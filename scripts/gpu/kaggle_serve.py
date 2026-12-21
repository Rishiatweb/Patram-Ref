"""Serve Patram 1.5 on a Kaggle notebook (2x T4, no Docker), then run the smoke test.

The model card's launcher, ``vllm_patch/launch_vllm.sh``, starts a vLLM Docker container with
the model's patch files mounted in. Kaggle has no Docker, so this script runs that launcher once
with a stand-in ``docker`` on PATH that only records its arguments. From the recorded
``docker run`` it takes the vLLM image version, the patch files and where they go, the
environment and the server flags, and reproduces them without a container:

    pip install vllm==<image version>  ->  copy each patch file to the path it was mounted at
    ->  vllm serve <the launcher's flags>  with these changes for 2x T4:
        --tensor-parallel-size 2   (the weights do not fit one 16 GB card)
        --dtype float16            (T4 has no BF16; recorded as a deviation)
        --max-model-len 16384      (KV cache room; a page needs ~2.5k image + 8k output tokens)

Every change from the launcher is listed under ``deviations`` in results/env/server.json.
Safe to re-run: finished steps are skipped. In a Kaggle notebook (GPU T4 x2, internet on,
HF_TOKEN added under Add-ons > Secrets):

    !python scripts/gpu/kaggle_serve.py

Locally, ``--plan-only`` stops after printing the server command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from importlib import metadata
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "manifests" / "model.json"
ENV_DIR = ROOT / "results" / "env"

# docker run options that take a value (the rest are flags). Enough for vLLM launchers.
VALUE_OPTS = {
    "-v", "--volume", "-e", "--env", "--env-file", "-p", "--publish", "--name", "--network", "--net",
    "--ipc", "--shm-size", "--gpus", "--entrypoint", "-w", "--workdir", "--runtime", "-u", "--user",
    "--ulimit", "--mount", "--device", "--cpus", "-m", "--memory", "--restart", "-l", "--label",
    "--cap-add", "--security-opt", "--log-driver", "--log-opt", "--pid", "--hostname", "-h",
}
# Server flags this script sets itself; the launcher's values for them are replaced.
OVERRIDDEN = {"--tensor-parallel-size", "-tp", "--dtype", "--port", "--host", "--max-model-len",
              "--gpu-memory-utilization", "--served-model-name"}


def say(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


def die(msg: str) -> None:
    sys.exit(f"ERROR: {msg}")


# ---------------------------------------------------------------- reading the launcher


def record_launcher(launcher: Path, model_dir: Path, port: int, timeout: int = 120) -> list[list[str]]:
    """Run the launcher with a recording ``docker``; return every docker invocation's argv."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "docker.jsonl"
        shim = Path(tmp) / "docker"
        shim.write_text(
            "#!/usr/bin/env bash\n"
            f'"{sys.executable}" -c \'import json,sys; '
            f'open(sys.argv[1], "a").write(json.dumps(sys.argv[2:]) + "\\n")\' "{log}" "$@"\n'
        )
        shim.chmod(0o755)
        env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ.get('PATH', '')}"}
        env.setdefault("USER", "kaggle")
        r = subprocess.run(["bash", str(launcher), "0", str(port), str(model_dir)], env=env,
                           capture_output=True, text=True, timeout=timeout)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        if not any(c[:1] == ["run"] for c in calls):
            die(f"the launcher made no 'docker run' call (exit {r.returncode}).\n"
                f"stdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}")
        return calls


def parse_docker_run(argv: list[str]) -> dict:
    """Split ``docker run ...`` into options, image and container command."""
    assert argv and argv[0] == "run", argv
    opts: dict[str, list[str]] = {}
    i = 1
    while i < len(argv):
        a = argv[i]
        if not a.startswith("-"):
            break
        name, eq, val = a.partition("=")
        if name in VALUE_OPTS:
            if not eq:
                i += 1
                val = argv[i]
            opts.setdefault(name, []).append(val)
        else:
            opts.setdefault(name, []).append("")
        i += 1
    if i >= len(argv):
        die(f"no image in docker run: {argv}")
    mounts = []
    for v in opts.get("-v", []) + opts.get("--volume", []):
        drive = v[:2] if len(v) > 2 and v[1] == ":" and v[2] in "\\/" else ""  # Windows host path
        parts = v[len(drive):].split(":")
        parts[0] = drive + parts[0]
        mounts.append({"src": parts[0], "dst": parts[1], "mode": parts[2] if len(parts) > 2 else "rw"})
    env = {}
    for e in opts.get("-e", []) + opts.get("--env", []):
        k, _, val = e.partition("=")
        env[k] = val if _ else os.environ.get(k, "")
    entry = opts.get("--entrypoint", [None])[-1]
    return {"image": argv[i], "mounts": mounts, "env": env, "entrypoint": entry, "args": argv[i + 1:],
            "options": opts}


def image_vllm_version(image: str) -> str | None:
    """'vllm/vllm-openai:v0.30.0' -> '0.30.0'; None for an image that is not vLLM's own."""
    name, _, tag = image.rpartition(":")
    if "vllm" not in name or not tag:
        return None
    tag = tag.lstrip("v")
    return tag if tag[:1].isdigit() else None


def _map_path(value: str, mounts: list[dict]) -> str:
    """Replace a container path with the host path mounted there."""
    for m in sorted(mounts, key=lambda m: -len(m["dst"])):
        dst = m["dst"].rstrip("/")
        if value == dst or value.startswith(dst + "/"):
            return m["src"].rstrip("/") + value[len(dst):]
    return value


def _strip_flags(args: list[str], flags: set[str]) -> list[str]:
    """Remove ``--flag value`` and ``--flag=value`` for the given flags."""
    out, i = [], 0
    while i < len(args):
        name = args[i].split("=", 1)[0]
        if name in flags:
            if "=" not in args[i] and i + 1 < len(args) and not args[i + 1].startswith("--"):
                i += 1
            i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def plan_server(run: dict, site_packages: Path, n_gpus: int, dtype: str, max_model_len: int | None,
                port: int, served_name: str, gpu_mem_util: float) -> dict:
    """Turn a parsed ``docker run`` into a local install-and-serve plan."""
    mounts = run["mounts"]
    patches, deviations = [], []
    for m in mounts:
        src = Path(m["src"])
        if not src.is_file():
            continue  # directories: the model itself, caches
        dst = m["dst"]
        if "/site-packages/" in dst or "/dist-packages/" in dst:
            rel = dst.split("/site-packages/" if "/site-packages/" in dst else "/dist-packages/", 1)[1]
            patches.append({"src": str(src), "dst": str(site_packages / rel), "container_dst": dst})
        # Other file mounts are used through their path in the command, which _map_path rewrites.

    if run["entrypoint"]:
        cmd = [_map_path(run["entrypoint"], mounts)]
    else:
        cmd = ["vllm", "serve"]  # the vllm/vllm-openai image's entrypoint
    args = [_map_path(a, mounts) for a in run["args"]]
    if args[:2] == ["vllm", "serve"]:
        args = args[2:]
    env = {k: _map_path(v, mounts) for k, v in run["env"].items() if k not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}
    kept = _strip_flags(args, OVERRIDDEN)  # the launcher's own values stay in `launcher_args`
    unmapped = [m["dst"] for m in mounts if Path(m["src"]).is_file() and m["dst"] not in
                {p["container_dst"] for p in patches} and not any(m["src"] in a for a in kept + list(env.values()))]
    if unmapped:
        deviations.append(f"file mounts not reproduced (check by hand): {unmapped}")
    cmd += kept + ["--tensor-parallel-size", str(n_gpus), "--dtype", dtype, "--port", str(port),
                   "--host", "127.0.0.1", "--served-model-name", served_name,
                   "--gpu-memory-utilization", str(gpu_mem_util)]
    if max_model_len:
        cmd += ["--max-model-len", str(max_model_len)]

    if dtype not in ("bfloat16", "auto"):
        deviations.append(f"dtype {dtype}: the GPU has no BF16; the model card serves BF16")
    if n_gpus > 1:
        deviations.append(f"tensor parallel over {n_gpus} GPUs; the launcher uses one")
    if max_model_len:
        deviations.append(f"max_model_len {max_model_len} (model context 32768) to fit the KV cache")
    deviations.append("no Docker: vLLM from PyPI with the launcher's patch files copied into site-packages")
    return {"vllm_version": image_vllm_version(run["image"]), "image": run["image"], "patches": patches,
            "cmd": cmd, "env": env, "deviations": deviations, "launcher_args": run["args"]}


# ---------------------------------------------------------------- machine steps


def gpus() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        name, mib, cc = [x.strip() for x in line.split(",")]
        rows.append({"name": name, "memory_mib": int(mib), "compute_cap": float(cc)})
    return rows


def hf_token() -> None:
    """Put the token in HF_TOKEN from the environment or Kaggle secrets. Never printed."""
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001
        die("HF_TOKEN not found: add it in the notebook under Add-ons > Secrets, "
            "after accepting the model's terms on Hugging Face")


def download(model_dir: Path) -> None:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verify = [sys.executable, str(ROOT / "scripts" / "model_manifest.py"), "verify", str(model_dir)]
    if subprocess.run(verify, capture_output=True).returncode == 0:
        print("already downloaded and verified")
        return
    from huggingface_hub import snapshot_download

    snapshot_download(m["repo_id"], revision=m["revision"], local_dir=str(model_dir))
    if subprocess.run(verify).returncode != 0:
        die("download does not match data/manifests/model.json")


def install_vllm(version: str | None) -> str:
    try:
        have = metadata.version("vllm")
    except metadata.PackageNotFoundError:
        have = None
    if version and have != version:
        print(f"installing vllm=={version} (have {have})")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"vllm=={version}"], check=True)
    elif not version and not have:
        die("the launcher's image is not a vLLM image with a version tag; pass --vllm-version")
    return metadata.version("vllm")


def apply_patches(patches: list[dict]) -> dict[str, str]:
    hashes = {}
    for p in patches:
        src, dst = Path(p["src"]), Path(p["dst"])
        orig = dst.with_name(dst.name + ".orig")
        if dst.exists() and not orig.exists():
            shutil.copy2(dst, orig)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
        print(f"patched {dst}")
    return hashes


def serving(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).ok
    except requests.RequestException:
        return False


def start(plan: dict, port: int, log_path: Path, wait_s: int) -> None:
    env = {**os.environ, **plan["env"]}
    log = log_path.open("ab")
    proc = subprocess.Popen(plan["cmd"], env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)  # keeps serving after this script exits
    (ENV_DIR / "vllm.pid").write_text(str(proc.pid))
    print(f"vllm pid {proc.pid}, log {log_path}")
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:]
            die(f"vllm exited with code {proc.returncode}:\n{tail}")
        if serving(port):
            print(f"up after {time.time() - t0:.0f} s")
            return
        time.sleep(10)
    die(f"server not up after {wait_s} s; see {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "models" / "Patram1.5-7B")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, help="default: 16384 on GPUs under 20 GB, else the model's")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--vllm-version", help="override the version read from the launcher's image tag")
    ap.add_argument("--wait", type=int, default=1500, help="seconds to wait for the API")
    ap.add_argument("--plan-only", action="store_true", help="print the server command and stop")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    ENV_DIR.mkdir(parents=True, exist_ok=True)

    say("Preflight")
    cards = gpus()
    if not cards:
        die("no NVIDIA GPU: in Kaggle, set Accelerator to 'GPU T4 x2'")
    for c in cards:
        print(f"{c['name']}: {c['memory_mib']} MiB, compute {c['compute_cap']}")
    total = sum(c["memory_mib"] for c in cards)
    if total < 28000:
        die(f"{total} MiB of GPU memory in all; Patram 1.5 needs about 28000 MiB over 2 GPUs or 22000 on one")
    dtype = "bfloat16" if min(c["compute_cap"] for c in cards) >= 8.0 else "float16"
    small = min(c["memory_mib"] for c in cards) < 20000
    max_len = a.max_model_len or (16384 if small else None)
    hf_token()

    say(f"Model -> {a.model_dir}")
    download(a.model_dir)

    say("Read the model's launcher")
    launcher = a.model_dir / "vllm_patch" / "launch_vllm.sh"
    if not launcher.exists():
        die(f"{launcher} not found")
    calls = record_launcher(launcher, a.model_dir, a.port)
    run = parse_docker_run(next(c for c in calls if c[:1] == ["run"]))
    site = Path(sysconfig.get_paths()["purelib"])
    plan = plan_server(run, site, len(cards), dtype, max_len, a.port, "patram", a.gpu_memory_utilization)
    if a.vllm_version:
        plan["vllm_version"] = a.vllm_version
    print(json.dumps({k: plan[k] for k in ("image", "vllm_version", "patches", "cmd", "deviations")}, indent=2))
    if a.plan_only:
        return 0

    say("Server")
    if serving(a.port):
        print(f"already serving on port {a.port}")
        installed = metadata.version("vllm")
        patch_hashes = {Path(p["src"]).name: hashlib.sha256(Path(p["src"]).read_bytes()).hexdigest()
                        for p in plan["patches"]}
    else:
        installed = install_vllm(plan["vllm_version"])
        patch_hashes = apply_patches(plan["patches"])
        start(plan, a.port, ENV_DIR / "vllm.log", a.wait)

    say("Record the server build")
    record = {
        "platform": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "local",
        "launcher": "vllm_patch/launch_vllm.sh, replayed without Docker by scripts/gpu/kaggle_serve.py",
        "launcher_image": plan["image"],
        "vllm": installed,
        "gpus": cards,
        "cmd": plan["cmd"],
        "deviations": plan["deviations"],
        "vllm_patch_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted((a.model_dir / "vllm_patch").iterdir()) if p.is_file()},
        "patched_files": patch_hashes,
    }
    (ENV_DIR / "server.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))

    if a.skip_smoke:
        return 0
    say("Smoke test")
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_patram.py"),
                           "--url", f"http://127.0.0.1:{a.port}/v1", "--out", str(ENV_DIR / "smoke.json")]).returncode


if __name__ == "__main__":
    sys.exit(main())
