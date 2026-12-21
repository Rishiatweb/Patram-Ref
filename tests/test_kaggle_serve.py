"""kaggle_serve.py: replaying the model's Docker launcher without Docker."""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_serve", ROOT / "scripts" / "gpu" / "kaggle_serve.py")
ks = importlib.util.module_from_spec(spec)
sys.modules["kaggle_serve"] = ks
spec.loader.exec_module(ks)

# Shaped like a typical vLLM launcher; the real one is gated and read at run time.
LAUNCHER = r"""#!/usr/bin/env bash
set -euo pipefail
GPU=$1; PORT=$2; MODEL_DIR=$3
HERE=$(cd "$(dirname "$0")" && pwd)
NAME="patram15-vllm-gpu${GPU}-${USER}"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus "device=${GPU}" --ipc=host -p "${PORT}:8000" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$HERE/patram15_vllm0.30.0_patched.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/patram.py:ro" \
  -e VLLM_USE_V1=1 \
  vllm/vllm-openai:v0.30.0 \
  --model /model --served-model-name patram --trust-remote-code --dtype bfloat16 \
  --max-model-len 32768 --port 8000
"""


def run_argv(model: Path) -> list[str]:
    patch = model / "vllm_patch" / "patram15_vllm0.30.0_patched.py"
    return ["run", "-d", "--name", "patram15-vllm-gpu0-kaggle", "--gpus", "device=0", "--ipc=host",
            "-p", "8000:8000", "-v", f"{model}:/model:ro",
            "-v", f"{patch}:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/patram.py:ro",
            "-e", "VLLM_USE_V1=1", "vllm/vllm-openai:v0.30.0",
            "--model", "/model", "--served-model-name", "patram", "--trust-remote-code",
            "--dtype", "bfloat16", "--max-model-len", "32768", "--port", "8000"]


@pytest.fixture
def model(tmp_path):
    d = tmp_path / "Patram1.5-7B"
    (d / "vllm_patch").mkdir(parents=True)
    (d / "vllm_patch" / "patram15_vllm0.30.0_patched.py").write_text("# patched\n")
    (d / "vllm_patch" / "launch_vllm.sh").write_text(LAUNCHER, newline="\n")
    return d


def test_parse_docker_run(model):
    run = ks.parse_docker_run(run_argv(model))
    assert run["image"] == "vllm/vllm-openai:v0.30.0"
    assert run["env"] == {"VLLM_USE_V1": "1"}
    assert [m["dst"] for m in run["mounts"]][0] == "/model"
    assert run["args"][:2] == ["--model", "/model"]
    assert ks.image_vllm_version(run["image"]) == "0.30.0"
    assert ks.image_vllm_version("ghcr.io/acme/server:latest") is None


def test_plan_maps_paths_patches_and_overrides(model, tmp_path):
    site = tmp_path / "site-packages"
    run = ks.parse_docker_run(run_argv(model))
    plan = ks.plan_server(run, site, n_gpus=2, dtype="float16", max_model_len=16384, port=8001,
                          served_name="patram", gpu_mem_util=0.9)
    cmd = plan["cmd"]
    assert cmd[:2] == ["vllm", "serve"]
    assert cmd[cmd.index("--model") + 1] == str(model)  # container path -> host path
    assert "--trust-remote-code" in cmd
    # Overridden flags appear exactly once, with our values.
    for flag, val in [("--dtype", "float16"), ("--port", "8001"), ("--max-model-len", "16384"),
                      ("--tensor-parallel-size", "2"), ("--served-model-name", "patram")]:
        assert cmd.count(flag) == 1 and cmd[cmd.index(flag) + 1] == val
    assert plan["patches"] == [{
        "src": str(model / "vllm_patch" / "patram15_vllm0.30.0_patched.py"),
        "dst": str(site / "vllm" / "model_executor" / "models" / "patram.py"),
        "container_dst": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/patram.py"}]
    assert plan["vllm_version"] == "0.30.0"
    assert any("float16" in d for d in plan["deviations"])
    assert not any("not reproduced" in d for d in plan["deviations"])


def test_unreproduced_file_mount_is_flagged(model, tmp_path):
    argv = run_argv(model)
    extra = model / "vllm_patch" / "hook.py"
    extra.write_text("")
    argv[argv.index("-e"):argv.index("-e")] = ["-v", f"{extra}:/opt/hook.py"]
    plan = ks.plan_server(ks.parse_docker_run(argv), tmp_path, 2, "float16", None, 8000, "patram", 0.9)
    assert any("/opt/hook.py" in d for d in plan["deviations"])


def test_token_never_in_plan(model, tmp_path):
    argv = run_argv(model)
    argv[argv.index("-e"):argv.index("-e")] = ["-e", "HF_TOKEN=hf_secret"]
    plan = ks.plan_server(ks.parse_docker_run(argv), tmp_path, 2, "float16", None, 8000, "patram", 0.9)
    assert "HF_TOKEN" not in plan["env"] and "hf_secret" not in " ".join(plan["cmd"])


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="needs bash with a POSIX PATH")
def test_record_launcher_captures_docker_run(model, monkeypatch):
    monkeypatch.setenv("USER", "kaggle")
    calls = ks.record_launcher(model / "vllm_patch" / "launch_vllm.sh", model, 8000)
    run = next(c for c in calls if c[0] == "run")
    assert run == run_argv(model)
    assert any(c[:2] == ["rm", "-f"] for c in calls)
