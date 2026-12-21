#!/usr/bin/env bash
# Set up and start the Patram 1.5 server on a Linux GPU machine, then run the smoke test.
# Safe to re-run: steps that are already done are checked and skipped.
#
#   export HF_TOKEN=...            # Hugging Face token with the model's access terms accepted
#   bash scripts/gpu/setup_server.sh [GPU_ID=0] [PORT=8000] [MODEL_DIR=$HOME/models/Patram1.5-7B]
#
# Needs: NVIDIA driver, Docker with the NVIDIA container toolkit, >= 22 GB of GPU memory
# (BF16 weights are ~15.5 GB; the rest is KV cache), and the Python environment from
# requirements/gpu-linux-py312.txt (see README, "GPU setup").
#
# Steps: preflight -> download the pinned revision -> verify hashes -> start the model's own
# vllm_patch/launch_vllm.sh -> wait for the API -> record the server -> smoke test.
set -euo pipefail

GPU_ID=${1:-0}
PORT=${2:-8000}
MODEL_DIR=${3:-$HOME/models/Patram1.5-7B}
MIN_MIB=${MIN_GPU_MIB:-22000}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
ENV_DIR=results/env
mkdir -p "$ENV_DIR"

REPO=$(python -c "import json;print(json.load(open('data/manifests/model.json'))['repo_id'])")
REV=$(python -c "import json;print(json.load(open('data/manifests/model.json'))['revision'])")
CONTAINER="patram15-vllm-gpu${GPU_ID}-${USER}"   # the name launch_vllm.sh uses (model card)

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

say "Preflight"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver"
GPU_LINE=$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits)
GPU_MIB=$(echo "$GPU_LINE" | cut -d, -f2 | tr -d ' ')
echo "GPU $GPU_ID: $GPU_LINE"
[ "$GPU_MIB" -ge "$MIN_MIB" ] || die "GPU has ${GPU_MIB} MiB; Patram 1.5 in BF16 needs about ${MIN_MIB} MiB (set MIN_GPU_MIB to override)"
command -v docker >/dev/null || die "docker not found"
docker info --format '{{json .Runtimes}}' | grep -q nvidia \
  || die "Docker has no nvidia runtime: install the NVIDIA container toolkit"
[ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is not set (accept the terms at https://huggingface.co/$REPO first)"
python -c "import patram_ref, huggingface_hub" 2>/dev/null \
  || die "Python environment missing: uv pip sync requirements/gpu-linux-py312.txt && uv pip install -e . --no-deps"

say "Model $REPO@$REV -> $MODEL_DIR"
if python scripts/model_manifest.py verify "$MODEL_DIR" >/dev/null 2>&1; then
  echo "already downloaded and verified"
else
  # The token is read from HF_TOKEN; it is never put on a command line.
  hf download "$REPO" --revision "$REV" --local-dir "$MODEL_DIR"
  python scripts/model_manifest.py verify "$MODEL_DIR" || die "download does not match data/manifests/model.json"
fi

say "Server"
if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
  echo "already serving on port $PORT"
else
  # The model's own launcher (Docker + its vLLM patch). Set HOST_NET=1 if the Docker bridge
  # network is broken ("veth... Device does not exist"), as the model card advises.
  bash "$MODEL_DIR/vllm_patch/launch_vllm.sh" "$GPU_ID" "$PORT" "$MODEL_DIR"
  printf 'waiting for the API'
  for _ in $(seq 1 90); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then echo " up"; break; fi
    printf '.'; sleep 10
  done
  curl -sf "http://localhost:$PORT/v1/models" >/dev/null || {
    docker logs --tail 50 "$CONTAINER" || true
    die "server did not come up within 15 minutes"
  }
fi

say "Record the server build"
python - "$CONTAINER" "$MODEL_DIR" "$ENV_DIR/server.json" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
container, model_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None
image = sh("docker", "inspect", "--format", "{{.Config.Image}}", container)
record = {
    "container": container,
    "image": image,
    "image_digest": sh("docker", "image", "inspect", "--format", "{{json .RepoDigests}}", image) if image else None,
    "container_args": sh("docker", "inspect", "--format", "{{json .Args}}", container),
    "vllm_patch_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((model_dir / "vllm_patch").iterdir()) if p.is_file()},
    "nvidia_smi": sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
}
out.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
PY

say "Smoke test"
python scripts/smoke_patram.py --url "http://localhost:$PORT/v1" --out "$ENV_DIR/smoke.json"
