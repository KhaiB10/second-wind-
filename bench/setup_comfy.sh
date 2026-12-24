#!/usr/bin/env bash
# Install ComfyUI, a PyTorch that still supports Pascal, and Z-Image Turbo into one folder. Safe to run again: it resumes.
# usage: bench/setup_comfy.sh /data/second-wind-studio      (needs about 35 GB free; downloads about 25 GB)
set -euo pipefail
root=${1:?usage: setup_comfy.sh FOLDER}; repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root"; cd "$root"
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
[ "$free" -ge 35 ] || [ -f .ready ] || { echo "only ${free} GB free in $root; 35 GB needed"; exit 1; }
export PIP_CACHE_DIR="$root/.pip" TMPDIR="$root/.tmp"; mkdir -p "$TMPDIR"          # keep the main drive clear

echo "[1/4] ComfyUI"
commit=25c0ed2                                                                    # the version this node was tested with
[ -d ComfyUI/.git ] || git clone -q https://github.com/comfyanonymous/ComfyUI
git -C ComfyUI checkout -q "$commit"
echo "[2/4] Python packages"
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126   # newer CUDA builds drop Pascal
venv/bin/pip install -q -r ComfyUI/requirements.txt ninja setuptools
venv/bin/pip uninstall -q -y triton || true                                       # not used on Pascal
ln -sfn "$repo" ComfyUI/custom_nodes/second-wind

echo "[3/4] Z-Image Turbo, 20.7 GB"
hub=https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files
for f in vae/ae text_encoders/qwen_3_4b diffusion_models/z_image_turbo_bf16; do
  to=ComfyUI/models/$f.safetensors
  [ -f "$to" ] && continue
  echo "  $f"
  curl -fsSL --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$to.part" "$hub/$f.safetensors"
  venv/bin/python - "$to.part" <<'PY'
import json, os, sys
p = sys.argv[1]
with open(p, "rb") as f:
    n = int.from_bytes(f.read(8), "little"); h = json.loads(f.read(n))
want = 8 + n + max(v["data_offsets"][1] for k, v in h.items() if k != "__metadata__")
if want != os.path.getsize(p): sys.exit(f"{p}: {os.path.getsize(p)} bytes, expected {want}. Run this again to resume.")
PY
  mv "$to.part" "$to"
done
echo "[4/4] checking the card"
TORCH_CUDA_ARCH_LIST=6.1 venv/bin/python -c "import torch; x = torch.ones(8, 8, device='cuda'); assert (x @ x)[0, 0] == 8; print('  PyTorch', torch.__version__, 'works on', torch.cuda.get_device_name())"
rm -rf .pip .tmp; touch .ready; echo "ready: $root"
