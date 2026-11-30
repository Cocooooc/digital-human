#!/bin/bash
# Audio2Face-3D (NVIDIA) as the face. As root:
#     bash a2f.sh inspect     download the model + ARKit<->FLAME tool, print their layout,
#                             run the network on 10 s of speech (~10 min, first time ~15)
# Output: $DL/inspect_a2f.txt  -> send it to Claude; the `run` stage is written from it.
set -eo pipefail
if id kg444 >/dev/null 2>&1; then DL=/home/kg444; else DL=/root/results; fi; mkdir -p $DL
STAGE=${1:-inspect}
cd /root/digital-human
source /root/miniconda3/etc/profile.d/conda.sh
# its own env: onnxruntime-gpu must not disturb pantomatrix's torch
if ! conda env list | grep -q "^a2f "; then
  CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes conda create -y -q -n a2f python=3.10
fi
conda activate a2f
python -c "import onnxruntime" 2>/dev/null || pip install -q "onnxruntime-gpu>=1.21" \
  nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
  nvidia-cuda-nvrtc-cu12 "numpy<2" scipy soundfile librosa "huggingface_hub<1.0"
if ! curl -s -m 6 -o /dev/null https://huggingface.co; then export HF_ENDPOINT=https://hf-mirror.com; echo "  using $HF_ENDPOINT"; fi
export HF_HUB_DISABLE_XET=1
mkdir -p /root/a2f
case $STAGE in
  inspect)
    PYTHONUNBUFFERED=1 python -u a2f_face.py inspect --out /root/a2f 2>&1 | tee /root/a2f/log_inspect.txt
    cp /root/a2f/inspect_a2f.txt $DL/ && (chown kg444 $DL/inspect_a2f.txt 2>/dev/null || true)
    ls -lh $DL/inspect_a2f.txt
    echo "  done -> download $DL/inspect_a2f.txt" ;;
  *) echo "usage: bash a2f.sh inspect" ;;
esac
