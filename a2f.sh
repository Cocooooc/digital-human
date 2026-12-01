#!/bin/bash
# Audio2Face-3D (NVIDIA) as the face. As root, after semtalk.sh:
#     bash a2f.sh inspect   model + ARKit<->FLAME tool layout, 10 s test   (done once)
#     bash a2f.sh run       Audio2Face on the 8 clips, 3 actors -> ARKit, jaw, eyes   (~40 min on a T4)
#     bash a2f.sh eval      ARKit -> SMPL-X, SemTalk body + A2F face, measures, videos (~10 min)
#     bash a2f.sh all       run + eval
# Output: $DL/a2f_eval.tgz
set -eo pipefail
if id kg444 >/dev/null 2>&1; then DL=/home/kg444; else DL=/root/results; fi; mkdir -p $DL
STAGE=${1:-inspect}
cd /root/digital-human
source /root/miniconda3/etc/profile.d/conda.sh
if ! curl -s -m 6 -o /dev/null https://huggingface.co; then export HF_ENDPOINT=https://hf-mirror.com; echo "  using $HF_ENDPOINT"; fi
export HF_HUB_DISABLE_XET=1
mkdir -p /root/a2f

a2f_env() {
  # its own env: onnxruntime-gpu must not disturb pantomatrix's torch
  if ! conda env list | grep -q "^a2f "; then
    CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes conda create -y -q -n a2f python=3.10
  fi
  conda activate a2f
  python -c "import onnxruntime" 2>/dev/null || pip install -q "onnxruntime-gpu>=1.21" \
    nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cuda-nvrtc-cu12 "numpy<2" scipy soundfile librosa "huggingface_hub<1.0"
}

case $STAGE in
  inspect)
    a2f_env
    PYTHONUNBUFFERED=1 python -u a2f_face.py inspect --out /root/a2f 2>&1 | tee /root/a2f/log_inspect.txt
    cp /root/a2f/inspect_a2f.txt $DL/ && (chown kg444 $DL/inspect_a2f.txt 2>/dev/null || true)
    echo "  done -> download $DL/inspect_a2f.txt" ;;
  run)
    a2f_env
    [ -f /root/a2f/model_v3/network.onnx ] || bash $0 inspect
    PYTHONUNBUFFERED=1 python -u a2f_run.py --out /root/a2f ${EMOTION:+--emotion $EMOTION} 2>&1 | tee /root/a2f/log_run.txt ;;
  eval)
    conda activate pantomatrix
    source /root/.render_env
    D=/root/a2f/eval
    PYTHONUNBUFFERED=1 python -u a2f_eval.py --out $D 2>&1 | tee /root/a2f/log_eval.txt
    # upper body: Lawrence | SemTalk + blink + gaze | SemTalk body + Audio2Face face
    for v in v1_lawrence v2_semtalk v3_a2f; do
      python face_export.py $D/$v.npz --audio $D/audio.wav --out-dir $D --keep-root --view upper --size 540 --label "$v" || true
    done
    ffmpeg -y -loglevel error -i $D/v1_lawrence_face.mp4 -i $D/v2_semtalk_face.mp4 -i $D/v3_a2f_face.mp4 \
      -filter_complex "[0:v][1:v][2:v]hstack=inputs=3[v]" -map "[v]" -map 0:a -c:v libx264 -crf 21 -pix_fmt yuv420p \
      -c:a aac $D/compare_a2f_upper.mp4 || true
    # face close-ups, where blinks, brows and eyes are visible
    mkdir -p $D/face
    for v in v1_lawrence v2_semtalk v3_a2f; do
      python face_export.py $D/$v.npz --audio $D/audio.wav --out-dir $D/face --keep-root --size 400 --label "$v" || true
    done
    ffmpeg -y -loglevel error -i $D/face/v1_lawrence_face.mp4 -i $D/face/v2_semtalk_face.mp4 -i $D/face/v3_a2f_face.mp4 \
      -filter_complex "[0:v][1:v][2:v]hstack=inputs=3[v]" -map "[v]" -map 0:a -c:v libx264 -crf 21 -pix_fmt yuv420p \
      -c:a aac $D/compare_a2f_face.mp4 || true
    cd /root && tar czf $DL/a2f_eval.tgz a2f/eval/a2f_vs_all.md a2f/eval/a2f_vs_all.json a2f/eval/eval_log.txt \
      a2f/eval/arkit_to_smplx_expr.npz a2f/run_log.txt a2f/run_stats.json \
      a2f/eval/compare_a2f_upper.mp4 a2f/eval/compare_a2f_face.mp4 2>/dev/null || true
    (chown kg444 $DL/a2f_eval.tgz 2>/dev/null || true); ls -lh $DL/a2f_eval.tgz
    echo "  done -> download $DL/a2f_eval.tgz" ;;
  all) bash $0 run && bash $0 eval ;;
  *) echo "usage: bash a2f.sh inspect|run|eval|all" ;;
esac
