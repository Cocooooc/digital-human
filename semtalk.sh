#!/bin/bash
# SemTalk (25-speaker release) vs EMAGE on the same clips as final_eval.sh.
# Needs restore.sh done once on this machine (pantomatrix env, EMAGE weights, SMPL-X, renderer).
# As root:
#     bash semtalk.sh                 (~15-20 min)
#     FT=/root/speaker4/final bash semtalk.sh   optional: also regenerate a fine-tuned EMAGE
# Output: $DL/semtalk_eval.tgz  (semtalk_vs_emage.md/json, log.txt, compare_semtalk_4way.mp4, compare_semtalk_face.mp4)
set -eo pipefail
# where results are left for download: the GCP login user's home, or /root/results elsewhere
if id kg444 >/dev/null 2>&1; then DL=/home/kg444; else DL=/root/results; fi; mkdir -p $DL
cd /root/digital-human
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pantomatrix
source /root/.render_env
# huggingface.co is unreachable from mainland China: use the mirror there.
if ! curl -s -m 6 -o /dev/null https://huggingface.co; then export HF_ENDPOINT=https://hf-mirror.com; echo "  using $HF_ENDPOINT"; fi
export HF_HUB_DISABLE_XET=1
pip install -q remotezip >/dev/null 2>&1 || echo "  (remotezip not installed: will download the whole prediction zip)"
D=/root/semtalk_eval
mkdir -p $D
PYTHONUNBUFFERED=1 python -u semtalk_eval.py --out $D ${FT:+--ft $FT} 2>&1 | tee $D/log.txt

# upper body, same framing as final_eval.sh: Lawrence | EMAGE original | SemTalk | SemTalk + blink + gaze
for v in v1_lawrence v2_original v3_semtalk v4_semtalk_full; do
  python face_export.py $D/$v.npz --audio $D/audio.wav --out-dir $D --keep-root --view upper --size 540 --label "$v" || true
done
ffmpeg -y -loglevel error -i $D/v1_lawrence_face.mp4 -i $D/v2_original_face.mp4 -i $D/v3_semtalk_face.mp4 -i $D/v4_semtalk_full_face.mp4 \
  -filter_complex "[0:v][1:v][2:v][3:v]hstack=inputs=4[v]" -map "[v]" -map 0:a -c:v libx264 -crf 21 -pix_fmt yuv420p \
  -c:a aac $D/compare_semtalk_4way.mp4 || true
# face close-ups: Lawrence | SemTalk | SemTalk + blink + gaze
mkdir -p $D/face
for v in v1_lawrence v3_semtalk v4_semtalk_full; do
  python face_export.py $D/$v.npz --audio $D/audio.wav --out-dir $D/face --keep-root --size 400 --label "$v" || true
done
ffmpeg -y -loglevel error -i $D/face/v1_lawrence_face.mp4 -i $D/face/v3_semtalk_face.mp4 -i $D/face/v4_semtalk_full_face.mp4 \
  -filter_complex "[0:v][1:v][2:v]hstack=inputs=3[v]" -map "[v]" -map 0:a -c:v libx264 -crf 21 -pix_fmt yuv420p \
  -c:a aac $D/compare_semtalk_face.mp4 || true

cd /root && tar czf $DL/semtalk_eval.tgz semtalk_eval/semtalk_vs_emage.md semtalk_eval/semtalk_vs_emage.json \
  semtalk_eval/log.txt semtalk_eval/compare_semtalk_4way.mp4 semtalk_eval/compare_semtalk_face.mp4 2>/dev/null || true
chown kg444 $DL/semtalk_eval.tgz 2>/dev/null || true
ls -lh $DL/semtalk_eval.tgz
echo "  done -> download $DL/semtalk_eval.tgz"
