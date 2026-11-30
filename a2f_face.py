"""
Audio2Face-3D (NVIDIA, v3.0 diffusion) as the FACE of our digital human.

Step 1 (this file, `inspect`): download the released model and the ARKit<->FLAME
conversion that BEAT2 itself was built with, print every file's layout, and run
the network on 10 s of real speech. Nothing here is guessed: the next step
(`run`, written from this output) needs the exact shapes, units and names.

    python a2f_face.py inspect --out /root/a2f      (env: a2f, see a2f.sh)

What the SDK does, read from its source (Audio2Face-3D-SDK, MIT):
  - network.onnx inputs: window (audio samples), identity (one-hot actor),
    emotion, input_latents (GRU state, carried chunk to chunk), noise.
    outputs: prediction (frames x [skin | tongue | jaw | eyes]), output_latents.
  - each call returns left + center + right frames; only the center is kept.
  - skin = neutral + strength * prediction            (vertex deltas)
  - jaw  = rigid fit (Kabsch) of 5 points against neutral_jaw
  - eyes = offset + strength * prediction + saccade_strength * saccade track
           (saccade_rot_matrix: a recorded track, 30 fps, looped)
  - ARKit weights = bounded least squares of skin against bs_skin_<actor>.npz
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["inspect"])
ap.add_argument("--out", default="/root/a2f")
ap.add_argument("--model-repo", default="nvidia/Audio2Face-3D-v3.0")
ap.add_argument("--tools-repo", default="haiyangliu0/BEAT2_Tools")
ap.add_argument("--audio", default="/root/semtalk_eval/audio.wav", help="any 16 kHz speech; falls back to a tone")
ap.add_argument("--actor", default="Claire")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
MODEL = OUT / "model_v3"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def show_array(name, x):
    x = np.asarray(x)
    if x.size == 0:
        say(f"    {name:<32} {str(x.shape):<22} {x.dtype}  (empty)")
    elif x.dtype.kind in "fiu":
        say(f"    {name:<32} {str(x.shape):<22} {x.dtype}  min {x.min():.4g}  max {x.max():.4g}  mean {x.mean():.4g}")
    else:
        v = x.tolist() if x.size <= 60 else f"{x.size} items, first {x.ravel()[:8].tolist()}"
        say(f"    {name:<32} {str(x.shape):<22} {x.dtype}  {v}")


def show_npz(p):
    say(f"  -- {p.name}")
    try:
        d = np.load(p, allow_pickle=False)
    except Exception:
        d = np.load(p, allow_pickle=True)
    for k in d.files:
        show_array(k, d[k])


def show_json(p):
    say(f"  -- {p.name}")
    for line in json.dumps(json.loads(p.read_text() or "{}"), indent=1).splitlines():
        say("    " + line)


# =============================================================================
say("== 1. download ==")
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

t = time.time()
snapshot_download(args.model_repo, local_dir=str(MODEL))
say(f"  {args.model_repo} -> {MODEL}  ({time.time() - t:.0f}s)")
z = Path(hf_hub_download(args.tools_repo, "ARkit_FLAME.zip", repo_type="dataset", local_dir=str(OUT)))
say(f"  {args.tools_repo}/ARkit_FLAME.zip -> {z}")

# =============================================================================
say("\n== 2. model files ==")
for p in sorted(MODEL.glob("*.json")):
    if p.name.startswith("bs_") and args.actor not in p.name:
        continue
    show_json(p)
for p in sorted(MODEL.glob("*.npz")):
    if args.actor in p.name or not any(a in p.name for a in ("Claire", "James", "Mark")):
        show_npz(p)
bs = np.load(MODEL / f"bs_skin_{args.actor}.npz", allow_pickle=True)
if "poseNames" in bs.files:
    say("  ARKit-style pose names in bs_skin:", ", ".join(map(str, bs["poseNames"].tolist())))

# =============================================================================
say("\n== 3. ARkit_FLAME.zip ==")
ark = OUT / "arkit_flame"
with zipfile.ZipFile(z) as zf:
    for i in zf.infolist():
        say(f"  {i.filename:<60} {i.file_size:>10}")
    zf.extractall(ark)
for p in sorted(ark.rglob("*")):
    if p.suffix == ".npz":
        show_npz(p)
    elif p.suffix == ".npy":
        say(f"  -- {p.relative_to(ark)}")
        show_array(p.stem, np.load(p, allow_pickle=True))
    elif p.suffix in (".json", ".txt", ".csv", ".py", ".md") and p.stat().st_size < 20000:
        say(f"  -- {p.relative_to(ark)}")
        for line in p.read_text(errors="replace").splitlines()[:60]:
            say("    " + line)
    elif p.suffix in (".pkl", ".pickle"):
        import pickle
        say(f"  -- {p.relative_to(ark)}")
        try:
            with open(p, "rb") as fh:
                obj = pickle.load(fh, encoding="latin1")
        except Exception as e:
            say(f"    (cannot unpickle: {type(e).__name__}: {e})")
            continue
        items = obj.items() if isinstance(obj, dict) else [("object", obj)]
        for k, v in items:
            if hasattr(v, "shape"):
                show_array(str(k), v)
            else:
                say(f"    {k}: {type(v).__name__} {str(v)[:120]}")
    elif p.is_file():
        say(f"  -- {p.relative_to(ark)}  ({p.stat().st_size} bytes)")

# =============================================================================
say("\n== 4. network ==")
import onnxruntime as ort  # noqa: E402

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        say(f"  preload_dlls: {e}")
say(f"  onnxruntime {ort.__version__}, available: {ort.get_available_providers()}")
so = ort.SessionOptions()
t = time.time()
sess = ort.InferenceSession(str(MODEL / "network.onnx"), so,
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
say(f"  loaded in {time.time() - t:.0f}s, using {sess.get_providers()}")
for i in sess.get_inputs():
    say(f"  input  {i.name:<16} {i.shape} {i.type}")
for o in sess.get_outputs():
    say(f"  output {o.name:<16} {o.shape} {o.type}")

info = json.loads((MODEL / "network_info.json").read_text())
P, A = info["params"], info["audio_params"]
nL, nC, nR = P["num_frames_left_truncate"], P["num_frames_center"], P["num_frames_right_truncate"]
frames = nL + nC + nR
dim = P["skin_size"] + P["tongue_size"] + P["jaw_size"] + P["eyes_size"]
ids = P["identities"]
say(f"  identities {ids}, emotions {P['emotions']}, frames/call {nL}+{nC}+{nR}, dim {dim}, "
    f"buffer {A['buffer_len']} samples, padding {A.get('padding_left')}/{A.get('padding_right')}, sr {A['samplerate']}")

# 10 s of speech, chunk by chunk, GRU state carried over: only to see shapes, ranges and speed
sr = A["samplerate"]
try:
    import soundfile as sf
    audio, asr = sf.read(args.audio, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(1)
    if asr != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=asr, target_sr=sr)
    say(f"  audio {args.audio}: {len(audio) / sr:.1f}s")
except Exception as e:
    say(f"  no audio ({e}); using a tone")
    tt = np.arange(10 * sr) / sr
    audio = (0.1 * np.sin(2 * np.pi * 180 * tt) * (np.sin(2 * np.pi * 3 * tt) > 0)).astype(np.float32)
audio = audio[:10 * sr]

ident = np.zeros((1, len(ids)), np.float32)
ident[0, ids.index(args.actor) if args.actor in ids else 0] = 1
shape = {i.name: i.shape for i in sess.get_inputs()}
emo_shape = [1] + [d if isinstance(d, int) else 1 for d in shape["emotion"][1:]]
emotion = np.zeros(emo_shape, np.float32)
if "default_emotion" in P:
    de = np.asarray(P["default_emotion"], np.float32)
    emotion[...] = de.reshape([1] * (len(emo_shape) - 1) + [-1])[..., :emo_shape[-1]]
lat_shape = [d if isinstance(d, int) else 1 for d in shape["input_latents"]]
latents = np.zeros(lat_shape, np.float32)
noise_shape = [1] + [d if isinstance(d, int) else 1 for d in shape["noise"][1:]]
buf, pad_l = A["buffer_len"], A.get("padding_left", 0)
stride = buf * nC // frames
say(f"  emotion {emo_shape}, latents {lat_shape}, noise {noise_shape}, stride {stride} samples")
padded = np.concatenate([np.zeros(pad_l, np.float32), audio, np.zeros(buf, np.float32)])
preds, t0, k = [], time.time(), 0
while k * stride < len(audio):
    w = padded[k * stride:k * stride + buf][None]
    feed = {"window": w, "identity": ident, "emotion": emotion, "input_latents": latents,
            "noise": np.random.default_rng(k).standard_normal(noise_shape).astype(np.float32)}
    pred, latents = sess.run(["prediction", "output_latents"], feed)
    preds.append(pred[0, nL:nL + nC])
    k += 1
pred = np.concatenate(preds)
el = time.time() - t0
say(f"  {k} calls in {el:.1f}s -> {len(pred)} frames ({len(pred) / 30 / max(el, 1e-6):.1f}x real time)")
o = 0
for name in ("skin_size", "tongue_size", "jaw_size", "eyes_size"):
    n = P[name]
    show_array(name.replace("_size", ""), pred[:, o:o + n])
    o += n
eyes = pred[:, -P["eyes_size"]:]
say("  eyes per channel  min", np.round(eyes.min(0), 3).tolist(), " max", np.round(eyes.max(0), 3).tolist())
jaw = pred[:, P["skin_size"] + P["tongue_size"]:P["skin_size"] + P["tongue_size"] + P["jaw_size"]]
say("  jaw (5 points x 3) range per channel", np.round(jaw.max(0) - jaw.min(0), 3).tolist())
np.save(OUT / "inspect_pred.npy", pred)
(OUT / "inspect_a2f.txt").write_text("\n".join(LOG))
say(f"\n  -> {OUT}/inspect_a2f.txt")
