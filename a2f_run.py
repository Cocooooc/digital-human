"""
Audio2Face-3D v3.0 on our clips -> ARKit weights, jaw rotation, eye rotations (30 fps).

Re-implements the SDK's diffusion pipeline in Python (no C++/TensorRT build),
following Audio2Face-3D-SDK (MIT) line by line where it matters:

  windows   1 s of audio per call (buffer_len), stride 0.5 s, the stream padded
            with padding_left zeros; each call returns 60 frames at 60 fps,
            frames 15..45 are kept (executor_diffusion_core.cpp GetProgressParameters)
  timing    frame F of the kept stream sits at F/60 - 0.75 s; frames before 0
            are dropped (executor_diffusion.cpp: "target < 0 -> skip")
  state     GRU latents carried call to call, fresh N(0,1) noise every call
  skin      delta * skin_strength + lip_open_pose_delta * lip_open_offset
            - eye_close_pose_delta * eyelid_open_offset   (animator_cuda.cu Step1;
            upper/lower strengths are 1 for all three actors, so Step2 is the identity)
  ARKit     bounded LS  A w = A^T d + T*s*w_prev, 0 <= w <= 1, with
            A = B^T B + L1^2*0.25s*11^T + L2*10s*I + T*100s*I + S*10s*Sym^T Sym,
            s = (bbox(neutral)/templateBBSize)^2 over frontalMask vertices,
            active poses only (blendshape_solver_base.cpp, bvls.cpp)
  jaw       Kabsch of the 5 jaw points against neutral_jaw (multitrack_animator_cuda.cu)
  eyes      offset + strength * prediction + saccade_strength * saccade_rot_matrix[t]
            (30 fps track, looped), degrees

All three actors (Claire, James, Mark) run in one batch.

    python a2f_run.py --out /root/a2f      (env: a2f)
Output: /root/a2f/out/<Actor>/<clip>.npz  (arkit (T,52), arkit_names, jaw_rotvec (T,3),
        eyes_deg (T,4), fps=30) and blink/brow/jaw stats in /root/a2f/run_log.txt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/root/a2f")
ap.add_argument("--clips-json", default="/root/digital-human/ref_five_problems.json")
ap.add_argument("--beat2", default="/root/beat2_semtalk", help="where semtalk_eval.py put the BEAT2 wavs")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--emotion", default="", help='e.g. "joy=0.3,amazement=0.2"; empty = neutral')
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out)
MODEL = OUT / "model_v3"
RES = OUT / "out"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

info = json.loads((MODEL / "network_info.json").read_text())
P, A = info["params"], info["audio_params"]
ACTORS = P["identities"]
nL, nC, nR = P["num_frames_left_truncate"], P["num_frames_center"], P["num_frames_right_truncate"]
NF = nL + nC + nR
SR, BUF, PAD_L = A["samplerate"], A["buffer_len"], A["padding_left"]
FPS_NET = NF * SR // BUF                       # 60
STRIDE = BUF * nC // NF                        # 8000 samples
SKIP = int(round((PAD_L - BUF * nL / NF) / SR * FPS_NET))   # frames before t=0: 45
S_SKIN, S_TONGUE, S_JAW, S_EYES = P["skin_size"], P["tongue_size"], P["jaw_size"], P["eyes_size"]
O_JAW = S_SKIN + S_TONGUE
O_EYES = O_JAW + S_JAW
say(f"network: {NF} frames/call ({nL}+{nC}+{nR}) at {FPS_NET} fps, stride {STRIDE}, first {SKIP} frames before t=0")

sess = ort.InferenceSession(str(MODEL / "network.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
say(f"onnxruntime {ort.__version__} using {sess.get_providers()[0]}")
shape = {i.name: i.shape for i in sess.get_inputs()}

emo = np.zeros(len(P["emotions"]), np.float32)
for kv in filter(None, args.emotion.split(",")):
    k, v = kv.split("=")
    emo[P["emotions"].index(k.strip())] = float(v)
say(f"emotion: {dict(zip(P['emotions'], emo.round(2).tolist())) if emo.any() else 'neutral (all zero)'}")


# =============================================================================
# per-actor data
# =============================================================================
class Actor:
    def __init__(self, name):
        self.name = name
        md = np.load(MODEL / f"model_data_{name}.npz")
        self.cfg = json.loads((MODEL / f"model_config_{name}.json").read_text())["config"]
        bs = np.load(MODEL / f"bs_skin_{name}.npz")
        bcfg = json.loads((MODEL / f"bs_skin_config_{name}.json").read_text())["blendshape_params"]
        self.names = [n.decode() if isinstance(n, bytes) else str(n) for n in bs["poseNames"]][1:]
        mask = np.asarray(bs["frontalMask"], np.int64)
        self.vmask = mask
        c = self.cfg
        self.extra = (md["lip_open_pose_delta"] * c["lip_open_offset"]
                      - md["eye_close_pose_delta"] * c["eyelid_open_offset"])[mask].reshape(-1)
        self.neutral_jaw = md["neutral_jaw"].astype(np.float64)
        self.saccade = md["saccade_rot_matrix"].astype(np.float64)
        # blendshape system over the frontal-mask vertices, active poses only
        active = np.asarray(bcfg["bsSolveActivePoses"], bool)
        self.active = np.where(active)[0]
        Bfull = np.stack([bs[n][mask].reshape(-1) for n in self.names], 1).astype(np.float64)
        B = Bfull[:, self.active]
        neu = bs["neutral"].astype(np.float64)
        s = (np.linalg.norm(neu.max(0) - neu.min(0)) / bcfg["templateBBSize"]) ** 2
        sym = np.asarray(bcfg["bsSolveSymmetryPoses"])[self.active]
        pairs = [np.where(sym == g)[0] for g in set(sym.tolist()) if g >= 0 and (sym == g).sum() == 2]
        Sym = np.zeros((len(pairs), len(self.active)))
        for r, (i, j) in enumerate(pairs):
            Sym[r, i], Sym[r, j] = 1, -1
        k = len(self.active)
        L1, L2 = bcfg["strengthL1regularization"], bcfg["strengthL2regularization"]
        T, SY = bcfg["strengthTemporalSmoothing"], bcfg["strengthSymmetry"]
        self.B, self.T, self.s = B, T, s
        self.A = (B.T @ B + L1 * L1 * 0.25 * s * np.ones((k, k)) + L2 * 10 * s * np.eye(k)
                  + T * 100 * s * np.eye(k) + SY * 10 * s * Sym.T @ Sym)
        self.mult = np.asarray(bcfg["bsWeightMultipliers"])
        self.offs = np.asarray(bcfg["bsWeightOffsets"])
        say(f"  {name}: {len(self.names)} ARKit poses ({k} active), {len(mask)} solve vertices, "
            f"scale {s:.3f}, {len(pairs)} symmetry pairs; lip_open {c['lip_open_offset']}, "
            f"eyelid_open {c['eyelid_open_offset']}, saccade x{c['saccade_strength']}")

    def solve(self, D):
        """D: (T, 3V) masked skin deltas -> (T, 52) ARKit weights, frame by frame (temporal term)."""
        D = D.astype(np.float64) + self.extra[None]
        ATb = D @ self.B                                   # (T, k)
        w = np.zeros(len(self.active))
        out = np.zeros((len(D), len(self.names)))
        for t in range(len(D)):
            b = ATb[t] + self.T * self.s * w
            w = lsq_linear(self.A, b, bounds=(0, 1), method="bvls").x
            out[t, self.active] = w
        return out * self.mult + self.offs

    def jaw(self, J):
        """J: (T, 15) jaw deltas -> (T, 3) rotation vectors (Kabsch against neutral)."""
        from scipy.spatial.transform import Rotation as R
        src = self.neutral_jaw
        tgt = src[None] + J.reshape(len(J), 5, 3) * self.cfg["lower_teeth_strength"]
        a = src - src.mean(0)
        b = tgt - tgt.mean(1, keepdims=True)
        H = np.einsum("pi,tpj->tij", a, b)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(np.einsum("tji,tkj->tik", Vt, U)))
        Dm = np.zeros((len(J), 3, 3))
        Dm[:, 0, 0] = Dm[:, 1, 1] = 1
        Dm[:, 2, 2] = d
        Rm = np.einsum("tji,tjk,tlk->til", Vt, Dm, U)      # V D U^T
        return R.from_matrix(Rm).as_rotvec()

    def eyes(self, E, start_frame=0):
        """E: (T, 4) network eye output at 30 fps -> degrees with offsets and the saccade track."""
        c = self.cfg
        off = np.array([c["right_eye_rot_x_offset"], c["right_eye_rot_y_offset"],
                        c["left_eye_rot_x_offset"], c["left_eye_rot_y_offset"]])
        idx = (int(c["eye_saccade_seed"]) + start_frame + np.arange(len(E))) % len(self.saccade)
        sac = self.saccade[idx]
        return off[None] + E * c["eyeballs_strength"] + c["saccade_strength"] * np.concatenate([sac, sac], 1)


actors = [Actor(a) for a in ACTORS]


# =============================================================================
# network over one clip, all actors in one batch
# =============================================================================
def run_network(audio, seed):
    nb = len(ACTORS)
    n60 = int(len(audio) / SR * FPS_NET)
    calls = int(np.ceil((SKIP + n60) / nC)) + 1
    padded = np.concatenate([np.zeros(PAD_L, np.float32), audio, np.zeros(BUF * 2 + calls * STRIDE, np.float32)])
    ident = np.eye(nb, dtype=np.float32)
    emotion = np.broadcast_to(emo, (nb, nC, len(emo))).astype(np.float32).copy()
    lat = np.zeros([d if isinstance(d, int) else nb for d in shape["input_latents"]], np.float32)
    noise_shape = [nb] + list(shape["noise"][1:])
    rng = np.random.default_rng(seed)
    masks = [a.vmask for a in actors]
    skin = [[] for _ in range(nb)]
    jaw, eyes = [], []
    for k in range(calls):
        w = np.repeat(padded[k * STRIDE:k * STRIDE + BUF][None], nb, 0)
        pred, lat = sess.run(["prediction", "output_latents"],
                             {"window": w, "identity": ident, "emotion": emotion, "input_latents": lat,
                              "noise": rng.standard_normal(noise_shape, dtype=np.float32)})
        c = pred[:, nL:nL + nC]
        for i in range(nb):
            skin[i].append(c[i, :, :S_SKIN].reshape(nC, -1, 3)[:, masks[i]].reshape(nC, -1))
        jaw.append(c[:, :, O_JAW:O_JAW + S_JAW])
        eyes.append(c[:, :, O_EYES:O_EYES + S_EYES])
    cut = lambda x: x[SKIP:SKIP + n60]
    skin = [cut(np.concatenate(s)) for s in skin]
    jaw, eyes = np.concatenate(jaw, 1), np.concatenate(eyes, 1)
    return skin, [cut(jaw[i]) for i in range(nb)], [cut(eyes[i]) for i in range(nb)], calls


# =============================================================================
# clips: the same ones every earlier evaluation used
# =============================================================================
clips = list(json.loads(Path(args.clips_json).read_text())["results"].keys())
wavs = {p.stem: p for p in Path(args.beat2).rglob("*.wav")}
missing = [c for c in clips if c not in wavs]
if missing:
    raise SystemExit(f"no wav for {missing} under {args.beat2} (run semtalk.sh first)")

say("\n== running ==")
stats = {a: [] for a in ACTORS}
for ci, cid in enumerate(clips):
    audio, sr = sf.read(str(wavs[cid]), dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(1)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    audio = audio[:int(args.seconds * SR)]
    t0 = time.time()
    skin, jaw, eyes, calls = run_network(audio, args.seed + ci)
    t_net = time.time() - t0
    for i, act in enumerate(actors):
        t1 = time.time()
        W60 = act.solve(skin[i])
        W, J, E = W60[::2], jaw[i][::2], eyes[i][::2]       # 60 -> 30 fps
        rv = act.jaw(J)
        eyes_deg = act.eyes(E)
        d = RES / act.name
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{cid}.npz", arkit=W.astype(np.float32), arkit_names=np.array(act.names),
                 jaw_rotvec=rv.astype(np.float32), eyes_deg=eyes_deg.astype(np.float32),
                 eyes_net_deg=E.astype(np.float32), fps=np.int32(30))
        nm = {n: k for k, n in enumerate(act.names)}
        bl = (W[:, nm["eyeBlinkLeft"]] + W[:, nm["eyeBlinkRight"]]) / 2
        mins = len(W) / 30 / 60
        blinks = int(((bl[1:] > 0.5) & (bl[:-1] <= 0.5)).sum())
        st = {"clip": cid, "blinks_per_min": blinks / mins,
              "jaw_deg_p95": float(np.degrees(np.percentile(np.linalg.norm(rv, axis=1), 95))),
              "jaw_rotvec_mean_deg": np.degrees(rv.mean(0)).round(2).tolist(),
              "jawOpen_p95": float(np.percentile(W[:, nm["jawOpen"]], 95)),
              "browDown_p95": float(np.percentile(W[:, [nm["browDownLeft"], nm["browDownRight"]]].mean(1), 95)),
              "browInnerUp_p95": float(np.percentile(W[:, nm["browInnerUp"]], 95)),
              "eye_mean_deg": eyes_deg.mean(0).round(2).tolist(), "eye_std_deg": eyes_deg.std(0).round(2).tolist()}
        stats[act.name].append(st)
        say(f"  {cid:<24} {act.name:<6} blinks {st['blinks_per_min']:5.1f}/min  jaw p95 {st['jaw_deg_p95']:4.1f} deg  "
            f"jawOpen p95 {st['jawOpen_p95']:.2f}  browDown p95 {st['browDown_p95']:.2f}  "
            f"browInnerUp p95 {st['browInnerUp_p95']:.2f}  solve {time.time() - t1:.0f}s")
    say(f"  {cid}: {len(audio) / SR:.0f}s audio, {calls} calls, network {t_net:.0f}s")

say("\n== jaw / eye conventions (for a2f_eval.py) ==")
for a in ACTORS:
    s = stats[a]
    say(f"  {a}: jaw rotvec mean (deg) {np.mean([x['jaw_rotvec_mean_deg'] for x in s], 0).round(2).tolist()}  "
        f"eyes mean (deg, ch0..3) {np.mean([x['eye_mean_deg'] for x in s], 0).round(2).tolist()}  "
        f"std {np.mean([x['eye_std_deg'] for x in s], 0).round(2).tolist()}")
(OUT / "run_stats.json").write_text(json.dumps(stats, indent=1))
(OUT / "run_log.txt").write_text("\n".join(LOG))
say(f"\n  -> {RES}/<Actor>/<clip>.npz")
