"""
Audio2Face-3D's face on our body, measured the same way as everything before.

  1. ARKit -> SMPL-X expression: BEAT2's own conversion tool (ARkit_FLAME.zip:
     Basis.obj + one mesh per ARKit shape). The meshes are aligned onto the
     SMPL-X head (similarity ICP, nearest vertex), and each ARKit shape's
     displacement is projected onto SMPL-X's 100 expression directions.
     -> a fixed (52 x 100) matrix; expression(t) = ARKit weights(t) @ matrix.
     jaw* shapes are left out: the jaw is a joint in SMPL-X, driven by
     Audio2Face's own jaw rotation instead.
  2. Eyes: Audio2Face channels are (right x, right y, left x, left y) in degrees
     (SDK: rightEyeballRotationOffsetX.. order, ComputeEyesRotation(right, left)).
     Its yaw sign is the mirror of SMPL-X's (both eyes converge on the camera
     only with the sign flipped), pitch is the same.
  3. Body: SemTalk's (the best body on unseen speakers), face: Audio2Face.
  4. Same measures, same clips, same 60 s as final_eval.py / semtalk_eval.py;
     the other columns come from semtalk_vs_emage.json.

Run (pantomatrix env): python a2f_eval.py      (see a2f.sh eval)
"""
import argparse
import json
from pathlib import Path

import numpy as np

import beat2_tools as bt
from evaluate_shortcomings import save_emage_npz

FPS = bt.FPS
ap = argparse.ArgumentParser()
ap.add_argument("--a2f", default="/root/a2f")
ap.add_argument("--semtalk", default="/root/semtalk_eval")
ap.add_argument("--beat2", default="/root/beat2_semtalk")
ap.add_argument("--model-folder", default="/root/PantoMatrix/emage_evaltools/smplx_models")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--out", default="/root/a2f/eval")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


import librosa  # noqa: E402
import soundfile as sf  # noqa: E402
import smplx  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

# =============================================================================
# 1. ARKit -> SMPL-X expression matrix
# =============================================================================
say("== ARKit -> SMPL-X expression ==")


def read_obj(p):
    v = []
    with open(p) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
    return np.asarray(v)


root = next(Path(args.a2f, "arkit_flame").rglob("Basis.obj")).parent
basis = read_obj(root / "Basis.obj")
shapes = {p.stem: read_obj(p) for p in sorted((root / "exp").glob("*.obj"))}
say(f"  {len(shapes)} ARKit meshes, {len(basis)} vertices each")

m = smplx.create(args.model_folder, model_type="smplx", gender="neutral", ext="npz", num_betas=300,
                 num_expression_coeffs=100, use_pca=False, flat_hand_mean=False)
vt = m.v_template.detach().cpu().numpy().astype(np.float64)
ed = m.expr_dirs.detach().cpu().numpy().astype(np.float64)           # (V, 3, 100)
W_lbs = m.lbs_weights.detach().cpu().numpy()
head = np.where(np.isin(W_lbs.argmax(1), [15, 22, 23, 24]))[0]
H = vt[head]
tree = cKDTree(H)


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()
    return s, R, my - s * R @ mx


def rot(axis, deg):
    from scipy.spatial.transform import Rotation as Rr
    return Rr.from_euler(axis, deg, degrees=True).as_matrix()


best = None
for R0 in (np.eye(3), rot("x", 90), rot("x", -90), rot("y", 180)):
    X = basis @ R0.T
    s = np.sqrt(((H - H.mean(0)) ** 2).sum(1).mean() / ((X - X.mean(0)) ** 2).sum(1).mean())
    R, t = np.eye(3), H.mean(0) - s * X.mean(0)
    for _ in range(40):
        dist, nn = tree.query(s * X @ R.T + t)
        keep = dist <= np.percentile(dist, 90)
        s, R, t = umeyama(X[keep], H[nn[keep]])
    dist, nn = tree.query(s * X @ R.T + t)
    if best is None or np.median(dist) < best[0]:
        best = (float(np.median(dist)), s, R @ R0, dist, nn)
med, s, Rt, dist, nn = best
use = dist <= max(3 * med, 1e-4)
say(f"  aligned onto the SMPL-X head: scale {s:.4f}, median gap {med * 1000:.2f} mm, "
    f"{use.sum()}/{len(basis)} vertices used")

Xe = ed[head[nn[use]]].reshape(-1, 100)
lam = 1e-6 * np.trace(Xe.T @ Xe) / 100
G = np.linalg.solve(Xe.T @ Xe + lam * np.eye(100), Xe.T)
JAW = {"jawOpen", "jawForward", "jawLeft", "jawRight"}
MAP, fit = {}, {}
for name, v in shapes.items():
    d = (s * (v - basis) @ Rt.T)[use].reshape(-1)
    e = G @ d
    MAP[name] = e
    fit[name] = 1 - np.sum((Xe @ e - d) ** 2) / (np.sum(d ** 2) + 1e-12)
say("  share of each ARKit shape that SMPL-X expressions reproduce (1 = all):")
say("   " + "  ".join(f"{k} {fit[k]:.2f}" for k in ("eyeBlinkLeft", "browDownLeft", "browInnerUp", "browOuterUpLeft",
                                                    "mouthSmileLeft", "mouthClose", "mouthFunnel", "jawOpen") if k in fit))
np.savez(OUT / "arkit_to_smplx_expr.npz", names=np.array(list(MAP)), matrix=np.stack(list(MAP.values())),
         fit=np.array([fit[k] for k in MAP]))


def to_expr(W, names):
    out = np.zeros((len(W), 100))
    for k, n in enumerate(names):
        if n in MAP and n not in JAW:
            out += W[:, k:k + 1] * MAP[n][None]
    return out.astype(np.float32)


# =============================================================================
# 2. measures (as final_eval.py / semtalk_eval.py)
# =============================================================================
def measures(P, E, audio, sr):
    n = len(P)
    _, sp, _ = bt.audio_feats(audio, sr, n)
    J, _ = bt.face_mesh(args.model_folder, P, E)
    sig = bt.face_signals(J)
    bl = bt.blinks(sig["aperture"])
    ra, fr, _ = bt.brow_events(sig["brow"], sig["inner"], exclude=bl)
    g = sig["gap"]
    k = min(len(g), len(sp))
    mins = n / FPS / 60
    eye = np.degrees(np.linalg.norm(P[:, 69:75].reshape(n, 2, 3), axis=2)).mean(1)
    ev = np.abs(np.diff(eye)) * FPS
    dy_h, dy_e = np.diff(P[:, 46] + P[:, 37]), np.diff(P[:, 70])
    return {"mouth_p95_mm": float(np.percentile(g[:k][sp[:k]], 95)),
            "gesture_speed_dps": bt.body_stats(P)["speed_dps"],
            "raises_per_min": len(ra) / mins, "frowns_per_min": len(fr) / mins,
            "blinks_per_min": len(bl) / mins,
            "eye_std_deg": float(eye.std()),
            "saccades_per_min": len(bt.runs(ev > 60, 1, 6)) / mins,
            "eye_head_corr": float(np.corrcoef(dy_h, dy_e)[0, 1]) if dy_e.std() > 1e-6 else 0.0,
            "jaw_p95_deg": float(np.degrees(np.percentile(np.linalg.norm(P[:, 66:69], axis=1), 95)))}


prev = json.loads(Path(args.semtalk, "semtalk_vs_emage.json").read_text())
CLIPS = prev["clips"]
res = {c: dict(prev["results"][c]) for c in CLIPS}
TARGETS = [c for c, k in CLIPS.items() if k == "target"]
files = {p.name: p for p in Path(args.beat2).rglob("*") if p.suffix in (".npz", ".wav")}
actors = sorted(p.name for p in Path(args.a2f, "out").iterdir() if p.is_dir())
say(f"\n== measuring: actors {actors} on {len(CLIPS)} clips ==")
gens, jaw_sign = {}, {}
for cid in CLIPS:
    d = np.load(files[f"{cid}.npz"], allow_pickle=True)
    n = int(min(len(d["poses"]), args.seconds * FPS))
    a = librosa.load(str(files[f"{cid}.wav"]), sr=16000)[0][:int(n / FPS * 16000)]
    n = min(n, int(len(a) / 16000 * FPS))
    res[cid]["jaw_real_p95_deg"] = float(np.degrees(np.percentile(np.linalg.norm(d["poses"][:n, 66:69], axis=1), 95)))
    body = np.asarray(np.load(Path(args.semtalk, "semtalk_res", f"res_{cid}.npz"))["poses"], np.float32)
    for act in actors:
        f = np.load(Path(args.a2f, "out", act, f"{cid}.npz"))
        W, names = f["arkit"], [str(x) for x in f["arkit_names"]]
        k = min(n, len(W), len(body))
        P = body[:k].copy()
        jx = f["jaw_rotvec"][:k, 0].astype(np.float64)
        if act not in jaw_sign:                       # opening must be the positive direction in SMPL-X
            jaw_sign[act] = 1.0 if np.percentile(jx, 95) >= -np.percentile(jx, 5) else -1.0
        P[:, 66:69] = 0
        P[:, 66] = jaw_sign[act] * jx
        ey = np.radians(f["eyes_deg"][:k].astype(np.float64))
        P[:, 69:72] = np.stack([ey[:, 2], -ey[:, 3], 0 * ey[:, 2]], 1)    # SMPL-X left eye
        P[:, 72:75] = np.stack([ey[:, 0], -ey[:, 1], 0 * ey[:, 0]], 1)    # SMPL-X right eye
        E = to_expr(W[:k], names)
        res[cid][f"a2f_{act}"] = measures(P, E, a[:int(k / FPS * 16000)], 16000)
        gens[(act, cid)] = (P, E)
    r = res[cid]
    say(f"  {cid:<24} real jaw p95 {r['jaw_real_p95_deg']:.1f} deg | " + " | ".join(
        f"{act}: blinks {r[f'a2f_{act}']['blinks_per_min']:.1f} frowns {r[f'a2f_{act}']['frowns_per_min']:.1f} "
        f"mouth {r[f'a2f_{act}']['mouth_p95_mm']:.2f} jaw {r[f'a2f_{act}']['jaw_p95_deg']:.1f}" for act in actors))
say(f"  jaw sign per actor: {jaw_sign}")

# =============================================================================
# 3. report
# =============================================================================
ROWS = [("② mouth open p95 (mm)", "mouth_p95_mm"), ("② jaw open p95 (deg)", "jaw_p95_deg"),
        ("③ brow raises /min", "raises_per_min"), ("③ frowns /min", "frowns_per_min"),
        ("① blinks /min", "blinks_per_min"), ("⑤ eye movement (deg std)", "eye_std_deg"),
        ("⑤ saccades /min", "saccades_per_min"), ("⑤ eye-head counter-rotation (corr)", "eye_head_corr")]
for c in CLIPS:                                   # real jaw for the "data" column
    res[c].setdefault("data", {})["jaw_p95_deg"] = res[c]["jaw_real_p95_deg"]
FACE = ("mouth_p95_mm", "raises_per_min", "frowns_per_min", "blinks_per_min")


def mean(cids, col, key):
    v = [res[c][col][key] for c in cids if isinstance(res[c].get(col), dict) and key in res[c][col]]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def score(cids, col):
    return float(np.mean([abs(mean(cids, col, k) - mean(cids, "data", k)) / (abs(mean(cids, "data", k)) + 1e-6)
                          for k in FACE]))


cols = ["data", "original", "step5000_full", "semtalk", "semtalk_full"] + [f"a2f_{a}" for a in actors]
head = {"data": "Lawrence (real)", "original": "EMAGE original", "step5000_full": "fine-tune + blink + gaze",
        "semtalk": "SemTalk", "semtalk_full": "SemTalk + blink + gaze",
        **{f"a2f_{a}": f"SemTalk body + A2F face ({a})" for a in actors}}
f2 = lambda x: "–" if x != x else f"{x:.2f}"
L = [f"# Audio2Face-3D face vs the rest: {len(TARGETS)} Lawrence clips, first {args.seconds:.0f} s", "",
     "| problem | " + " | ".join(head[c] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
for lab, k in ROWS:
    L.append(f"| {lab} | " + " | ".join(f2(mean(TARGETS, c, k)) for c in cols) + " |")
L += ["", "Face distance to the real data (mouth, raises, frowns, blinks; lower = closer):", "",
      "| " + " | ".join(head[c] for c in cols[1:]) + " |", "|---" * (len(cols) - 1) + "|",
      "| " + " | ".join(f2(score(TARGETS, c)) for c in cols[1:]) + " |", ""]
oth = [c for c, k in CLIPS.items() if k == "other"]
if oth:
    oc = ["data", "original", "semtalk"] + [f"a2f_{a}" for a in actors]
    L += ["Other speakers (each against their own data):", "",
          "| measure | " + " | ".join(head[c] for c in oc) + " |", "|---" * (len(oc) + 1) + "|"]
    for lab, k in ROWS[:5]:
        L.append(f"| {lab} | " + " | ".join(f2(mean(oth, c, k)) for c in oc) + " |")
    L += ["", "| face distance | " + " | ".join(f2(score(oth, c)) for c in oc[1:]) + " |", "|---" * len(oc) + "|"]
best_act = min(actors, key=lambda a: score(TARGETS, f"a2f_{a}"))
L += ["", f"Closest Audio2Face actor on Lawrence: {best_act}"]
(OUT / "a2f_vs_all.md").write_text("\n".join(L))
(OUT / "a2f_vs_all.json").write_text(json.dumps({"results": res, "clips": CLIPS, "best_actor": best_act,
                                                 "jaw_sign": jaw_sign, "arkit_fit": fit}, indent=2, default=float))
say("\n" + "\n".join(L))

# =============================================================================
# 4. video sources: the clip every earlier video used
# =============================================================================
cid = TARGETS[0]
d = np.load(files[f"{cid}.npz"], allow_pickle=True)
P, E = gens[(best_act, cid)]
n = len(P)
save_emage_npz(OUT / "v1_lawrence.npz", np.asarray(d["poses"][:n], np.float32), np.asarray(d["expressions"][:n], np.float32),
               np.zeros((n, 3)))
# SemTalk with our blink + gaze, as rendered in semtalk.sh (same clip, same length)
st = np.load(Path(args.semtalk, "v4_semtalk_full.npz"))
save_emage_npz(OUT / "v2_semtalk.npz", np.asarray(st["poses"][:n], np.float32), np.asarray(st["expressions"][:n], np.float32),
               np.zeros((n, 3)))
save_emage_npz(OUT / "v3_a2f.npz", P, E, np.zeros((n, 3)))
sf.write(OUT / "audio.wav", librosa.load(str(files[f"{cid}.wav"]), sr=16000)[0][:int(n / FPS * 16000)], 16000)
(OUT / "eval_log.txt").write_text("\n".join(LOG))
say(f"\n  video sources -> {OUT}/v1_lawrence, v2_semtalk, v3_a2f ({best_act}) + audio.wav ({cid})")
