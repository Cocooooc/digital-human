"""
SemTalk (released 25-speaker checkpoint) against EMAGE on the SAME clips and
the SAME measures as final_eval.py, plus one new measure for what SemTalk is
about: do the arms move more where the speech carries meaning?

No SemTalk install, no training: the authors publish their model's output on
the whole BEAT2 test split (SemTalk_all_speakers_results_npz_25spk.zip, one
res_<clip>.npz per clip). We take the eight clips final_eval.py used
(4 Lawrence + 4 other speakers) out of that zip.

  data      BEAT2 motion capture (the real person)
  original  released EMAGE (trained on Scott only), regenerated here
  step5000  our Lawrence fine-tune: numbers carried over from final_eval
            (ref_five_problems.json), same clips, same 60 s, same measures
  semtalk   SemTalk, 25 speakers (Lawrence among them)
  semtalk_full  semtalk + our blink branch + gaze (same as final_eval "full")

The semantic measure uses BEAT2's own human labels (sem/<clip>.txt): spans
where the annotators marked a meaningful gesture (score > 0.1).
  sem_ratio   arm speed inside those spans / outside  (>1: moves more on meaning)
  sem_hit     share of spans whose peak arm speed is in the clip's top quarter

Run (pantomatrix env): python semtalk_eval.py      (see semtalk.sh)
"""
import argparse
import csv
import json
import os
import zipfile
from pathlib import Path

import numpy as np

import beat2_tools as bt
from evaluate_shortcomings import make_gaze, save_emage_npz

FPS = bt.FPS
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/root/semtalk_eval")
ap.add_argument("--repo", default="/root/PantoMatrix")
ap.add_argument("--weights", default="/root/emage_weights")
ap.add_argument("--ft", default="", help="optional: a fine-tuned EMAGE folder (config.json + model.safetensors)")
ap.add_argument("--model-folder", default="/root/PantoMatrix/emage_evaltools/smplx_models")
ap.add_argument("--ref", default=str(HERE / "ref_five_problems.json"), help="final_eval.py's five_problems.json")
ap.add_argument("--blink", default=str(HERE / "ref_blink_model.npz"), help="final_eval.py's blink_model.npz")
ap.add_argument("--zip-repo", default="X-Zhang/SemTalk-Inference-Data")
ap.add_argument("--zip-file", default="SemTalk_all_speakers_results_npz_25spk.zip")
ap.add_argument("--beat2", default="/root/beat2_semtalk", help="where the BEAT2 files for these clips go")
ap.add_argument("--look", type=float, default=0.6)
ap.add_argument("--seconds", type=float, default=60)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url  # noqa: E402

# =============================================================================
# 0. which clips: exactly the ones final_eval.py measured
# =============================================================================
DEFAULT_CLIPS = {"4_lawrence_0_103_103": "target", "4_lawrence_0_111_111": "target",
                 "4_lawrence_0_1_1": "target", "4_lawrence_0_2_2": "target",
                 "1_wayne_0_103_103": "other", "2_scott_0_103_103": "other",
                 "3_solomon_0_103_103": "other", "5_stewart_0_103_103": "other"}
ref, BEST = {}, "step5000"
if Path(args.ref).exists():
    _r = json.loads(Path(args.ref).read_text())
    ref, BEST = _r["results"], _r.get("best", "step5000")
    CLIPS = {k: v["kind"] for k, v in ref.items()}
    print(f"  reference numbers from {args.ref} ({len(ref)} clips)")
else:
    CLIPS = DEFAULT_CLIPS
    print(f"  no {args.ref}: step5000 column will be empty")
TARGETS = [c for c, k in CLIPS.items() if k == "target"]


def endpoint():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co")


# =============================================================================
# 1. BEAT2 files for these clips: motion, audio, semantic labels
# =============================================================================
print("== BEAT2 files ==")
repo = "H-Liu1997/BEAT2"
files = HfApi(endpoint=endpoint()).list_repo_files(repo, repo_type="dataset")
english = [f for f in files if "english" in f.lower()]


def find(folder, stem, ext):
    hits = [f for f in english if f"/{folder}/" in f and Path(f).name == stem + ext]
    return hits[0] if hits else None


src = {}
for cid in CLIPS:
    got = {}
    for key, folder, ext in (("npz", "smplxflame_30", ".npz"), ("wav", "wave16k", ".wav"), ("sem", "sem", ".txt")):
        f = find(folder, cid, ext)
        got[key] = Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=args.beat2)) if f else None
    src[cid] = got
    print(f"  {cid:<24} motion {'ok' if got['npz'] else 'MISSING'}  audio {'ok' if got['wav'] else 'MISSING'}  "
          f"semantic labels {'ok' if got['sem'] else 'none'}")


# =============================================================================
# 2. SemTalk's released predictions: only our eight files out of the zip
# =============================================================================
print("== SemTalk predictions ==")
sem_dir = OUT / "semtalk_res"
sem_dir.mkdir(exist_ok=True)
want = {f"res_{c}.npz" for c in CLIPS}
have = {p.name for p in sem_dir.glob("res_*.npz")}


def pull(zf):
    names = {Path(n).name: n for n in zf.namelist()}
    for w in sorted(want - have):
        if w in names:
            (sem_dir / w).write_bytes(zf.read(names[w]))
            print(f"  {w}")
        else:
            print(f"  {w}: not in the zip")


if want - have:
    url = hf_hub_url(args.zip_repo, args.zip_file, repo_type="dataset", endpoint=endpoint())
    try:
        # read just these members over HTTP range requests (a few MB instead of the whole zip)
        from remotezip import RemoteZip
        with RemoteZip(url, timeout=60) as zf:
            pull(zf)
    except Exception as e:  # no remotezip / server without range support: take the whole file
        print(f"  partial read failed ({type(e).__name__}: {e}); downloading the whole zip")
        z = hf_hub_download(args.zip_repo, args.zip_file, repo_type="dataset", local_dir=str(OUT / "zip"))
        with zipfile.ZipFile(z) as zf:
            pull(zf)
missing = [c for c in CLIPS if not (sem_dir / f"res_{c}.npz").exists()]
if missing:
    raise SystemExit(f"SemTalk predictions missing for {missing}")


# =============================================================================
# 3. measures (identical to final_eval.py) + the semantic measure
# =============================================================================
def load_clip(cid, sr):
    d = np.load(src[cid]["npz"], allow_pickle=True)
    n = int(min(len(d["poses"]), args.seconds * FPS))
    a = librosa.load(str(src[cid]["wav"]), sr=sr)[0][:int(n / FPS * sr)]
    n = min(n, int(len(a) / sr * FPS))
    return np.asarray(d["poses"][:n], np.float32), np.asarray(d["expressions"][:n], np.float32), a, n


def sem_spans(cid, n):
    """BEAT2 semantic labels -> [(start_frame, end_frame)] with score > 0.1, inside the first n frames."""
    p = src[cid]["sem"]
    if p is None:
        return []
    out = []
    with open(p, newline="") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            try:
                s, e, score = float(row[1]), float(row[2]), float(row[4])
            except (IndexError, ValueError):
                continue
            a, b = int(round(s * FPS)), int(round(e * FPS))
            if score > 0.1 and b > a and a < n:
                out.append((a, min(b, n)))
    return out


def arm_speed(P):
    """Per-frame mean angular speed of the arm joints (deg/s), same joints as body_stats."""
    from scipy.spatial.transform import Rotation as R
    sp = np.mean([np.degrees((R.from_rotvec(P[:-1, 3 * j:3 * j + 3]).inv()
                              * R.from_rotvec(P[1:, 3 * j:3 * j + 3])).magnitude()) for j in bt.UPPER], 0) * FPS
    return np.append(sp, sp[-1])


def semantic(P, spans):
    if not spans:
        return {"sem_ratio": float("nan"), "sem_hit": float("nan"), "sem_spans": 0}
    sp = bt.rolling_median(arm_speed(P), 3)
    mask = np.zeros(len(sp), bool)
    for a, b in spans:
        mask[a:b] = True
    if mask.all() or not mask.any():
        return {"sem_ratio": float("nan"), "sem_hit": float("nan"), "sem_spans": len(spans)}
    top = np.percentile(sp, 75)
    pad = int(0.2 * FPS)
    hits = [sp[max(0, a - pad):b + pad].max() >= top for a, b in spans]
    return {"sem_ratio": float(sp[mask].mean() / (sp[~mask].mean() + 1e-9)),
            "sem_hit": float(np.mean(hits)), "sem_spans": len(spans)}


def measures(P, E, audio, sr, spans):
    n = len(P)
    _, sp, _ = bt.audio_feats(audio, sr, n)
    J, _ = bt.face_mesh(args.model_folder, P, E)
    sig = bt.face_signals(J)
    bl = bt.blinks(sig["aperture"])
    ra, fr, _ = bt.brow_events(sig["brow"], sig["inner"], exclude=bl)
    g = sig["gap"]
    m = min(len(g), len(sp))
    mins = n / FPS / 60
    eye = np.degrees(np.linalg.norm(P[:, 69:75].reshape(n, 2, 3), axis=2)).mean(1)
    ev = np.abs(np.diff(eye)) * FPS
    dy_h, dy_e = np.diff(P[:, 46] + P[:, 37]), np.diff(P[:, 70])
    r = {"mouth_p95_mm": float(np.percentile(g[:m][sp[:m]], 95)),
         "gesture_speed_dps": bt.body_stats(P)["speed_dps"],
         "raises_per_min": len(ra) / mins, "frowns_per_min": len(fr) / mins,
         "blinks_per_min": len(bl) / mins,
         "eye_std_deg": float(eye.std()),
         "saccades_per_min": len(bt.runs(ev > 60, 1, 6)) / mins,
         "eye_head_corr": float(np.corrcoef(dy_h, dy_e)[0, 1]) if dy_e.std() > 1e-6 else 0.0}
    r.update(semantic(P, spans))
    return r


# blink branch learned in final_eval.py from Lawrence's training clips
bm = np.load(args.blink)
tpl, prof, ibis = bm["template"], bm["profile"], bm["intervals"]


def add_blinks(E, seed):
    rng = np.random.default_rng(seed)
    E = E.copy()
    t = int(rng.uniform(0, 1) * np.median(ibis) * FPS)
    while t + len(prof) < len(E):
        E[t:t + len(prof)] += prof[:, None] * tpl[None, :]
        t += max(len(prof) + 2, int(rng.choice(ibis) * FPS))
    return E


# =============================================================================
# 4. run everything
# =============================================================================
print("== measuring ==")
res = {c: {"kind": k} for c, k in CLIPS.items()}
gens = {}
models = {"original": args.weights}
if args.ft:
    models["ft"] = args.ft
ems = {name: bt.Emage(args.repo, w, vq_weights=args.weights) for name, w in models.items()}
sr = ems["original"].sr
for k, cid in enumerate(CLIPS):
    P0, E0, a, n = load_clip(cid, sr)
    spans = sem_spans(cid, n)
    res[cid]["data"] = measures(P0, E0, a, sr, spans)
    for name, em in ems.items():
        P, E = em.gen(a)
        P, E = P[:n], E[:n]
        res[cid][name] = measures(P, E, a, sr, spans)
        gens[(name, cid)] = (P, E)
    d = np.load(sem_dir / f"res_{cid}.npz", allow_pickle=True)
    P, E = np.asarray(d["poses"], np.float32), np.asarray(d["expressions"], np.float32)
    m = min(n, len(P))
    if m < n:
        print(f"  {cid}: SemTalk output is {len(P)} frames, measuring {m}")
    P, E = P[:m], E[:m]
    res[cid]["semtalk"] = measures(P, E, a[:int(m / FPS * sr)], sr, [(s, min(e, m)) for s, e in spans if s < m])
    gens[("semtalk", cid)] = (P, E)
    P2, E2 = P.copy(), add_blinks(E, seed=k)
    gz, _, _ = make_gaze(P2, seed=k, look_ratio=args.look, include_root=True)
    P2[:, 69:72] = gz
    P2[:, 72:75] = gz
    res[cid]["semtalk_full"] = measures(P2, E2, a[:int(m / FPS * sr)], sr, [(s, min(e, m)) for s, e in spans if s < m])
    gens[("semtalk_full", cid)] = (P2, E2)
    if cid in ref:
        res[cid]["step5000"] = ref[cid].get(BEST)
        res[cid]["step5000_full"] = ref[cid].get("full")
    s = res[cid]["semtalk"]
    print(f"  {cid:<24} {len(spans):>2} semantic spans | SemTalk: mouth {s['mouth_p95_mm']:.2f} "
          f"speed {s['gesture_speed_dps']:.1f} frowns {s['frowns_per_min']:.1f} blinks {s['blinks_per_min']:.1f} "
          f"sem_ratio {s['sem_ratio']:.2f}")

# sanity: this run's real-data and original-EMAGE numbers should reproduce final_eval's
if ref:
    print("\n== check against final_eval (same clips, same code: should be ~equal) ==")
    for col in ("data", "original"):
        for key in ("mouth_p95_mm", "gesture_speed_dps", "blinks_per_min"):
            a_ = np.mean([res[c][col][key] for c in TARGETS])
            b_ = np.mean([ref[c][col][key] for c in TARGETS if c in ref])
            print(f"  {col:<9} {key:<18} now {a_:7.2f}   final_eval {b_:7.2f}")


# =============================================================================
# 5. report
# =============================================================================
def mean(cids, col, key):
    v = [res[c][col][key] for c in cids if res[c].get(col) and key in res[c][col]]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


ROWS = [("② mouth open p95 (mm)", "mouth_p95_mm"), ("④ gesture speed (deg/s)", "gesture_speed_dps"),
        ("③ brow raises /min", "raises_per_min"), ("③ frowns /min", "frowns_per_min"),
        ("① blinks /min", "blinks_per_min"), ("⑤ eye movement (deg std)", "eye_std_deg"),
        ("⑤ saccades /min", "saccades_per_min"), ("⑤ eye-head counter-rotation (corr)", "eye_head_corr"),
        ("⑥ arm speed on meaning / elsewhere", "sem_ratio"), ("⑥ meaning spans with a gesture peak", "sem_hit")]
cols = ["data", "original"] + (["ft"] if args.ft else []) + ["step5000", "step5000_full", "semtalk", "semtalk_full"]
head = {"data": "Lawrence (real)", "original": "EMAGE original", "ft": "EMAGE --ft", "step5000": "our fine-tune",
        "step5000_full": "fine-tune + blink + gaze", "semtalk": "SemTalk 25 spk", "semtalk_full": "SemTalk + blink + gaze"}
f = lambda x: "–" if x != x else f"{x:.2f}"
L = [f"# SemTalk vs EMAGE: same {len(TARGETS)} Lawrence clips, first {args.seconds:.0f} s", "",
     "| problem | " + " | ".join(head[c] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
for lab, k in ROWS:
    L.append(f"| {lab} | " + " | ".join(f(mean(TARGETS, c, k)) for c in cols) + " |")


def score(cids, col, keys=("mouth_p95_mm", "gesture_speed_dps", "raises_per_min", "frowns_per_min")):
    return float(np.mean([abs(mean(cids, col, k) - mean(cids, "data", k)) / (abs(mean(cids, "data", k)) + 1e-6)
                          for k in keys]))


L += ["", "Distance to the real data on mouth / speed / raises / frowns (lower = closer; final_eval's score):",
      "", "| " + " | ".join(head[c] for c in cols[1:]) + " |", "|---" * (len(cols) - 1) + "|",
      "| " + " | ".join(f(score(TARGETS, c)) for c in cols[1:]) + " |", ""]
oth = [c for c, k in CLIPS.items() if k == "other"]
if oth:
    oc = ["data", "original", "step5000", "semtalk"]
    L += ["Other speakers (each against their own data):", "",
          "| measure | their data | EMAGE original | our fine-tune | SemTalk |", "|---|---|---|---|---|"]
    for lab, k in ROWS[:5] + ROWS[8:]:
        L.append(f"| {lab} | " + " | ".join(f(mean(oth, c, k)) for c in oc) + " |")
    L += ["", "| distance | " + " | ".join(f(score(oth, c)) for c in oc[1:]) + " |", "|---|---|---|---|"]
(OUT / "semtalk_vs_emage.md").write_text("\n".join(L))
(OUT / "semtalk_vs_emage.json").write_text(json.dumps({"results": res, "clips": CLIPS}, indent=2))
print("\n" + "\n".join(L))

# =============================================================================
# 6. video sources: the same clip final_eval used (first Lawrence clip)
# =============================================================================
cid = TARGETS[0]
P0, E0, a, n = load_clip(cid, 16000)
save_emage_npz(OUT / "v1_lawrence.npz", P0, E0, np.zeros((n, 3)))
for tag, key in (("v2_original", "original"), ("v3_semtalk", "semtalk"), ("v4_semtalk_full", "semtalk_full")):
    P, E = gens[(key, cid)]
    save_emage_npz(OUT / f"{tag}.npz", P, E, np.zeros((len(P), 3)))
sf.write(OUT / "audio.wav", a, 16000)
print(f"\n  video sources -> {OUT}/v1..v4 .npz + audio.wav ({cid})")
