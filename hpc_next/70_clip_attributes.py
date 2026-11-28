"""CPU: per-clip nuisance attributes for the judge benchmark failure slicing (research/benchmark/PLAN.md, S5).
usage: python 70_clip_attributes.py SAMPLE VERSIONS_DIR OUT.csv [VERSION=r100] [SHARD=0/1]
Per clip (from 8 evenly spaced frames of VERSIONS_DIR/<uid>/<VERSION>.mp4 and the matching .wav):
  face_h_frac   face box height / frame height (median)          face_px  face box height in pixels
  yaw, pitch, roll  head pose in degrees (insightface 1k3d68), median and |yaw| spread
  age, female_prob  insightface genderage (median age; share of frames called female)   [model estimate]
  luma, contrast    mean and SD of grey level inside the face box (0-255); sharpness = Laplacian variance
  det_score, n_faces  detector confidence (median), max faces seen in a frame
  snr_db        WADA-SNR estimate of the audio (Kim and Stern 2008), duration_s
Needs insightface buffalo_l (cached by 02_env*.sh under LatentSync/checkpoints/auxiliary). Writes rows as it goes.
"""
import os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.io import wavfile

S, VD, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
V = sys.argv[4] if len(sys.argv) > 4 else "r100"
si, sk = (int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0/1").split("/"))
ROOT = os.environ.get("INSIGHT_ROOT", "")
s = pd.read_csv(S, dtype={"uid": str}).drop_duplicates("uid").iloc[si::sk]

from insightface.app import FaceAnalysis
app = FaceAnalysis(name="buffalo_l", root=ROOT, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def wada_snr(x):
    """WADA-SNR (Kim and Stern 2008), the common numpy port: gamma-distribution fit to |x|."""
    x = x / (np.abs(x).max() + 1e-9)
    db = np.arange(-20, 101)
    g = np.array([0.40974774, 0.40986926, 0.40998566, 0.40969089, 0.40986186, 0.40999006, 0.41027138, 0.41052627,
                  0.41101024, 0.41143264, 0.41231718, 0.41337272, 0.41526426, 0.4178192, 0.42077252, 0.42452799,
                  0.42918886, 0.43510373, 0.44234195, 0.45161485, 0.46221153, 0.47491647, 0.48883809, 0.50509236,
                  0.52353709, 0.54372088, 0.56532427, 0.58847532, 0.61346212, 0.63954496, 0.66750818, 0.69583724,
                  0.72454762, 0.75414799, 0.78323148, 0.81240985, 0.84219775, 0.87166406, 0.90030504, 0.92880418,
                  0.95655449, 0.9835349, 1.01047155, 1.0362095, 1.06136425, 1.08579312, 1.1094819, 1.13277995,
                  1.15472826, 1.17627308, 1.19703503, 1.21671694, 1.23535898, 1.25364313, 1.27103891, 1.28718029,
                  1.30302865, 1.31839527, 1.33294817, 1.34700935, 1.3605727, 1.37345513, 1.38577122, 1.39733504,
                  1.40856397, 1.41959619, 1.42983624, 1.43958467, 1.44902176, 1.45804831, 1.46669568, 1.47486938,
                  1.48269965, 1.49034339, 1.49748214, 1.50435106, 1.51076426, 1.51698915, 1.5229097, 1.528578,
                  1.53389835, 1.5391211, 1.5439065, 1.54858517, 1.55310776, 1.55744391, 1.56164927, 1.56566348,
                  1.56938671, 1.57307767, 1.57654764, 1.57980083, 1.58304129, 1.58602496, 1.58880681, 1.59162477,
                  1.5941969, 1.59693155, 1.599446, 1.60185011, 1.60408668, 1.60627134, 1.60826199, 1.61004547,
                  1.61192472, 1.61369656, 1.61534074, 1.61688905, 1.61838916, 1.61985374, 1.62135878, 1.62268119,
                  1.62390423, 1.62513143, 1.62632463, 1.6274027, 1.62842767, 1.62945532, 1.6303307, 1.63128026,
                  1.63204102])
    a = np.abs(x) + 1e-10
    v = np.log(a.mean()) - np.log(a).mean()
    v = np.clip(v, g[0], g[-1])
    snr = float(np.interp(v, g, db))
    return snr


COLS = ["uid", "n_frames_face", "n_faces", "duration_s", "face_h_frac", "face_px", "det_score", "yaw", "abs_yaw", "pitch",
        "roll", "yaw_spread", "age", "female_prob", "luma", "contrast", "sharpness", "snr_db", "error"]
done = set()
if OUT.exists():
    done = set(pd.read_csv(OUT, dtype={"uid": str}).uid)
first = not OUT.exists()
for n, r in enumerate(s.itertuples(), 1):
    if r.uid in done:
        continue
    vid, wav = VD / r.uid / f"{V}.mp4", VD / r.uid / f"{V}.wav"
    row = dict(uid=r.uid)
    try:
        cap = cv2.VideoCapture(str(vid)); T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
        idx = np.linspace(0, max(T - 1, 0), 8).astype(int)
        F = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
            if ok:
                F.append(fr)
        cap.release()
        vals = []
        nf = 0
        for fr in F:
            faces = app.get(fr)
            nf = max(nf, len(faces))
            if not faces:
                continue
            f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
            x0, y0, x1, y1 = [int(round(v)) for v in f.bbox]
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, fr.shape[1]), min(y1, fr.shape[0])
            g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if x1 > x0 and y1 > y0 else None
            pose = getattr(f, "pose", None)
            vals.append(dict(face_px=y1 - y0, face_h_frac=(y1 - y0) / fr.shape[0], det=float(f.det_score),
                             yaw=float(pose[1]) if pose is not None else np.nan, pitch=float(pose[0]) if pose is not None else np.nan,
                             roll=float(pose[2]) if pose is not None else np.nan,
                             age=float(getattr(f, "age", np.nan) if getattr(f, "age", None) is not None else np.nan),
                             fem=float(getattr(f, "gender", -1) == 0) if getattr(f, "gender", None) is not None else np.nan,
                             luma=float(g.mean()) if g is not None else np.nan, contrast=float(g.std()) if g is not None else np.nan,
                             sharp=float(cv2.Laplacian(g, cv2.CV_64F).var()) if g is not None else np.nan))
        D = pd.DataFrame(vals)
        row.update(n_frames_face=len(D), n_faces=nf, duration_s=T / fps if T else np.nan)
        if len(D):
            row.update(face_h_frac=D.face_h_frac.median(), face_px=D.face_px.median(), det_score=D.det.median(),
                       yaw=D.yaw.median(), abs_yaw=D.yaw.abs().median(), pitch=D.pitch.median(), roll=D.roll.median(),
                       yaw_spread=D.yaw.std(), age=D.age.median(), female_prob=D.fem.mean(), luma=D.luma.median(),
                       contrast=D.contrast.median(), sharpness=D.sharp.median())
        if wav.exists():
            sr, x = wavfile.read(wav); x = x.mean(1) if x.ndim > 1 else x
            row["snr_db"] = wada_snr(x.astype(np.float64))
    except Exception as e:  # keep going; record the error
        row["error"] = repr(e)[:200]
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(OUT, mode="a", header=first, index=False); first = False
    if n % 50 == 0:
        print(n, "clips", flush=True)
print("done", flush=True)
