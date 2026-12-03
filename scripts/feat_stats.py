"""Compare raw feature statistics between the training cache and the evaluation caches (domain check for
heads that read raw features). Prints, per stream and set: mean per-frame L2 norm, the norm of the mean
vector, and the cosine between that set's mean vector and the training set's."""
import glob, sys
import numpy as np

W = sys.argv[1]
A3 = f"{W}/articsync_v3"
sets = {
    "train_vb2": (sorted(glob.glob(f"{A3}/feats/vb2_train_a/*.npz"))[:150], {"mvsr": "mvsr_clean", "vtp": "vtp_clean", "mms": "mms"}),
    "train_mt": (sorted(glob.glob(f"{W}/factorsync/articsync_feats/mt/*.npz"))[:150], {"mvsr": "mvsr_clean", "vtp": "vtp_clean", "mms": "mms"}),
}
for name, d in (("talkvid", f"{W}/factorsync/articsync_feats/talkvid"), ("vb2_dev", f"{W}/factorsync/articsync_feats/vb2_dev"),
                ("vb2_b1", f"{A3}/feats/vb2_b1"), ("zeroshot", f"{A3}/feats/zeroshot_6lang")):
    v = sorted(glob.glob(f"{d}/*__v_null.npz"))[:150]
    sets[name + "_vid"] = (v, {"mvsr": "mvsr", "vtp": "vtp"})
    sets[name + "_aud"] = (sorted(glob.glob(f"{d}/*__aud.npz"))[:150], {"mms": "mms_0"})
ref = {}
for name, (files, keys) in sets.items():
    acc = {k: [] for k in keys}
    for f in files:
        z = np.load(f)
        for k, key in keys.items():
            if key in z:
                acc[k].append(z[key].astype(np.float32))
    for k, arrs in acc.items():
        if not arrs:
            print(f"{name:16s} {k:5s} none"); continue
        x = np.concatenate(arrs)
        mu = x.mean(0)
        if name == "train_vb2":
            ref[k] = mu
        cos = float(mu @ ref[k] / (np.linalg.norm(mu) * np.linalg.norm(ref[k]) + 1e-9)) if k in ref else float("nan")
        print(f"{name:16s} {k:5s} n={len(arrs):4d} frames={len(x):7d} frame_norm={np.linalg.norm(x, axis=1).mean():8.3f} "
              f"mean_norm={np.linalg.norm(mu):8.3f} std={x.std():7.3f} cos_to_train={cos:.3f} dtype={arrs[0].dtype}", flush=True)
