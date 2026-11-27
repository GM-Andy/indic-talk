"""CPU end-to-end test of the swarm internals sweep (40_probe_conv, 40b_probe_analyse, probe_lib)
on a random-weight SyncNet and synthetic clips. No real data or weights. Run:
    python hpc_next/test_probe_sweep.py
Checks: torch scoring rules equal internals_lib's numpy rules; pick_layers finds the conv-tower
activations; erase/steer hooks change only the edited layer's downstream output; the dump ->
dirs -> intervene -> summary chain runs and writes the expected tables; erasing a direction
leaves the projection of every position onto it at the English mean.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_lib as L  # noqa: E402
import probe_lib as P  # noqa: E402

SYNCNET_SRC = '''
import torch.nn as nn
class S(nn.Module):
    def __init__(self, num_layers_in_fc_layers=1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d((1, 1), (1, 1)),
            nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d((3, 3), (1, 2)),
            nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d((3, 3), (2, 2)),
            nn.Conv2d(32, 64, (5, 4)), nn.BatchNorm2d(64), nn.ReLU())
        self.netfcaud = nn.Sequential(nn.Linear(64 * 1 * 1, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 128))
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 16, (5, 7, 7), (1, 4, 4), 0), nn.BatchNorm3d(16), nn.ReLU(inplace=True), nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
            nn.Conv3d(16, 32, (1, 5, 5), (1, 2, 2), (0, 1, 1)), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)), nn.Conv3d(32, 64, (1, 5, 5)), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)))
        self.netfclip = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 128))
'''


def test_scoring():
    rng = np.random.default_rng(0)
    v, a = rng.standard_normal((60, 32)), rng.standard_normal((58, 32))
    assert abs(P.t_lse_euclid(torch.tensor(v), torch.tensor(a)) - L.lse_euclid(v, a)[0]) < 1e-6
    vu, au = L.unit(v), L.unit(a)
    assert abs(P.t_lse_cos(torch.tensor(vu), torch.tensor(au)) - L.lse_cos(vu, au)[0]) < 1e-6
    print("scoring rules match")


def test_hooks():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3), nn.ReLU(), nn.Linear(4, 4)).eval()
    lay = P.pick_layers([("t", net)], 6)
    names = [n for n, _ in lay]
    assert names == ["t.1", "t.3", "t.4"], names
    x = torch.randn(2, 3, 8, 8)
    with P.Taps(lay) as t:
        y0 = net(x)
    rec = t.take(); assert rec["t.1"].shape == (2, 8)
    U = P.orth(np.random.default_rng(0).standard_normal((8, 1))); mu = np.zeros(8, np.float32)
    seen = {}

    def spy(m, i, o):
        seen["o"] = o
    h = net[1].register_forward_hook(lambda m, i, o: None)
    with P.Taps(lay) as t:
        t.edit = ("t.1", P.erase_fn(U, mu))
        y1 = net(x)
        e = t.take()["t.1"]
    h.remove()
    assert not torch.allclose(y0, y1)
    assert np.abs(e @ U).max() < 1e-4, "erased layer still has a component along U"
    with P.Taps(lay) as t:
        t.edit = ("t.1", P.steer_fn(U[:, 0], 2.0))
        net(x); s_ = t.take()["t.1"]
    assert np.allclose(s_ - rec["t.1"], 2.0 * U[:, 0], atol=1e-4)
    print("hooks: pick, record, erase, steer ok")


def make_data(root, n_per=8):
    import cv2
    from scipy.io import wavfile
    vd = root / "versions"; rows = []
    rng = np.random.default_rng(0)
    for lang, amp in (("en", 60.0), ("ja", 25.0), ("ko", 30.0)):
        for i in range(n_per):
            uid = f"{lang}_{i:03d}"; rows.append((uid, lang, i // 2))
            d = vd / uid; d.mkdir(parents=True)
            base = rng.integers(60, 200, (224, 224, 3)).astype(np.float32)
            for ver, sp in (("r076", 0.76), ("r100", 1.0), ("r132", 1.32)):
                T = int(round(50 / sp)); t = np.arange(T) / 25.0
                env = np.sin(2 * np.pi * 4 * sp * t + i)
                w = cv2.VideoWriter(str(d / f"{ver}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (224, 224))
                for k in range(T):
                    fr = base.copy(); fr[130:200, 60:164] += amp * env[k]
                    w.write(np.clip(fr, 0, 255).astype(np.uint8))
                w.release()
                ts = np.arange(int(T * 640)) / 16000.0
                aud = (np.interp(ts, t, env) * np.sin(2 * np.pi * 220 * ts) * 8000).astype(np.int16)
                wavfile.write(str(d / f"{ver}.wav"), 16000, aud)
    import pandas as pd
    pd.DataFrame(rows, columns=["uid", "group", "speaker_id"]).to_csv(root / "sample.csv", index=False)
    return vd


def test_chain():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td); sn = root / "syncnet"; (sn / "data").mkdir(parents=True)
        (sn / "SyncNetModel.py").write_text(SYNCNET_SRC)
        sys.path.insert(0, str(sn)); from SyncNetModel import S  # noqa: E402
        torch.manual_seed(1); torch.save(S().state_dict(), sn / "data" / "syncnet_v2.model")
        vd = make_data(root)
        env = dict(os.environ, SYNCNET_DIR=str(sn), VERSIONS_DIR=str(vd), SAMPLE=str(root / "sample.csv"),
                   DUMP=str(root / "dump"), RESULTS=str(root / "res"), DIRS_OUT=str(root / "dirs"), BOOT="50",
                   JUDGE="syncnet_v2", JUDGES="syncnet_v2", MAXL="4")
        run = lambda script, **kw: subprocess.run([sys.executable, str(HERE / script)], env=dict(env, **kw),
                                                  check=True, capture_output=True, text=True)
        out = run("40_probe_conv.py", STEP="dump"); assert "ok 24 failed 0" in out.stdout, out.stdout[-2000:]
        run("40b_probe_analyse.py", STEP="dirs")
        res = root / "res"
        import pandas as pd
        pl = pd.read_csv(res / "probe_layers_syncnet_v2.csv"); g = pd.read_csv(res / "probe_geom_syncnet_v2.csv")
        assert len(pl) == len(g) >= 4 and "cos_rate_lang" in g and "ja_speed_equiv" in g, g.columns
        D = np.load(root / "dirs" / "syncnet_v2_dirs.npz")
        assert any(k.endswith("|artic|U") for k in D.files)
        for sh in ("0/2", "1/2"):
            run("40_probe_conv.py", STEP="intervene", DIRS=str(root / "dirs" / "syncnet_v2_dirs.npz"), SHARD=sh)
        out = run("40b_probe_analyse.py", STEP="summary")
        T = pd.read_csv(res / "probe_int_summary_syncnet_v2.csv")
        raw = T[T.cond == "raw"].iloc[0]
        assert abs(raw.share) < 1e-9 and np.isfinite(raw.gap_ja)
        assert T.cond.str.startswith("steer|").any() and T.margin_vs_ctrl.notna().any()
        print(f"chain ok: {len(pl)} layers, {len(T)} conditions; raw ja gap {raw.gap_ja:.2f}")
        print(g[["layer", "cos_rate_lang", "ja_deficit_rate_sd", "ja_speed_equiv"]].round(2).to_string())


if __name__ == "__main__":
    test_scoring(); test_hooks(); test_chain()
