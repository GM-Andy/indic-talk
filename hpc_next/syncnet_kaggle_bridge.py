"""Kaggle in-process bridge for joonson/syncnet_python (S3FD tracker + SyncNet v2 judge)."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import uuid
import cv2
import numpy as np

SYNCNET_DIR = os.environ.get("SYNCNET_PY_DIR", "/kaggle/tmp/software/syncnet_python")
BRIDGE_TMP = os.environ.get("BRIDGE_TMP", "/kaggle/tmp")

_SN_INSTANCE = None
_S3FD_PATCHED = False
_IM_FEAT_CACHE = {}


def _ensure_syncnet_path():
    if SYNCNET_DIR not in sys.path:
        sys.path.insert(0, SYNCNET_DIR)


def _patch_s3fd():
    global _S3FD_PATCHED
    if _S3FD_PATCHED:
        return
    _ensure_syncnet_path()
    import detectors
    orig = detectors.S3FD
    cache = {}

    def _cached(device="cuda"):
        if device not in cache:
            cache[device] = orig(device=device)
        return cache[device]

    detectors.S3FD = _cached
    if hasattr(detectors, "s3fd") and hasattr(detectors.s3fd, "S3FD"):
        detectors.s3fd.S3FD = _cached
    _S3FD_PATCHED = True


def track_and_crop(path):
    """Run official syncnet_python S3FD+IoU tracker+224 crop in-process -> (crops BGR uint8 [T,224,224,3], fps, face_rate)."""
    _patch_s3fd()
    uid = os.path.splitext(os.path.basename(str(path)))[0]
    tmp_dir = f"{BRIDGE_TMP}/sn_pipe_{os.getpid()}/{uid}_{uuid.uuid4().hex[:6]}"
    os.makedirs(tmp_dir, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    old_argv, old_cwd = sys.argv[:], os.getcwd()
    try:
        os.chdir(SYNCNET_DIR)
        sys.argv = [
            f"{SYNCNET_DIR}/run_pipeline.py",
            "--videofile", str(path),
            "--reference", uid,
            "--data_dir", tmp_dir,
            "--min_face_size", "40",
            "--min_track", "25",
        ]
        runpy.run_path(f"{SYNCNET_DIR}/run_pipeline.py", run_name="__main__")
        tracks = sorted(glob.glob(f"{tmp_dir}/pycrop/{uid}/*.avi"))
        if not tracks:
            return None, 25.0, 0.0
        # Evaluate or pick longest/first track matching run_pipeline pycrop
        s = _get_syncnet()
        best_frames, best_conf = None, -1e9
        for tr in tracks:
            cap = cv2.VideoCapture(tr)
            fr_list = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if fr.shape[0] != 224 or fr.shape[1] != 224:
                    fr = cv2.resize(fr, (224, 224))
                fr_list.append(fr)
            cap.release()
            if not fr_list:
                continue
            if len(tracks) == 1:
                best_frames = fr_list
                break
            class Opt:
                pass
            opt = Opt()
            opt.batch_size = 20
            opt.vshift = 15
            opt.tmp_dir = f"{tmp_dir}/pytmp_pick"
            opt.reference = uid
            os.makedirs(opt.tmp_dir, exist_ok=True)
            _, conf, _ = s.evaluate(opt, videofile=tr)
            if conf > best_conf:
                best_conf = float(conf)
                best_frames = fr_list
        if not best_frames:
            return None, 25.0, 0.0
        crops = np.stack(best_frames).astype(np.uint8)
        face_rate = float(min(1.0, len(crops) / max(1, src_frames))) if src_frames > 0 else 1.0
        return crops, 25.0, face_rate
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _get_syncnet():
    global _SN_INSTANCE
    if _SN_INSTANCE is None:
        _ensure_syncnet_path()
        import SyncNetInstance
        s = SyncNetInstance.SyncNetInstance()
        s.loadParameters(f"{SYNCNET_DIR}/data/syncnet_v2.model")
        _SN_INSTANCE = s
    return _SN_INSTANCE


def syncnet_score_official(video, wav):
    """Score (video mp4/avi, wav path) with official SyncNetInstance -> (conf LSE-C, dist LSE-D, offset_frames)."""
    s = _get_syncnet()
    tmp_dir = f"{BRIDGE_TMP}/sn_eval_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_dir, exist_ok=True)
    mux = f"{tmp_dir}/mux.avi"
    try:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-i", str(wav),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest", mux],
            check=True,
        )
        class Opt:
            pass
        opt = Opt()
        opt.batch_size = 20
        opt.vshift = 15
        opt.tmp_dir = f"{tmp_dir}/pytmp"
        opt.reference = "clip"
        os.makedirs(opt.tmp_dir, exist_ok=True)
        offset, conf, dists = s.evaluate(opt, videofile=mux)
        return float(conf), float(np.min(dists)), float(offset)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def syncnet_score(video, wav):
    """In-memory exact SyncNetInstance evaluation with visual feature caching per video."""
    import math
    import torch
    import python_speech_features
    from scipy.io import wavfile
    _ensure_syncnet_path()   # HPC: nothing else has put syncnet_python on sys.path yet
    import SyncNetInstance

    s = _get_syncnet()
    s.__S__.eval()
    vkey = str(video)
    sr, audio = wavfile.read(str(wav))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        audio = resample_poly(audio.astype(np.float32), 16000 // g, sr // g)
    if audio.dtype != np.int16:
        audio = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    mfcc = zip(*python_speech_features.mfcc(audio, 16000))
    mfcc = np.stack([np.array(i) for i in mfcc])
    cct = torch.from_numpy(np.expand_dims(np.expand_dims(mfcc, axis=0), axis=0).astype(float)).float()

    if vkey in _IM_FEAT_CACHE:
        n_imgs, im_feat_all = _IM_FEAT_CACHE[vkey]
    else:
        cap = cv2.VideoCapture(vkey)
        images = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[0] != 224 or fr.shape[1] != 224:
                fr = cv2.resize(fr, (224, 224))
            images.append(fr)
        cap.release()
        n_imgs = len(images)
        im = np.stack(images, axis=3)
        im = np.expand_dims(im, axis=0)
        im = np.transpose(im, (0, 3, 4, 1, 2))
        imtv = torch.from_numpy(im.astype(float)).float()
        last_v = n_imgs - 5
        feats = []
        with torch.no_grad():
            for i in range(0, last_v, 20):
                im_batch = [imtv[:, :, vf:vf + 5, :, :] for vf in range(i, min(last_v, i + 20))]
                im_out = s.__S__.forward_lip(torch.cat(im_batch, 0).to(s.device))
                feats.append(im_out.data.cpu())
        im_feat_all = torch.cat(feats, 0)
        if len(_IM_FEAT_CACHE) >= 32:
            _IM_FEAT_CACHE.clear()
        _IM_FEAT_CACHE[vkey] = (n_imgs, im_feat_all)

    min_length = min(n_imgs, math.floor(len(audio) / 640))
    lastframe = min_length - 5
    if lastframe <= 0:
        raise ValueError(f"clip too short for syncnet_v2: n_imgs={n_imgs}, n_aud={len(audio)}")
    im_feat = im_feat_all[:lastframe]
    cc_feats = []
    with torch.no_grad():
        for i in range(0, lastframe, 20):
            cc_batch = [cct[:, :, :, vf * 4:vf * 4 + 20] for vf in range(i, min(lastframe, i + 20))]
            cc_out = s.__S__.forward_aud(torch.cat(cc_batch, 0).to(s.device))
            cc_feats.append(cc_out.data.cpu())
    cc_feat = torch.cat(cc_feats, 0)

    vshift = 15
    dists = SyncNetInstance.calc_pdist(im_feat, cc_feat, vshift=vshift)
    mdist = torch.mean(torch.stack(dists, 1), 1)
    minval, minidx = torch.min(mdist, 0)
    offset = vshift - minidx
    conf = torch.median(mdist) - minval
    dists_npy = np.array([d.numpy() for d in dists])
    return float(conf.item()), float(np.min(dists_npy)), float(offset.item())
