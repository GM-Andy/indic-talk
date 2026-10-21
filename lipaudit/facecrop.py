"""Face crops in the exact geometry of syncnet_python's run_pipeline.py (S3FD boxes, crop_scale 0.4, 224x224)."""

import cv2
import numpy as np
import torch
from scipy import signal

from third_party.syncnet.box_utils import nms_
from third_party.syncnet.nets import S3FDNet

IMG_MEAN = np.array([104.0, 117.0, 123.0])[:, None, None].astype("float32")


class S3FD:
    def __init__(self, weights, device="cpu"):
        self.device = device
        self.net = S3FDNet(device=device).to(device)
        self.net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def detect(self, image, conf_th=0.9, scale=0.25):
        """Same preprocessing as syncnet_python/detectors/s3fd/__init__.py. Returns (K, 5) boxes x1 y1 x2 y2 score."""
        h, w = image.shape[:2]
        img = cv2.resize(image, dsize=(0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        img = img.transpose(2, 0, 1)[[2, 1, 0]].astype("float32")
        img -= IMG_MEAN
        img = img[[2, 1, 0]]
        y = self.net(torch.from_numpy(img).unsqueeze(0).to(self.device)).data
        boxes = []
        size = torch.Tensor([w, h, w, h])
        for i in range(y.size(1)):
            j = 0
            while y[0, i, j, 0] > conf_th:
                pt = (y[0, i, j, 1:] * size).cpu().numpy()
                boxes.append((*pt, float(y[0, i, j, 0])))
                j += 1
        if not boxes:
            return np.empty((0, 5))
        boxes = np.array(boxes)
        return boxes[nms_(boxes, 0.1)]


def track_largest_face(frames, detector, every=5, scale=0.25, min_hit_rate=0.8):
    """Detect on every `every`-th frame, keep the largest face, interpolate to all frames.

    Returns (T, 4) boxes or None if the face is missing in too many sampled frames.
    """
    idx = np.arange(0, len(frames), every)
    hits, boxes = [], []
    for i in idx:
        b = detector.detect(frames[i], scale=scale)
        if len(b):
            areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            hits.append(i)
            boxes.append(b[np.argmax(areas), :4])
    if len(hits) < min_hit_rate * len(idx):
        return None
    hits, boxes = np.array(hits), np.array(boxes)
    t = np.arange(len(frames))
    return np.stack([np.interp(t, hits, boxes[:, k]) for k in range(4)], 1)


def mouth_motion(crops):
    """How much the mouth region moves: mean absolute grey-level change between consecutive frames.

    In the syncnet_crop geometry the mouth sits at roughly 55 to 85% of the height and the middle
    half of the width. A control variable: a language spoken with less visible lip movement gives a
    judge less to match, which lowers confidence without any bias in the judge.
    """
    h, w = crops.shape[1:3]
    roi = crops[:, int(0.55 * h):int(0.85 * h), int(0.25 * w):int(0.75 * w)].astype(np.float32).mean(-1)
    return float(np.abs(np.diff(roi, axis=0)).mean()) if len(roi) > 1 else float("nan")


def syncnet_crop(frames, boxes, crop_scale=0.4, out=224):
    """Port of run_pipeline.crop_video: square around the face, padded below for the mouth and chin."""
    s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    k = min(13, len(frames) - (1 - len(frames) % 2))
    if k >= 3:
        s, cy, cx = (signal.medfilt(v, kernel_size=k) for v in (s, cy, cx))
    crops = np.empty((len(frames), out, out, 3), np.uint8)
    for f, img in enumerate(frames):
        bs = s[f]
        bsi = int(bs * (1 + 2 * crop_scale))
        pad = np.pad(img, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = cy[f] + bsi, cx[f] + bsi
        face = pad[int(my - bs): int(my + bs * (1 + 2 * crop_scale)),
                   int(mx - bs * (1 + crop_scale)): int(mx + bs * (1 + crop_scale))]
        crops[f] = cv2.resize(face, (out, out))
    return crops, float(np.median(2 * s))
