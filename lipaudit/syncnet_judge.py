"""SyncNet (Chung and Zisserman 2016) embeddings and the standard Sync-C / LSE-D scores.

`standard_scores` reproduces SyncNetInstance.evaluate from syncnet_python exactly (zero padding,
vshift 15), so numbers are comparable with papers that report LSE-C / LSE-D.
"""

import numpy as np
import python_speech_features
import torch

from third_party.syncnet.SyncNetModel import S


class SyncNetJudge:
    name = "syncnet_v2"

    def __init__(self, weights, device="cpu", batch_size=64):
        self.device = device
        self.batch_size = batch_size
        self.net = S(num_layers_in_fc_layers=1024).to(device)
        state = torch.load(weights, map_location=device, weights_only=True)
        own = self.net.state_dict()
        for k, v in state.items():
            own[k].copy_(v)
        self.net.eval()

    @torch.no_grad()
    def embed(self, crops, audio):
        """crops: (T, 224, 224, 3) BGR uint8 at 25 fps. audio: int16 at 16 kHz.

        Returns video and audio embeddings, each (N, 1024), where row i covers video frames i..i+4
        and the matching 0.2 s of audio. N = min(T, len(audio) // 640) - 5, as in the original.
        """
        mfcc = np.stack(list(zip(*python_speech_features.mfcc(audio, 16000))))  # (13, 100 per s)
        cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
        imtv = torch.from_numpy(crops.transpose(3, 0, 1, 2)[None].astype(np.float32))  # (1, 3, T, H, W)
        n = min(len(crops), len(audio) // 640) - 5
        v_out, a_out = [], []
        for i in range(0, n, self.batch_size):
            r = range(i, min(n, i + self.batch_size))
            v_in = torch.cat([imtv[:, :, f:f + 5] for f in r], 0).to(self.device)
            a_in = torch.cat([cct[:, :, :, f * 4:f * 4 + 20] for f in r], 0).to(self.device)
            v_out.append(self.net.forward_lip(v_in).cpu())
            a_out.append(self.net.forward_aud(a_in).cpu())
        return torch.cat(v_out).numpy(), torch.cat(a_out).numpy()


def standard_scores(v, a, vshift=15):
    """Return (offset, sync_c, lse_d) exactly as syncnet_python computes them for a whole clip."""
    v, a = torch.from_numpy(v), torch.from_numpy(a)
    win = 2 * vshift + 1
    ap = torch.nn.functional.pad(a, (0, 0, vshift, vshift))
    dists = torch.stack([torch.nn.functional.pairwise_distance(v[[i]].repeat(win, 1), ap[i:i + win])
                         for i in range(len(v))], 1)
    mdist = dists.mean(1)
    minval, minidx = torch.min(mdist, 0)
    offset = vshift - minidx.item()
    return int(offset), float(torch.median(mdist) - minval), float(minval)
