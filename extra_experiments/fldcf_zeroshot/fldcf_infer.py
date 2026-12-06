"""Minimal single-image inference wrapper for FLDCF (Sui et al., TGRS 2024), Fake-LoveDA weights.
Third-party code in ./repo (unmodified clone of github.com/littlebeen/Forgery-localization-for-remote-sensing);
weights in ./weights from huggingface.co/littlebeen/FLDCF (pretrain/fldcf/model_fakeL.pt, pretrain/prior/model_lo.pt).
No license is stated upstream: use for evaluation only, do not redistribute code or weights.

Follows the repo's own test path (src/trainer.py test, src/loss/__init__.py test_handle for 'fldcf'):
  input  = RGB uint8 HxWx3 -> float tensor / 255 (rgb_range 1, np2Tensor), full image, no chop
  output = (score3, out); localization class = argmax over 2 channels, channel 0 = forged
           (GT masks: black = edited -> label 0; saved predictions are 1 - argmax);
           detection: argmax of `out`, index 1 = real (real label 1.0 for all-white masks).
We return p_forged = softmax(score3)[0] per pixel and p_fake = softmax(out)[0] per image.
FLDCF.__init__ hard-codes torch.load('./model/model_vi.pt') for its prior; we satisfy it with the LoveDA prior in a temp dir,
then load the full checkpoint (which contains all 'learned.*' prior weights) with strict=True.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo" / "src"))


def load(device=None):
    from model.fldcf.fldcf import FLDCF  # noqa: E402
    dev = device or (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "model").mkdir()
        os.symlink(HERE / "weights" / "model_lo.pt", Path(td) / "model" / "model_vi.pt")
        os.chdir(td)
        try:
            _orig = torch.load
            torch.load = lambda f, *a, **k: _orig(f, *a, map_location="cpu", **{x: y for x, y in k.items() if x != "map_location"})
            net = FLDCF(SimpleNamespace(data_train_dir="fakeL"))
        finally:
            torch.load = _orig
            os.chdir(cwd)
    sd = torch.load(HERE / "weights" / "model_fakeL.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.to(dev).eval(), dev


@torch.no_grad()
def predict(net, dev, rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div(255).unsqueeze(0).to(dev)
    score3, out = net(x)
    p = F.softmax(score3.float(), 1)[0, 0].cpu().numpy()
    q = float(F.softmax(out.float(), 1)[0, 0].cpu())
    return p, q
