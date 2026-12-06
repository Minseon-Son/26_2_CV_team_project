"""BatchNorm 모델의 비지도 시험 시점 적응 (7.3절). 두 방법 모두 transductive 설정으로, 라벨 없이
평가할 타일 자체에 적응한 뒤 같은 타일을 평가한다. SegFormer는 LayerNorm을 쓰므로 적용하지 않는다.

report 설정: 대상 타일을 고정된 무작위 순서(seed 0)로 한 번 통과. AdaBN 배치 16, TENT는 Adam lr 1e-4, 배치 8.
"""
import numpy as np
import torch
import torch.nn as nn

from .data import TileDataset
from .engine import make_loader
from .models import FFT2Stream


def _batchnorms(model):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        raise ValueError("model has no BatchNorm layers (SegFormer is not supported)")
    return bns


def _loader(df, root, batch, workers, degrade_spec=None):
    # degrade_spec: 평가할 때와 같은 변형(evaluate.py --degrade)을 건 타일로 적응한다
    order = np.random.default_rng(0).permutation(len(df))
    ds = TileDataset(df.iloc[order].reset_index(drop=True), root, degrade_spec=degrade_spec)
    return make_loader(ds, workers, batch_size=batch, shuffle=False)


@torch.no_grad()
def adabn(model, df, root, batch=16, workers=2, degrade_spec=None):
    """AdaBN (Li et al.): BatchNorm 통계를 초기화하고 df를 한 번 통과하며 누적 평균으로 다시 추정한다.
    마스크와 라벨은 쓰지 않는다. eval 모드의 모델을 돌려준다."""
    device = next(model.parameters()).device
    bns = _batchnorms(model)
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    for img, _, _ in _loader(df, root, batch, workers, degrade_spec):
        model(img.to(device))
    return model.eval()


def tent(model, df, root, lr=1e-4, batch=8, workers=2, degrade_spec=None):
    """분할용 TENT (Wang et al., ICLR 2021): AdaBN처럼 BatchNorm 통계를 다시 추정하면서, 픽셀별 이진
    엔트로피 평균이 작아지도록 BatchNorm affine 파라미터를 갱신한다. df를 한 번 통과한다.
    (eval 모드의 모델, 처음과 마지막 다섯 배치의 평균 엔트로피)를 돌려준다."""
    device = next(model.parameters()).device
    if isinstance(model, FFT2Stream) and device.type == "mps":
        # FFT 모델은 Apple GPU에서 여기의 역전파가 멈추므로 CPU에서 적응한다 (알고리즘은 같다).
        model.to("cpu")
        try:
            return tent(model, df, root, lr, batch, workers, degrade_spec)
        finally:
            model.to(device)
    bns = _batchnorms(model)
    model.requires_grad_(False)
    params = []
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
        m.weight.requires_grad_(True)
        m.bias.requires_grad_(True)
        params += [m.weight, m.bias]
    opt = torch.optim.Adam(params, lr=lr)
    ent = []
    for img, _, _ in _loader(df, root, batch, workers, degrade_spec):
        seg, _ = model(img.to(device))
        p = torch.sigmoid(seg.float()).clamp(1e-6, 1 - 1e-6)
        loss = -(p * p.log() + (1 - p) * (1 - p).log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        ent.append(loss.item())
    model.eval()
    model.requires_grad_(False)
    return model, (float(np.mean(ent[:5])), float(np.mean(ent[-5:])))
