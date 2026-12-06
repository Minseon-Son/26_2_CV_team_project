"""2단계: 고전 조작 2종.
  python -m pipeline.gen_classic opencv   --root WORK [--shard 0/1]
  python -m pipeline.gen_classic copymove --root WORK [--shard 0/1]

opencv   : cv2.inpaint (Telea / Navier-Stokes 번갈아, 반경 3–9 px). 주변 픽셀을 끌어와 채움.
copymove : 같은 타일의 다른 위치에서 마스크와 같은 모양의 영역을 복사해 붙임.
           건물이 적은 곳을 원본으로 골라 '건물을 배경으로 덮는' 조작이 되게 함. 경계 3 px만 부드럽게 섞음.
"""
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config as C
from .common import paths, run_method, stable_int


def opencv_fn(img, mask, job, ctx):
    import cv2
    rng = np.random.default_rng(stable_int(job["sample_id"]))
    algo = "telea" if stable_int(job["sample_id"] + "a") % 2 == 0 else "ns"
    radius = int(rng.integers(C.OPENCV_RADIUS[0], C.OPENCV_RADIUS[1] + 1))
    flag = cv2.INPAINT_TELEA if algo == "telea" else cv2.INPAINT_NS
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, radius, flag)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), dict(algo=algo, radius=radius)


def copymove_fn(img, mask, job, ctx):
    rng = np.random.default_rng(stable_int(job["sample_id"]))
    lab = np.array(Image.open(ctx["P"]["label"](job["tile_id"])))
    H, W = mask.shape
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    avoid = ndimage.binary_dilation(mask, iterations=8)
    best = None
    for _ in range(300):
        dy = int(rng.integers(-y0, H - y1))
        dx = int(rng.integers(-x0, W - x1))
        if abs(dy) < 16 and abs(dx) < 16:
            continue
        sy, sx = ys + dy, xs + dx
        if avoid[sy, sx].any():           # 원본 영역이 조작 영역과 겹치면 안 됨
            continue
        src_lab = lab[sy, sx]
        # 건물·no-data가 적고, 원본과 붙여 넣을 곳 주변 밝기가 비슷할수록 좋음
        score = float((src_lab == C.BUILDING).mean() + (src_lab == C.NODATA).mean())
        score += abs(float(img[sy, sx].mean()) - float(img[~mask].mean())) / 255 * 0.3
        if best is None or score < best[0]:
            best = (score, dy, dx)
            if score < 0.02:
                break
    if best is None:  # 안 겹치는 자리가 없을 만큼 마스크가 크면 좌우 반전 복사로 대체
        src = img[:, ::-1]
        dy = dx = 0
        mode = "flip"
    else:
        _, dy, dx = best
        src = np.roll(img, (-dy, -dx), axis=(0, 1))
        mode = "shift"
    # 마스크 안쪽 3 px만 원본과 섞어 경계를 부드럽게 (마스크 밖은 그대로)
    dist = ndimage.distance_transform_edt(mask)
    alpha = np.clip(dist / 3.0, 0, 1)[..., None]
    out = (alpha * src + (1 - alpha) * img).round().astype(np.uint8)
    return out, dict(mode=mode, dy=int(dy), dx=int(dx), score=round(best[0], 4) if best else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["opencv", "copymove"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    fn = opencv_fn if args.method == "opencv" else copymove_fn
    run_method(args.root, args.method, fn, args.shard, args.limit, setup=lambda: dict(P=paths(args.root)))


if __name__ == "__main__":
    main()
