"""1단계-b: 타일마다 조작 마스크 1개 생성.  python -m pipeline.masks --root WORK

- 마스크마다 목표 면적을 5–30%(config.MASK_AREA) 사이에서 무작위로 정하고 그만큼 채운다.
  (5%를 넘자마자 멈추면 대부분 5–10%에 몰리기 때문)
- 의미 기반 (sem_building): 라벨에서 건물 연결 성분을 하나씩 더해 목표 면적까지 채우고 8 px 팽창.
  타일의 건물이 목표보다 적으면 가능한 만큼만(최소 5%) 채운다. 너무 큰 성분은 무작위 창으로 잘라 씀.
  (config에 도로·수역을 추가하면 sem_road / sem_water도 생성)
- 무작위 (rand_brush / rand_box): 지형과 무관한 붓 자국 또는 사각형을 목표 면적까지 추가.
- 정답 마스크 = 팽창한 마스크 그대로. 같은 마스크를 모든 조작 방법이 공유한다(방법 간 공정 비교).
"""
import argparse
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import config as C
from .common import stable_int, write_csv
from .tiles import merge

LO, HI = C.MASK_AREA


def _dilate(m):
    return ndimage.binary_dilation(m, iterations=C.MASK_DILATE)


def semantic(lab, cls, rng, target):
    b = lab == cls
    cc, n = ndimage.label(b)
    if n == 0:
        return None
    sizes = ndimage.sum(b, cc, index=np.arange(1, n + 1))
    ids = [i + 1 for i in range(n) if sizes[i] >= C.MIN_COMPONENT]
    if not ids:
        return None
    rng.shuffle(ids)
    raw = np.zeros_like(b)
    cur = raw
    for i in ids:
        comp = cc == i
        if _dilate(comp).mean() > HI * 0.6:
            # 큰 성분은 무작위 창으로 잘라서 일부만 사용
            ys, xs = np.where(comp)
            k = rng.integers(len(ys))
            s = int(rng.integers(80, 260))
            y0, x0 = max(0, ys[k] - s // 2), max(0, xs[k] - s // 2)
            win = np.zeros_like(comp)
            win[y0:y0 + s, x0:x0 + s] = True
            comp = comp & win
        cand = _dilate(raw | comp)
        if cand.mean() > HI:
            continue
        raw, cur = raw | comp, cand
        if cur.mean() >= target:
            break
    return cur if cur.mean() >= LO else None


def rand_brush(rng, target, H=C.TILE, W=C.TILE):
    for _ in range(30):
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        m = np.zeros((H, W), bool)
        for _ in range(20):
            w = int(rng.integers(14, 40))
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            for _ in range(int(rng.integers(3, 8))):
                a = rng.uniform(0, 2 * np.pi)
                L = rng.uniform(30, 120)
                nx = int(np.clip(x + L * np.cos(a), 0, W - 1))
                ny = int(np.clip(y + L * np.sin(a), 0, H - 1))
                d.line([(x, y), (nx, ny)], fill=255, width=w)
                d.ellipse([nx - w // 2, ny - w // 2, nx + w // 2, ny + w // 2], fill=255)
                x, y = nx, ny
            m = np.array(im) > 0
            if m.mean() >= target:
                break
        if LO <= m.mean() <= HI:
            return m
    return None


def rand_box(rng, target, H=C.TILE, W=C.TILE):
    for _ in range(30):
        m = np.zeros((H, W), bool)
        for _ in range(10):
            h, w = int(rng.integers(40, 220)), int(rng.integers(40, 220))
            y, x = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
            m[y:y + h, x:x + w] = True
            if m.mean() >= target:
                break
        if LO <= m.mean() <= HI:
            return m
    return None


def make_mask(lab, rng):
    target = rng.uniform(LO, HI)
    if rng.random() < C.SEMANTIC_RATIO:
        classes = [c for c in C.SEMANTIC_CLASS_WEIGHTS if (lab == c).mean() > 0.005]
        classes.sort(key=lambda c: -C.SEMANTIC_CLASS_WEIGHTS[c] * rng.random())
        for c in classes:
            m = semantic(lab, c, rng, target)
            if m is not None:
                return m, f"sem_{C.CLASS_NAME[c]}", C.CLASS_NAME[c], target
    kind = "rand_brush" if rng.random() < 0.6 else "rand_box"
    m = (rand_brush if kind == "rand_brush" else rand_box)(rng, target)
    if m is None:  # 안전장치: 목표 면적에 맞춘 정사각형 하나
        kind, m = "rand_box", np.zeros((C.TILE, C.TILE), bool)
        s = int(np.sqrt(target) * C.TILE)
        y, x = int(rng.integers(0, C.TILE - s)), int(rng.integers(0, C.TILE - s))
        m[y:y + s, x:x + s] = True
    return m, kind, "", target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    tiles = merge(args.root)
    os.makedirs(os.path.join(args.root, "masks"), exist_ok=True)
    rows = []
    for i, t in enumerate(tiles):
        rng = np.random.default_rng(stable_int(t["tile_id"]) + C.SEED)
        lab = np.array(Image.open(os.path.join(args.root, "tiles", "labels", f"{t['tile_id']}.png")))
        m, kind, cls, target = make_mask(lab, rng)
        mid = f"{t['tile_id']}_m"
        Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(args.root, "masks", f"{mid}.png"))
        rows.append(dict(mask_id=mid, tile_id=t["tile_id"], mask_type=kind, target_class=cls,
                         area_target=round(float(target), 4), area_frac=round(float(m.mean()), 4)))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(tiles)}", flush=True)
    write_csv(os.path.join(args.root, "masks.csv"), rows)
    a = np.array([r["area_frac"] for r in rows])
    print("mask types:", dict(Counter(r["mask_type"] for r in rows)))
    print("area: " + " ".join(f"{lo:.0%}-{hi:.0%}: {((a >= lo) & (a < hi)).sum()}"
                              for lo, hi in [(0, .1), (.1, .15), (.15, .2), (.2, .25), (.25, .31)]))


if __name__ == "__main__":
    main()
