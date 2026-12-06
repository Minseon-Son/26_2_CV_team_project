"""SD 프롬프트 시험: sd15 작업 몇 개만 골라 프롬프트 버전별로 만들어 보고 비교 그림을 저장.
  python -m pipeline.sd_try --root WORK --n 12 --sets v3 [--old DIR] [--also lama] [--out DIR]

- 마스크 종류(building/road/water/random)가 고르게 섞이도록 고름 (항상 같은 샘플)
- 그림 한 줄: 원본 | --old 폴더의 기존 결과(있으면) | --also 방법 결과 | 버전별 결과  (빨간 선 = 마스크 경계)
- 줄마다 마스크 안 평균 변화량을 출력 (값이 클수록 많이 바뀜)
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from . import config as C
from .common import load_mask, load_rgb, paths, read_csv
from .gen_ai import sd_fn, sd_setup


def pick(root, n):
    masks = {m["mask_id"]: m for m in read_csv(os.path.join(root, "masks.csv"))}
    by = defaultdict(list)
    for j in read_csv(os.path.join(root, "jobs.csv")):
        if j["method"] == "sd15":
            by[masks[j["mask_id"]]["target_class"] or "random"].append(j)
    rng = np.random.default_rng(0)
    for k in by:
        rng.shuffle(by[k])
    out, keys = [], sorted(by)
    while len(out) < n and any(by.values()):
        for k in keys:
            if by[k] and len(out) < n:
                out.append((k, by[k].pop()))
    return out


def outline(img, mask):
    img = img.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (255, 0, 0), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--sets", nargs="+", default=["v2"], choices=list(C.SD_PROMPT_SETS))
    ap.add_argument("--old", default=None, help="기존 sd15 결과 폴더 (비교용, 없어도 됨)")
    ap.add_argument("--also", nargs="*", default=[], help="같이 보여 줄 기존 방법 (예: lama)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    P = paths(args.root)
    out_dir = args.out or os.path.join(args.root, "sd_try")
    os.makedirs(out_dir, exist_ok=True)
    jobs = pick(args.root, args.n)
    res = {}
    for s in args.sets:
        ctx = sd_setup("sd15", args.root, prompt_set=s)()
        for _, j in jobs:
            img, mask = load_rgb(P["tile"](j["tile_id"])), load_mask(P["mask"](j["mask_id"]))
            o, _ = sd_fn(img, mask, j, ctx)
            o = np.where(mask[..., None], o, img).astype(np.uint8)  # 실제 생성과 똑같이 마스크 밖 복원
            Image.fromarray(o).save(os.path.join(out_dir, f"{j['sample_id']}__{s}.png"))
            res[(j["sample_id"], s)] = o
        del ctx
        import torch
        torch.cuda.empty_cache()

    rows, cols = [], ["orig"] + (["old"] if args.old else []) + args.also + args.sets
    print("sample".ljust(40), "class".ljust(9), "  ".join(c.rjust(6) for c in cols[1:]))
    for cls, j in jobs:
        img, mask = load_rgb(P["tile"](j["tile_id"])), load_mask(P["mask"](j["mask_id"]))
        ims = [img]
        if args.old:
            op = os.path.join(args.old, f"{j['sample_id']}.png")
            ims.append(load_rgb(op) if os.path.exists(op) else np.zeros_like(img))
        for m in args.also:
            mp = P["out"](m, f"{j['tile_id']}__{m}")
            ims.append(load_rgb(mp) if os.path.exists(mp) else np.zeros_like(img))
        ims += [res[(j["sample_id"], s)] for s in args.sets]
        diffs = [np.abs(x.astype(int) - img.astype(int))[mask].mean() for x in ims[1:]]
        print(j["sample_id"].ljust(40), cls.ljust(9), "  ".join(f"{d:6.1f}" for d in diffs))
        rows.append(np.concatenate([outline(x, mask) for x in ims], axis=1))
    grid = np.concatenate(rows, axis=0)
    h = grid.shape[0] * 1600 // grid.shape[1]
    path = os.path.join(out_dir, f"compare_{'_'.join(args.sets)}.jpg")
    Image.fromarray(grid).resize((1600, h), Image.LANCZOS).save(path, quality=90)
    print("columns:", " | ".join(cols))
    print("saved:", path)


if __name__ == "__main__":
    main()
