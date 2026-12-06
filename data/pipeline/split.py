"""1단계-c: 데이터 분할 정의 + 조작 작업 목록(jobs.csv) 만들기.  python -m pipeline.split --root WORK

분할 (원본 이미지 단위로 나눠서 같은 사진의 타일이 학습/평가에 섞이지 않게 함)
  train      LoveDA Train/Urban                  (학습)
  val        LoveDA Train/Urban 중 일부 원본 이미지 (검증)
  test_in    LoveDA Val/Urban                    (같은 도메인 평가)
  test_rural LoveDA Val/Rural                    (핵심 질문 3: 농촌)
  test_inria Inria vienna + tyrol-w (각각 도시형+시골형) (핵심 질문 3: 다른 데이터셋)

조작 방법은 config.METHODS 장수만큼 분할별 타일 수에 비례해 배정. 타일마다 고정 순위(rank)가 있어서
장수가 적은 방법(OpenCV, SD)은 순위가 높은 타일만 쓰고, 그 타일은 LaMa 등 다른 방법도 모두 처리 -> 같은 타일·같은
마스크로 방법 간 비교 가능.
마스크 생성과는 독립이라 masks.py와 동시에 돌려도 된다.
"""
import argparse
import os
from collections import Counter, defaultdict

import numpy as np

from . import config as C
from .common import stable_int, write_csv
from .tiles import merge


def assign_splits(tiles):
    rng = np.random.default_rng(C.SEED + 7)
    split = {}
    train_pool = [t for t in tiles if t["pool"] == "loveda_train_urban"]
    srcs = sorted({t["source_image"] for t in train_pool})
    rng.shuffle(srcs)
    per_src = Counter(t["source_image"] for t in train_pool)
    val_src, n = set(), 0
    for s in srcs:
        if n >= C.VAL_TILES:
            break
        val_src.add(s)
        n += per_src[s]
    for t in tiles:
        if t["pool"] == "loveda_train_urban":
            split[t["tile_id"]] = "val" if t["source_image"] in val_src else "train"
        else:
            split[t["tile_id"]] = C.POOL_TO_SPLIT[t["pool"]]
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    tiles = merge(args.root)
    split = assign_splits(tiles)
    rank = {t["tile_id"]: stable_int("rank" + t["tile_id"]) for t in tiles}
    write_csv(os.path.join(args.root, "splits.csv"),
              [dict(tile_id=t["tile_id"], split=split[t["tile_id"]], rank=rank[t["tile_id"]]) for t in tiles])

    by_split = defaultdict(list)
    for t in tiles:
        by_split[split[t["tile_id"]]].append(t["tile_id"])
    # 나중에 추가한 타일(pool 이름이 _extra로 끝남)은 같은 분할 안에서 기존 타일 뒤에 둔다.
    # -> 장수를 늘려도 기존 타일에 이미 배정된 작업은 그대로 남고, 늘어난 몫만 새 타일로 감
    extra = {t["tile_id"] for t in tiles if t["pool"].endswith("_extra")}
    for s in by_split:
        by_split[s].sort(key=lambda tid: (tid in extra, rank[tid]))

    jobs = []
    for method, spec in C.METHODS.items():
        allowed = [s for s in spec["splits"] if by_split.get(s)]
        total = sum(len(by_split[s]) for s in allowed)
        if total == 0:
            continue
        n_target = min(spec["n"], total)
        # 비례 배분 (반올림 오차는 큰 분할부터 보정)
        alloc = {s: int(n_target * len(by_split[s]) / total) for s in allowed}
        for s in sorted(allowed, key=lambda s: -len(by_split[s])):
            if sum(alloc.values()) >= n_target:
                break
            if alloc[s] < len(by_split[s]):
                alloc[s] += 1
        for s in allowed:
            for tid in by_split[s][:alloc[s]]:
                jobs.append(dict(sample_id=f"{tid}__{method}", tile_id=tid, mask_id=f"{tid}_m",
                                 method=method, split=s))
    write_csv(os.path.join(args.root, "jobs.csv"), jobs)

    print("tiles per split:", {s: len(v) for s, v in sorted(by_split.items())})
    tab = Counter((j["method"], j["split"]) for j in jobs)
    splits = sorted(by_split)
    print("jobs:", " ".join(f"{s:>10}" for s in splits), "     total")
    for m in C.METHODS:
        print(f"  {m:8}", " ".join(f"{tab[(m, s)]:>10}" for s in splits), f"{sum(tab[(m, s)] for s in splits):>10}")


if __name__ == "__main__":
    main()
