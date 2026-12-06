"""1단계-a: 원본 데이터를 512x512 타일로 자르기.

  python -m pipeline.tiles loveda --zip Train.zip --zip Val.zip --root WORK
  python -m pipeline.tiles inria  --dir AerialImageDataset/train --root WORK

두 명령은 서로 독립이라 동시에 돌려도 된다(각자 tiles_<source>.csv를 씀).
LoveDA는 zip을 풀지 않고 바로 읽는다.
"""
import argparse
import glob
import io
import os
import zipfile

import numpy as np
from PIL import Image

from . import config as C
from .common import write_csv

Image.MAX_IMAGE_PIXELS = None  # Inria 5000x5000 tif


def _save(root, tile_id, img, lab):
    for sub, arr in (("images", img), ("labels", lab)):
        d = os.path.join(root, "tiles", sub)
        os.makedirs(d, exist_ok=True)
        Image.fromarray(arr).save(os.path.join(d, f"{tile_id}.png"))


def _bad(img, lab):
    nod = (lab == C.NODATA) | (img.max(axis=2) < 5)
    return nod.mean() > C.MAX_NODATA_FRAC


def _stats(lab):
    return {f"frac_{n}": round(float((lab == c).mean()), 4) for c, n in C.CLASS_NAME.items()}


def loveda(zips, root):
    rng = np.random.default_rng(C.SEED)
    members = {}
    for z in zips:
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if "/images_png/" in n and n.endswith(".png"):
                members[n] = zf
    rows = []
    leftover = {}  # pool -> 아직 안 쓴 원본 이미지 (추가 pool이 이어서 씀)
    for pool, quota in C.POOLS.items():
        if not pool.startswith("loveda_"):
            continue
        if pool.endswith("_extra"):
            # 예: loveda_train_urban_extra = loveda_train_urban에서 안 쓴 원본 이미지로 타일을 더 뽑음.
            # 다른 pool을 다 뽑은 뒤에 뽑으므로 기존 타일 선택은 바뀌지 않는다.
            base = pool[:-len("_extra")]
            _, sset, dom = base.split("_")
            cand = leftover.get(base, [])
        else:
            _, sset, dom = pool.split("_")  # loveda_train_urban
            cand = sorted(n for n in members if f"{sset.capitalize()}/{dom.capitalize()}/images_png/" in n)
            rng.shuffle(cand)
        if not cand:
            print(f"[{pool}] zip에 이미지가 없음 -> 건너뜀")
            continue
        got = 0
        leftover[pool] = []
        for idx, n in enumerate(cand):
            if got >= quota:
                leftover[pool] = cand[idx:]
                break
            zf = members[n]
            try:
                img = np.array(Image.open(io.BytesIO(zf.read(n))).convert("RGB"))
                lab = np.array(Image.open(io.BytesIO(zf.read(n.replace("images_png", "masks_png")))))
            except Exception as e:  # 깨진 파일, 라벨 없음 등은 건너뜀
                print(f"  skip {n}: {type(e).__name__}", flush=True)
                continue
            src = os.path.splitext(os.path.basename(n))[0]
            cells = [(r, c) for r in range(img.shape[0] // C.TILE) for c in range(img.shape[1] // C.TILE)]
            rng.shuffle(cells)
            used = 0
            for r, c in cells:
                if used >= C.MAX_TILES_PER_IMAGE or got >= quota:
                    break
                ti = img[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
                tl = lab[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
                if _bad(ti, tl) or (tl == C.BUILDING).mean() < C.MIN_BUILDING_FRAC:
                    continue
                tid = f"{pool}_{src}_{r}{c}"
                _save(root, tid, ti, tl)
                rows.append(dict(tile_id=tid, pool=pool, dataset="loveda", domain=dom, density="",
                                 source_image=f"{sset}/{dom}/{src}", row=r, col=c, **_stats(tl)))
                used += 1
                got += 1
        print(f"[{pool}] {got}/{quota} tiles", flush=True)
    write_csv(os.path.join(root, "tiles_loveda.csv"), rows)


def inria(directory, root, cities=None):
    """Inria train/images/{city}{n}.tif + train/gt/{city}{n}.tif (gt 255 = 건물).
    도시마다 POOLS["inria"] / 도시 수 만큼 뽑아서 tiles_inria.csv 하나에 씀 (domain 열 = 도시 이름)."""
    cities = cities or C.INRIA_CITIES
    quota = C.POOLS["inria"] // len(cities)
    rng = np.random.default_rng(C.SEED + 1)   # 도시 순서가 같으면 앞 도시의 선택 결과는 도시를 추가해도 그대로
    rows = []
    for city in cities:
        rows += _inria_city(directory, root, city, quota, rng)
    write_csv(os.path.join(root, "tiles_inria.csv"), rows)


def _inria_city(directory, root, city, quota, rng):
    imgs = sorted(glob.glob(os.path.join(directory, "images", f"{city}[0-9]*.tif")))
    if not imgs:
        raise SystemExit(f"{directory}/images/{city}[0-9]*.tif 가 없음")
    dense, sparse = [], []
    for p in imgs:
        src = os.path.splitext(os.path.basename(p))[0]
        img = np.array(Image.open(p).convert("RGB"))
        gt = np.array(Image.open(os.path.join(directory, "gt", os.path.basename(p))))
        if gt.ndim == 3:
            gt = gt[..., 0]
        lab = np.where(gt > 127, C.BUILDING, C.BACKGROUND).astype(np.uint8)
        for r in range(img.shape[0] // C.TILE):
            for c in range(img.shape[1] // C.TILE):
                tl = lab[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
                b = float((tl == C.BUILDING).mean())
                ti = img[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
                if _bad(ti, tl):
                    continue
                if b >= C.INRIA_DENSE_MIN:
                    dense.append((src, r, c, b))
                elif C.MIN_BUILDING_FRAC <= b <= C.INRIA_SPARSE_MAX:
                    sparse.append((src, r, c, b))
        print(f"  {src}: dense {len(dense)} / sparse {len(sparse)} (누적)", flush=True)
    # 도시형/시골형 반반 (한쪽이 부족하면 다른 쪽으로 채움)
    rng.shuffle(dense)
    rng.shuffle(sparse)
    half = quota // 2
    nd = min(len(dense), max(half, quota - len(sparse)))
    ns = min(len(sparse), quota - nd)
    pick = [("dense", t) for t in dense[:nd]] + [("sparse", t) for t in sparse[:ns]]
    print(f"[inria/{city}] dense {nd} + sparse {ns} = {len(pick)}/{quota}")
    by_src = {}
    for dens, (src, r, c, b) in pick:
        by_src.setdefault(src, []).append((dens, r, c))
    rows = []
    for src, cells in by_src.items():
        p = os.path.join(directory, "images", f"{src}.tif")
        img = np.array(Image.open(p).convert("RGB"))
        gt = np.array(Image.open(os.path.join(directory, "gt", f"{src}.tif")))
        if gt.ndim == 3:
            gt = gt[..., 0]
        lab = np.where(gt > 127, C.BUILDING, C.BACKGROUND).astype(np.uint8)
        for dens, r, c in cells:
            ti = img[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
            tl = lab[r * C.TILE:(r + 1) * C.TILE, c * C.TILE:(c + 1) * C.TILE]
            tid = f"inria_{src}_{r:02d}{c:02d}"
            _save(root, tid, ti, tl)
            rows.append(dict(tile_id=tid, pool="inria", dataset="inria", domain=city, density=dens,
                             source_image=src, row=r, col=c, **_stats(tl)))
    return rows


def merge(root):
    """tiles_*.csv 를 tiles.csv 하나로 합침 (masks/split 단계 전에 자동 호출)."""
    from .common import read_csv
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "tiles_*.csv"))):
        rows += read_csv(p)
    write_csv(os.path.join(root, "tiles.csv"), rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("loveda")
    a.add_argument("--zip", action="append", required=True)
    a.add_argument("--root", required=True)
    b = sub.add_parser("inria")
    b.add_argument("--dir", required=True, help="AerialImageDataset/train (images/, gt/ 포함)")
    b.add_argument("--city", action="append", default=None, help="여러 번 지정 가능. 없으면 config.INRIA_CITIES")
    b.add_argument("--root", required=True)
    args = ap.parse_args()
    if args.cmd == "loveda":
        loveda(args.zip, args.root)
    else:
        inria(args.dir, args.root, args.city)


if __name__ == "__main__":
    main()
