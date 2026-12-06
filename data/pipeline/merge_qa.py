"""2단계 마무리: 결과 검수 + meta.csv 통합.  python -m pipeline.merge_qa --root WORK

검수 항목 (조작 샘플마다)
  missing      결과 파일 없음
  bad_shape    512x512x3 아님
  outside_diff 마스크 밖 픽셀이 원본과 다름 (모든 방법에서 0이어야 함)
  no_change    마스크 안이 거의 안 바뀜 (평균 차이 < 2)
  dark         마스크 안이 거의 검정 (생성 실패, 안전 필터 등)
  flat         마스크 안이 단색에 가까움 (표준편차 < 3)

meta.csv: 원본(label 0, mask_path 비어 있음 = 전부 0) + 조작(label 1) 한 줄씩.
경로는 ROOT 기준 상대 경로. qa_ok=0 인 줄은 학습에서 빼면 된다.
qa/<method>.jpg : 방법별 무작위 16장 확인용 그림 (원본 | 결과, 빨간 선 = 마스크 경계)
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config as C
from .common import load_mask, load_rgb, paths, read_csv, write_csv


def check(img, out, mask):
    if out.shape != (C.TILE, C.TILE, 3):
        return "bad_shape"
    if (out[~mask] != img[~mask]).any():
        return "outside_diff"
    d = np.abs(out[mask].astype(int) - img[mask].astype(int)).mean()
    if d < 2:
        return "no_change"
    if out[mask].mean() < 8:
        return "dark"
    if out[mask].std() < 3:
        return "flat"
    return ""


def contact_sheet(root, method, samples, P, n=16):
    rng = np.random.default_rng(0)
    pick = [samples[i] for i in rng.choice(len(samples), min(n, len(samples)), replace=False)]
    S = 192
    sheet = Image.new("RGB", (4 * 2 * S + 30, ((len(pick) + 3) // 4) * (S + 6)), "white")
    for i, j in enumerate(pick):
        img = load_rgb(P["tile"](j["tile_id"]))
        out = load_rgb(P["out"](method, j["sample_id"]))
        mask = load_mask(P["mask"](j["mask_id"]))
        edge = mask ^ ndimage.binary_erosion(mask, iterations=2)
        out = out.copy()
        out[edge] = [255, 40, 40]
        x0 = (i % 4) * (2 * S + 8)
        y0 = (i // 4) * (S + 6)
        sheet.paste(Image.fromarray(img).resize((S, S)), (x0, y0))
        sheet.paste(Image.fromarray(out).resize((S, S)), (x0 + S, y0))
    os.makedirs(os.path.join(root, "qa"), exist_ok=True)
    sheet.save(os.path.join(root, "qa", f"{method}.jpg"), quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()
    R, P = args.root, paths(args.root)
    tiles = {t["tile_id"]: t for t in read_csv(os.path.join(R, "tiles.csv"))}
    masks = {m["mask_id"]: m for m in read_csv(os.path.join(R, "masks.csv"))}
    split = {s["tile_id"]: s["split"] for s in read_csv(os.path.join(R, "splits.csv"))}
    jobs = read_csv(os.path.join(R, "jobs.csv"))
    results = {}
    for p in glob.glob(os.path.join(R, "manip", "*", "results_*.csv")):
        for r in read_csv(p):
            results[r["sample_id"]] = r

    rel = lambda p: os.path.relpath(p, R).replace(os.sep, "/")
    rows = []
    for tid, t in tiles.items():
        rows.append(dict(sample_id=f"{tid}__orig", split=split[tid], label=0, method="orig", mask_type="",
                         target_class="", mask_area=0, dataset=t["dataset"], domain=t["domain"], density=t["density"],
                         tile_id=tid, mask_id="", image_path=rel(P["tile"](tid)), mask_path="",
                         gen_params="", gen_time_s="", qa_ok=1, qa_reason=""))
    fails = Counter()
    by_method = {}
    for i, j in enumerate(jobs):
        m = masks[j["mask_id"]]
        t = tiles[j["tile_id"]]
        outp = P["out"](j["method"], j["sample_id"])
        res = results.get(j["sample_id"], {})
        if not os.path.exists(outp):
            reason = "missing"
        else:
            reason = check(load_rgb(P["tile"](j["tile_id"])), load_rgb(outp), load_mask(P["mask"](j["mask_id"])))
        fails[(j["method"], reason or "ok")] += 1
        if not reason:
            by_method.setdefault(j["method"], []).append(j)
        rows.append(dict(sample_id=j["sample_id"], split=j["split"], label=1, method=j["method"],
                         mask_type=m["mask_type"], target_class=m["target_class"], mask_area=m["area_frac"],
                         dataset=t["dataset"], domain=t["domain"], density=t["density"], tile_id=j["tile_id"],
                         mask_id=j["mask_id"], image_path=rel(outp), mask_path=rel(P["mask"](j["mask_id"])),
                         gen_params=res.get("params", ""), gen_time_s=res.get("time_s", ""),
                         qa_ok=int(not reason), qa_reason=reason))
        if (i + 1) % 1000 == 0:
            print(f"  checked {i + 1}/{len(jobs)}", flush=True)
    write_csv(os.path.join(R, "meta.csv"), rows)

    # 요약
    print("\n검수 결과 (method: ok / 실패 사유)")
    for meth in ["orig"] + list(C.METHODS):
        if meth == "orig":
            print(f"  orig     {len(tiles)}")
            continue
        c = {k[1]: v for k, v in fails.items() if k[0] == meth}
        if c:
            print(f"  {meth:8} ok {c.get('ok', 0)}", {k: v for k, v in c.items() if k != "ok"})
    tab = Counter((r["method"], r["split"]) for r in rows if int(r["qa_ok"]))
    splits = sorted({r["split"] for r in rows})
    print("\n학습에 쓸 수 있는 장수 (qa_ok=1)")
    print("          " + " ".join(f"{s:>10}" for s in splits))
    for meth in ["orig"] + list(C.METHODS):
        print(f"  {meth:8}" + " ".join(f"{tab[(meth, s)]:>10}" for s in splits))
    if not args.no_sheets:
        for meth, ok in by_method.items():
            contact_sheet(R, meth, ok, P)
        print("\n확인용 그림:", os.path.join(R, "qa"))


if __name__ == "__main__":
    main()
