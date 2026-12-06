"""타일별 결과로 report의 표 1, 2, 4를 만든다.

    python scripts/make_tables.py                              # results/에 저장된 타일별 결과로
    python scripts/make_tables.py --results outputs/eval       # 직접 평가한 evaluate.py 출력이 있으면 그것을 씀
    python scripts/make_tables.py --check                      # 모든 칸을 report에 적힌 값과 비교

입력은 scripts/evaluate.py가 쓰는 <dir>/per_image/<run>/<set>.csv 파일이다 (set = test_in, test_inria,
test_in_jpeg95, ...). 파일마다 --results 폴더를 먼저 찾고 없으면 results/를 쓴다. --results의 파일은 제공한
파일과 타일 구성이 같을 때만 쓰므로, 일부만 평가한 파일은 경고와 함께 무시된다.
표 4의 Chicago 열은 집계 표(results/chicago_pristine_area.csv)에서 읽는다. 데이터셋과 GPU가 필요 없고 1초 안팎에 끝난다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
SEEDS = (42, 43, 44)
MODELS = ("unet", "segformer", "fft2stream")
NAMES = {"unet": "U-Net", "segformer": "SegFormer", "fft2stream": "FFT"}
SEARCH = []          # --results로 받은 추가 결과 폴더
USED = set()         # 그 폴더에서 읽은 파일
TOUCH = set()        # 지금 계산하는 칸이 쓴 --results 파일
WARNED = set()


def load(run, split):
    shipped = RES / "per_image" / run / f"{split}.csv"
    ref = pd.read_csv(shipped) if shipped.exists() else None
    for d in SEARCH:
        for f in (d / "per_image" / run / f"{split}.csv", d / run / f"{split}.csv"):
            if f.exists():
                df = pd.read_csv(f)
                if ref is not None and set(df.sample_id) != set(ref.sample_id):
                    if f not in WARNED:
                        print(f"warning: {f} has {len(df)} tiles, not the {len(ref)} of the full set; not used")
                        WARNED.add(f)
                    continue
                USED.add(f"{run}/{split} ({f})")
                TOUCH.add(f)
                return df
    return ref


def cell(f):
    """표 한 칸의 값과, 그 칸이 --results 파일을 썼는지 여부."""
    TOUCH.clear()
    v = f()
    return v, bool(TOUCH)


def iou(d, method=None, domain=None):
    f = d[d.label == 1]
    if method:
        f = f[f.method == method]
    if domain:
        f = f[f.domain == domain]
    return f.iou.mean()


def pristine(d, domain=None):
    f = d[d.label == 0]
    return f[f.domain == domain].pred_area if domain else f.pred_area


def fa(d, domain=None):
    """원본 오탐률: 면적의 1% 이상을 조작으로 칠한 원본 타일의 비율."""
    return float((pristine(d, domain) >= 0.01).mean())


def over(runs, split, f):
    """각 실행의 결과에 f를 적용한다. 하나라도 없으면 None."""
    ds = [load(r, split) for r in runs]
    return None if any(d is None for d in ds) else [f(d) for d in ds]


def mean(v):
    return None if v is None else float(np.mean(v))


def one(v):
    return None if v is None else (v[0] if len(v) == 1 else v)


# report에 적힌 값: (표, 행, 열) -> 문자열. 범위 "a--b"는 실행들의 최솟값과 최댓값이다.
REPORT = {}


def table1():
    printed = {
        "test_in IoU": ("0.836", "0.918", "0.935"), "test_in pristine FA": ("0.189", "0.000", "0.020"),
        "test_rural IoU": ("0.872", "0.926", "0.953"), "JPEG 95 IoU": ("0.455", "0.342", "0.214"),
        "JPEG 75 IoU": ("0.076", "0.117", "0.073"), "Unseen generator SD IoU": ("0.307", "0.569", "0.744"),
        "Tyrol-W IoU": ("0.426", "0.823", "0.811"), "Tyrol-W pristine FA": ("0.964", "0.096", "0.128"),
        "Vienna IoU": ("0.212", "0.439", "0.240"), "Vienna pristine FA": ("1.000", "0.755", "0.991"),
        "Vienna pristine area": (".49--.68", ".14--.15", ".61--.66")}
    rows = {}
    for i, m in enumerate(MODELS):
        runs = [f"{m}_seed{s}" for s in SEEDS]
        col = {
            "test_in IoU": cell(lambda: mean(over(runs, "test_in", iou))),
            "test_in pristine FA": cell(lambda: mean(over(runs, "test_in", fa))),
            "test_rural IoU": cell(lambda: mean(over(runs, "test_rural", iou))),
            "JPEG 95 IoU": cell(lambda: mean(over(runs, "test_in_jpeg95", iou))),
            "JPEG 75 IoU": cell(lambda: mean(over(runs, "test_in_jpeg75", iou))),
            "Unseen generator SD IoU": cell(lambda: one(over([f"{m}_no_sd15_seed42"], "test_in", lambda d: iou(d, "sd15")))),
            "Tyrol-W IoU": cell(lambda: mean(over(runs, "test_inria", lambda d: iou(d, domain="tyrol-w")))),
            "Tyrol-W pristine FA": cell(lambda: mean(over(runs, "test_inria", lambda d: fa(d, "tyrol-w")))),
            "Vienna IoU": cell(lambda: mean(over(runs, "test_inria", lambda d: iou(d, domain="vienna")))),
            "Vienna pristine FA": cell(lambda: mean(over(runs, "test_inria", lambda d: fa(d, "vienna")))),
            "Vienna pristine area": cell(lambda: over(runs, "test_inria", lambda d: pristine(d, "vienna").mean()))}
        for row in printed:
            rows.setdefault(row, {})[NAMES[m]] = col[row]
            REPORT[("Table 1", row, NAMES[m])] = printed[row][i]
    return "Table 1. Three-seed means (Vienna pristine area: range over seeds; unseen generator: seed 42)", rows


def table2():
    printed = {"OpenCV": ("0.967", "0.977", "0.985"), "copy-move": ("0.645", "0.771", "0.783"),
               "LaMa": ("0.852", "0.937", "0.956"), "SD 1.5": ("0.855", "0.941", "0.964")}
    key = {"OpenCV": "opencv", "copy-move": "copymove", "LaMa": "lama", "SD 1.5": "sd15"}
    rows = {}
    for i, m in enumerate(MODELS):
        for row in printed:
            rows.setdefault(row, {})[NAMES[m]] = cell(lambda: one(over([f"{m}_seed42"], "test_in", lambda d: iou(d, key[row]))))
            REPORT[("Table 2", row, NAMES[m])] = printed[row][i]
    return "Table 2. test_in IoU by manipulation type (seed 42)", rows


def table4():
    chicago = pd.read_csv(RES / "chicago_pristine_area.csv").set_index("run").chicago_area
    loveda_usgs_lama = ["fft2stream_src_unused_loveda_usgs_lama_seed42_local",
                        "fft2stream_src_unused_loveda_usgs_lama_seed42_colab"]
    spec = [  # 행, 실행, Chicago 실행, report 값 (Chicago 면적, Vienna 면적, Vienna IoU, Vienna LaMa IoU)
        ("Baseline", [f"fft2stream_seed{s}" for s in SEEDS],
         [f"fft2stream__baseline__seed{s}" for s in SEEDS], ("0.69--0.80", "0.61--0.66", "0.23--0.25", None)),
        ("LoveDA repeated", ["fft2stream_rebal_oversample_seed42"], ["fft2stream__rebal__seed42__colab"],
         ("0.88", "0.71", "0.22", None)),
        ("+ unused LoveDA", ["fft2stream_src_unused_loveda_seed42"], ["fft2stream__xsrc_lovedau__seed42__colab"],
         ("0.83", "0.59", "0.24", None)),
        ("+ Tyrol-East", ["fft2stream_src_tyrol_east_seed42"], ["fft2stream__xsrc_tyrole__seed42__colab"],
         ("0.51", "0.44", "0.29", None)),
        ("+ USGS", [f"fft2stream_src_usgs_seed{s}" for s in SEEDS],
         [f"fft2stream__xsrc_usgs__seed{s}__colab" for s in SEEDS], ("<0.0002", "0.004--0.009", "0.18--0.21", None)),
        ("+ USGS with LaMa", [f"fft2stream_src_usgs_lama_seed{s}" for s in SEEDS],
         [f"fft2stream__xsrc_usgsm__seed{s}__colab" for s in SEEDS], ("0.003--0.007", "0.06--0.13", "0.48--0.53", "0.62--0.71")),
        ("+ unused LoveDA, USGS LaMa", loveda_usgs_lama, ["fft2stream__xsrc_lovedaum__seed42__mps"],
         ("0.02", "0.06--0.10", "0.53--0.54", "0.67--0.70"))]
    cols = ("Chicago pristine area", "Vienna pristine area", "Vienna IoU", "Vienna LaMa IoU")
    rows = {}
    for row, runs, chi, printed in spec:
        vals = ((one([float(chicago[r]) for r in chi]), False),
                cell(lambda: one(over(runs, "test_inria", lambda d: pristine(d, "vienna").mean()))),
                cell(lambda: one(over(runs, "test_inria", lambda d: iou(d, domain="vienna")))),
                cell(lambda: one(over(runs, "test_inria", lambda d: iou(d, "lama", "vienna")))))
        for c, v, p in zip(cols, vals, printed):
            rows.setdefault(row, {})[c] = v
            if p:
                REPORT[("Table 4", row, c)] = p
    return "Table 4. FFT two-stream by source of the training pristine images (ranges over seeds or runs)", rows


def digits(printed):
    return len(printed.split("--")[0].split(".")[1]) if printed else 3


def fmt(v, printed):
    v = v[0]
    if v is None:
        return "-"
    nd = digits(printed)
    if isinstance(v, list):
        lo, hi = f"{min(v):.{nd}f}", f"{max(v):.{nd}f}"
        if printed and printed.startswith("."):
            lo, hi = lo[1:], hi[1:]
        return f"{lo}-{hi}"
    return f"{v:.{nd}f}"


GPU_TOL = 0.002  # 다른 GPU나 fp32로 다시 평가하면 (report 수치는 T4 fp16) 몇몇 타일 값이 조금 달라진다


def matches(v, printed, tol=0.0):
    if printed.startswith("<"):  # report에 "<0.0002"처럼 상한으로 적은 칸
        return max(v if isinstance(v, list) else [v]) < float(printed[1:]) + tol
    parts = printed.split("--")
    vals = [v] if len(parts) == 1 else [min(v), max(v)]
    return all(abs(float(p) - x) <= 0.5 * 10 ** -len(p.split(".")[1]) + tol + 1e-9 for p, x in zip(parts, vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="*", default=[], help="evaluate.py 출력 폴더. results/보다 먼저 찾는다")
    ap.add_argument("--check", action="store_true", help="모든 칸을 report에 적힌 값과 비교")
    a = ap.parse_args()
    for p in map(Path, a.results):
        if p.is_dir():
            SEARCH.append(p)
        else:
            print(f"warning: --results folder {p} does not exist")

    tables = [table1(), table2(), table4()]
    if USED:
        print("Runs read from --results:")
        print("\n".join(f"  {u}" for u in sorted(USED)) + "\n")
    for (title, rows), name in zip(tables, ("Table 1", "Table 2", "Table 4")):
        cols = list(next(iter(rows.values())))
        t = pd.DataFrame({c: [fmt(rows[r][c], REPORT.get((name, r, c))) for r in rows] for c in cols}, index=list(rows))
        print(title)
        print(t.to_string() + "\n")

    if a.check:
        bad, near, n, n_user = [], [], 0, 0
        for (name, row, col), printed in REPORT.items():
            v, user = dict(tables[("Table 1", "Table 2", "Table 4").index(name)][1])[row][col]
            if v is None:
                continue
            n += 1
            n_user += user
            line = f"  {name} | {row} | {col}: report {printed}, computed {fmt((v, user), printed)}"
            if not matches(v, printed):
                (near if user and matches(v, printed, GPU_TOL) else bad).append(line)
        print(f"Check against the report: {n - len(bad) - len(near)} of {n} cells match exactly "
              f"({n_user} cells use your --results files, {n - n_user} only the shipped results/).")
        if near:
            print(f"{len(near)} cells differ by at most {GPU_TOL} because runs were re-evaluated on another GPU "
                  "(the report runs used fp16 on a T4):")
            print("\n".join(near))
        if bad:
            print("Cells that differ:")
            print("\n".join(bad))
            sys.exit(1)


if __name__ == "__main__":
    main()
