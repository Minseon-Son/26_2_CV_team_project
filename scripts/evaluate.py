"""체크포인트를 시험 분할에서 평가한다. 유통 변형이나 시험 시점 적응을 건 뒤 평가할 수도 있다.

    python scripts/evaluate.py --data data/dataset --ckpt checkpoints/fft2stream_seed42/best.pt
    python scripts/evaluate.py --data data/dataset --ckpt <best.pt> --splits test_in --degrade jpeg 95      # 6.4절
    python scripts/evaluate.py --data data/dataset --ckpt <best.pt> --splits test_inria --domain vienna --adapt tent   # 7.3절

<out>/per_image/<run>/<set>.csv (타일당 한 행: score, iou, pred_area. results/와 형식이 같아 scripts/make_tables.py가
읽을 수 있음)를 쓰고, 평가한 묶음마다 요약 한 행을 <out>/summary.csv에 쓴다 (같은 묶음을 다시 돌리면 그 행을 교체). --splits가 없으면 데이터셋
meta.csv에 있는 시험 분할을 모두 평가한다. 지표는 5절과 같다: val에서 고른 임계값에서 조작 타일의 IoU,
이미지·픽셀 AUC, 원본 오탐률 (면적의 1% 이상을 조작으로 칠한 원본 타일의 비율).
"""
import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import satforensics as sf  # noqa: E402
from satforensics.adapt import adabn, tent  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="meta.csv가 든 데이터셋 폴더")
    ap.add_argument("--ckpt", required=True, help="best.pt 또는 그것이 든 실행 폴더")
    ap.add_argument("--splits", nargs="+", choices=sf.TEST_SPLITS, help="기본값: meta.csv에 있는 시험 분할 전부")
    ap.add_argument("--domain", default="", help="이 도메인만 평가. 예: test_inria의 vienna, tyrol-w")
    ap.add_argument("--degrade", nargs=2, metavar=("KIND", "VALUE"), help="jpeg Q | resize F | blur SIGMA | noise STD")
    ap.add_argument("--adapt", default="none", choices=["none", "adabn", "tent"],
                    help="평가 전에 평가할 타일로 BatchNorm 적응 (transductive)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = sf.get_device(a.device)
    base, info = sf.load_checkpoint(a.ckpt, device)
    run = Path(a.ckpt).parent.name if Path(a.ckpt).suffix == ".pt" else Path(a.ckpt).name
    spec = (a.degrade[0], float(a.degrade[1])) if a.degrade else None
    meta = sf.load_meta(a.data)
    out = Path(a.out) / "per_image" / run
    out.mkdir(parents=True, exist_ok=True)
    splits = a.splits or [s for s in sf.TEST_SPLITS if (meta.split == s).any()]

    rows = []
    for split in splits:
        df = meta[meta.split == split]
        if a.domain:
            df = df[df.domain == a.domain]
        if df.empty:
            sys.exit(f"no tiles for split={split} domain={a.domain!r}")
        model = base
        if a.adapt != "none":
            model = copy.deepcopy(base)  # 묶음마다 학습된 가중치에서 새로 적응한다
            if a.adapt == "adabn":
                adabn(model, df, a.data, workers=a.workers, degrade_spec=spec)
            else:
                tent(model, df, a.data, workers=a.workers, degrade_spec=spec)
        tag = "_".join(x for x in [split, a.domain, f"{spec[0]}{a.degrade[1]}" if spec else "", a.adapt if a.adapt != "none" else ""] if x)
        d, pix = sf.per_image(model, df, a.data, float(info["thr"]), batch=a.batch, workers=a.workers, degrade_spec=spec)
        d.to_csv(out / f"{tag}.csv", index=False)
        row = {"run": run, "model": info["name"], "set": tag, "thr": info["thr"], **sf.summarize(d, pix)}
        rows.append(row)
        print(f"{run} {tag}: IoU {row['iou']:.3f}, image AUC {row['image_auc']:.3f}, "
              f"pristine FA {row['pristine_fa']:.3f}, pristine area {row['pristine_area']:.3f}")

    summary = Path(a.out) / "summary.csv"
    new = pd.DataFrame(rows)
    if summary.exists():  # 같은 실행·묶음을 다시 돌리면 이전 행을 지우고 새 행으로 교체
        old = pd.read_csv(summary)
        old = old[~old.set_index(["run", "set"]).index.isin(new.set_index(["run", "set"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(summary, index=False)


if __name__ == "__main__":
    main()
