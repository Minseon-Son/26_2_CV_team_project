"""학습한 체크포인트로 타일 한 장 이상의 조작 영역을 예측한다.

    python scripts/demo.py --ckpt checkpoints/segformer_seed42/best.pt                 # 예시 타일 4장
    python scripts/demo.py --ckpt <best.pt> --image my_tile.png [--gt my_mask.png]

입력 <stem>마다 --out (기본 outputs/demo)에 다음을 저장한다:
    <stem>_prob.png     확률 지도 (0 = 0.0, 255 = 1.0)
    <stem>_overlay.png  예측 영역을 빨간색으로 덮은 입력 (정답이 있으면 정답 경계를 청록색으로)
    <stem>.json         이미지 점수, 임계값, 예측 면적, 정답이 있으면 IoU
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import satforensics as sf  # noqa: E402


def examples():
    d = ROOT / "examples" / "inputs"
    for img in sorted(d.glob("*.png")):
        if not img.stem.endswith("_gt"):
            gt = img.with_name(img.stem + "_gt.png")
            yield img, gt if gt.exists() else None


def overlay(img, mask, gt=None):
    out = img.copy()
    red = np.zeros_like(img)
    red[..., 0] = 255
    out[mask] = (0.55 * img[mask] + 0.45 * red[mask]).astype(np.uint8)
    if gt is not None:
        contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="best.pt 또는 그것이 든 실행 폴더")
    ap.add_argument("--image", help="RGB 타일. 기본값: examples/inputs의 타일 4장")
    ap.add_argument("--gt", help="--image의 정답 마스크 (흰색 = 조작)")
    ap.add_argument("--thr", type=float, help="마스크 임계값. 기본값: val에서 골라 체크포인트에 저장된 값")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo"))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps, cpu 중 하나")
    a = ap.parse_args()

    model, info = sf.load_checkpoint(a.ckpt, sf.get_device(a.device))
    thr = a.thr if a.thr is not None else float(info["thr"])
    print(f"{info['name']} (epoch {info['epoch']}), mask threshold {thr}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [(Path(a.image), Path(a.gt) if a.gt else None)] if a.image else list(examples())

    for path, gt_path in items:
        img = sf.read_rgb(path)
        h, w = img.shape[:2]
        x = cv2.copyMakeBorder(img, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_REFLECT_101)  # 가로세로가 32의 배수여야 한다
        t0 = time.time()
        prob, _, score = sf.predict(model, x, thr)
        prob = prob[:h, :w]
        mask = prob > thr
        rec = {"image": path.name, "image_score": round(score, 4), "threshold": thr,
               "predicted_area": round(float(mask.mean()), 4), "seconds": round(time.time() - t0, 3)}
        gt = None
        if gt_path:
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127
            rec["iou"] = round(float((mask & gt).sum() / max(1, (mask | gt).sum())), 4)
        cv2.imwrite(str(out / f"{path.stem}_prob.png"), (prob * 255).round().astype(np.uint8))
        cv2.imwrite(str(out / f"{path.stem}_overlay.png"), cv2.cvtColor(overlay(img, mask, gt), cv2.COLOR_RGB2BGR))
        (out / f"{path.stem}.json").write_text(json.dumps(rec, indent=1))
        print("  ".join(f"{k}={v}" for k, v in rec.items()))
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
