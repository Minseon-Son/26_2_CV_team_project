"""examples/inputs의 입력과 scripts/demo.py의 출력으로 examples/demo_examples.png를 그린다.

    python scripts/demo.py --ckpt checkpoints/segformer_seed42/best.pt --out examples/outputs
    python scripts/make_demo_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

EX = Path(__file__).resolve().parents[1] / "examples"
ROWS = [("loveda_val_urban_4102_00__lama", "LaMa"), ("loveda_val_urban_3561_01__sd15", "SD 1.5"),
        ("loveda_val_urban_3801_01__copymove", "Copy-move"), ("loveda_val_urban_4102_00__orig", "Pristine")]


def load(path, gray=False):
    if not path.exists():
        return None
    im = Image.open(path).convert("L" if gray else "RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def main():
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(13, 14))
    for c, title in enumerate(["Input", "Ground truth", "Probability map", "Prediction"]):
        axes[0, c].set_title(title, fontsize=14, fontweight="bold")
    for r, (stem, label) in enumerate(ROWS):
        img = load(EX / "inputs" / f"{stem}.png")
        gt = load(EX / "inputs" / f"{stem}_gt.png", gray=True)
        gt = np.zeros(img.shape[:2]) if gt is None else (gt > 0.5).astype(float)
        prob = load(EX / "outputs" / f"{stem}_prob.png", gray=True)
        info = json.loads((EX / "outputs" / f"{stem}.json").read_text())
        pred = prob >= info["threshold"]
        over = img.copy()
        over[pred] = 0.55 * over[pred] + 0.45 * np.array([1.0, 0.0, 0.0])
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        im = axes[r, 2].imshow(prob, cmap="magma", vmin=0, vmax=1)
        axes[r, 3].imshow(over)
        if gt.any():
            axes[r, 3].contour(gt, levels=[0.5], colors="cyan", linewidths=0.8)
            iou = (pred & (gt > 0)).sum() / max((pred | (gt > 0)).sum(), 1)
            note = f"IoU {iou:.2f}"
        else:
            note = "pristine tile"
        axes[r, 3].set_xlabel(f"score {info['image_score']:.2f}, area {info['predicted_area']:.2f}\n{note}", fontsize=11)
        tile = stem.split("__")[0].replace("loveda_val_", "")
        axes[r, 0].set_ylabel(f"{label}\n{tile}", fontsize=12)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="manipulation probability")
    fig.suptitle("SegFormer (seed 42) on four test_in tiles; red = predicted, cyan = ground-truth outline", fontsize=14, y=0.91)
    out = EX / "demo_examples.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
