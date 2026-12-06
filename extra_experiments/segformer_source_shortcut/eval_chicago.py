"""Chicago 원본 250 + LaMa 250으로 SegFormer 출처 실험 체크포인트 평가 (추론만). 출력: per_image_<run>.csv, summary.csv.
Checkpoints expected in <project>/sat_forensics_aug_colab/checkpoints/segformer__xsrc_{usgs,usgsm}__seed{42,43,44}__colab/."""
import os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ANA = Path(os.environ.get("ANALYSIS_DIR", "original_code/analysis"))  # archive/original_code.zip을 푼 analysis 폴더
sys.path.insert(0, str(ANA / "outputs" / "XC_chicago_xl"))
sys.path.insert(0, str(ANA / "outputs" / "G_score_gate"))
sys.path.insert(0, str(ANA / "보완_3단계" / "aug_retrain"))
import sf_mps, cv2, numpy as np, pandas as pd  # noqa: E402
import eval_local as el  # noqa: E402  (paths only)
import runs  # noqa: E402
sf = sf_mps.sf
NB = 2000
PAINT_ALL = 0.1806268
COL = ANA.parent / "sat_forensics_aug_colab" / "checkpoints"
CK = {k: runs.RUNS[k]["ckpt"] for k in ("segformer__seed42", "segformer__seed43", "segformer__seed44")}
CK.update({f"segformer__xsrc_{m}__seed{s}__colab": COL / f"segformer__xsrc_{m}__seed{s}__colab"
           for m in ("usgs", "usgsm") for s in (42, 43, 44)})
CK = {k: v for k, v in CK.items() if (Path(v) / "best.pt").exists() or print("skip (not downloaded yet):", k)}


def auc(pos, neg):
    tp, fp = np.cumsum(pos[::-1])[::-1], np.cumsum(neg[::-1])[::-1]
    tpr = np.append(tp / tp[0], 0); fpr = np.append(fp / fp[0], 0)
    return float(np.sum((fpr[:-1] - fpr[1:]) * (tpr[:-1] + tpr[1:]) / 2))


def binc(p, sel=None):
    b = np.minimum((p * NB).astype(int), NB - 1)
    return np.bincount((b if sel is None else b[sel]).ravel(), minlength=NB)


def main():
    t0 = time.time(); dev = sf_mps.get_device()
    mk = pd.read_csv(el.HERE / "masks_chicago.csv"); assert len(mk) == 250
    old = pd.read_csv(HERE / "summary.csv") if (HERE / "summary.csv").exists() else pd.DataFrame(columns=["run"])
    rows = old.to_dict("records")
    for run, ck in CK.items():
        if run in set(old.run):
            continue
        model, info = sf_mps.load_checkpoint_dev(ck, dev); thr = info["thr"]
        hin, hout, hpri = (np.zeros(NB) for _ in range(3)); per = []
        for t in mk.itertuples():
            m = cv2.imread(str(el.GEN / "masks" / f"{t.mask_id}.png"), cv2.IMREAD_GRAYSCALE) > 127
            p, _, _ = sf.predict(model, sf.read_rgb(el.GEN / "manip" / "lama" / f"{t.tile_id}__lama.png"), thr)
            q, _, _ = sf.predict(model, sf.read_rgb(el.TILES / f"{t.tile_id}.png"), thr)
            hin += binc(p, m); hout += binc(p, ~m); hpri += binc(q)
            pr = p > thr
            per.append(dict(tile_id=t.tile_id, thr=thr, mask_area=m.mean(), lama_pred_area=pr.mean(),
                            iou=(pr & m).sum() / max((pr | m).sum(), 1), pristine_pred_area=(q > thr).mean()))
        d = pd.DataFrame(per); d.to_csv(HERE / f"per_image_{run}.csv", index=False)
        rows.append(dict(run=run, thr=thr, paint_all=PAINT_ALL, chicago_lama_iou=d.iou.mean(),
                         chicago_lama_iou_median=d.iou.median(), lama_pred_area=d.lama_pred_area.mean(),
                         pristine_fa1=(d.pristine_pred_area >= .01).mean(), pristine_fa5=(d.pristine_pred_area >= .05).mean(),
                         pristine_area=d.pristine_pred_area.mean(), auc_vs_pristine=auc(hin, hpri), auc_within=auc(hin, hout)))
        print(rows[-1], round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(HERE / "summary.csv", index=False)
    print(f"device {dev}, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
