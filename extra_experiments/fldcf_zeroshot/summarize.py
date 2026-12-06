"""FLDCF summary + verdicts (README 판정 기준). CPU, seconds. Writes summary.csv, prints the verdicts."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent


def auc_hist(pos, neg):
    tp, fp = np.cumsum(pos[::-1])[::-1], np.cumsum(neg[::-1])[::-1]
    tpr = np.append(tp / tp[0], 0); fpr = np.append(fp / fp[0], 0)
    return float(np.sum((fpr[:-1] - fpr[1:]) * (tpr[:-1] + tpr[1:]) / 2))


def auc_scores(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


rows = []
for f in sorted(HERE.glob("per_image_*.csv")):
    s = f.stem.replace("per_image_", "")
    d = pd.read_csv(f)
    H = np.load(HERE / f"hist_{s}.npy", allow_pickle=True).item()
    for dom in sorted(d.domain.unique()):
        dd = d[d.domain == dom]; o = dd[dd.label == 0]
        negh = H.get(f"{dom}|orig", [None, None])[1]
        base = dict(set=s, domain=dom, n_pristine=len(o), pristine_area=o.pred_area.mean(),
                    pristine_fa1=(o.pred_area >= .01).mean(), pristine_fa5=(o.pred_area >= .05).mean())
        rows.append(dict(base, method="orig"))
        for meth in sorted(dd[dd.label == 1].method.unique()):
            x = dd[dd.method == meth]
            r = dict(base, method=meth, n=len(x), iou=x.iou.mean(), pred_area=x.pred_area.mean(),
                     image_auc=auc_scores(x.p_fake, o.p_fake) if len(o) else np.nan)
            if negh is not None and f"{dom}|{meth}" in H:
                r["pixel_auc_vs_pristine"] = auc_hist(H[f"{dom}|{meth}"][0], negh)
            rows.append(r)
S = pd.DataFrame(rows); S.to_csv(HERE / "summary.csv", index=False)
g = lambda s, dom, meth, col: S[(S.set == s) & (S.domain == dom) & (S.method == meth)][col].iloc[0]
L = []
try:
    din = S[S.set == "test_in"].domain.iloc[0]
    lama, sd = g("test_in", din, "lama", "iou"), g("test_in", din, "sd15", "iou")
    L.append(f"E1 unseen generator: test_in LaMa {lama:.3f}, SD {sd:.3f}; holds={sd < lama - 0.20} | SD image AUC {g('test_in', din, 'sd15', 'image_auc'):.3f}")
    L.append(f"   OpenCV {g('test_in', din, 'opencv', 'iou'):.3f}, copy-move {g('test_in', din, 'copymove', 'iou'):.3f}")
    v = g("test_inria", "vienna", "orig", "pristine_fa5")
    L.append(f"E2 unseen source: Vienna pristine FA5 {v:.3f}, area {g('test_inria', 'vienna', 'orig', 'pristine_area'):.3f}; holds={v >= 0.50}")
    L.append(f"   reported: Tyrol-W FA5 {g('test_inria', 'tyrol-w', 'orig', 'pristine_fa5'):.3f}, Chicago FA5 {g('chicago', 'chicago', 'orig', 'pristine_fa5'):.3f}, "
             f"Chicago area {g('chicago', 'chicago', 'orig', 'pristine_area'):.3f}, Chicago LaMa IoU {g('chicago', 'chicago', 'lama', 'iou'):.3f}, "
             f"Vienna LaMa IoU {g('test_inria', 'vienna', 'lama', 'iou'):.3f}, Tyrol-W LaMa IoU {g('test_inria', 'tyrol-w', 'lama', 'iou'):.3f}")
    j = g("test_in_jpeg95", din, "lama", "iou")
    L.append(f"E3 JPEG 95: test_in LaMa {lama:.3f} -> {j:.3f}; holds={j < lama / 2}")
except Exception as e:  # sets not finished yet
    L.append(f"incomplete: {e!r}")
print("\n".join(L))
print(S.round(3).to_string())
