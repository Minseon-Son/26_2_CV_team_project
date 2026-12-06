"""FLDCF zero-shot 평가. 세트별 per_image_<set>.csv 저장 (끝난 세트는 건너뜀). 요약은 summarize.py."""
import os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ANA = Path(os.environ.get("ANALYSIS_DIR", "original_code/analysis"))  # archive/original_code.zip을 푼 analysis 폴더
sys.path.insert(0, str(HERE))  # fldcf_infer.py, repo/, weights/
sys.path.insert(0, str(ANA / "보완_3단계" / "aug_retrain"))
sys.path.insert(0, str(ANA / "outputs" / "XC_chicago_xl"))
import sf_mps, cv2, numpy as np, pandas as pd  # noqa: E402
import eval_local as el  # noqa: E402
import fldcf_infer as FI  # noqa: E402
sf = sf_mps.sf
DATA = ANA / "work" / "data"
NB = 1000


def items():
    m = sf.load_meta(DATA)
    for s in ("test_in", "test_rural", "test_inria"):
        d = m[m.split == s]
        yield s, [(r.sample_id, r.label, r.method, r.domain, DATA / r.image_path, DATA / r.mask_path if r.mask_path else None, None)
                  for r in d.itertuples()]
    d = m[m.split == "test_in"]
    yield "test_in_jpeg95", [(r.sample_id, r.label, r.method, r.domain, DATA / r.image_path, DATA / r.mask_path if r.mask_path else None, 95)
                             for r in d.itertuples()]
    mk = pd.read_csv(el.HERE / "masks_chicago.csv")
    lst = []
    for t in mk.itertuples():
        lst.append((t.tile_id + "__orig", 0, "orig", "chicago", el.TILES / f"{t.tile_id}.png", None, None))
        lst.append((t.tile_id + "__lama", 1, "lama", "chicago", el.GEN / "manip" / "lama" / f"{t.tile_id}__lama.png",
                    el.GEN / "masks" / f"{t.mask_id}.png", None))
    yield "chicago", lst


def main():
    t0 = time.time(); net, dev = FI.load(); print("device", dev, flush=True)
    for name, lst in items():
        out = HERE / f"per_image_{name}.csv"
        if out.exists():
            print("skip", name); continue
        rows, hist = [], {}
        for sid, lab, meth, dom, ip, mp, jq in lst:
            img = sf.read_rgb(ip)
            if jq:
                img = sf.degrade(img, "jpeg", jq)
            p, q = FI.predict(net, dev, img); pr = p > 0.5
            g = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127) if (lab == 1 and mp is not None) else np.zeros(pr.shape, bool)
            b = np.minimum((p * NB).astype(int), NB - 1)
            key = (dom, meth)
            h = hist.setdefault(key, [np.zeros(NB), np.zeros(NB)])
            if lab == 1:
                h[0] += np.bincount(b[g], minlength=NB)
            h[1] += np.bincount(b[~g].ravel(), minlength=NB)
            rows.append(dict(sample_id=sid, label=lab, method=meth, domain=dom, mask_area=g.mean() if lab else np.nan,
                             pred_area=pr.mean(), iou=((pr & g).sum() / max((pr | g).sum(), 1)) if lab else np.nan, p_fake=q))
        pd.DataFrame(rows).to_csv(out, index=False)
        np.save(HERE / f"hist_{name}.npy", {f"{k[0]}|{k[1]}": np.stack(v) for k, v in hist.items()}, allow_pickle=True)
        print(name, len(rows), "done", round(time.time() - t0), "s", flush=True)
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
