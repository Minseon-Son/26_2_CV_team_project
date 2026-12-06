"""손실, 평가, 체크포인트 저장·불러오기, 예측, 이어서 할 수 있는 학습."""
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import METHODS, THRS, TILE, ResumableBatches, TileDataset, apply_train_manifest, load_meta
from .models import build_model


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled=True):
    """CUDA에서 fp16 autocast (Colab T4 실행과 같음). 요청하면 Apple GPU에서도 쓴다."""
    return torch.autocast(device.type, dtype=torch.float16, enabled=enabled and device.type in ("cuda", "mps"))


def make_loader(ds, workers, **kw):
    return DataLoader(ds, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      prefetch_factor=4 if workers else None, **kw)


def loss_fn(seg, cls, mask, label):
    """픽셀 BCE + Dice (조작 이미지만) + 0.3 x 이미지 단위 BCE."""
    seg, cls, mask, label = seg.float().squeeze(1), cls.float(), mask.float(), label.float()
    bce = F.binary_cross_entropy_with_logits(seg, mask)
    p = torch.sigmoid(seg)
    inter, total = (p * mask).sum((1, 2)), p.sum((1, 2)) + mask.sum((1, 2))
    dice = 1 - (2 * inter + 1) / (total + 1)
    dice = (dice * label).sum() / label.sum().clamp(min=1)
    return bce + dice + 0.3 * F.binary_cross_entropy_with_logits(cls, label)


@torch.no_grad()
def evaluate(model, df, root, thrs=THRS, batch=16, workers=2, degrade_spec=None, amp=True):
    """df 전체에 모델을 돌린다.

    (이미지 점수가 든 이미지별 DataFrame, 크기 N x len(thrs)의 tp/fp/fn 픽셀 수 dict, df 전체 픽셀의 픽셀
    AUC)를 돌려준다. GPU에서는 순전파만 하고, 임계값 적용과 1,000칸 픽셀 히스토그램은 CPU에서 계산한다
    (Apple GPU에서 큰 합산은 느리고 GPU 감시 타이머에 걸렸다).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    loader = make_loader(TileDataset(df, root, degrade_spec=degrade_spec), workers, batch_size=batch, shuffle=False)
    score, tps, fps, fns = [], [], [], []
    hist = torch.zeros(2, 1000, dtype=torch.float64)
    t = torch.tensor(thrs)
    for img, mask, _ in loader:
        with autocast(device, amp and device.type == "cuda"):
            seg, cls = model(img.to(device))
        p = torch.sigmoid(seg.float().squeeze(1)).cpu()
        score.append(torch.sigmoid(cls.float()).cpu())
        mask = mask.bool()
        pred = p[:, None] > t[None, :, None, None]
        tp = (pred & mask[:, None]).sum((2, 3))
        fp = (pred & ~mask[:, None]).sum((2, 3))
        tps.append(tp), fps.append(fp), fns.append(mask.sum((1, 2))[:, None] - tp)
        idx = (p * 999).round().long().flatten() + 1000 * mask.long().flatten()
        hist += torch.bincount(idx, minlength=2000).double().view(2, 1000)
    model.train(was_training)
    cols = ["sample_id", "tile_id", "split", "method", "label", "mask_type", "mask_area", "domain", "density"]
    out = df[[c for c in cols if c in df.columns]].reset_index(drop=True)
    out["score"] = torch.cat(score).numpy()
    cnt = {k: torch.cat(v).numpy().astype(np.int64) for k, v in (("tp", tps), ("fp", fps), ("fn", fns))}
    neg, pos = hist[0].flip(0).cumsum(0), hist[1].flip(0).cumsum(0)
    if neg[-1] > 0 and pos[-1] > 0:
        z = torch.zeros(1, dtype=torch.float64)
        pix_auc = torch.trapezoid(torch.cat([z, pos / pos[-1]]), torch.cat([z, neg / neg[-1]])).item()
    else:
        pix_auc = float("nan")
    return out, cnt, pix_auc


def iou_f1(cnt):
    tp, fp, fn = cnt["tp"], cnt["fp"], cnt["fn"]
    return tp / np.maximum(tp + fp + fn, 1), 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def image_auc(df):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(df.label, df.score)) if df.label.nunique() == 2 else float("nan")


def per_image(model, df, root, thr, **kw):
    """임계값 하나에서의 이미지별 표: score, iou, f1 (조작 이미지만), pred_area (모든 이미지)."""
    d, cnt, pix = evaluate(model, df.reset_index(drop=True), root, thrs=(thr,), **kw)
    iou, f1 = iou_f1(cnt)
    d["iou"], d["f1"] = iou[:, 0], f1[:, 0]
    d["pred_area"] = (cnt["tp"] + cnt["fp"])[:, 0] / TILE ** 2
    d.loc[d.label == 0, ["iou", "f1"]] = np.nan  # 원본 이미지는 정답이 비어 있다
    return d, pix


def summarize(d, pix=float("nan")):
    """이미지별 표 하나의 report 지표 (5절)."""
    fake, orig = d[d.label == 1], d[d.label == 0]
    row = {"n_manipulated": len(fake), "n_pristine": len(orig), "iou": fake.iou.mean(), "f1": fake.f1.mean(),
           **{f"iou_{m}": d[d.method == m].iou.mean() for m in METHODS},
           "image_auc": image_auc(d), "pixel_auc": pix,
           "pristine_fa": (orig.pred_area >= 0.01).mean(), "pristine_fa5": (orig.pred_area >= 0.05).mean(),
           "pristine_area": orig.pred_area.mean()}
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


# 체크포인트
class SlotStore:
    """두 파일(<name>_a.pt, <name>_b.pt)에 번갈아 저장해서, 저장 중에 끊겨도 마지막 정상 상태가 남게 한다.
    같은 두 파일을 덮어쓰므로 Google Drive 휴지통도 차지 않는다."""

    def __init__(self, folder, name):
        self.paths = [Path(folder) / f"{name}_{s}.pt" for s in "ab"]
        self.n = 0

    def save(self, obj):
        self.n += 1
        dst = self.paths[self.n % 2]
        fd, tmp = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        try:
            torch.save({**obj, "_n": self.n}, tmp)
            for attempt in range(3):
                try:
                    with open(tmp, "rb") as s, open(dst, "wb") as d:
                        shutil.copyfileobj(s, d, 8 << 20)
                    if os.path.getsize(dst) != os.path.getsize(tmp):
                        raise OSError("size mismatch after copy")
                    return
                except OSError as e:
                    if attempt == 2:
                        raise RuntimeError(f"could not write {dst} (disk or Drive full?)") from e
                    time.sleep(3)
        finally:
            os.remove(tmp)

    def load(self):
        best = None
        for p in self.paths:
            if not p.exists() or p.stat().st_size == 0:
                continue
            try:
                obj = torch.load(p, map_location="cpu", weights_only=True)
            except Exception as e:
                print(f"ignoring unreadable {p.name} ({type(e).__name__})", flush=True)
                continue
            if best is None or obj["_n"] > best["_n"]:
                best = obj
        if best:
            self.n = best["_n"]
        return best

    def clear(self):
        for p in self.paths:
            if p.exists():
                open(p, "wb").close()
                p.unlink()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_checkpoint(path, device=None):
    """best.pt (또는 그것이 든 실행 폴더)를 불러온다. (eval 모드의 모델, info dict)를 돌려준다.

    info에는 모델 이름, val에서 고른 마스크 임계값('thr'), 선택된 에폭, val 지표, 학습 설정이 들어 있다.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "best.pt"
    ck = torch.load(p, map_location="cpu", weights_only=True)
    model = build_model(ck["name"], pretrained=False)
    model.load_state_dict(ck.pop("model"))
    return model.to(device or get_device()).eval(), ck


@torch.no_grad()
def predict(model, img, thr=0.5):
    """img: 가로세로가 32의 배수인 RGB uint8 HxWx3. (확률 지도, 이진 마스크, 이미지 점수)를 돌려준다."""
    device = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].to(device)
    seg, cls = model(x)
    p = torch.sigmoid(seg.float())[0, 0].cpu().numpy()
    return p, (p > thr).astype(np.uint8), float(torch.sigmoid(cls.float())[0])


# 학습
@dataclass
class Config:
    model: str
    data_root: str
    out_dir: str
    epochs: int = 10
    batch: int = 16
    seed: int = 42
    held_out: str = ""         # leave-one-out으로 뺄 조작 방법, 예: "sd15" (6.2절)
    aug: str = "none"          # 7.3절 증강이면 "blur_jpeg"
    train_manifest: str = ""   # train 행 목록 (7.3절 재균형, 7.4절 학습 원본 출처)
    extra_meta: str = ""       # meta.csv에 없는 타일의 메타데이터 (train_manifest와 함께 씀)
    lr_enc: float = 2e-4       # 사전학습 인코더 (SegFormer는 1e-4)
    lr_head: float = 1e-3      # 새로 초기화한 층
    wd: float = 0.01
    workers: int = 2
    micro: int = 0             # 배치를 이 크기의 마이크로 배치로 나눔 (0 = 나누지 않음). 기울기는 같다
    amp: bool = True           # CUDA/MPS에서 fp16 autocast
    name: str = ""             # 실행 이름. 기본값은 옵션으로 만든다

    @property
    def run(self):
        if self.name:
            return self.name
        # results/와 같은 이름: fft2stream_seed42, unet_no_sd15_seed42, fft2stream_src_usgs_seed43, ...
        r = self.model + (f"_no_{self.held_out}" if self.held_out else "") + (f"_{self.aug}" if self.aug != "none" else "")
        if self.train_manifest:
            r += "_" + re.sub(r"_seed\d+$", "", Path(self.train_manifest).stem)
        return f"{r}_seed{self.seed}"

    @property
    def run_dir(self):
        return Path(self.out_dir) / self.run


def param_groups(model, cfg):
    enc = list(model.encoder.parameters()) + list(getattr(model, "freq_layers", nn.Module()).parameters())
    ids = {id(p) for p in enc}
    head = [p for p in model.parameters() if id(p) not in ids]
    lr_enc = 1e-4 if cfg.model == "segformer" else cfg.lr_enc
    return [{"params": enc, "base_lr": lr_enc, "lr": lr_enc}, {"params": head, "base_lr": cfg.lr_head, "lr": cfg.lr_head}]


def lr_factor(step, total):
    """min(200, 전체 step의 5%) 동안 선형 워밍업, 이후 기본 학습률의 1%까지 코사인 감소."""
    warm = max(1, min(200, total // 20))
    if step < warm:
        return (step + 1) / warm
    return max(0.01, 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))


def select_on_val(model, va, cfg):
    """val 조작 이미지의 평균 IoU가 가장 높은 마스크 임계값과 그때의 지표."""
    d, cnt, _ = evaluate(model, va, cfg.data_root, workers=cfg.workers, batch=cfg.batch, amp=cfg.amp)
    iou, f1 = iou_f1(cnt)
    fake = (d.label == 1).to_numpy()
    j = int(iou[fake].mean(0).argmax())
    rec = {"val_iou": float(iou[fake, j].mean()), "val_f1": float(f1[fake, j].mean()), "val_auc": image_auc(d), "thr": THRS[j]}
    for m in METHODS:
        k = (d.method == m).to_numpy()
        if k.any():
            rec[f"val_iou_{m}"] = float(iou[k, j].mean())
    return rec


def train(cfg, device=None, log_every=100):
    """모델 하나를 학습한다. val IoU가 가장 높은 에폭을 <run_dir>/best.pt로 저장한다.

    에폭마다(그리고 5분마다) 진행 상황을 저장하므로, 같은 설정으로 train()을 다시 부르면 멈춘 곳부터 이어간다.
    """
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if read_json(run_dir / "done.json"):
        print(f"[{cfg.run}] already finished", flush=True)
        return run_dir / "best.pt"
    device = device or get_device()
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    meta = load_meta(cfg.data_root, cfg.held_out)
    if cfg.train_manifest:
        m = re.search(r"_seed(\d+)$", Path(cfg.train_manifest).stem)
        if m and int(m.group(1)) != cfg.seed:
            print(f"[{cfg.run}] warning: manifest {Path(cfg.train_manifest).name} was made for seed {m.group(1)}, "
                  f"training with --seed {cfg.seed}", flush=True)
        meta = apply_train_manifest(meta, cfg.train_manifest, cfg.extra_meta or None)
    tr = meta[meta.split == "train"].reset_index(drop=True)
    va = meta[meta.split == "val"].reset_index(drop=True)
    steps = len(tr) // cfg.batch
    total = steps * cfg.epochs

    last, best = SlotStore(run_dir, "last"), SlotStore(run_dir, "best")
    ck, best_ck = last.load(), best.load()
    model = build_model(cfg.model, pretrained=ck is None)
    if ck:
        model.load_state_dict(ck["model"])
    model.to(device).train()
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.wd)
    use_amp = cfg.amp and device.type in ("cuda", "mps")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    epoch, step, history = 0, 0, []
    best_iou = best_ck["val_iou"] if best_ck else -1.0
    if ck:
        opt.load_state_dict(ck["opt"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        epoch, step, history = ck["epoch"], ck["step"], ck["history"]
        for k in ("epochs", "batch", "seed"):  # 끊긴 실행의 학습 일정을 그대로 쓴다
            if k in ck.get("cfg", {}) and ck["cfg"][k] != getattr(cfg, k):
                print(f"[{cfg.run}] resume: using {k}={ck['cfg'][k]} from the interrupted run", flush=True)
                setattr(cfg, k, ck["cfg"][k])
        steps, total = len(tr) // cfg.batch, len(tr) // cfg.batch * cfg.epochs
        print(f"[{cfg.run}] resuming at epoch {epoch + 1}, step {step}/{steps}", flush=True)
    print(f"[{cfg.run}] train {len(tr)} / val {len(va)} images, {cfg.epochs} epochs x {steps} steps, {device}", flush=True)
    del ck, best_ck
    micro = cfg.micro or cfg.batch

    def state():
        return {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "step": step, "history": history, "cfg": asdict(cfg)}

    t_save = time.time()
    while epoch < cfg.epochs:
        if step < steps:
            sampler = ResumableBatches(len(tr), cfg.batch, cfg.seed, epoch, step)
            loader = make_loader(TileDataset(tr, cfg.data_root, cfg.seed, aug=cfg.aug), cfg.workers, batch_sampler=sampler)
            t0, n_img, losses = time.time(), 0, []
            for img, mask, label in loader:
                f = lr_factor(epoch * steps + step, total)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                img, mask, label = img.to(device), mask.to(device), label.to(device)
                opt.zero_grad(set_to_none=True)
                loss_val = 0.0
                for a in range(0, len(img), micro):
                    with autocast(device, use_amp):
                        seg, cls = model(img[a:a + micro])
                    loss = loss_fn(seg, cls, mask[a:a + micro], label[a:a + micro]) * (len(seg) / len(img))
                    scaler.scale(loss).backward()
                    loss_val += loss.item()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                step += 1
                n_img += len(img)
                if math.isfinite(loss_val):
                    losses.append(loss_val)
                if step % log_every == 0 or step == steps:
                    ips = n_img / max(1e-6, time.time() - t0)
                    print(f"[{cfg.run}] epoch {epoch + 1}/{cfg.epochs} step {step}/{steps} "
                          f"loss {np.mean(losses[-log_every:]):.4f} | {ips:.1f} img/s", flush=True)
                if time.time() - t_save > 300:
                    last.save(state())
                    t_save = time.time()
            history.append({"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4) if losses else None})
            last.save(state())

        rec = select_on_val(model, va, cfg)
        if not history or history[-1]["epoch"] != epoch + 1:
            history.append({"epoch": epoch + 1})
        history[-1].update(rec)
        note = ""
        if rec["val_iou"] > best_iou:
            best_iou, note = rec["val_iou"], " (best so far)"
            best.save({"model": model.state_dict(), "name": cfg.model, "epoch": epoch + 1, "epochs": cfg.epochs,
                       "cfg": asdict(cfg), **rec})
        print(f"[{cfg.run}] epoch {epoch + 1} val IoU {rec['val_iou']:.4f} at threshold {rec['thr']}{note}", flush=True)
        epoch, step = epoch + 1, 0
        last.save(state())
        t_save = time.time()
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    final = best.load()
    if final is None:
        raise RuntimeError(f"no readable best checkpoint in {run_dir}; delete the folder and train again")
    final.pop("_n", None)
    torch.save(final, run_dir / "best.pt")
    torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)  # 완료 표시 전에 파일이 열리는지 확인
    write_json(run_dir / "done.json", {"val_iou": best_iou, "epoch": final["epoch"], "thr": final["thr"], "history": history})
    last.clear()
    best.clear()
    print(f"[{cfg.run}] done: {run_dir / 'best.pt'}", flush=True)
    return run_dir / "best.pt"
