"""데이터셋 메타데이터, 이미지 읽기, 시험 시점 변형, 학습용 Dataset."""
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

MODELS = ("unet", "segformer", "fft2stream")
MODEL_LABEL = {"unet": "U-Net", "segformer": "SegFormer", "fft2stream": "FFT 2-stream"}
METHODS = ("opencv", "lama", "sd15", "copymove")
METHOD_LABEL = {"opencv": "OpenCV", "lama": "LaMa", "sd15": "SD 1.5", "copymove": "copy-move"}
TEST_SPLITS = ("test_in", "test_rural", "test_inria")
THRS = tuple(round(0.05 * i, 2) for i in range(1, 20))  # val에서 고르는 마스크 임계값 후보: 0.05, 0.10, ..., 0.95
TILE = 512


def load_meta(root, held_out=None):
    """<root>/meta.csv를 읽고 자동 검수를 통과한 행(qa_ok == 1)만 남긴다.

    held_out: train과 val에서만 뺄 조작 방법 (leave-one-out, 6.2절). 시험 분할에는 그대로 남는다.
    """
    meta = pd.read_csv(Path(root) / "meta.csv", keep_default_na=False)
    meta = meta[meta.qa_ok.astype(int) == 1].copy()
    meta["label"] = meta.label.astype(int)
    if held_out:
        if held_out not in METHODS:
            raise ValueError(f"held_out must be one of {METHODS}, got {held_out!r}")
        meta = meta[~(meta.split.isin(["train", "val"]) & (meta.method == held_out))]
    return meta.reset_index(drop=True)


def apply_train_manifest(meta, manifest_csv, extra_csv=None):
    """train 분할을 지정한 행 목록으로 바꾼다 (재균형 실험, 7.4절 학습 원본 출처 실험).

    manifest_csv: 열 i(행 순서), sample_id. 같은 행이 여러 번 나올 수 있다 (오버샘플링).
    extra_csv: meta.csv에 없는 타일의 메타데이터 (열은 meta.csv와 같음). 예: 추가 USGS / Tyrol 동부 /
    LoveDA 미사용 원본 타일과 USGS LaMa 조작.
    """
    man = pd.read_csv(manifest_csv).sort_values("i")
    pool = meta
    if extra_csv:
        extra = pd.read_csv(extra_csv, keep_default_na=False)
        extra["label"] = extra.label.astype(int)
        pool = pd.concat([meta, extra], ignore_index=True)
    pool = pool.drop_duplicates("sample_id").set_index("sample_id")
    missing = set(man.sample_id) - set(pool.index)
    if missing:
        raise KeyError(f"{len(missing)} manifest rows not found in meta.csv or --extra-meta, e.g. {sorted(missing)[:3]}")
    train = pool.loc[man.sample_id].reset_index()
    return pd.concat([meta[meta.split != "train"], train.assign(split="train")], ignore_index=True)


def imread(path, flag):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    if im is None:
        raise IOError(f"cannot read image: {path}")
    return im


def read_rgb(path):
    return cv2.cvtColor(imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(img, kind, value, seed=0):
    """시험 시점에 거는 유통 변형 (6.4절). img: RGB uint8, 크기는 유지된다.

    kind: 'jpeg' (품질 1-100), 'resize' (축소 비율, 축소 후 원래 크기로 복원),
          'blur' (가우시안 sigma), 'noise' (0-255 척도의 가우시안 표준편차).
    """
    h, w = img.shape[:2]
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(value)])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "resize":
        small = cv2.resize(img, (max(1, round(w * value)), max(1, round(h * value))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), float(value))
    if kind == "noise":
        n = np.random.default_rng(seed).normal(0, float(value), img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).round().astype(np.uint8)
    raise ValueError(f"unknown degradation: {kind}")


def blur_jpeg(img, rng):
    """Wang et al. (CVPR 2020)의 Blur+JPEG 학습 증강 (7.3절): 확률 0.5로 블러(sigma ~ U[0, 3]),
    이어서 확률 0.5로 JPEG(품질 ~ U{30..100})."""
    if rng.random() < 0.5:
        sigma = float(rng.uniform(0.0, 3.0))
        if sigma >= 0.1:  # cv2는 sigma > 0이어야 하고, 0.1 미만이면 블러 효과가 없다
            img = degrade(img, "blur", sigma)
    if rng.random() < 0.5:
        img = degrade(img, "jpeg", int(rng.integers(30, 101)))
    return img


class TileDataset(Dataset):
    """(uint8 이미지 CxHxW, 이진 마스크 HxW, 이미지 라벨)을 돌려준다.

    평가에서는 int로, 학습에서는 (epoch, int)로 인덱싱한다. 학습 때는 픽셀 값을 바꾸지 않는 무작위 90도
    회전과 좌우 뒤집기를 쓰고, aug="blur_jpeg"이면 그 전에 Blur+JPEG 증강을 건다. 모든 난수는
    (seed, epoch, index)로만 정해지므로 이어서 학습해도 같은 이미지를 본다.
    """

    def __init__(self, df, root, seed=0, degrade_spec=None, aug="none"):
        self.img = df.image_path.tolist()
        self.msk = df.mask_path.tolist()
        self.label = df.label.tolist()
        self.root, self.seed, self.spec, self.aug = str(root), seed, degrade_spec, aug

    def __len__(self):
        return len(self.img)

    def __getitem__(self, key):
        epoch, i = key if isinstance(key, tuple) else (None, key)
        img = read_rgb(os.path.join(self.root, self.img[i]))
        if self.msk[i]:
            mask = (imread(os.path.join(self.root, self.msk[i]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        else:
            mask = np.zeros(img.shape[:2], np.uint8)
        if self.spec:
            img = degrade(img, self.spec[0], self.spec[1], seed=i)
        if epoch is not None:
            if self.aug == "blur_jpeg":
                img = blur_jpeg(img, np.random.default_rng([self.seed, epoch, i, 7919]))
            rng = np.random.default_rng([self.seed, epoch, i])
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
            if flip:
                img, mask = img[:, ::-1], mask[:, ::-1]
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask))
        return img, mask, self.label[i]


class ResumableBatches:
    """한 에폭의 고정된 배치 순서 (seed와 epoch로 정해짐). `start`번째 배치부터 시작할 수 있다."""

    def __init__(self, n, batch, seed, epoch, start=0):
        order = np.random.default_rng([seed, epoch]).permutation(n).tolist()
        self.batches = [[(epoch, i) for i in order[b * batch:(b + 1) * batch]] for b in range(n // batch)][start:]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
