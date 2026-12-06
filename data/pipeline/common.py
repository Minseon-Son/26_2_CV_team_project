"""생성 단계 공통 코드: 작업 목록 읽기, 이어서 하기(resume), 마스크 밖 원본 복원, 결과 기록."""
import csv
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def stable_int(s, mod=2 ** 31):
    """문자열 -> 항상 같은 정수 (시드용)."""
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % mod


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


def paths(root):
    return dict(
        tile=lambda t: os.path.join(root, "tiles", "images", f"{t}.png"),
        label=lambda t: os.path.join(root, "tiles", "labels", f"{t}.png"),
        mask=lambda m: os.path.join(root, "masks", f"{m}.png"),
        out=lambda method, s: os.path.join(root, "manip", method, f"{s}.png"),
    )


def run_method(root, method, fn, shard="0/1", limit=None, setup=None):
    """jobs.csv에서 method 작업을 꺼내 fn(img, mask, job, ctx) -> (out_rgb, params) 를 실행.

    - shard "k/n": n개 Colab 세션으로 나눠 돌릴 때 k번째 몫만 처리
    - 이미 만든 샘플은 건너뜀 (런타임이 끊겨도 다시 실행하면 이어서 함)
    - 마스크 밖은 항상 원본으로 되돌림 (GT 마스크와 실제 조작 영역을 정확히 일치시키기 위함)
    """
    P = paths(root)
    k, n = map(int, shard.split("/"))
    jobs = [j for j in read_csv(os.path.join(root, "jobs.csv")) if j["method"] == method]
    jobs = [j for i, j in enumerate(jobs) if i % n == k]
    if limit:
        jobs = jobs[:limit]
    out_dir = os.path.join(root, "manip", method)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"results_{k}of{n}.csv")
    done = set()
    if os.path.exists(log_path):
        done = {r["sample_id"] for r in read_csv(log_path) if os.path.exists(P["out"](method, r["sample_id"]))}
    todo = [j for j in jobs if j["sample_id"] not in done]
    print(f"[{method}] shard {k}/{n}: {len(jobs)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    ctx = setup() if setup else {}
    new = not os.path.exists(log_path)
    f = open(log_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=["sample_id", "time_s", "params"])
    if new:
        w.writeheader()
    t_start = time.time()
    for i, job in enumerate(todo):
        img = load_rgb(P["tile"](job["tile_id"]))
        mask = load_mask(P["mask"](job["mask_id"]))
        t0 = time.perf_counter()
        out, params = fn(img, mask, job, ctx)
        dt = time.perf_counter() - t0
        out = np.where(mask[..., None], out, img).astype(np.uint8)
        Image.fromarray(out).save(P["out"](method, job["sample_id"]))
        w.writerow(dict(sample_id=job["sample_id"], time_s=f"{dt:.3f}", params=json.dumps(params, ensure_ascii=False)))
        f.flush()  # 한 장마다 기록 -> 중간에 멈추거나 끊겨도 만든 장은 다음 실행 때 건너뜀
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t_start
            print(f"  {i + 1}/{len(todo)}  {el / (i + 1):.2f}s/img  eta {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)
    f.close()
