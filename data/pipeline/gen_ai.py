"""2단계: AI 조작 3종.
  python -m pipeline.gen_ai lama --root WORK --lama-model big-lama.pt [--shard 0/1]
  python -m pipeline.gen_ai sd15 --root WORK [--shard 0/1]

lama : big-lama TorchScript, fp32 (fp16은 결과에 NaN이 나와 사용 불가 — T4에서 확인)
sd15 : Stable Diffusion 1.5 inpainting (diffusers, fp16). SD 2는 팀 결정으로 제외
       마스크 종류별 프롬프트 2개를 샘플마다 번갈아 사용. 시드는 샘플 ID로 고정.
마스크 밖 원본 복원은 common.run_method가 모든 방법에 공통으로 적용.
"""
import argparse
import os

import numpy as np
from PIL import Image

from . import config as C
from .common import load_rgb, paths, read_csv, run_method, stable_int


def lama_setup(model_path):
    def setup():
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", dev, flush=True)
        return dict(torch=torch, dev=dev, model=torch.jit.load(model_path, map_location=dev).eval())
    return setup


def lama_fn(img, mask, job, ctx):
    torch = ctx["torch"]
    with torch.inference_mode():
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(ctx["dev"])
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(ctx["dev"])
        y = ctx["model"](x, m)
        out = y[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return out, dict(model="big-lama", dtype="fp32")


def sd_setup(method, root, model_id=None, prompt_set=None):
    def setup():
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        mid = model_id or C.SD_MODELS[method]
        pipe = StableDiffusionInpaintPipeline.from_pretrained(mid, torch_dtype=torch.float16, safety_checker=None,
                                                              requires_safety_checker=False)
        pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        masks = {r["mask_id"]: r for r in read_csv(os.path.join(root, "masks.csv"))}
        ps = prompt_set or C.SD_PROMPT_SET
        print("prompt set:", ps, flush=True)
        return dict(torch=torch, pipe=pipe, model_id=mid, masks=masks, prompt_set=ps, root=root)
    return setup


def sd_fn(img, mask, job, ctx):
    torch = ctx["torch"]
    info = ctx["masks"][job["mask_id"]]
    key = info["target_class"] or "random"
    k = stable_int(job["sample_id"] + "p") % 2
    prompts, negative = C.SD_PROMPT_SETS[ctx["prompt_set"]]
    prompt = prompts[key][k]
    seed = stable_int(job["sample_id"])
    g = torch.Generator("cuda").manual_seed(seed)
    init, strength, extra = img, 1.0, {}
    if ctx["prompt_set"] in C.SD_INIT:
        src, strength = C.SD_INIT[ctx["prompt_set"]]
        p = paths(ctx["root"])["out"](src, f"{job['tile_id']}__{src}")  # 같은 타일·같은 마스크의 결과 (방법끼리 마스크 공유)
        if not os.path.exists(p):
            raise FileNotFoundError(f"시작 이미지 없음: {p} ({src} 결과 폴더가 manip/{src}에 연결돼 있어야 함)")
        init = load_rgb(p)
        extra = dict(init=src, strength=strength)
    kw = dict(strength=strength) if strength < 1.0 else {}
    out = ctx["pipe"](prompt=prompt, negative_prompt=negative,
                      image=Image.fromarray(init), mask_image=Image.fromarray((mask * 255).astype(np.uint8)),
                      height=img.shape[0], width=img.shape[1], num_inference_steps=C.SD_STEPS,
                      guidance_scale=C.SD_GUIDANCE, generator=g, **kw).images[0]
    out = np.array(out.convert("RGB").resize((img.shape[1], img.shape[0]), Image.LANCZOS))
    return out, dict(model=ctx["model_id"], prompt_set=ctx["prompt_set"], prompt_id=f"{key}_{k}", seed=seed,
                     steps=C.SD_STEPS, guidance=C.SD_GUIDANCE, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["lama", "sd15"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lama-model", default="big-lama.pt")
    ap.add_argument("--sd-model", default=None, help="Hugging Face 모델 ID를 바꿀 때")
    ap.add_argument("--prompt-set", default=None, choices=list(C.SD_PROMPT_SETS), help="기본값: config.SD_PROMPT_SET")
    args = ap.parse_args()
    if args.method == "lama":
        run_method(args.root, "lama", lama_fn, args.shard, args.limit, setup=lama_setup(args.lama_model))
    else:
        run_method(args.root, args.method, sd_fn, args.shard, args.limit,
                   setup=sd_setup(args.method, args.root, args.sd_model, args.prompt_set))


if __name__ == "__main__":
    main()
