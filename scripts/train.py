"""모델 하나를 학습한다. 같은 명령을 다시 실행하면 끊긴 학습을 이어서 한다.

    python scripts/train.py --data data/dataset --model fft2stream --seed 42                 # 기본 모델 (4절)
    python scripts/train.py --data data/dataset --model segformer --held-out sd15            # leave-one-out (6.2절)
    python scripts/train.py --data data/dataset --model segformer --aug blur_jpeg            # 증강 (7.3절)
    python scripts/train.py --data data/dataset --model fft2stream \
        --train-manifest configs/train_manifests/src_usgs_seed42.csv --extra-meta data/extra_meta.csv   # 7.4절

val IoU가 가장 높은 체크포인트를 <out>/<실행 이름>/best.pt에 history.csv와 함께 저장한다.
10에폭 학습은 Colab T4에서 약 32분(SegFormer), 42분(U-Net), 58분(FFT) 걸린다.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import satforensics as sf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="meta.csv가 든 데이터셋 폴더")
    ap.add_argument("--model", required=True, choices=sf.MODELS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--held-out", default="", choices=["", *sf.METHODS], help="train과 val에서 뺄 조작 방법")
    ap.add_argument("--aug", default="none", choices=["none", "blur_jpeg"])
    ap.add_argument("--train-manifest", default="", help="train 분할을 대신할 CSV (i, sample_id)")
    ap.add_argument("--extra-meta", default="", help="manifest가 가리키는 추가 타일의 메타데이터")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=0, help="배치 16이 메모리에 안 들어갈 때 쓸 마이크로 배치 크기")
    ap.add_argument("--no-amp", action="store_true", help="float32로 학습")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--name", default="", help="실행 이름 (기본값은 옵션으로 만듦)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    cfg = sf.Config(model=a.model, data_root=a.data, out_dir=a.out, epochs=a.epochs, batch=a.batch, seed=a.seed,
                    held_out=a.held_out, aug=a.aug, train_manifest=a.train_manifest, extra_meta=a.extra_meta,
                    workers=a.workers, micro=a.micro, amp=not a.no_amp, name=a.name)
    sf.train(cfg, sf.get_device(a.device))


if __name__ == "__main__":
    main()
