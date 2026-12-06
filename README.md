# 원격탐사 영상의 생성형 인페인팅 조작 영역 탐지

Report "When Low False Alarms Hide Missed Edits: Localizing Generative Manipulations in Remote Sensing Imagery"의 코드입니다.

512x512 항공·위성 타일에서 생성형 인페인팅(LaMa, Stable Diffusion 1.5)으로 지우거나 다시 그린 영역을 픽셀 단위로 찾고, 처음 보는 생성기·영상 출처·압축 같은 변화에서 탐지가 어떻게 실패하는지 평가합니다.

- 모델: U-Net, SegFormer, FFT 2-stream (LoveDA로 학습)
- 비교용 조작: OpenCV 인페인팅, copy-move (생성 흔적이 없는 조작)

## 무엇을 실행하면 되나

| 목적 | 필요한 것 | 시간 | 절 |
|---|---|---|---|
| 데모, test_in 평가, report 표 확인 | Drive의 `quickstart/` (660 MB) | GPU 약 10분, CPU 30~40분 | 1~4 |
| 전체 테스트 분할 평가, 재학습 | 데이터셋 직접 생성 | T4 약 4시간 + 모델당 30~80분 | 5~6 |

Colab에서는 `notebooks/colab_run.ipynb`를 열고 모든 셀을 실행하면 1~4절이 한 번에 끝납니다. 마지막 학습 셀은 `RUN_TRAIN = True`로 바꿨을 때만 돕니다.

## 1. 설치

```bash
pip install -r requirements.txt
```

- Python 3.12. CPU, CUDA, Apple GPU 모두 가능 (`--device auto`가 자동 선택)
- Colab은 기본 패키지로 돌아가서 이 단계가 필요 없음

## 2. 체크포인트와 test_in 타일 받기

체크포인트와 이미지는 용량 때문에 Google Drive에 따로 있습니다.
공유 폴더: https://drive.google.com/drive/folders/1fff9rFfIt0r2W_kZVipylOVSkNWbzknu?usp=sharing

| 폴더 | 내용 | 크기 |
|---|---|---|
| `quickstart/` | seed 42 체크포인트 3개(`unet_seed42`, `segformer_seed42`, `fft2stream_seed42`), `test_in_data.zip`(test_in 791장, 마스크, `meta.csv`), `code.zip`(이 저장소) | 660 MB |
| `all_checkpoints/` | report에 나온 모델의 체크포인트 27개 전체 (이름은 `results/`와 같음) | 2.5 GB |

1~4절에는 `quickstart/`만 있으면 됩니다. 이 저장소 폴더에서:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1ZE7aJVaDicGHZS9fhd8PkWXVkPClLWrY?usp=sharing" -O quickstart   # quickstart/ 폴더
mv quickstart/checkpoints checkpoints && unzip -q quickstart/test_in_data.zip -d data
```

- 결과: `checkpoints/<이름>/best.pt`, `data/test_in_data/`
- gdown이 Drive 다운로드 한도에 걸리면 브라우저로 받아서 같은 위치에 두면 됨
- 라이선스: test_in 타일은 LoveDA(CC BY-NC-SA 4.0) 기반이라 같은 라이선스로 공유 (zip 안 `LICENSE.txt`). Inria 타일은 재배포할 수 없어서 포함하지 않음

`all_checkpoints/`에는 seed 43·44 기본 모델과 아래 실험의 체크포인트가 들어 있습니다.
- 생성기 하나를 뺀 학습: `<model>_no_sd15_seed42`, `segformer_no_lama_seed42`
- Blur+JPEG 증강: `segformer_blur_jpeg_seed42`, `fft2stream_blur_jpeg_seed42`
- 재균형: `segformer_rebal_oversample_seed42`, `segformer_rebal_fixed_volume_seed42`, `fft2stream_rebal_oversample_seed42`
- 학습 원본 출처 (표 4): `fft2stream_src_*`

## 3. 데모

```bash
python scripts/demo.py --ckpt checkpoints/segformer_seed42/best.pt
```

`examples/inputs`의 타일 4장(test_in의 LaMa, SD 1.5, copy-move 조작 각 1장과 원본 1장)으로 확률 지도, 겹쳐 그린 그림, JSON 요약을 만들어 `outputs/demo`에 저장합니다.

| 입력 | 이미지 점수 | 예측 면적 | IoU |
|---|---|---|---|
| LaMa 조작 | 1.00 | 0.120 | 0.923 |
| SD 1.5 조작 | 1.00 | 0.283 | 0.952 |
| copy-move 조작 | 1.00 | 0.177 | 0.853 |
| 원본 타일 | 0.00 | 0.000 | - |

![demo](examples/demo_examples.png)

- 다른 타일: `--image my_tile.png` (512x512 RGB), 정답 마스크가 있으면 `--gt my_mask.png`
- 위 그림 다시 그리기: `--out examples/outputs`를 붙여 실행한 뒤 `python scripts/make_demo_figure.py`

## 4. test_in 평가와 report 표

### test_in 평가

```bash
python scripts/evaluate.py --data data/test_in_data --ckpt checkpoints/segformer_seed42/best.pt
```

GPU로 모델당 약 1분 걸립니다.

- 타일별 결과: `outputs/eval/per_image/<run>/test_in.csv`
- 요약 한 행: `outputs/eval/summary.csv` (같은 모델을 다시 평가하면 그 행만 바뀜)

| 체크포인트 | IoU | 이미지 AUC | 원본 오탐률 | 원본 예측 면적 |
|---|---|---|---|---|
| `unet_seed42` | 0.839 | 0.996 | 0.184 | 0.012 |
| `segformer_seed42` | 0.919 | 1.000 | 0.000 | 0.000 |
| `fft2stream_seed42` | 0.936 | 1.000 | 0.012 | 0.000 |

- IoU: 조작 타일 평균, val에서 고른 임계값 사용
- 원본 오탐률: 면적 1% 이상을 조작으로 칠한 원본 타일 비율
- report 표 1은 시드 3개 평균이라 위 값과 조금 다름

### 유통 변형 (report 6.4절, 그림 4)

같은 명령에 `--degrade jpeg 95`를 붙이면 됩니다 (`jpeg 75`, `resize 0.5`, `blur 1.0`도 가능). 예를 들어 SegFormer seed 42는 JPEG 95에서 IoU 0.333입니다. report 수치는 T4 fp16으로 계산해서 GPU에 따라 소수 셋째 자리가 조금 다를 수 있습니다.

### report 표 다시 만들기

```bash
python scripts/make_tables.py --results outputs/eval --check
```

- report 표 1, 2, 4를 타일별 결과로 다시 계산해 출력 (1초 안팎, 데이터셋과 GPU 불필요)
- 기본 입력은 `results/`에 저장해 둔 타일별 결과. 위에서 직접 평가한 칸은 `outputs/eval` 값을 대신 씀
- `--check`: 68칸을 report 값과 비교. 직접 평가한 칸은 GPU 차이로 마지막 자리가 다를 수 있어 따로 표시

## 5. 전체 데이터셋으로 평가

데이터셋 만드는 법은 `data/README.md`에 있습니다 (LoveDA, Inria를 받은 뒤 `data/build_dataset_colab.ipynb` 실행, Colab T4 약 4시간, 대부분 SD 1.5 생성 시간).

| 분할 | 출처 |
|---|---|
| train, val | LoveDA Train (도시) |
| test_in | LoveDA Val (도시) |
| test_rural | LoveDA Val (농촌) |
| test_inria | Inria Vienna, Tyrol-W |

분할은 원본 사진 단위이고 목록은 `data/meta.csv`에 있습니다. `--splits`를 빼면 테스트 분할 3개를 한 번에 평가합니다.

| report 항목 | 명령 |
|---|---|
| 표 1, 6.1~6.3절 | `evaluate.py --data DATA --ckpt <기본 또는 no_sd15 체크포인트>` |
| 표 3, AdaBN / TENT | 위 명령에 `--splits test_inria --domain vienna --adapt adabn` (또는 `tent`, `--domain tyrol-w`) |
| 표 4, Vienna 열 | `evaluate.py --data DATA --ckpt <fft2stream_src_* 체크포인트> --splits test_inria` |

## 6. 학습

```bash
python scripts/train.py --data DATA --model fft2stream --seed 42
```

- 전체 데이터셋의 train, val 분할이 필요
- val IoU가 가장 높은 에폭을 임계값과 함께 `checkpoints/<run>/best.pt`로 저장. 에폭별 기록은 `history.csv`
- 에폭마다 체크포인트 저장. 같은 명령을 다시 실행하면 저장된 에폭부터 시작
- 설정 (report 4절): 10에폭, 배치 16, AdamW(워밍업 후 코사인), 손실 = 픽셀 BCE + Dice + 0.3 x 이미지 BCE, 증강은 뒤집기와 90도 회전

| report 항목 | 옵션 |
|---|---|
| 기본 모델 (표 1) | `--model {unet,segformer,fft2stream} --seed {42,43,44}` |
| 처음 보는 생성기 (6.2절) | `--held-out sd15` (또는 `lama`) |
| Blur+JPEG 증강 (표 3) | `--aug blur_jpeg` |
| 재균형 (표 3) | `--train-manifest configs/train_manifests/rebal_oversample_seed42.csv` (SegFormer, FFT) 또는 `rebal_fixed_volume_seed42.csv` (SegFormer) |
| 학습 원본 출처 (표 4) | `--model fft2stream --train-manifest configs/train_manifests/src_<설정>_seed<s>.csv --extra-meta data/extra_meta.csv` |

- 저장 이름은 `results/`와 같음 (예: `fft2stream_seed42`, `unet_no_sd15_seed42`, `fft2stream_src_usgs_seed43`)
- manifest 파일: 해당 모델을 학습할 때 쓴 train 행 목록 (순서 포함)
- Colab T4 10에폭: SegFormer 약 32분, U-Net 42분, FFT 58분 (표 4 모델은 학습 타일이 많아 평가 포함 약 80분)
- SegFormer 시작 때 나오는 `classifier.weight | UNEXPECTED` 경고는 무시해도 됨
- Apple GPU에서 메모리가 부족하면 `--micro 8`

## 7. 그 밖의 report 항목

| 항목 | 위치 |
|---|---|
| SegFormer 출처 지름길 (7.4절 끝) | `extra_experiments/segformer_source_shortcut/` |
| FLDCF 공개 모델 비교 (8절) | `extra_experiments/fldcf_zeroshot/` |
| 표 3 이미지 점수 게이팅, 표 3 요약 | `archive/original_code.zip`의 `analysis/outputs/G_score_gate/`, `report_tables/` |
| 표 4 Chicago 열 | 같은 zip의 `analysis/outputs/XC_chicago_xl/` |
| 7.2절 원인 검증, 7.4절 Vienna 미세조정 | 같은 zip의 `analysis/outputs/<분석>/` (각 폴더에 README) |

`archive/original_code.zip`은 실험 당시 코드를 그대로 묶은 것이라 원래 프로젝트 폴더 구조와 전체 데이터가 있어야 돌아갑니다 (zip 안 README 참고). 표 3의 값은 `results/table3_mitigation.csv`에 있습니다.

## 폴더 구조

```
satforensics/      data.py (메타데이터, 이미지 읽기, 변형), models.py, engine.py (학습, 평가), adapt.py (AdaBN, TENT)
scripts/           demo.py, evaluate.py, train.py, make_tables.py, make_demo_figure.py
configs/           재균형, 학습 원본 출처 실험의 train 행 목록
data/              meta.csv, extra_meta.csv, 데이터셋 생성 코드와 노트북
results/           report 표의 타일별 결과, 표 3 요약
examples/          데모 입력과 출력
notebooks/         colab_run.ipynb
extra_experiments/ SegFormer 출처 지름길, FLDCF 비교
archive/           original_code.zip (실험 당시 코드)
```

`satforensics/`는 실험 코드를 정리한 것으로, 모듈과 층 이름이 같아서 report 체크포인트를 그대로 불러옵니다. seed 42 체크포인트 3개로 test_in IoU(0.839, 0.919, 0.936)와 SegFormer JPEG 95 IoU(0.333)가 report와 같게 나오는 것을 확인했습니다.

## 팀

| 담당 | 팀원 |
|---|---|
| 데이터셋 생성 (`data/pipeline`) | 김민영 |
| 모델, 학습·평가 코드 | 김태희 |
| leave-one-out, 교차 도메인, 강건성 실험 | 박서희 |
| 추가 분석과 재학습 (report 7절), 코드 정리 | 손민선 |
