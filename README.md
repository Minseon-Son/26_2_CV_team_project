# 원격탐사 영상의 생성형 인페인팅 조작 영역 탐지

보고서 "Localizing generative manipulations in remote sensing imagery"의 코드.

- 입력: 512x512 항공·위성 타일
- 출력: 생성형 인페인팅(LaMa, Stable Diffusion 1.5)으로 지우거나 다시 그린 픽셀의 위치
- 비교군: 생성 흔적이 없는 OpenCV 인페인팅, copy-move
- 모델: U-Net, SegFormer, FFT 2-stream (LoveDA로 학습)
- 시험 조건: 처음 보는 생성기, 처음 보는 영상 출처, 유통 변형(압축·축소·블러)

| 항목 | 위치 |
|---|---|
| 코드 | https://github.com/Minseon-Son/26_2_CV_team_project |
| 체크포인트, 평가용 타일 | Google Drive (용량 문제로 분리, 2단계 참고) |

실행 순서

- 1~5단계: 데이터셋 생성 불필요. 무료 Colab T4나 Apple GPU에서 약 10분 (CPU 30~40분)
- `notebooks/colab_run.ipynb`: 1~5단계를 순서대로 실행하는 노트북
- 6~7단계: 전체 데이터셋 생성과 학습

## 1. 설치

```bash
pip install -r requirements.txt
```

- Python 3.12
- 추론: CPU, CUDA, Apple GPU 모두 가능 (`--device auto`로 자동 선택)
- 학습: GPU 필요. 보고서의 모든 학습이 무료 Colab T4 세션 1회 안에 끝남
- Colab: 이 단계 생략 (기본 설치된 패키지로 실행)

## 2. 체크포인트와 평가용 타일 받기

Google Drive: https://drive.google.com/drive/folders/1fff9rFfIt0r2W_kZVipylOVSkNWbzknu?usp=sharing

공유 폴더 `CV2026_Team1_Checkpoints_and_Data`의 구성

| 폴더 | 내용 | 크기 |
|---|---|---|
| `quickstart/` | `checkpoints/unet_seed42`, `segformer_seed42`, `fft2stream_seed42` (각각 `best.pt`), `test_in_data.zip` (test_in 791장, 마스크, `meta.csv`), `code.zip` (이 코드 묶음, Colab 노트북용) | 660 MB |
| `all_checkpoints/` | 보고서의 체크포인트 27개 전체 (`results/`의 실행 이름과 동일) | 2.5 GB |

3~5단계에는 `quickstart/`만 필요. 코드 폴더에서 실행:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1ZE7aJVaDicGHZS9fhd8PkWXVkPClLWrY?usp=sharing" -O quickstart
mv quickstart/checkpoints checkpoints && unzip -q quickstart/test_in_data.zip -d data
```

- 결과: `checkpoints/<이름>/best.pt`, `data/test_in_data/`
- gdown이 Drive 다운로드 한도에 걸리면 브라우저로 같은 파일 다운로드

`all_checkpoints/`의 내용

- seed 43·44 기본 모델
- leave-one-out: `<model>_no_sd15_seed42`, `segformer_no_lama_seed42`
- Blur+JPEG 증강: `segformer_blur_jpeg_seed42`, `fft2stream_blur_jpeg_seed42`
- 재균형: `segformer_rebal_oversample_seed42`, `segformer_rebal_fixed_volume_seed42`, `fft2stream_rebal_oversample_seed42`
- 표 4 학습 원본 출처 실험: `fft2stream_src_*`

참고

- SHA-256 (앞 16자리): `unet_seed42` 4f8440b6d8212f34, `segformer_seed42` e3205bd4269bbd65, `fft2stream_seed42` 78db3a4a3806f37b
- test_in 타일: LoveDA(CC BY-NC-SA 4.0) 기반이라 같은 라이선스로 공유 (zip 안 `LICENSE.txt`)
- Inria 타일(test_inria): 재배포하지 않음. Vienna·Tyrol-W 수치는 데이터셋 재생성(6단계)이나 `results/`의 타일별 결과로 확인

## 3. 데모

```bash
python scripts/demo.py --ckpt checkpoints/segformer_seed42/best.pt
```

- 입력: `examples/inputs`의 타일 4장 (LoveDA test_in의 LaMa, SD 1.5, copy-move 조작 각 1장, 원본 1장)
- 출력: 타일별 확률 지도, 겹쳐 그린 그림, JSON 요약 (`outputs/demo`)
- 직접 준비한 512x512 RGB 타일: `--image my_tile.png` (정답 마스크가 있으면 `--gt my_mask.png`)

예상 출력 (임계값 0.45, val에서 선택)

| 입력 | 이미지 점수 | 예측 면적 | IoU |
|---|---|---|---|
| LaMa 조작 | 1.00 | 0.120 | 0.923 |
| SD 1.5 조작 | 1.00 | 0.283 | 0.952 |
| copy-move 조작 | 1.00 | 0.177 | 0.853 |
| 원본 타일 | 0.00 | 0.000 | - |

![demo](examples/demo_examples.png)

## 4. test_in 평가

```bash
python scripts/evaluate.py --data data/test_in_data --ckpt checkpoints/segformer_seed42/best.pt
```

- 소요 시간: T4나 Apple GPU에서 모델당 약 1분
- 출력 1: `outputs/eval/per_image/<run>/test_in.csv` (타일당 한 행)
- 출력 2: `outputs/eval/summary.csv` (요약 한 행 추가)
- 요약 지표
  - IoU: val에서 고른 임계값에서 조작 타일 기준
  - 이미지 AUC, 픽셀 AUC
  - 원본 오탐률: 면적의 1% 이상을 조작으로 칠한 원본 타일의 비율
  - 원본 예측 면적: 원본 타일의 평균 예측 면적

예상 값 (seed 42; 보고서 표는 시드 3개 평균)

| 체크포인트 | IoU | 이미지 AUC | 원본 오탐률 | 원본 예측 면적 |
|---|---|---|---|---|
| `unet_seed42` | 0.839 | 0.996 | 0.184 | 0.012 |
| `segformer_seed42` | 0.919 | 1.000 | 0.000 | 0.000 |
| `fft2stream_seed42` | 0.936 | 1.000 | 0.012 | 0.000 |

유통 변형 (6.4절, 그림 4)

- 같은 타일에 `--degrade jpeg 95` 추가 (`jpeg 75`, `resize 0.5`, `blur 1.0`도 가능)
- 결과 파일 `test_in_jpeg95.csv`는 5단계에서 표 1의 JPEG 행에 사용
- 예: SegFormer seed 42는 JPEG 95에서 IoU 0.333
- 원래 실행은 T4 fp16이라 GPU에 따라 타일별 값이 소수 셋째 자리에서 조금 다를 수 있음

## 5. 보고서 표 만들기

```bash
python scripts/make_tables.py --results outputs/eval
```

- 출력: 보고서 표 1, 2, 4 (타일별 결과로 계산)
- 4단계에서 만든 파일은 `outputs/eval`에서 읽고 표 위에 목록으로 표시
- 시험 분할 전체를 덮지 않는 파일은 경고와 함께 무시
- 나머지 칸은 우리 실행의 타일별 결과(`results/`) 사용 → 전체 데이터셋 없이도 표 완성
- `--check`: 68칸 전부를 보고서 값과 비교하고, 직접 돌린 결과를 쓴 칸 수를 표시
  - seed 42 세 모델과 SegFormer JPEG 95를 돌렸다면 19칸이 직접 돌린 결과
  - 다른 GPU로 다시 계산한 칸은 마지막 자리가 다를 수 있음 (T4 fp16 대 fp32). 이런 칸은 따로 표시
- 표 4의 Chicago 열: 집계 표 `results/chicago_pristine_area.csv`에서 읽음

## 6. 전체 데이터셋

- 만드는 방법: `data/README.md` (LoveDA, Inria 다운로드 후 `data/build_dataset_colab.ipynb` 실행, T4에서 약 4시간)
- `data/meta.csv`: 모든 타일과 분할 목록
- 분할 기준: 원본 사진 단위
  - train, val: LoveDA Train (도시)
  - test_in: LoveDA Val (도시)
  - test_rural: LoveDA Val (농촌)
  - test_inria: Inria Vienna, Tyrol-W
- 전체 데이터셋이 있으면 `evaluate.py`에 `--splits`를 빼서 시험 분할 3개를 한 번에 평가

| 보고서 항목 | 명령 |
|---|---|
| 표 1, 6.1~6.3절 | `evaluate.py --data DATA --ckpt <기본 또는 no_sd15 체크포인트>` |
| 표 3, AdaBN / TENT | `--splits test_inria --domain vienna --adapt adabn` 추가 (또는 `tent`, `--domain tyrol-w`) |
| 표 4, Vienna 열 | `evaluate.py --data DATA --ckpt <fft2stream_src_* 체크포인트> --splits test_inria` |

`scripts/`에 없는 보고서 항목

- 코드 위치: `archive/original_code.zip` (아래는 zip 안 경로)
- 필요 조건: 원래 프로젝트 폴더 구조와 전체 데이터 (archive README 참고)
- 표 3 이미지 점수 게이팅: `original_code/analysis/outputs/G_score_gate/gate.py`
- 표 3 요약: `original_code/analysis/outputs/report_tables/make_tables.py` (출력은 `results/table3_mitigation.csv`로 복사)
- 표 4 Chicago 열: `original_code/analysis/outputs/XC_chicago_xl/`
- 7.2절 원인 검증, 7.4절 Vienna 미세조정: `original_code/analysis/outputs/<분석>/` (각각 README 포함)

## 7. 학습

```bash
python scripts/train.py --data DATA --model fft2stream --seed 42
```

- 필요: 전체 데이터셋 (train, val 분할)
- 출력: `checkpoints/<run>/best.pt` (val IoU 최고 에폭과 그 마스크 임계값), `history.csv`
- 이어서 학습: 에폭마다 저장하므로 끊기면 같은 명령을 다시 실행
- 설정 (4절)
  - 10에폭, 배치 16
  - AdamW, 워밍업 후 코사인 감소
  - 손실: 픽셀 BCE + Dice + 0.3 x 이미지 BCE
  - 증강: 뒤집기, 90도 회전

| 보고서 항목 | 옵션 |
|---|---|
| 기본 모델 (표 1) | `--model {unet,segformer,fft2stream} --seed {42,43,44}` |
| 처음 보는 생성기 (6.2절) | `--held-out sd15` (또는 `lama`) |
| Blur+JPEG 증강 (표 3) | `--aug blur_jpeg` |
| 재균형 (표 3) | `--model {segformer,fft2stream} --train-manifest configs/train_manifests/rebal_oversample_seed42.csv`, 또는 `--model segformer --train-manifest configs/train_manifests/rebal_fixed_volume_seed42.csv` |
| 학습 원본 출처 (표 4) | `--model fft2stream --train-manifest configs/train_manifests/src_<setting>_seed<s>.csv --extra-meta data/extra_meta.csv` |

- 저장 이름: `results/`와 동일 (예: `fft2stream_seed42`, `unet_no_sd15_seed42`, `fft2stream_src_usgs_seed43`)
- manifest 파일: 보고서 실행의 train 행을 순서까지 그대로 기록
- Colab T4 10에폭 소요 시간 (기록된 처리 속도로 추정): SegFormer 약 32분, U-Net 42분, FFT 58분
- 표 4의 609 step 실행: 평가 포함 77~83분
- Apple GPU에서 배치 16이 메모리에 안 들어가면 `--micro 8` 추가

## 8. 폴더 구조

```
satforensics/      data.py (메타데이터, 이미지 읽기, 변형, Dataset), models.py, engine.py (학습, 평가), adapt.py (AdaBN, TENT)
scripts/           demo.py, evaluate.py, make_tables.py, train.py, make_demo_figure.py
configs/           재균형, 학습 원본 출처 실험의 train 행 목록
data/              meta.csv, extra_meta.csv, 데이터셋 생성 코드와 노트북
results/           우리 실행의 타일별 결과 (make_tables.py 입력), 표 3 요약
examples/          데모 입력과 출력
notebooks/         colab_run.ipynb (Colab에서 2~5단계, 학습 셀 포함)
archive/           original_code.zip: 실제로 돌린 코드 원본. 7.2절 원인 분석, Vienna 미세조정(7.4절),
                   Chicago LaMa 생성, 그림 스크립트, Colab 노트북 포함
```

- `satforensics/`: 보고서에 쓴 학습·평가 코드를 정리한 사본. 모듈과 층 이름이 같아 체크포인트를 그대로 불러옴
- 재평가 확인: seed 42 체크포인트 3개로 보고서의 test_in IoU(0.839, 0.919, 0.936), SegFormer JPEG 95 IoU(0.333), Vienna U-Net TENT 결과 재현
- `scripts/`에 없는 분석: `archive/original_code.zip`의 `original_code/analysis/outputs/<분석>/` (각자 README 포함, 6단계 참고)

## 9. 팀

| 담당 | 팀원 |
|---|---|
| 데이터셋 생성 (`data/pipeline`) | 팀원 1 |
| 모델, 학습·평가 코드 | 팀원 2 |
| leave-one-out, 교차 도메인, 강건성 실험 | 팀원 3 |
| 추가 분석과 재학습 (7절), 코드 정리 | 팀원 4 |
