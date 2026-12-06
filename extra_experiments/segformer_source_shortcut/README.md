# SegFormer 출처 지름길 재현 (report 7.4절)

- 질문: FFT 2-stream에서 본 출처 지름길이 주파수 스트림이 없는 SegFormer에서도 생기는지
- 판정 기준: 아래 "판정 기준" 절 (실행 전 작성)
- 설정: 표 4의 5행(+USGS 원본), 6행(+USGS 원본과 USGS LaMa 조작)과 같은 학습 세트, 모델만 SegFormer, 시드 42·43·44
  - 학습 세트 목록: `configs/`의 학습 원본 출처 실험 train 행 목록과 같음

## 파일

| 파일 | 내용 |
|---|---|
| `train_colab.ipynb` | Colab 학습과 test_in·Vienna 평가 (설정당 1회, 10에폭) |
| `eval_chicago.py` | Chicago 원본 250타일과 Chicago LaMa 250타일 평가 (추론만) |
| `summary.csv` | Chicago 결과: 실행별 LaMa IoU, 원본 오탐률(1%, 5%), 원본 면적, 픽셀 AUC |
| `vienna_summary.csv` | Vienna 조작 방법별 IoU, 원본 오탐, test_in IoU |
| `per_image_<run>.csv` | Chicago 타일별 결과 |

- 실행 이름: `segformer__seed4x` = 기본 모델, `xsrc_usgs` = +USGS 원본, `xsrc_usgsm` = +USGS 원본과 USGS LaMa 조작
- 체크포인트: 미포함 (설정당 SegFormer 1개, 요청 시 제공)
- `eval_chicago.py`는 `archive/original_code.zip`의 평가 코드를 씀: zip을 풀고 `ANALYSIS_DIR=<풀린 위치>/original_code/analysis`로 지정 (기본값 `original_code/analysis`)

## 결과 (시드 3개 범위)

| | 기본 모델 | + USGS 원본 | + USGS 원본과 LaMa 조작 |
|---|---|---|---|
| Chicago LaMa IoU | 0.338–0.381 | 0.002–0.013 | 0.824–0.840 |
| Chicago LaMa 픽셀 AUC | 0.843–0.900 | 0.506–0.522 | 0.999 |
| Chicago 원본 면적 | 0.007–0.010 | 0.0002 미만 | 0.00004 이하 |
| Vienna LaMa IoU | – | 0.143–0.183 | 0.838–0.845 |
| test_in IoU | 0.918 ± 0.001 | 0.923–0.924 | 0.920–0.922 |

- 판정: 두 예측(USGS 원본만 넣으면 Chicago LaMa IoU < 전부 칠하기 0.181, 조작도 넣으면 ≥ 0.381)이 세 시드 모두 성립
- 한계: Chicago는 항공사진 4장, LaMa 조작만 있음

## 판정 기준 (실행 전 작성, 2026-12-06)

목적: FFT 2-stream에서 확인한 출처 지름길(표 4, 3시드)이 주파수 스트림이 없는 transformer(SegFormer)에서도 생기는지 본다.
사전 점검 (기준 모델 Chicago LaMa IoU 0.338–0.381, 원본 면적 0.007–0.010).

### 설계 (표 4의 FFT 출처 실험과 같은 학습 세트, 모델만 SegFormer)
| 이름 | 학습 세트 | 시드 |
|---|---|---|
| 기본 모델 (기존) | 기준 (LoveDA만) | 42/43/44 |
| USGS 원본 모델 | + USGS 원본 1,314장 (x_usgs, 9,754행, 609 step/에폭) | 42/43/44 |
| USGS 조작 모델 | USGS 원본 모델 세트에서 LoveDA LaMa 1,314행을 USGS LaMa 1,314장으로 교체 (x_usgsm) | 42/43/44 |
- 나머지(10에폭, 배치 16, AdamW+코사인, SegFormer 인코더 lr 1e-4, 손실, 증강, val 임계값 선택)는 기존과 같다.
- 학습: Colab. 노트북 `train_colab.ipynb`.
- 평가: Chicago 원본 250 + Chicago LaMa 250 (report 7.4절과 같은 타일·마스크)은 로컬 `eval_chicago.py`. test_in/rural/Inria는 노트북이 기존 `sf.test_run`으로 계산.

### 예측과 판정 (기준: Chicago LaMa IoU, 자기 val 임계값, paint-all = 0.1806)
- P1 (USGS 원본 모델이 조작을 놓친다): USGS 원본 모델 IoU < 0.181.
- P2 (USGS 조작 모델이 찾는다): USGS 조작 모델 IoU ≥ 0.381 (paint-all + 0.20).
- 재현 확인: P1과 P2가 세 시드 모두에서 성립. 부분: 두 시드에서만 성립. 기각: 그 밖.
- P1만 기각되고 P2가 성립하면 -> "SegFormer에서는 USGS 원본 추가가 조작을 놓치게 만들지 않는다. 지름길은 FFT 구조에서 강하다"로 주장 범위를 좁힌다.

### 보조 지표 (판정에 쓰지 않음)
- Chicago 원본 FA1/FA5·면적, 임계값 없는 픽셀 AUC(LaMa 마스크 vs Chicago 원본).
- Vienna LaMa / SD / OpenCV / copy-move IoU, Vienna 원본 FA5·면적.
- test_in IoU (학습 도메인 비용).
결과를 본 뒤에는 이 기준을 바꾸지 않는다. Chicago는 항공사진 4장, LaMa만이라는 한계를 함께 적는다.
