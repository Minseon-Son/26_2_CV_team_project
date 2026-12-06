# FLDCF 공개 모델 zero-shot 비교 (report 8절 Comparison)

- 질문: 외부 위성 조작 위치 탐지 모델도 같은 이동 조건에서 실패하는지
- 모델: FLDCF (Sui et al., TGRS 2024)의 Fake-LoveDA 가중치 (LaMa와 RePaint로 학습), 재학습 없음, 저장소 기본 임계값 0.5
- 판정 기준: 아래 "판정 기준" 절 (실행 전 작성)

## 준비

- FLDCF 코드: https://github.com/littlebeen/Forgery-localization-for-remote-sensing 를 `repo/`로 복제 (수정 없음)
- 가중치: https://huggingface.co/littlebeen/FLDCF 의 `pretrain/fldcf/model_fakeL.pt`, `pretrain/prior/model_lo.pt`를 `weights/`에
- 원 저장소에 라이선스 표기가 없어 코드와 가중치는 포함하지 않음

## 파일

| 파일 | 내용 |
|---|---|
| `fldcf_infer.py` | 한 장 추론 래퍼 (저장소의 test 경로를 그대로 따름) |
| `run.py` | test_in, test_rural, test_inria, test_in JPEG 95, Chicago 평가 -> `per_image_<set>.csv` |
| `summarize.py` | `summary.csv` 생성, 판정 결과 출력 |
| `summary.csv` | 세트·조작 방법별 IoU, 원본 오탐률·면적, 이미지·픽셀 AUC |

- `run.py`는 `archive/original_code.zip`의 평가 코드를 씀: zip을 풀고 `ANALYSIS_DIR=<풀린 위치>/original_code/analysis`로 지정 (기본값 `original_code/analysis`)

## 결과

| 세트 | LaMa | SD 1.5 | OpenCV | copy-move | 원본 오탐률(1%) / 면적 |
|---|---|---|---|---|---|
| test_in | 0.957 | 0.048 | 0.953 | 0.000 | 0.000 / 0.000 |
| Vienna | 0.490 | 0.007 | 0.763 | 0.009 | 0.288 / 0.015 |
| Chicago (LaMa만) | 0.302 | – | – | – | 0.008 / 0.000 |
| test_in JPEG 95 | 0.000 | 0.000 | 0.663 | 0.000 | 0.000 / 0.000 |

- 판정: 처음 보는 생성기(SD IoU < LaMa − 0.20) 성립, JPEG 95(LaMa IoU 절반 미만) 성립, 처음 보는 출처의 원본 과잉 탐지(Vienna 5% 이상 칠한 타일 ≥ 0.50) 기각 (0.068)
- 해석: 새 출처에서 원본은 거의 칠하지 않지만 LaMa IoU가 0.957에서 0.490(Vienna), 0.302(Chicago)로 떨어짐
- 주의: Fake-LoveDA는 LoveDA 전체를 8:2로 나눠 이 프로젝트의 test_in·test_rural 사진이 FLDCF 학습에 있었을 수 있음 (미확인). Inria와 Chicago는 FLDCF에게도 처음 보는 데이터

## 판정 기준 (실행 전 작성, 2026-12-06)

목적: 이 프로젝트 데이터의 세 가지 이동 조건에서 외부 모델도 같은 실패를 보이는지 확인한다. 외부 모델은 같은 LoveDA와 LaMa로 학습한 위성 위치 탐지 모델이다.
범위: 평가만 한다. 학습은 하지 않는다. 래퍼는 `fldcf_infer.py`이고, 저장소의 test 경로를 그대로 따른다.
- 입력은 /255로 정규화하고 512 전체 영상을 넣는다.
- 픽셀 출력은 softmax 결과의 채널 0(조작)이고, 임계값 0.5를 쓴다(= argmax, 저장소 기본값).
가중치: `model_fakeL.pt`. 학습 데이터는 Fake-LoveDA이고, 생성기는 LaMa와 RePaint, 마스크는 무작위 10–40%다.
사전 점검: test_in LaMa 20장 IoU 0.965, 원본 20장 칠한 면적 0.000.

### 주의 (판정 전에 적어 둠)
- Fake-LoveDA는 LoveDA 전체를 8:2로 나눴다. 그래서 이 프로젝트의 test_in·test_rural(LoveDA Val) 사진이 FLDCF 학습에 들어 있었을 수 있다(미확인). 마스크와 조작은 이 프로젝트에서 만든 것이다.
- Inria(Vienna, Tyrol-W)와 Chicago는 FLDCF 학습에 없다.
- FLDCF에게는 SD 1.5, OpenCV, copy-move 모두 처음 보는 조작이다.
- 임계값은 저장소 기본값 0.5로 고정하고, 이 프로젝트의 val로 다시 고르지 않는다. 임계값에 의존하지 않는 지표로 픽셀 AUC와 이미지 AUC를 함께 낸다.

### 평가 세트
- test_in, test_rural: 조작 4종과 원본.
- test_inria: Vienna, Tyrol-W 각각 조작과 원본.
- Chicago: 원본 250장, LaMa 250장 (report 7.4절과 같은 타일·마스크).
- test_in JPEG 95: 조작 4종과 원본. `sf.degrade`의 jpeg 95를 쓴다.

### 예측과 판정
- E1 (처음 보는 생성기): test_in SD IoU가 LaMa IoU − 0.20보다 낮다. -> "외부 모델도 처음 보는 생성기를 덜 칠한다."
  - 보조: test_in SD 이미지 AUC(SD vs 원본) ≥ 0.90이면 "있다는 건 알지만 위치는 덜 짚는다"는 이 프로젝트 모델의 패턴과 같다.
- E2 (처음 보는 출처, 원본 과잉 탐지): Vienna 원본 중 5% 이상 칠한 타일 비율(FA5)이 0.50 이상이다. -> "외부 모델도 처음 보는 출처의 원본을 칠한다."
  - Chicago 원본 FA5, Tyrol-W 원본 FA5, 평균 면적은 함께 보고하되 판정에는 쓰지 않는다.
- E3 (압축): test_in LaMa IoU가 JPEG 95 후 원래 값의 절반 미만으로 떨어진다.
- 각 예측은 성립 / 기각 중 하나로 판정한다. 결과를 본 뒤에는 기준을 바꾸지 않는다.
- 참고값 paint-all IoU: test_in 0.180, Vienna 0.155, Tyrol-W 0.144, Chicago 0.181.
