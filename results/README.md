# report 표의 타일별 결과 (`scripts/make_tables.py` 입력)

`per_image/<run>/<split>.csv`

- 테스트 타일당 한 행
- 열: sample_id, split, method, label, domain, score, iou, pred_area
- 기준: 모델마다 val에서 고른 임계값
- 원본 타일의 `iou`: 빈 칸
- `pred_area`: 타일에서 조작으로 예측한 면적 비율

| 실행 | 사용처 |
|---|---|
| `<model>_seed{42,43,44}` (test_in, test_rural, test_inria) | 표 1, 표 2 (seed 42) |
| `<model>_seed{42,43,44}` (test_in_jpeg95, test_in_jpeg75) | 표 1 JPEG 행 |
| `<model>_no_sd15_seed42` (test_in) | 표 1 처음 보는 생성기 행 |
| `fft2stream_rebal_oversample_seed42`, `fft2stream_src_*` (test_inria) | 표 4 |

집계 표

- `robustness_three_seeds.csv`: 세 모델 × 시드 3개의 유통 변형 조건 전체 요약 (JPEG 95/90/75/50, 축소, 블러)
  - 그림 4는 seed 42 사용
  - `make_tables.py`에서는 읽지 않음
- `chicago_pristine_area.csv`: Chicago 원본 250타일의 평균 예측 면적 (표 4)
- `table3_mitigation.csv`, `table3_mitigation_per_run.csv`: 표 3의 값 (실행 간 평균 ± 표준편차, 실행별 한 행)
  - 생성 코드: `archive/original_code.zip`의 `original_code/analysis/outputs/report_tables/make_tables.py`
  - 표 3은 `scripts/make_tables.py`로 다시 만들지 않음

학습 환경

- seed 42 기본 모델: 원래 노트북으로 Colab T4에서 학습
- seed 43·44: Colab T4 (SegFormer seed 43만 Apple M1 Pro)

원래 폴더의 실행 이름 -> 여기 이름

- `unet__seed43__colab` -> `unet_seed43`
- `fft2stream__xsrc_usgs__seed42__colab` -> `fft2stream_src_usgs_seed42`
- `fft2stream__xsrc_usgsm__*` -> `fft2stream_src_usgs_lama_*`
- `fft2stream__xsrc_lovedaum__*` -> `fft2stream_src_unused_loveda_usgs_lama_*`
