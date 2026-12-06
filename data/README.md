# 데이터

- 이미지는 미포함 (LoveDA는 CC BY-NC-SA 4.0, Inria는 등록 필요)
- 대신 데이터셋을 다시 만드는 코드와 데이터셋을 정의하는 파일 제공

## 이 폴더의 파일

| 파일 | 내용 |
|---|---|
| `meta.csv` | 타일당 한 행 (11,084행, 이미지·마스크 파일 18,089개). 분할, 라벨, 조작 방법, 마스크 종류와 면적, 출처 도메인, 이미지·마스크 경로, 생성 파라미터, 검수 통과 여부. 학습과 평가에는 `qa_ok == 1`인 행만 사용 |
| `pipeline/` | 데이터셋 생성 코드 (타일, 마스크, 분할, 조작 4종, 검수) |
| `build_dataset_colab.ipynb` | `pipeline/`을 Colab T4에서 처음부터 끝까지 실행해 `meta.csv`와 `dataset.tar` 생성 |
| `extra_meta.csv` | report 7.4절 전용 타일의 메타데이터. LoveDA 미사용 타일, Inria Tyrol 동부, Inria Austin/Kitsap(USGS) 원본 각 1,314타일, USGS 타일 위 LaMa 조작 1,314장. `--train-manifest`와 함께 사용 |

## 출처

- LoveDA (Wang et al., 2021): https://zenodo.org/records/5706578 의 `Train.zip`, `Val.zip`
- Inria Aerial Image Labeling (Maggiori et al., 2017): https://project.inria.fr/aerialimagelabeling/ (등록 필요)
  - 공식 배포본이 약 20 GB 파일 하나라서, 같은 파일을 담은 Hugging Face 미러 `blanchon/INRIA-Aerial-Image-Labeling`에서 도시별 파일만 다운로드
  - Vienna, Tyrol-W: 테스트용
  - Chicago, Innsbruck: 확인용 도시
  - Austin, Kitsap, Tyrol 동부: report 7.4절 전용
- LaMa 가중치 `big-lama.pt`: https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
- Stable Diffusion 1.5 inpainting: `stable-diffusion-v1-5/stable-diffusion-inpainting` (Hugging Face)

## 데이터셋 만들기

Colab에서

1. `data/`에서 `zip -r pipeline.zip pipeline`으로 압축해 Drive의 `sat_forensics/code/`에 업로드 (zip 안 최상위에 `pipeline/` 폴더)
2. `build_dataset_colab.ipynb`를 열고 T4 GPU 선택
3. 모든 셀 실행

- LoveDA와 Inria 테스트 도시 두 곳이 Drive에 없으면 노트북이 자동 다운로드
- 전체 소요 시간: T4에서 약 4시간. 대부분 SD 1.5 (1,750장, 장당 약 4초)
- 만든 이미지는 한 장씩 Drive에 저장되고, 다시 실행하면 이미 만든 이미지는 건너뜀
- 타일과 마스크가 이미 Drive에 있으면(같은 `config.py`로 만든 `prep.tar`) 그 단계는 생략

명령으로 실행할 때 (`data/`에서, 원본 파일은 `raw/`에)

```bash
python -m pipeline.tiles loveda --zip raw/Train.zip --zip raw/Val.zip --root work
python -m pipeline.tiles inria --dir raw/inria --root work
python -m pipeline.masks --root work
python -m pipeline.split --root work
python -m pipeline.gen_classic opencv --root work
python -m pipeline.gen_classic copymove --root work
python -m pipeline.gen_ai lama --root work --lama-model big-lama.pt
python -m pipeline.gen_ai sd15 --root work --lama-model big-lama.pt
python -m pipeline.merge_qa --root work
tar -chf dataset.tar -C work tiles masks manip meta.csv
```

생성 규칙 (`pipeline/config.py`, seed 2026)

- 마스크: 건물 라벨 기반 70%, 무작위 붓·사각형 30%
- 면적: 타일의 5~30%, 8픽셀 팽창
- 정답: 팽창한 마스크. 한 타일에는 모든 조작 방법이 같은 마스크 사용
- 마스크 밖 픽셀은 원본으로 복원
- 분할: 원본 사진 단위 (한 사진의 타일이 두 분할에 들어가지 않음)
- 재현성: 시드는 고정했지만 GPU 인페인팅(특히 SD 1.5)은 GPU와 라이브러리 버전에 따라 결과가 완전히 같지 않음. 다시 만든 데이터셋은 report에 쓴 것과 조금 다를 수 있으며, 실제로 쓴 타일·마스크·생성 파라미터는 `meta.csv`에 기록

| 분할 | 출처 | 원본 | LaMa | SD 1.5 | OpenCV | copy-move | 합계 |
|---|---|---|---|---|---|---|---|
| train | LoveDA Train, 도시 | 2,250 | 2,250 | 1,125 | 751 | 751 | 7,127 |
| val | LoveDA Train, 도시 (다른 사진) | 250 | 250 | 125 | 83 | 83 | 791 |
| test_in | LoveDA Val, 도시 | 250 | 250 | 125 | 83 | 83 | 791 |
| test_rural | LoveDA Val, 농촌 | 250 | 250 | 125 | 83 | 83 | 791 |
| test_inria | Inria Vienna + Tyrol-W | 500 | 500 | 250 | 167 | 167 | 1,584 |

- T4 생성 시간 (장당 중앙값): LaMa 0.14초, SD 1.5 4.4초, OpenCV 0.14초, copy-move 0.13초
- `dataset.tar`: 4.5 GB. 압축을 풀고 `meta.csv`가 든 폴더를 `--data`로 지정

report 7.4절 추가 타일

- 생성 코드: `archive/original_code.zip`
  - 원본 타일: `original_code/analysis/outputs/X_multisource/`
  - USGS LaMa 조작: `original_code/analysis/notebooks/09_xm_manip_source_colab.ipynb`
- 배치: `extra_meta.csv`에 적힌 경로대로 데이터셋 폴더 아래에 저장
