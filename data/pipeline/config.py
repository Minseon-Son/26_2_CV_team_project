"""파이프라인 전체 설정. 숫자를 바꾸려면 이 파일만 고치면 된다.

폴더 구조 (ROOT 아래):
  tiles/images/{tile_id}.png   512x512 RGB 원본 타일
  tiles/labels/{tile_id}.png   512x512 라벨 (LoveDA 클래스 코드로 통일, Inria는 1=배경 2=건물)
  tiles.csv                    타일 목록
  masks/{mask_id}.png          조작 마스크 (255 = 조작 영역)
  masks.csv                    마스크 목록
  splits.csv                   타일별 데이터 분할
  jobs.csv                     (샘플, 타일, 마스크, 조작 방법) 작업 목록 = 생성 단계의 유일한 입력
  manip/{method}/{sample_id}.png, manip/{method}/results.csv
  meta.csv                     최종 통합 메타데이터 (merge_qa.py)
"""

TILE = 512
SEED = 2026

# LoveDA 라벨 코드
NODATA, BACKGROUND, BUILDING, ROAD, WATER, BARREN, FOREST, AGRI = range(8)
CLASS_NAME = {BUILDING: "building", ROAD: "road", WATER: "water"}

# ---------- 1. 타일 ----------
# pool: (데이터셋, 원본 세트, 지역) 묶음별로 뽑을 타일 수. 합계 = 원본 3,500장 (LoveDA 3,000 + Inria 500, Inria는 test 전용)
POOLS = {
    "loveda_train_urban": 2250,   # -> train 2,000 / val 250 (원본 이미지 단위로 나눔)
    "loveda_val_urban": 250,      # -> test_in    (학습과 같은 도시 도메인)
    "loveda_val_rural": 250,      # -> test_rural (핵심 질문 3: 농촌)
    "loveda_train_urban_extra": 250,  # -> train. [팀 결정] LoveDA를 3,000장으로 맞추려고 추가 (train 2,250).
                                      #    위 pool을 다 뽑은 뒤 뽑아서 기존 타일은 그대로, val 선택에도 안 들어감
    "inria": 500,                 # -> test_inria (핵심 질문 3: 다른 나라/데이터셋). 도시마다 250
}
MAX_TILES_PER_IMAGE = 3           # 한 원본 이미지에서 최대 몇 개 타일을 쓸지 (다양성)
MAX_NODATA_FRAC = 0.05            # 라벨 0(no-data) 또는 검은 픽셀이 이보다 많으면 제외
MIN_BUILDING_FRAC = 0.03          # [팀 결정] 건물이 타일의 3% 이상인 타일만 사용 (팀원 1 샘플 기준과 같음)
# Inria 학습 세트 도시: austin, chicago, kitsap, tyrol-w, vienna
# vienna(오스트리아 수도, 도시 위주) + tyrol-w(오스트리아 서부 알프스, 소도시·마을·농지). 순서 바꾸지 말 것(타일 선택 재현성)
INRIA_CITIES = ["vienna", "tyrol-w"]
# 도시형/시골형이 모두 들어가도록 타일을 건물 비율로 나눠 반반 뽑음
INRIA_DENSE_MIN = 0.15            # 건물 비율이 이 이상이면 dense(도시형)
INRIA_SPARSE_MAX = 0.08           # 3% 이상 ~ 이 값 이하이면 sparse(시골형). 그 사이 타일은 쓰지 않음

# ---------- 2. 분할 ----------
VAL_TILES = 250                   # loveda_train_urban 중 val로 뺄 타일 수 (원본 이미지 단위)
POOL_TO_SPLIT = {
    "loveda_val_urban": "test_in",
    "loveda_val_rural": "test_rural",
    "inria": "test_inria",
    "loveda_train_urban_extra": "train",
}
TEST_SPLITS = ["test_in", "test_rural", "test_inria"]

# ---------- 3. 마스크 ----------
SEMANTIC_RATIO = 0.7              # [팀 결정] 건물 기반 70 / 무작위 30
SEMANTIC_CLASS_WEIGHTS = {BUILDING: 1.0}   # [팀 결정] 의미 기반은 건물만 (도로·수역을 넣으려면 ROAD: .., WATER: .. 추가)
MASK_AREA = (0.05, 0.30)          # [팀 결정] 타일 대비 마스크 면적 5–30% (30% 넘으면 LaMa 품질이 급격히 나빠짐)
MASK_DILATE = 8                   # [팀 결정] 팽창 8 px. 정답 마스크 = 팽창한 마스크 그대로
MIN_COMPONENT = 80                # 이보다 작은 연결 성분은 무시 (px)

# ---------- 4. 조작 방법별 장수 ----------
# splits: 이 방법을 넣을 분할. 장수는 분할별 타일 수에 비례해 나눔.
# 같은 타일을 여러 방법이 공유하도록, 타일마다 고정 순위(rank)를 매기고 순위가 높은 타일부터 배정.
# 원본이 3,500장(LoveDA 3,000 + Inria 500)이 되어 처음 정한 장수(LaMa 3,000 / OpenCV 1,000 / copy-move 1,000 / SD 1,500)를
# 같은 비율(x 3500/3000)로 늘림. LaMa = 원본 전부(1:1)
METHODS = {
    "lama":     {"n": 3500, "splits": ["train", "val", "test_in", "test_rural", "test_inria"]},
    "opencv":   {"n": 1167, "splits": ["train", "val", "test_in", "test_rural", "test_inria"]},
    "copymove": {"n": 1167, "splits": ["train", "val", "test_in", "test_rural", "test_inria"]},
    "sd15":     {"n": 1750, "splits": ["train", "val", "test_in", "test_rural", "test_inria"]},
    # [팀 결정] SD 2는 제외. 핵심 질문 2(미학습 생성 모델)는 4단계에서 LaMa / SD 1.5를 하나씩 빼고 학습하는
    # leave-one-out으로 시험 (meta.csv의 method 열로 거르면 되므로 추가 데이터 불필요)
}

# ---------- 5. 생성 세부 설정 ----------
OPENCV_RADIUS = (3, 9)
SD_MODELS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-inpainting",
}
SD_STEPS = 25
SD_GUIDANCE = 7.5
# [팀 결정] 프롬프트 2개를 샘플마다 번갈아 사용 (meta.csv gen_params의 prompt_id: <마스크종류>_0 = p1, _1 = p2)
SD_P1 = "empty land, clear sky, natural landscape, grass and trees, photorealistic, high quality"          # 채울 내용을 구체적으로 묘사
SD_P2 = "background continues seamlessly, same scene without any structure, natural lighting, photorealistic"  # 배경이 이어지는 것을 강조
SD_NEGATIVE = ("building, house, architecture, tower, wall, windows, roof, structure, text, watermark, "
               "blurry, distorted, artifacts")                                                       # p1, p2 공통
SD_PROMPTS = {k: [SD_P1, SD_P2] for k in ["building", "road", "water", "random"]}

# v2 (재생성): v1은 지상 시점 문구(clear sky, landscape)라 위성 사진에서 건물을 지우지 않고 다시 그린 경우가 많았음
# -> 위성 수직 시점 문구 + 마스크 종류별로 채울 내용 지정 + 음성 프롬프트에 지붕·차량·지상 시점 추가
_AER = "aerial satellite image, top-down nadir view, "
_SEAM = ", same lighting and colors as the surrounding area, seamless, high resolution"
SD_PROMPTS_V2 = {
    "building": [_AER + "empty open ground with grass lawn and bare soil, no buildings" + _SEAM,
                 _AER + "vacant lot, flat grass and dirt ground, nothing built" + _SEAM],
    "road":     [_AER + "continuous grass field and trees, no road" + _SEAM,
                 _AER + "green vegetation and soil, no pavement" + _SEAM],
    "water":    [_AER + "dry land with grass and soil, no water" + _SEAM,
                 _AER + "farmland and vegetation, no river or pond" + _SEAM],
    "random":   [_AER + "natural ground surface continuing the surroundings" + _SEAM,
                 _AER + "same terrain and texture as the surroundings" + _SEAM],
}
SD_NEGATIVE_V2 = ("building, house, roof, rooftop, structure, construction, car, vehicle, "
                  "perspective view, sky, horizon, clouds, ground-level photo, text, watermark, blurry, distorted, artifacts")
# v3: v2 프롬프트 그대로 + 원본 대신 LaMa 결과(건물이 이미 지워진 상태)에서 시작해 마스크 안을 75%만 다시 그림
#     (v2도 주변·마스크 모양 때문에 건물을 다시 그리는 경우가 많았음). 마스크 안 픽셀은 SD가 새로 생성
SD_PROMPT_SETS = {"v1": (SD_PROMPTS, SD_NEGATIVE), "v2": (SD_PROMPTS_V2, SD_NEGATIVE_V2),
                  "v3": (SD_PROMPTS_V2, SD_NEGATIVE_V2)}
SD_INIT = {"v3": ("lama", 0.75)}   # 버전: (시작 이미지로 쓸 방법, strength). 없으면 원본에서 시작(strength 1.0)
SD_PROMPT_SET = "v1"   # 데이터셋에 쓰는 버전. v2(위성 시점 프롬프트)·v3(LaMa에서 시작)는 시험했으나 건물을 다시 그리는 문제가 나아지지 않아 v1 유지
