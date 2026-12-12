<!-- knowledge: {"id":"doc_b0e7291f-d749-4413-8dc9-7b77265dbd45","status":"확정","checked":"2026-12-13","sources":["../../visualizations/extract_arch.py","../../visualizations/extract_activations.py","../../visualizations/render.py","../../visualizations/render_all.ps1","../../visualizations/scenes/common.py","../../visualizations/scenes/mechanics.py","../../roadcls/model.py"],"aliases":["manim","구조 영상","아키텍처 애니메이션"]} -->
# 모델 구조 애니메이션(Manim) 생성

## 구성

모델 구조 영상 9개와 ViT 실험 비교 영상 1개를 만든다. 실제 run의 구조를 추출하는 단계와 영상 렌더링 단계를 분리한다.

| 단계 | 환경 | 파일 | 산출물 |
|---|---|---|---|
| 구조 추출 | 학습용 `.venv` (torch·timm·transformers·ultralytics) | `visualizations/extract_arch.py` | `visualizations/arch/<experiment_key>.json`, `index.json` |
| 실제 이미지 통과 | 학습용 `.venv` | `visualizations/extract_activations.py` | `visualizations/activations/<experiment_key>/{pothole,normal}/*.png`, `summary.json`, `samples.json` |
| 렌더링 | 별도 `.venv-manim` (`visualizations/requirements-manim.txt`) | `visualizations/render.py`, `visualizations/scenes/common.py`, `visualizations/scenes/mechanics.py`, `visualizations/scenes/*.py` | `media/roadcls/<quality>/<name>.mp4` (`--png` 사용 시 마지막 프레임 PNG도 저장) |

추출기는 `runs/<run_id>/config.json`의 `model_spec`·`image_size`를 사용해 모델을 오프라인(`pretrained=False`)으로 다시 만든다. 이후 `best.pth`를 `strict=True`로 불러온다. 더미 입력을 한 번 통과시키고 forward hook으로 단계별 실제 출력 크기, 파라미터 수, 학습 가능 범위를 기록한다. 기록한 학습·전체 파라미터 수가 `metrics.json`과 다르면 `MISMATCH`를 출력하고 종료 코드 1을 반환한다. 장면 코드는 JSON 값만 화면에 표시한다.

## 실제 이미지 통과

각 구조 영상은 공통 헤드 설명 직전에 실제 사진 2장(포트홀·정상)이 학습된 모델을 통과하는 과정을 보여준다. 모델 입력, 단계별 특징 맵, CommonHead의 확률을 순서대로 표시한다. 비교 영상은 다섯 ViT 실험의 포트홀 확률을 막대로 나란히 보여준다.

- 전처리: 해당 run의 test 변환(`config.json`의 resize·mean/std)에 `ImageOps.exif_transpose`를 적용한다. 추론 경로(`roadcls/predict.py`, `demo.py`)와 같다. EXIF 회전을 빼면 휴대폰 사진이 옆으로 누운 상태로 입력된다.
- 시각화: CNN 특징 맵은 위치별 채널 L2 노름으로 그린다. 토큰은 CLS 등 접두 토큰을 제외한 패치 토큰의 첫 번째 주성분(PCA-1)으로 그린다. 노름이 중앙값의 3배를 넘는 소수 극단값 토큰은 주성분 적합에서 뺀다. 벡터는 값을 격자로 배치한다. 색은 단계별로 독립 정규화한다. 이 그림은 구조를 따라 활성값의 공간 분포를 보여주는 것이며, 판단 근거를 설명하는 XAI가 아니다.
- 이미지 선택: `--auto`는 `images/labels.json` 후보 중 13개 run이 가장 많이 맞힌 사진을 고르고, 동률이면 평균 확률이 높은 사진을 고른다. 후보는 직접 촬영한 사진(`IMG_*`)과 CC0·CC BY 웹 이미지이며, 직접 촬영한 사진을 우선한다. 웹 이미지가 선택되면 출처를 화면에 표기한다. 2026-12-12 선택 결과는 포트홀 `IMG_20261208_085749.jpg`(11/13 정답, DeepLabV3·YOLO 오분류)와 정상 `IMG_20261208_113501.jpg`(13/13 정답)이다. 오분류는 화면에 그대로 표시한다.
- 다른 사진을 쓰려면 `extract_activations.py --pothole <파일> --normal <파일>`을 실행한다. 선택 결과는 `samples.json`에 저장되어 다음 실행에서 재사용된다.

## 실행 (연구 PC, 저장소 루트)

```powershell
# 전체: 구조 추출 → .venv-manim 생성(최초 1회) → 1080p60 렌더
powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1
# 초안(480p15), 일부 장면, PNG 포함
powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1 -Quality l -Only vit_b16,swin_base -Png
# 추출 생략(이미 생성한 arch/*.json 재사용)
powershell -ExecutionPolicy Bypass -File visualizations\render_all.ps1 -SkipExtract
```

개별 실행:

```powershell
.venv\Scripts\python.exe visualizations\extract_arch.py [--only vit_b16_full] [--no-weights]
.venv\Scripts\python.exe visualizations\extract_activations.py [--auto | --pothole X.jpg --normal Y.jpg]
.venv-manim\Scripts\python.exe visualizations\render.py --list
.venv-manim\Scripts\python.exe visualizations\render.py -q l --only yolo11m_seg
.venv-manim\Scripts\python.exe visualizations\contact_sheet.py media\roadcls\480p15\vit_b16.mp4   # 프레임 검토용 시트
```

- 장면 이름: `vgg16_bn`, `resnet50`, `mixer_b16`, `vit_b16`, `swin_base`, `dinov2_vitb14`, `unet_resnet50`, `deeplabv3_resnet50`, `yolo11m_seg`, `vit_compare`.
- 한글은 Manim `Text`(Pango)로 렌더링한다. 폰트는 Pretendard → Malgun Gothic → Noto Sans KR 순서로 찾는다. 환경 변수 `ROADCLS_MANIM_FONT`로 지정할 수 있다. LaTeX는 사용하지 않는다.
- FFmpeg는 PyAV wheel에 포함되어 있어 별도로 설치하지 않는다.
- `.venv-manim/`, `media/`는 `.gitignore` 대상이다. 구조 JSON(`visualizations/arch/`)과 활성값 PNG(`visualizations/activations/`, 약 4MB)는 가중치를 포함하지 않으므로 커밋한다.

## 표현 원칙

- 모든 영상은 `입력 → 특징 추출 → 집계(풀링/CLS) → CommonHead(LayerNorm→Dropout→Linear) → 정상/포트홀`로 끝난다.
- U-Net·DeepLabV3·YOLO11m-seg는 원래의 분할·검출 헤드를 "제거" 표시로 그리고, 프로젝트에서 변경한 분류 경로를 보여준다.
- 색상은 학습(파랑), 동결(회색), 공통 헤드(주황)로 구분한다. 학습 여부는 JSON의 `groups[*].trainable` 값을 사용한다.
- ViT Attention 부채꼴은 구조를 설명하기 위한 예시이며 화면에 "실제 Attention 가중치 아님"이라고 표기한다. 실제 활성값·Attention 시각화는 XAI 도구(`scripts/generate_figures.py`)에서 다룬다.
- DINOv2는 구조(Part A)와 Meta가 공개한 가중치의 사전학습 방식(Part B)을 분리해 설명한다.

## 검증 기록

- **2026-12-12 (구조 추출)**: `extract_arch.py`로 13개 run 모두 `best.pth`를 strict 로드했고 학습·전체 파라미터 수는 `metrics.json`과 13/13 일치했다.
- **2026-12-13 (역동적 분해·재조립 전면 개편)**: 공통 모션·실제 이미지 분해 엔진(`visualizations/scenes/mechanics.py`, `common.py`)을 구축하고 10개 장면 전체를 모델별 내부 원리(RGB 분해·커널 투영·MaxPool, Bottleneck 모래시계+Skip 합산, QKV Attention 행렬·패치 폭발, 90° 행렬 전치, W-MSA/SW-MSA 윈도우 분할·이동·Patch Merging, LayerScale·Multi-Crop/iBOT 마스킹, U-Net 2.5D Skip 적층, Atrous d=1/2/4·5분기 ASPP 실사 결합, 3단 FPN/PAN·1280D 바코드 결합, 역전파 동결 장벽·실사 BBox Crop·확률 레이스)와 `real_pass` 연산자 오버레이 중심으로 개편했다.
- `render.py -q l --png`로 10/10 장면(40.2~51.4초) 전체 렌더링 및 16프레임 시트 시각 검증을 완료했다. 연구 PC에서의 1080p60 최종 렌더링은 필요 시 `render_all.ps1 -SkipExtract`로 실행한다.
