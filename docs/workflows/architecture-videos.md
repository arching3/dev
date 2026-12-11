<!-- knowledge: {"id":"doc_b0e7291f-d749-4413-8dc9-7b77265dbd45","status":"확정","checked":"2026-12-12","sources":["../../visualizations/extract_arch.py","../../visualizations/render.py","../../visualizations/render_all.ps1","../../visualizations/scenes/common.py","../../roadcls/model.py"],"aliases":["manim","구조 영상","아키텍처 애니메이션"]} -->
# 모델 구조 애니메이션(Manim) 생성

## 구성

모델 구조 영상 9개와 ViT 실험 비교 영상 1개를 만든다. 실제 run의 구조를 추출하는 단계와 영상 렌더링 단계를 분리한다.

| 단계 | 환경 | 파일 | 산출물 |
|---|---|---|---|
| 구조 추출 | 학습용 `.venv` (torch·timm·transformers·ultralytics) | `visualizations/extract_arch.py` | `visualizations/arch/<experiment_key>.json`, `index.json` |
| 렌더링 | 별도 `.venv-manim` (`visualizations/requirements-manim.txt`) | `visualizations/render.py`, `visualizations/scenes/*.py` | `media/roadcls/<quality>/<name>.mp4` (`--png` 사용 시 마지막 프레임 PNG도 저장) |

추출기는 `runs/<run_id>/config.json`의 `model_spec`·`image_size`를 사용해 모델을 오프라인(`pretrained=False`)으로 다시 만든다. 이후 `best.pth`를 `strict=True`로 불러온다. 더미 입력을 한 번 통과시키고 forward hook으로 단계별 실제 출력 크기, 파라미터 수, 학습 가능 범위를 기록한다. 기록한 학습·전체 파라미터 수가 `metrics.json`과 다르면 `MISMATCH`를 출력하고 종료 코드 1을 반환한다. 장면 코드는 JSON 값만 화면에 표시한다.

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
.venv-manim\Scripts\python.exe visualizations\render.py --list
.venv-manim\Scripts\python.exe visualizations\render.py -q l --only yolo11m_seg
.venv-manim\Scripts\python.exe visualizations\contact_sheet.py media\roadcls\480p15\vit_b16.mp4   # 프레임 검토용 시트
```

- 장면 이름: `vgg16_bn`, `resnet50`, `mixer_b16`, `vit_b16`, `swin_base`, `dinov2_vitb14`, `unet_resnet50`, `deeplabv3_resnet50`, `yolo11m_seg`, `vit_compare`.
- 한글은 Manim `Text`(Pango)로 렌더링한다. 폰트는 Pretendard → Malgun Gothic → Noto Sans KR 순서로 찾는다. 환경 변수 `ROADCLS_MANIM_FONT`로 지정할 수 있다. LaTeX는 사용하지 않는다.
- FFmpeg는 PyAV wheel에 포함되어 있어 별도로 설치하지 않는다.
- `.venv-manim/`, `media/`는 `.gitignore` 대상이다. 구조 JSON(`visualizations/arch/`)은 가중치를 포함하지 않으므로 커밋한다.

## 표현 원칙

- 모든 영상은 `입력 → 특징 추출 → 집계(풀링/CLS) → CommonHead(LayerNorm→Dropout→Linear) → 정상/포트홀`로 끝난다.
- U-Net·DeepLabV3·YOLO11m-seg는 원래의 분할·검출 헤드를 "제거" 표시로 그리고, 프로젝트에서 변경한 분류 경로를 보여준다.
- 색상은 학습(파랑), 동결(회색), 공통 헤드(주황)로 구분한다. 학습 여부는 JSON의 `groups[*].trainable` 값을 사용한다.
- ViT Attention 부채꼴은 구조를 설명하기 위한 예시이며 화면에 "실제 Attention 가중치 아님"이라고 표기한다. 실제 활성값·Attention 시각화는 XAI 도구(`scripts/generate_figures.py`)에서 다룬다.
- DINOv2는 구조(Part A)와 Meta가 공개한 가중치의 사전학습 방식(Part B)을 분리해 설명한다.

## 검증 기록 (2026-12-12, 개발 PC)

- `extract_arch.py`: 13개 run 모두 `best.pth`를 strict 로드했다. 학습·전체 파라미터 수는 `metrics.json`과 13/13 일치했다.
- 480p 초안으로 렌더링한 뒤 장면별 프레임 시트로 겹침·잘림을 점검했다. 연구 PC에서 1080p로 최종 렌더링하는 작업은 아직 하지 않았다.
