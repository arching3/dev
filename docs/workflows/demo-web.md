<!-- knowledge: {"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","status":"확정","checked":"2026-12-13","sources":["../../roadcls/demo.py","../../roadcls/tunnel.py","../../roadcls/occlusion.py","../../roadcls/predict.py","../../web/src/App.jsx","../../tests/test_demo_web.py","../../tests/test_occlusion.py","../../roadcls/xai.py","../../web/src/Arena.jsx","../../web/src/LayerExplorer.jsx"]} -->
# 웹 시연 실행 안내

## 목적과 구조

연구 PC의 `runs/*/best.pth`를 선택해 이미지를 추론하는 단일 React 앱이다. FastAPI가 React 빌드 파일과 API를 같은 포트로 제공하며 ngrok는 그 포트를 외부에 연결한다. 학습 설정·데이터·기존 결과는 수정하지 않는다.

이미지 그리드 또는 업로드 → 미리보기 → 모델 선택 → 추론 시작 → 원본·예측 이미지·정답·출력 확률 → 모델별 XAI·가림 실험 순서로 사용한다. 모델을 변경하면 이전 추론 결과는 지워진다. 학습 중 새 best가 저장되면 다음 요청에서 파일 변경을 확인해 다시 로드한다. 서버는 한 번에 한 모델을 캐시하고 추론·XAI를 한 요청씩 실행한다.

## 설치와 실행

기존 학습 가상환경이 준비되어 있다는 전제다. Python 의존성 설치는 환경에 맞는 도구 한 가지를 사용한다.

```powershell
# uv로 만든 가상환경
uv pip install --python .venv/Scripts/python.exe -r requirements-demo.txt

# 또는 pip이 설치된 가상환경
.venv/Scripts/python.exe -m pip install -r requirements-demo.txt

cd web
npm ci
npm run build
cd ..
.venv/Scripts/python.exe -m roadcls.demo
```

브라우저에서 `http://127.0.0.1:8000`을 연다. 프론트엔드 빌드에는 현재 패키지가 지원하는 Node.js가 필요하다. 로컬 검증 환경은 Node 24.16.0이다. 개발 화면은 `web/`에서 `npm run dev`로 실행하며 `/api`를 로컬 8000 포트에 프록시한다.

다른 모델·이미지 경로 또는 CPU를 지정할 수 있다.

```powershell
.venv/Scripts/python.exe -m roadcls.demo --runs-dir ./runs --images-dir ./images --device cpu --port 8000
```

기본값은 저장소의 `runs/`, `images/`, 자동 선택 장치, `127.0.0.1:8000`이다. 장치는 `auto`, `cpu`, `cuda`를 지원한다. 여러 프로세스로 실행하면 프로세스별 모델 메모리를 차지하므로 기본 단일 프로세스로 사용한다.

## 모델과 이미지 배치

```text
runs/
  vit_b16_full_<run>/
    best.pth
    config.json
  resnet50_full_<run>/
    best.pth
    config.json
images/
  road_01.jpg
  road_02.png
  labels.json
```

완료 여부에 관계없이 `best.pth`가 있는 실행 폴더만 목록에 나타난다. `config.json`은 모델 목록의 이름·아키텍처 표시에 활용하며 추론 복원은 실제 checkpoint를 기준으로 한다. 사용자는 서버의 임의 경로 또는 checkpoint를 업로드할 수 없다. 로컬에서 관리하는 연구 체크포인트만 runs 아래에 배치한다.

labels.json 형식은 이미지 상대 경로를 키로 하는 JSON 객체다.

```json
{
  "road_01.jpg": "pothole",
  "road_02.png": "normal",
  "subfolder/road_03.jpg": 1
}
```

`normal`/`pothole`, 정수0/1, 또는 `{"label":"normal"}`을 지원한다. 정답이 없거나 알 수 없으면 정답 없음으로 표시한다. 하위 폴더 경로 구분자는 `/`다. 업로드는 별도의 임시 이미지이므로 파일 이름이 같아도 갤러리의 정답을 자동으로 붙이지 않는다.

업로드는 JPG·PNG·WEBP·BMP를 대상으로 실제 이미지 디코딩을 검증하며 파일당 12MB, 2,400만 화소 이하다. EXIF 방향을 보정한다. 임시 업로드는 64개까지 보관하고 서버 종료 시 정리한다. `images/`와 가중치는 Git에 포함하지 않는다.

## 추론과 XAI

- 체크포인트의 `model_spec`, `classes`, `preprocess`, `threshold`를 기존 `load_predictor()`로 복원한다. 입력 크기·정규화·구조를 특정 ViT 설정으로 고정하지 않는다.
- normal/pothole 확률과 임계값 기반 예측, labels.json의 정답, 예측 라벨·확률이 표시된 이미지가 반환된다.
- 기존 `explain_image()`로 해당 아키텍처가 제공하는 Saliency/Grad-CAM/Attention Rollout 등을 자동 표시한다. 같은 맵은 중복 표시하지 않는다. XAI 계산 대상은 pothole이다.
- 레이어 흐름은 CNN의 단계별 특징 활성화, Mixer의 블록별 활성화, ViT·DINOv2의 블록별 활성화와 CLS→패치 Attention, Swin의 단계별 활성화와 윈도 Attention을 지원한다. 실제로 수집된 맵만 표시하며 활성화와 Attention을 전환하고 초기→후기 슬라이더로 탐색한다. 레이어마다 독립 정규화되므로 색 농도를 레이어 사이의 절대 크기로 해석하지 않는다.
- 별도 Weight map 패널은 학습된 입력 필터(상위16개, 필터별 정규화), 최종 2클래스 선형 헤드의 실제 가중치 행렬(행=normal/pothole, 열=특징 채널)을 표시한다. 분류 가중치는 0을 중심으로 파랑=음수·빨강=양수다. 이미지 위 히트맵과는 구분한다.
- 지원 모델은 마지막 레이어의 헤드별 CLS→패치 어텐션 가중치(현재 입력에 의존, 헤드별 정규화)를 함께 표시한다. MLP-Mixer는 기존 XAI에서 추출한 Token-mixing 가중치를 표시한다. 없는 자료는 만들어 채우지 않는다.
- 가림 실험은 버튼을 눌렀을 때 별도로 실행한다. 원본 포트홀 확률에서 가린 이미지의 포트홀 확률을 뺀 값을 영역별로 계산하고 겹치는 부분은 평균한다. 일반 화면과 A/B 화면 모두 가린 후의 변화를 기준으로 설명한다: 빨강은 "가리면 포트홀 확률이 낮아지는 영역", 파랑은 "가리면 포트홀 확률이 높아지는 영역"이다. 진하기는 확률이 변한 크기다. "판단을 강화·약화한 단서"라는 가리기 전 기준의 표현은 사용하지 않는다. 화면 색 농도는 이미지별 최대 절댓값으로 정규화하므로 모델 간 절대 영향 비교에는 쓰지 않는다. 실제 포트홀 위치나 정답을 표시하는 색이 아니다.
- 마스크 기본 크기는 입력의 약1/7, 이동 간격은 마스크의 약1/2, 배치는8이다. 기본 채움 값0은 정규화된 입력 공간의 값이다. 여러 번 추론하므로 CPU에서는 일반 추론보다 오래 걸린다.
- 모델 작업이 진행 중이면 다른 추론 요청은409로 응답한다. 화면은 작업 중 모델 변경·추론 중복 실행을 막는다.

## 시간과 체크포인트 일관성

분류 결과에 모델 추론 시간을 ms로 표시한다. `timing.inference_ms`는 준비된 입력의 모델 forward, softmax, 출력의 CPU 반환을 측정하며 GPU 실행 전후를 동기화한다. 모델 로딩·이미지 전처리·XAI·네트워크 시간을 포함하지 않는다. `timing.total_ms`는 모델 준비와 이미지 처리·예측 이미지 생성을 포함하는 서버 추론 요청 처리 시간이다. XAI·가림 실험 응답은 각 처리의 `timing.explain_ms`를 제공한다. 측정값이 없으면 0 대신 미측정으로 표시한다.

추론은 로드한 checkpoint의 파일 버전 식별자를 반환한다. 후속 XAI·가림 실험은 같은 식별자를 보내 캐시된 동일 모델을 사용한다. 그 사이 학습이 새 best를 저장해도 진행 중 결과의 모델을 바꾸지 않는다. 해당 버전이 캐시에서 사라졌으면409로 재추론을 요청하며 새 버전의 XAI를 이전 예측에 붙이지 않는다. 새 추론 요청은 최신 파일을 확인한다.

## Extreme A/B 비교

선택 이미지의 미리보기에서 **Extreme · 전체 모델 비교**를 누르면, 시작 시점 목록의 모든 `best.pth`에 같은 이미지로 모델 추론 → 기본 XAI·Weight map·레이어 흐름 → 가림 실험을 순차 실행한다. 여러 큰 모델을 GPU에 동시에 올리지 않는다. 모델별로 상태·예측·출력 확률·추론 시간을 먼저 표시하고 시각화가 준비되면 이어서 표시한다.

왼쪽 A와 오른쪽 B의 모델을 각각 선택한다. 판단 영역 / Weight map / 레이어 흐름 / 가림 실험 탭을 두 열에 공통 적용한다. 모델 선택과 탭 변경은 브라우저에 보관한 결과를 사용하며 재추론하지 않는다. 레이어 비교는 종류와 초기→후기 진행 비율을 함께 조절한다. 아키텍처마다 블록·단계 수가 달라 같은 진행 비율이 같은 레이어 구조라는 뜻은 아니다. 각 패널에 실제 레이어 이름·순번을 표시한다.

한 모델의 로딩·분석이 실패해도 오류를 표시하고 나머지 모델을 계속 실행한다. 부분 실패도 구분한다. 분석 중지는 현재 요청을 완료한 다음 후속 요청을 중단하며, 완료한 결과는 계속 비교할 수 있다. 페이지를 떠나거나 새로고침하면 비교 실행과 브라우저 결과 보관은 끝난다. 서버의 진행 중 연산 자체를 강제 종료하지 않는다. 현재 모델이 한 개뿐이면 두 패널이 같은 모델임을 표시한다.

## ngrok로 접속

서버가 공식 ngrok Python SDK(`ngrok` 패키지, `requirements-demo.txt`)로 직접 터널을 연다. 별도 ngrok CLI는 필요 없다. 구현은 `roadcls/tunnel.py`다.

1. `.env.example`을 참고해 프로젝트 루트 `.env`에 `NGROK_AUTHTOKEN`을 넣는다. 고정 도메인이 있으면 `NGROK_DOMAIN`도 지정한다.
2. `NGROK_ENABLED=true`로 두거나 실행 시 `--ngrok`을 붙인다. `--no-ngrok`은 `.env` 설정보다 우선해 터널을 끈다. 환경변수가 `.env`보다 우선한다.

```powershell
.venv/Scripts/python.exe -m roadcls.demo --ngrok
```

서버 시작 직후 로그(stderr)에 `NGROK TUNNEL` 블록 문자 배너와 공개 HTTPS URL을 크게 출력하고, `roadcls.tunnel` 로거에도 URL을 남긴다. 콘솔 인코딩(cp949 등)이 블록 문자를 지원하지 않으면 `#` 문자로 대체한다. 웹 화면 헤더에는 `/api/tunnel` 응답으로 받은 공개 URL과 복사 버튼을 표시하며, 터널이 없으면 표시하지 않는다. API 요청에는 `ngrok-skip-browser-warning` 헤더를 붙여 무료 도메인 경고 페이지가 JSON 응답을 가로채지 않게 한다. 서버 종료 시 터널도 닫는다.

터널을 켰는데 토큰이 없으면 서버가 시작을 중단하고 설정 방법을 안내한다. Vite 개발 서버를 직접 터널링할 경우를 위해 `web/vite.config.js`의 `allowedHosts`에 ngrok 도메인을 허용했다. ngrok 인증값은 문서·저장소에 기록하지 않는다. 토큰 누락 시 시작 중단은 로컬에서 확인했으나, 실제 터널 생성과 원격 접속은 토큰을 가진 연구 PC에서 검증해야 한다(미확인). [ngrok Python SDK](https://ngrok.com/docs/getting-started/python)

## 검증

```powershell
.venv/Scripts/python.exe -m pytest tests/test_demo_web.py tests/test_occlusion.py -q
cd web
npm test
npm run build
npm audit
```

백엔드는 실제 작은 체크포인트로 모델 변경·확률·정답·XAI·가림 실험·업로드 검증·임의 경로 차단·교차 출처 요청 차단·크기 제한·작업 중 응답을 검사한다. 프론트엔드는 미리보기 후 추론, 선택 모델 전송, 가림 실험 실행, 모델 변경 시 결과 초기화, 빈 목록을 검사한다.

로컬의 `D:/temp/runs_smoke/vit_b16_full_bbox_crop_20261211_010443/best.pth`로 CPU 추론·XAI·가림 실험 브라우저 검증을 수행했다. 초기 합성 이미지 검증 후, 사용자 요청에 따라 `D:/temp/dev_temp/`의 실제 이미지 445장을 `images/dev_temp/`로 복사했다. 원본 파일을 보존하고 전 파일의 SHA-256 일치를 확인했다. 현재 서버는 합성 이미지 폴더 대신 프로젝트의 `images/`를 사용한다.

현재 실행은 smoke 경로 지정을 제거한 `python -m roadcls.demo`이며, 저장소의 `runs/`와 `images/`를 사용한다. `vgg16_bn_full_20261211_013115`와 `vit_b16_full_20261211_013136`의 실제 이미지 CPU 추론을 확인했다. 목록은 디스크의 `best.pth`를 동적으로 읽으므로 추가된 실행은 새로고침으로 표시된다. 원본 checkpoint 파일은 변경하지 않는다.

정답은 사용자가 허용한 임의 시연 라벨이다. 파일 순서대로 normal 223장·pothole 222장을 부여했으며, `images/labels.json`의 각 항목에 `status: arbitrary_demo`를 기록했다. 이는 검수된 정답이나 OOD 평가 라벨이 아니며 연구 결과 집계에 사용하지 않는다. 실제 이미지 한 장의 웹 추론과 Attention Rollout·Token Grad-CAM 표시를 확인했다. 연구 PC GPU·본 학습 checkpoint·ngrok 원격 접속은 별도 검증 대상이다.
