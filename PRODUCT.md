<!-- knowledge: {"id":"doc_0fb3b6d2-bca9-4945-847e-6db64fd7870d","status":"확정","checked":"2026-12-11","sources":["docs/research/EXPERIMENT_PLAN.md","roadcls/predict.py"],"references":[{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"based_on"}]} -->
# RoadCls 시연 앱

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

사용자 지정: React, FastAPI, ngrok. 연구 PC의 FastAPI 한 포트에서 React 빌드와 API를 제공한다.

## Users

포트홀 분류 연구 결과를 시연하는 연구자와 원격으로 시연을 보는 사람.

## Product Purpose

사진과 모델을 선택해 정상·포트홀 예측과 모델의 판단 영역을 확인한다. 학습은 기존 연구 PC에서 별도로 진행한다.

## Operating Context

`runs/*/best.pth`를 모델 선택 목록으로 사용한다. `images/`의 이미지 그리드 또는 업로드에서 이미지를 선택하고 미리보기 후 추론한다. 정답은 `images/labels.json`에서 읽는다. 결과에는 원본, 정답·예측 라벨, 출력 확률, 이미지 위 라벨, 기존 XAI와 가림 실험을 제공한다.

## Capabilities and Constraints

클래스는 normal/pothole. 확신도에는 모델 출력 확률만 표시한다. 체크포인트의 모델 구조·전처리·임계값을 재사용한다. 정답 없는 이미지는 정답 없음으로 표시한다. 학습 코드·데이터·결과를 변경하지 않는다. 실제 학습 모델과 이미지가 없는 상태를 가짜 결과로 채우지 않는다.

## Brand Commitments

사용자가 밝고 차분한 연구 도구 스타일을 선택했다. 한국어 인터페이스, 이미지 그리드·모델 선택·결과 비교에 집중하는 단일 앱이다.

## 비교 시연

사용자 요청에 따라 추론 시간과 레이어별 활성화·Attention 흐름을 제공한다. Extreme 버튼은 같은 이미지로 모든 모델의 추론·XAI·가림 실험을 순차 실행한다. 결과는 왼쪽 A·오른쪽 B에서 모델과 시각화 종류를 선택해 비교하며, 비교 선택만으로 재추론하지 않는다.
