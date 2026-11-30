# 데이터 폴더

AIHub [도로장애물/표면 인지 영상(수도권)]에서 구성한 이미지를 아래 구조로 넣습니다.
폴더명이 클래스명이며 `config.py`의 `CLASSES = ("normal", "damaged")`와 같아야 합니다.

```
data/
  train/
    normal/     정상 노면 (label 0)
    damaged/    크랙 또는 포트홀 (label 1, positive)
  val/
    normal/
    damaged/
  test/         선택: 있으면 학습 후 최종 평가, 없으면 val로 평가
    normal/
    damaged/
```

이미지 형식은 torchvision `ImageFolder`가 읽는 확장자(jpg, jpeg, png, bmp 등)면 됩니다.
