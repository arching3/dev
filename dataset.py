"""도로 크랙/포트홀 이진 분류 데이터셋.

data_dir 아래를 다음과 같이 구성한다 (폴더명 = 클래스명, config.CLASSES와 일치해야 함).

  data/
    train/
      normal/    *.jpg ...   # 정상 노면 (label 0)
      damaged/   *.jpg ...   # 크랙 또는 포트홀 (label 1, positive)
    val/
      normal/
      damaged/
    test/        # 선택. 있으면 학습 후 최종 평가에 사용, 없으면 val로 평가
      normal/
      damaged/
"""

from pathlib import Path

from torchvision import datasets


class RoadDamageFolder(datasets.ImageFolder):
    """ImageFolder와 같지만 클래스 순서(=label 번호)를 classes 인자로 고정한다.

    기본 ImageFolder는 폴더명을 알파벳순으로 정렬해 label을 매기므로,
    positive 클래스(damaged)가 항상 1이 되도록 순서를 명시한다.
    """

    def __init__(self, root, classes, transform=None):
        self._fixed_classes = list(classes)
        super().__init__(str(root), transform=transform)

    def find_classes(self, directory):
        directory = Path(directory)
        found = sorted(p.name for p in directory.iterdir() if p.is_dir())
        missing = [c for c in self._fixed_classes if c not in found]
        extra = [c for c in found if c not in self._fixed_classes]
        if missing or extra:
            raise FileNotFoundError(
                f"{directory}의 클래스 폴더가 설정과 다릅니다. "
                f"필요: {self._fixed_classes}, 발견: {found}")
        return self._fixed_classes, {c: i for i, c in enumerate(self._fixed_classes)}


def split_dir(data_dir, split):
    return Path(data_dir) / split


def has_split(data_dir, split):
    return split_dir(data_dir, split).is_dir()


def load_split(data_dir, split, classes, transform):
    path = split_dir(data_dir, split)
    if not path.is_dir():
        raise FileNotFoundError(
            f"데이터 폴더가 없습니다: {path} (dataset.py 상단의 폴더 구성을 참고하세요)")
    return RoadDamageFolder(path, classes, transform=transform)


def class_counts(dataset):
    """{클래스명: 이미지 수}."""
    counts = {name: 0 for name in dataset.classes}
    for label in dataset.targets:
        counts[dataset.classes[label]] += 1
    return counts
