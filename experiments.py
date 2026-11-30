"""실험 정의 레지스트리.

새 실험은 파일 하단에 register(Experiment(...))를 하나 추가하면 된다.
공통 값(optimizer 포함)은 config.py의 Config를 따르고, 실험마다 다른 값만 overrides에 적는다.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Mapping

import torch.nn as nn
from torchvision import transforms

import net


# ---------------------------------------------------------------- transforms
# ViT 입력: 224×224, 체크포인트 전처리와 같은 mean=std=0.5 정규화
def base_transform(size=net.VIT_IMAGE_SIZE):
    """증강 없이 Resize + 텐서 변환 + 정규화만 적용한다 (검증·테스트용)."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(net.VIT_MEAN, net.VIT_STD),
    ])


def augment_transform(size=net.VIT_IMAGE_SIZE):
    """RandomResizedCrop + HorizontalFlip + 약한 ColorJitter 증강 (학습용).

    크랙은 가늘어서 너무 작게 잘라내면 사라질 수 있으므로 crop 비율을 0.6 이상으로 둔다.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(net.VIT_MEAN, net.VIT_STD),
    ])


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Experiment:
    number: int
    key: str                                   # 출력 폴더 이름
    title: str                                 # 로그·그래프 제목
    model: Callable[[int], nn.Module]          # num_classes -> 모델 (functools.partial 가능)
    train_transform: Callable[[], Callable] = base_transform
    test_transform: Callable[[], Callable] = base_transform
    criterion: Callable[[], nn.Module] = nn.CrossEntropyLoss
    # Config 필드 덮어쓰기. optimizer도 여기서 지정:
    #   {"optimizer": "sgd", "optimizer_params": {"momentum": 0.9}, "lr": 0.01}
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def config(self, base):
        return base.updated(**self.overrides)


EXPERIMENTS: dict[int, Experiment] = {}


def register(experiment):
    if experiment.number in EXPERIMENTS:
        raise ValueError(f"실험 번호 {experiment.number}가 이미 등록되어 있습니다.")
    EXPERIMENTS[experiment.number] = experiment
    return experiment


def select(numbers):
    """번호 목록을 Experiment 목록으로 바꾼다. 순서를 유지하고 중복은 제거한다."""
    unknown = [n for n in numbers if n not in EXPERIMENTS]
    if unknown:
        available = ", ".join(map(str, sorted(EXPERIMENTS)))
        raise KeyError(f"등록되지 않은 실험: {unknown} (사용 가능: {available})")
    return [EXPERIMENTS[n] for n in dict.fromkeys(numbers)]

# ---------------------------------------------------------------- experiments
# 새 실험은 여기에 register(Experiment(...))로 추가한다.
# 공통: google/vit-base-patch16-224 사전학습 가중치, AdamW(weight_decay=0.01), batch_size=32

# 1) Linear probing: 백본 고정, 새 분류 헤드만 학습. 헤드는 처음부터 학습하므로 lr을 크게.
register(Experiment(
    number=1, key="vit_b16_linear_probe", title="ViT-B/16 Linear probe",
    model=partial(net.vit_b16, train_blocks=0),
    train_transform=augment_transform,
    test_transform=base_transform,
    overrides={"lr": 1e-3},
))

# 2) 부분 미세조정: 마지막 4개 인코더 블록 + 헤드 학습
register(Experiment(
    number=2, key="vit_b16_last4", title="ViT-B/16 Fine-tune last 4 blocks",
    model=partial(net.vit_b16, train_blocks=4),
    train_transform=augment_transform,
    test_transform=base_transform,
    overrides={"lr": 5e-5},
))

# 3) 전체 미세조정: 모든 파라미터 학습. 사전학습 표현이 망가지지 않도록 lr을 작게.
register(Experiment(
    number=3, key="vit_b16_full", title="ViT-B/16 Full fine-tune",
    model=partial(net.vit_b16, train_blocks=None),
    train_transform=augment_transform,
    test_transform=base_transform,
    overrides={"lr": 2e-5},
))
