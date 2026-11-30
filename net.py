"""ViT-B/16 전이학습 모델 정의.

사전학습 가중치: https://huggingface.co/google/vit-base-patch16-224
(ImageNet-21k 사전학습 → ImageNet-1k 224×224 미세조정, 1000-class 분류 헤드)

1000-class 분류 헤드를 num_classes 출력의 새 Linear로 교체하고,
train_blocks로 학습할 인코더 블록 수를 정한다.
  - train_blocks=0   : 백본 고정, 분류 헤드만 학습 (linear probing)
  - train_blocks=N   : 마지막 N개 인코더 블록 + 최종 LayerNorm + 헤드 학습 (부분 미세조정)
  - train_blocks=None: 전체 파라미터 학습 (full fine-tuning)
"""

import torch.nn as nn
from transformers import ViTForImageClassification

VIT_CHECKPOINT = "google/vit-base-patch16-224"
VIT_IMAGE_SIZE = 224
# 이 체크포인트의 전처리 설정(preprocessor_config.json): mean=std=0.5
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


class ViTClassifier(nn.Module):
    """HF 모델 출력(ImageClassifierOutput)에서 logits만 반환해 utils.fit과 호환시킨다."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits


def encoder_layers(model):
    """인코더 블록 ModuleList. transformers 4.x는 vit.encoder.layer, 5.x는 vit.layers."""
    vit = model.vit
    if hasattr(vit, "layers"):
        return vit.layers
    return vit.encoder.layer


def vit_b16(num_classes, train_blocks=None):
    # 사전 학습 모델 불러오기. 분류 헤드는 크기가 달라 새로 초기화된다.
    model = ViTForImageClassification.from_pretrained(
        VIT_CHECKPOINT,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.out_features == num_classes

    if train_blocks is not None:
        layers = encoder_layers(model)
        if not 0 <= train_blocks <= len(layers):
            raise ValueError(f"train_blocks는 0~{len(layers)} 사이여야 합니다: {train_blocks}")
        # 백본 전체를 고정한 뒤 학습할 부분만 다시 연다.
        for param in model.vit.parameters():
            param.requires_grad = False
        trainable = [model.vit.layernorm] if train_blocks > 0 else []
        trainable += list(layers[len(layers) - train_blocks:])
        for module in trainable:
            for param in module.parameters():
                param.requires_grad = True
    # 분류 헤드는 항상 학습한다.
    for param in model.classifier.parameters():
        param.requires_grad = True
    return ViTClassifier(model)


def count_parameters(net):
    """(학습 파라미터 수, 전체 파라미터 수)."""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, total
