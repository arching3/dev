import math

import numpy as np
import pytest
import torch
from torch import nn

from roadcls.occlusion import occlusion_sensitivity


class PixelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        score = self.weight * (x[:, 0, 0, 0] - x[:, 0, -1, -1])
        return torch.stack((torch.zeros_like(score), score), dim=1)


def test_signed_exact_drops_and_edges():
    image = torch.zeros(3, 3, 4)
    image[0, 0, 0] = 2
    image[0, -1, -1] = 1
    result = occlusion_sensitivity(PixelModel(), image, window_size=1, stride=1)
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[0, 0] = torch.sigmoid(torch.tensor(1.)).item() - torch.sigmoid(torch.tensor(-1.)).item()
    expected[-1, -1] = torch.sigmoid(torch.tensor(1.)).item() - torch.sigmoid(torch.tensor(2.)).item()
    np.testing.assert_allclose(result['heatmap'], expected, atol=1e-7)
    assert result['heatmap'].dtype == np.float32
    assert result['original_probability'] == pytest.approx(torch.sigmoid(torch.tensor(1.)).item())
    assert result['evaluations'] == 12


def test_batching_overlap_and_mode_preservation():
    model = PixelModel().train()
    model.weight.grad = torch.tensor(7.)
    image = torch.ones(1, 3, 5, 7, requires_grad=True)
    before = image.detach().clone()
    a = occlusion_sensitivity(model, image, window_size=(2, 3), stride=(2, 2), batch_size=1, baseline=-1)
    b = occlusion_sensitivity(model, image, window_size=(2, 3), stride=(2, 2), batch_size=4, baseline=-1)
    np.testing.assert_allclose(a['heatmap'], b['heatmap'], atol=1e-7)
    assert a['heatmap'][0, 0] > 0 and a['heatmap'][-1, -1] < 0
    assert model.training and model.weight.grad.item() == 7
    assert torch.equal(image, before) and image.requires_grad
    assert a['window_size'] == (2, 3) and a['stride'] == (2, 2) and a['baseline'] == -1


def test_restores_mode_after_model_failure():
    class Broken(nn.Module):
        def forward(self, x):
            raise RuntimeError('failure')
    model = Broken().train()
    with pytest.raises(RuntimeError):
        occlusion_sensitivity(model, torch.zeros(3, 2, 2))
    assert model.training


@pytest.mark.parametrize('kwargs', [
    {'batch_size': 0}, {'batch_size': 1.5}, {'window_size': 0},
    {'window_size': (1, 4)}, {'window_size': (1,)}, {'stride': 0},
    {'window_size': 1, 'stride': 2}, {'target_class': -1},
    {'target_class': 2}, {'target_class': 0.5}, {'baseline': math.nan},
    {'baseline': math.inf},
])
def test_invalid_arguments(kwargs):
    with pytest.raises((ValueError, TypeError)):
        occlusion_sensitivity(PixelModel(), torch.zeros(3, 3, 3), **kwargs)


@pytest.mark.parametrize('shape', [(2, 3, 3), (2, 3, 3, 3), (3, 0, 2), (3, 3)])
def test_invalid_image_shape(shape):
    with pytest.raises(ValueError):
        occlusion_sensitivity(PixelModel(), torch.zeros(shape))


def test_overlapping_masks_average_drops():
    image = torch.zeros(3, 1, 3)
    image[0, 0, 0] = 2
    image[0, 0, 2] = 1
    result = occlusion_sensitivity(PixelModel(), image, window_size=(1, 2), stride=1)
    left = 0.7310586 - 0.2689414
    right = 0.7310586 - 0.8807971
    np.testing.assert_allclose(result['heatmap'], [[left, (left + right) / 2, right]], atol=1e-7)
