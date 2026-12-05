"""Shared-weights two-view CDIS model."""

import math

import torch
from torch import nn

from .ConvNext.make_model import CDISFeatures


class SupervisedModel(nn.Module):
    def __init__(self, num_classes, img_size=384, backbone="base", pretrained=True):
        super().__init__()
        self.model_1 = CDISFeatures(num_classes, img_size, backbone, pretrained)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        # Preserve the auxiliary scalars from the original checkpoint schema.
        self.logit_scale_blocks = nn.Parameter(torch.tensor(math.log(1 / 0.07)), requires_grad=False)
        self.w_blocks1 = nn.Parameter(torch.ones(()), requires_grad=False)
        self.w_blocks2 = nn.Parameter(torch.ones(()), requires_grad=False)
        self.w_blocks3 = nn.Parameter(torch.ones(()), requires_grad=False)

    def forward(self, satellite, drone=None):
        satellite_features = self.model_1(satellite)
        if drone is None:
            return satellite_features
        return satellite_features, self.model_1(drone)
