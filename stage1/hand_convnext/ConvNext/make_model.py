"""The structural and spatial feature branches of CDIS."""

from torch import nn
import torch

from .backbones.model_convnext import convnext_base, convnext_tiny


class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((x.max(dim=1, keepdim=True).values, x.mean(dim=1, keepdim=True)), dim=1)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False)
        self.pointwise = nn.Conv2d(2, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        return self.bn(self.pointwise(self.depthwise(x)))


class TripletAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.cw_compress = ZPool()
        self.cw_conv = DepthwiseSeparableConv()
        self.hc_compress = ZPool()
        self.hc_conv = DepthwiseSeparableConv()
        self.cross_dim_cw = nn.Conv2d(1, 1, 1, bias=False)
        self.cross_dim_hc = nn.Conv2d(1, 1, 1, bias=False)

    def forward(self, x):
        cw_axes = x.permute(0, 2, 1, 3).contiguous()
        hc_axes = x.permute(0, 3, 2, 1).contiguous()
        cw = self.cw_conv(self.cw_compress(cw_axes))
        hc = self.hc_conv(self.hc_compress(hc_axes))
        cw = self.cross_dim_cw(cw) + self.cross_dim_cw(hc).transpose(2, 3)
        hc = self.cross_dim_hc(hc) + self.cross_dim_hc(cw).transpose(2, 3)
        return (
            (cw.sigmoid() * cw_axes).permute(0, 2, 1, 3).contiguous(),
            (hc.sigmoid() * hc_axes).permute(0, 3, 2, 1).contiguous(),
        )


class ClassBlock(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        projection = nn.Linear(input_dim, 512)
        classifier = nn.Linear(512, num_classes)
        nn.init.kaiming_normal_(projection.weight, a=0, mode="fan_out")
        nn.init.zeros_(projection.bias)
        nn.init.normal_(classifier.weight, std=0.001)
        nn.init.zeros_(classifier.bias)
        self.add_block = nn.Sequential(projection, nn.BatchNorm1d(512), nn.Dropout(p=0.5))
        self.classifier = nn.Sequential(classifier)

    def forward(self, x):
        return self.classifier(self.add_block(x))


class Mlp(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.fc1 = nn.Linear(features, 4 * features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * features, features)
        self.se_fc1 = nn.Linear(features, max(1, features // 4))
        self.se_fc2 = nn.Linear(max(1, features // 4), features)
        self.se_act = nn.ReLU()

    def forward(self, inputs):
        x = self.fc2(self.act(self.fc1(inputs)))
        se = self.se_fc2(self.se_act(self.se_fc1(x.mean(dim=1, keepdim=True))))
        return x * se.sigmoid()


class MambaLayer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv = nn.Conv1d(features, features, 3, padding=1, groups=features)
        self.ssm = nn.Linear(features, features)
        self.norm = nn.LayerNorm(features)

    def forward(self, x):
        local = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(local * self.ssm(x).sigmoid())


class MLLABlock(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.cpe1 = nn.Conv1d(features, features, 3, padding=1, groups=features)
        self.norm1 = nn.LayerNorm(features)
        self.in_proj = nn.Linear(features, features)
        self.act_proj = nn.Linear(features, features)
        self.dwc = nn.Conv1d(features, features, 3, padding=1, groups=features)
        self.act = nn.SiLU()
        self.mamba = MambaLayer(features)
        self.out_proj = nn.Linear(features, features)
        self.cpe2 = nn.Conv1d(features, features, 3, padding=1, groups=features)
        self.norm2 = nn.LayerNorm(features)
        self.mlp = Mlp(features)

    def forward(self, x):
        shortcut = x + self.cpe1(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm1(shortcut)
        gate = self.act(self.act_proj(x))
        x = self.act(self.dwc(self.in_proj(x).transpose(1, 2))).transpose(1, 2)
        x = shortcut + self.out_proj(self.mamba(x) * gate)
        x = x + self.cpe2(x.transpose(1, 2)).transpose(1, 2)
        return x + self.mlp(self.norm2(x))


class CDISFeatures(nn.Module):
    def __init__(self, num_classes, img_size=384, backbone="base", pretrained=True):
        super().__init__()
        backbones = {"base": (convnext_base, 1024), "tiny": (convnext_tiny, 768)}
        build_backbone, channels = backbones[backbone]
        self.convnext = build_backbone(pretrained=pretrained)
        self.classifier1 = ClassBlock(channels, num_classes)
        self.tri_layer = TripletAttention()
        self.classifier_mcb1 = ClassBlock(channels, num_classes)
        self.classifier_mcb2 = ClassBlock(channels, num_classes)
        self.mlla_block = MLLABlock((img_size // 32) ** 2)

    def forward(self, images):
        global_features, spatial_features = self.convnext(images)
        if not self.training:
            return global_features

        aligned = self.mlla_block(spatial_features.flatten(2))
        cw, hc = self.tri_layer(spatial_features)
        classification = (
            self.classifier_mcb1(cw.mean((-2, -1))),
            self.classifier_mcb2(hc.mean((-2, -1))),
            self.classifier1(global_features),
        )
        return global_features, aligned, classification
