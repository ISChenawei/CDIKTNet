"""ConvNeXt feature extractor and the Stage 1 checkpoint contract."""

from collections.abc import Mapping

import torch
from torch import nn

from stage1.hand_convnext.ConvNext.backbones.model_convnext import convnext_base, convnext_tiny


BACKBONES = {"convnext_base": (128, convnext_base), "convnext_tiny": (96, convnext_tiny)}
STEM_KEY = "model_1.convnext.downsample_layers.0.0.weight"


class AdaptationModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        # Keep the same feature extractor namespace as the supervised model.
        self.model_1 = nn.Module()
        self.model_1.convnext = BACKBONES[backbone][1](pretrained=False)

    def forward(self, inputs):
        pooled, _ = self.model_1.convnext(inputs)
        return pooled


def load_adaptation_model(path, backbone=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(payload.get(key), Mapping):
                payload = payload[key]
                break
    if not isinstance(payload, Mapping) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"Expected a model state dictionary in {path}")

    state = {key.removeprefix("module."): value for key, value in payload.items()
             if isinstance(value, torch.Tensor)}
    if backbone is None:
        stem = state.get(STEM_KEY)
        width = stem.shape[0] if stem is not None and stem.ndim == 4 else None
        backbone = next((name for name, (size, _) in BACKBONES.items() if size == width), None)
        if backbone is None:
            raise ValueError(f"Cannot identify a ConvNeXt-Base or ConvNeXt-Tiny backbone in {path}; "
                             f"expected the checkpoint to contain {STEM_KEY}")

    model = AdaptationModel(backbone)
    expected = model.state_dict()
    matched = {key: state[key] for key, value in expected.items()
               if key in state and state[key].shape == value.shape}
    required = [key for key in expected if not key.startswith("model_1.convnext.head.")]
    incompatible = [key for key in required if key not in matched]
    if incompatible:
        examples = ", ".join(incompatible[:5])
        raise ValueError(f"{path} is incompatible with {backbone}: "
                         f"{len(incompatible)}/{len(required)} feature tensors are missing or have an incorrect "
                         f"shape ({examples})")

    model.load_state_dict(matched, strict=False)
    print(f"Loaded {len(matched)} compatible tensors from {path} into {backbone}; "
          f"ignored {len(state) - len(matched)} checkpoint tensors")
    return model
