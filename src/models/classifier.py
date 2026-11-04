"""Stage 2 backbones (timm). Output = 5 logits: [0] fracture vs not, [1:5] type (displaced, nondisplaced,
buckle, segmental). Tri-planar crops are fed as the 3 RGB channels so ImageNet weights load unchanged."""
from __future__ import annotations

import timm
import torch


def build_classifier(name: str, pretrained: bool, img_size: int, init_from: str | None = None,
                     **kwargs) -> torch.nn.Module:
    """init_from: build `name` with custom kwargs (e.g. fewer Swin stages/blocks) and copy every tensor whose
    name and shape match from the pretrained `init_from` model (structured depth reduction). The classifier
    head is always fresh."""
    if any(k in name for k in ("vit", "swin", "deit")):  # transformers need the input size for pos-emb / windows
        kwargs["img_size"] = img_size
    model = timm.create_model(name, pretrained=pretrained and not init_from, num_classes=5, in_chans=3, **kwargs)
    if init_from and pretrained:
        src = timm.create_model(init_from, pretrained=True, num_classes=5, img_size=img_size).state_dict()
        dst = model.state_dict()
        copied = {k: src[k] for k, v in dst.items() if k in src and src[k].shape == v.shape and not k.startswith("head")}
        model.load_state_dict(copied, strict=False)
        print(f"init_from {init_from}: copied {len(copied)}/{len(dst)} tensors; fresh: "
              f"{[k for k in dst if k not in copied]}")
    return model
