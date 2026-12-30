"""
conformance_adapter.py for PHyCLIP (adapted from ../conformance_adapter_hycoclip.py).

Imported only by the shared `dtype_checker.py`; training never imports it. It
mirrors the forward call of the training loop for PHyCLIP, `scripts/train.py:255-263`:

    if isinstance(actual_model, HyCoCLIP) or isinstance(actual_model, PHyCLIP):
        tokens = tokenizer(batch["text"])
        box_tokens = tokenizer(batch["box_text"])
        output_dict = model(batch["image"].to(device), batch["box_image"].to(device), tokens, box_tokens)

minus the autocast context (the checker opens the training autocast) and minus data
loading (random images in [0, 1], fixed captions). One box crop and one phrase per
image, as the training mapper draws one random box per image
(`phyclip/data/webdataset_mapper.py:123-132`).
"""
from __future__ import annotations

import os

import torch

from phyclip.config import LazyConfig, LazyFactory
from phyclip.models import HyCoCLIP, PHyCLIP
from phyclip.tokenizer import Tokenizer

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = "configs/train_phyclip_vit_s.py"

CAPTIONS = [
    "a brown dog running across a green park on a sunny afternoon",
    "two people riding bicycles along a river path in the city",
    "a plate of pasta with tomato sauce and fresh basil leaves",
    "a red car parked in front of an old brick building",
    "a cat sleeping on a wooden chair next to the window",
    "children playing football on a sandy beach at sunset",
    "a bowl of fruit with apples bananas and oranges on a table",
    "a tall lighthouse standing on rocks above the stormy sea",
    "a woman reading a book on a bench under a large tree",
    "a bus driving down a busy street full of shops",
    "snow covered mountains reflected in a calm blue lake",
    "a man cooking vegetables in a small restaurant kitchen",
    "a group of ducks swimming in a pond near tall grass",
]
PHRASES = [
    "a brown dog", "two people", "a plate of pasta", "a red car", "a cat",
    "children", "a bowl of fruit", "a tall lighthouse", "a woman", "a bus",
    "snow covered mountains", "a man", "a group of ducks",
]


def build(device: torch.device, batch_size: int, config: str | None = None):
    cfg = LazyConfig.load(os.path.join(REPO, config or DEFAULT_CONFIG))
    # Pass the device explicitly: build_model otherwise calls torch.cuda.current_device().
    model = LazyFactory.build_model(cfg, device)  # world size 1 -> no DDP wrapper, as on 1 GPU
    model.train()
    if not isinstance(model, (HyCoCLIP, PHyCLIP)):
        raise ValueError(f"{config}: this adapter covers the box-based PHyCLIP / HyCoCLIP forward only")
    tokenizer = Tokenizer()

    def pick(items: list[str]) -> list[str]:
        return [items[i % len(items)] for i in range(batch_size)]

    def run():
        images = torch.rand(batch_size, 3, 224, 224, device=device)  # pixels in [0, 1], like ToTensor
        box_images = torch.rand(batch_size, 3, 224, 224, device=device)
        tokens = tokenizer(pick(CAPTIONS))
        box_tokens = tokenizer(pick(PHRASES))
        return model(images, box_images, tokens, box_tokens)  # scripts/train.py:258-263

    return run
