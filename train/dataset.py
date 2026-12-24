"""The training data: one sample per (image pair, intent). train/README.md has the format."""
from __future__ import annotations

import itertools
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from lime_camera.pose import mat_to_pose9, pose7_to_mat, relative_pose
from lime_camera.prompt import build_messages

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
POSE_DECIMALS = 2     # lime_v1 trained on poses rounded to centimetres
RETRIES = 3


def training_messages(image, intent: str, gain: str) -> list[dict]:
    """The prompt inference uses, followed by the observation-gain text as the answer."""
    return build_messages(image, intent) + [
        {"role": "assistant", "content": [{"type": "text", "text": gain}]}]


def target_pose9(start_pose_w2c, end_pose_w2c) -> list[float]:
    """The 9-D target pose for a pair; see `lime_camera.pose` for the convention."""
    T = relative_pose(pose7_to_mat(start_pose_w2c), pose7_to_mat(end_pose_w2c))
    return [round(float(x), POSE_DECIMALS) for x in mat_to_pose9(T)]


def assistant_labels(input_ids: torch.Tensor, im_start_id: int) -> torch.Tensor:
    """Language-model targets for (1, L) tokens: only the assistant turn's content.

    The turn is the last in the sequence, so this covers the text, <|im_end|> and the
    newline after it, and skips the turn's header, "<|im_start|>assistant\\n".
    """
    start = (input_ids[0] == im_start_id).nonzero()[-1].item() + 3
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[0, start:] = input_ids[0, start:]
    return labels


def set_image_budget(processor, min_pixels: int, max_pixels: int) -> None:
    """Set the image size range. Checkpoints inherit it through their preprocessor config."""
    image_processor = processor.image_processor
    if hasattr(image_processor, "min_pixels") and hasattr(image_processor, "max_pixels"):
        image_processor.min_pixels = min_pixels
        image_processor.max_pixels = max_pixels
    image_processor.size["shortest_edge"] = min_pixels
    image_processor.size["longest_edge"] = max_pixels


class PoseDataset(Dataset):
    def __init__(self, path, processor):
        path = Path(path)
        self.root = path.parent
        self.processor = processor
        self.im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        with path.open() as f:
            self.pairs = [json.loads(line) for line in f if line.strip()]
        self.samples = [(p, i) for p, pair in enumerate(self.pairs)
                        for i in range(len(pair["intents"]))]
        # Where each pair's samples start in `samples`.
        self.pair_starts = list(itertools.accumulate(
            (len(pair["intents"]) for pair in self.pairs), initial=0))
        logger.info("%d pairs, %d samples from %s", len(self.pairs), len(self.samples), path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        # A filesystem hiccup or one bad image shouldn't end a run lasting many hours. After
        # retrying, fall back to the next pair: this pair's other intents share its image.
        fallback = self.pair_starts[self.samples[index][0] + 1] % len(self)
        error = None
        for i in (index, fallback):
            for _ in range(RETRIES):
                try:
                    return self._load(i)
                except Exception as e:
                    logger.warning("failed to load sample %d: %s", i, e)
                    error = e
                    time.sleep(1)
        raise error

    def _load(self, index: int) -> dict:
        pair_index, intent_index = self.samples[index]
        pair = self.pairs[pair_index]
        messages = training_messages(str(self.root / pair["image"]),
                                     pair["intents"][intent_index]["t"].strip(), pair["gain"])
        sample = dict(self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt"))
        sample["labels"] = assistant_labels(sample["input_ids"], self.im_start_id)
        sample["gt_pose9"] = torch.tensor(
            [target_pose9(pair["start_pose_w2c"], pair["end_pose_w2c"])], dtype=torch.float32)
        return sample


@dataclass
class Collator:
    pad_token_id: int

    def __call__(self, samples: list[dict]) -> dict:
        input_ids = self._pad(samples, "input_ids", self.pad_token_id)
        batch = {
            "input_ids": input_ids,
            "labels": self._pad(samples, "labels", IGNORE_INDEX),
            "attention_mask": input_ids.ne(self.pad_token_id),
            "pixel_values": torch.cat([s["pixel_values"] for s in samples]),
            "image_grid_thw": torch.cat([s["image_grid_thw"] for s in samples]),
            "gt_pose9": torch.cat([s["gt_pose9"] for s in samples]),
        }
        # transformers 5.x needs these to compute M-RoPE positions.
        if "mm_token_type_ids" in samples[0]:
            batch["mm_token_type_ids"] = self._pad(samples, "mm_token_type_ids", 0)
        return batch

    @staticmethod
    def _pad(samples: list[dict], key: str, value: int) -> torch.Tensor:
        return pad_sequence([s[key][0] for s in samples], batch_first=True,
                            padding_value=value)
