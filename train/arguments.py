"""Training settings. The defaults are the recipe of the released lime_v1 weights."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import transformers

logger = logging.getLogger(__name__)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    train_file: str = field(default=None,
                            metadata={"help": "Training JSONL; see train/README.md."})
    pose_norm_stats: str = field(default=None,
                                 metadata={"help": "Per-axis pose mean and std, JSON."})
    base_model: str = field(default="Qwen/Qwen3-VL-4B-Instruct")
    attn_implementation: str = field(default="flash_attention_2", metadata={"help": "Or sdpa."})
    min_pixels: int = field(default=784)
    max_pixels: int = field(default=200704)

    lambda_fm: float = field(default=1.0, metadata={"help": "Weight of the pose loss."})
    hidden_noise: float = field(
        default=0.01,
        metadata={"help": "Noise on the head's hidden states, relative to their norm."})
    head_embed_dim: int = field(default=512)
    head_layers: int = field(default=6)
    head_heads: int = field(default=8)
    head_time_embed_dim: int = field(default=256)
    warmup_fraction: float = field(default=0.03)
    global_batch_size: int = field(
        default=2048, metadata={"help": "Samples per optimizer step over all GPUs. Sets "
                                        "--gradient_accumulation_steps from the GPU count; "
                                        "0 uses --gradient_accumulation_steps as given."})

    # Overrides of transformers' own defaults.
    bf16: bool = field(default=True)
    learning_rate: float = field(default=1e-5)
    weight_decay: float = field(default=0.1)
    lr_scheduler_type: str = field(default="cosine")
    optim: str = field(default="adamw_torch")
    num_train_epochs: float = field(default=1)
    per_device_train_batch_size: int = field(default=16)
    gradient_checkpointing: bool = field(default=True)
    dataloader_num_workers: int = field(default=4)
    logging_steps: float = field(default=1)
    save_strategy: str = field(default="steps")
    save_steps: float = field(default=200)
    save_total_limit: int = field(default=6)
    remove_unused_columns: bool = field(default=False)
    report_to: str = field(default="none")

    def __post_init__(self):
        for name in ("train_file", "pose_norm_stats", "output_dir"):
            if getattr(self, name) is None:
                raise ValueError(f"--{name} is required")
        if self.global_batch_size:
            if self.gradient_accumulation_steps != 1:
                logger.warning("--gradient_accumulation_steps follows from --global_batch_size; "
                               "pass --global_batch_size 0 to set it yourself")
            self.gradient_accumulation_steps = accumulation_steps(
                self.global_batch_size, self.per_device_train_batch_size, world_size())
        # transformers 5.x folded warmup_ratio into warmup_steps; on 4.57 it still works.
        if getattr(self, "warmup_ratio", 0):
            self.warmup_fraction = self.warmup_ratio
        if hasattr(self, "warmup_ratio"):
            self.warmup_ratio = self.warmup_fraction
        else:
            self.warmup_steps = self.warmup_fraction
        super().__post_init__()


def world_size() -> int:
    """The number of GPUs in the run, as torchrun and the deepspeed launcher set it."""
    return int(os.environ.get("WORLD_SIZE", 1))


def accumulation_steps(global_batch_size: int, per_device: int, gpus: int) -> int:
    """Accumulation steps that bring `gpus` x `per_device` closest to `global_batch_size`."""
    steps = max(1, round(global_batch_size / (gpus * per_device)))
    if steps * gpus * per_device != global_batch_size:
        logger.warning("%d GPUs x %d per GPU x %d accumulation steps gives a batch of %d, "
                       "not %d", gpus, per_device, steps, steps * gpus * per_device,
                       global_batch_size)
    return steps
