"""`Trainer`, with per-loss logging and checkpoints that `LIME.from_pretrained` can load."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file


class LIMETrainer(transformers.Trainer):
    def __init__(self, *args, head_config: dict, pose_stats_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_config = head_config
        self.pose_stats_path = pose_stats_path
        self._last_losses = {}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        self._last_losses = {k: float(outputs[k]) for k in ("lm_loss", "fm_loss")}
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def log(self, logs, *args, **kwargs):
        return super().log({**self._last_losses, **logs}, *args, **kwargs)

    def _save(self, output_dir=None, state_dict=None):
        output_dir = Path(output_dir or self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model)
        backbone_state, head_state = None, model.flow_head.state_dict()
        # Under DeepSpeed's ZeRO-3 the parameters are partitioned across GPUs, and this
        # state dict is the only gathered copy.
        if state_dict:
            backbone_state = {k.removeprefix("backbone."): v for k, v in state_dict.items()
                              if k.startswith("backbone.")}
            head_state = {k.removeprefix("flow_head."): v for k, v in state_dict.items()
                          if k.startswith("flow_head.")}
        model.backbone.save_pretrained(output_dir, state_dict=backbone_state)
        self.processing_class.save_pretrained(output_dir)
        torch.save(self.args, output_dir / "training_args.bin")
        save_file({k: v.detach().cpu().contiguous() for k, v in head_state.items()},
                  output_dir / "flow_head.safetensors",
                  metadata={"step": str(self.state.global_step)})
        (output_dir / "flow_head_config.json").write_text(json.dumps(self.head_config, indent=2))
        shutil.copy(self.pose_stats_path, output_dir / "pose_norm_stats.json")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        # Only used without DeepSpeed, which restores its own checkpoint. The default
        # expects one state dict for the whole model, but `_save` splits it.
        model = model or self.model
        saved = type(model.backbone).from_pretrained(resume_from_checkpoint)
        model.backbone.load_state_dict(saved.state_dict())
        model.flow_head.load_state_dict(
            load_file(Path(resume_from_checkpoint) / "flow_head.safetensors"))
