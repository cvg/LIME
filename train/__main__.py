"""Train LIME: python -m train. The defaults are the lime_v1 recipe; see train/README.md."""
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from lime_camera.models.flow_head import FlowMatchingPoseHead
from lime_camera.pose import PoseNorm

from .arguments import TrainingArguments
from .dataset import Collator, PoseDataset, set_image_budget
from .model import TrainingModel
from .trainer import LIMETrainer


def main():
    args = transformers.HfArgumentParser(TrainingArguments).parse_args_into_dataclasses()[0]
    # Without a launcher, Trainer would split each batch over every visible GPU.
    if args.n_gpu > 1:
        raise SystemExit(f"{args.n_gpu} GPUs are visible to one process. Launch one per GPU "
                         f"with torchrun --nproc_per_node {args.n_gpu} -m train, or pick one "
                         f"with CUDA_VISIBLE_DEVICES=0.")
    transformers.set_seed(args.seed)

    # DeepSpeed runs on bf16 but keeps fp32 master weights for the optimizer. Without it
    # Adam would update bf16 weights directly, where steps this small mostly round away,
    # so stay in fp32 and let the Trainer's autocast use bf16.
    dtype = torch.bfloat16 if args.deepspeed and args.bf16 else torch.float32
    # Every backbone parameter trains, including the vision tower: lime_v1 did too.
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base_model, dtype=dtype, attn_implementation=args.attn_implementation)
    backbone.config.use_cache = False
    backbone.enable_input_require_grads()

    processor = AutoProcessor.from_pretrained(args.base_model)
    set_image_budget(processor, args.min_pixels, args.max_pixels)

    head_config = {
        "vlm_hidden_size": backbone.config.text_config.hidden_size,
        "embed_dim": args.head_embed_dim,
        "n_layers": args.head_layers,
        "n_heads": args.head_heads,
        "time_embed_dim": args.head_time_embed_dim,
        "detach_vlm": True,
        "predict_x": True,
    }
    # Same dtype as the backbone: DeepSpeed needs one dtype, and since 0.19 no longer casts.
    model = TrainingModel(backbone, FlowMatchingPoseHead(**head_config).to(dtype),
                          PoseNorm.from_file(args.pose_norm_stats), args.lambda_fm,
                          args.hidden_noise)

    trainer = LIMETrainer(
        model=model, args=args, processing_class=processor,
        train_dataset=PoseDataset(args.train_file, processor),
        data_collator=Collator(processor.tokenizer.pad_token_id),
        head_config=head_config, pose_stats_path=args.pose_norm_stats,
    )
    resume = args.resume_from_checkpoint or any(Path(args.output_dir).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_state()
    backbone.config.use_cache = True
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
