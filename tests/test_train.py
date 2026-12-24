"""The training pieces, on a tiny random model. No weights or GPU needed."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import IMAGE_TOKEN, TinyProcessor, tiny_model
from safetensors import safe_open
from safetensors.torch import load_file

from lime_camera.models.backbone import last_layer_outputs
from lime_camera.models.flow_head import FlowMatchingPoseHead
from lime_camera.models.lime import CHECKPOINT_FILES
from lime_camera.pose import PoseNorm, pose7_to_mat
from train.arguments import TrainingArguments, accumulation_steps
from train.dataset import (
    IGNORE_INDEX,
    Collator,
    PoseDataset,
    assistant_labels,
    target_pose9,
    training_messages,
)
from train.model import TrainingModel
from train.trainer import LIMETrainer

HEAD_CONFIG = {"vlm_hidden_size": 32, "embed_dim": 16, "n_layers": 1, "n_heads": 2,
               "time_embed_dim": 8, "detach_vlm": True, "predict_x": True}
IM_START = 5


class TrainingProcessor(TinyProcessor):
    """Adds an assistant turn to the tiny prompt, and what training needs from a processor."""

    def __init__(self, model):
        super().__init__(model)
        self.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0,
                                         convert_tokens_to_ids=lambda _token: IM_START)

    def apply_chat_template(self, *args, **kwargs):
        inputs = super().apply_chat_template(*args, **kwargs)
        turn = torch.tensor([[IM_START, 6, 7, 8, 9, 10, 11]])
        inputs["input_ids"] = torch.cat([inputs["input_ids"], turn], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        if self.needs_type_ids:
            inputs["mm_token_type_ids"] = (inputs["input_ids"] == IMAGE_TOKEN).long()
        return inputs

    def save_pretrained(self, output_dir):
        (Path(output_dir) / "preprocessor_config.json").write_text("{}")


@pytest.fixture()
def data(tmp_path):
    pair = {"image": "unused.jpg", "gain": "x", "intents": [{"t": " a "}, {"t": "b"}],
            "start_pose_w2c": [1, 0, 0, 0, 0, 0, 0], "end_pose_w2c": [1, 0, 0, 0, 0, 0, -1]}
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(pair) for _ in range(4)) + "\n")
    (tmp_path / "stats.json").write_text(json.dumps({"mean": [0.0] * 9, "std": [1.0] * 9}))
    return tmp_path


def build(data):
    backbone = tiny_model().train()
    backbone.enable_input_require_grads()
    model = TrainingModel(backbone, FlowMatchingPoseHead(**HEAD_CONFIG),
                          PoseNorm.from_file(data / "stats.json"))
    processor = TrainingProcessor(backbone)
    return model, processor, PoseDataset(data / "train.jsonl", processor)


def batch_of(processor, dataset):
    return Collator(processor.tokenizer.pad_token_id)([dataset[0], dataset[1]])


def test_pose7_is_quaternion_first_and_normalized():
    T = pose7_to_mat([2, 0, 0, 2, 1, 2, 3])     # 90 degrees about z, unnormalized
    assert np.allclose(T[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(T[:3, 3], [1, 2, 3])


def test_target_pose_follows_the_convention_and_is_rounded():
    # An end camera one metre ahead of the start has tz = +1.
    pose = target_pose9([1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, -1.23456])
    assert pose == [0, 0, 1.23, 1, 0, 0, 0, 1, 0]


def test_training_adds_the_target_as_an_assistant_turn():
    messages = training_messages("room.jpg", "Find my bike", "A bike.")
    assert messages[0]["content"][1] == {"type": "text", "text": "Find my bike"}
    assert messages[1] == {"role": "assistant",
                           "content": [{"type": "text", "text": "A bike."}]}


def test_labels_cover_only_the_assistant_turn():
    ids = torch.tensor([[IM_START, 1, 2, 3, IM_START, 6, 7, 8, 9]])
    labels = assistant_labels(ids, IM_START)
    assert labels[0].tolist() == [IGNORE_INDEX] * 7 + [8, 9]


def test_each_intent_is_its_own_sample(data):
    _, _, dataset = build(data)
    assert len(dataset) == 8
    assert dataset.samples[:3] == [(0, 0), (0, 1), (1, 0)]


def test_a_bad_image_falls_back_to_the_next_pair_then_fails(data, monkeypatch):
    _, _, dataset = build(data)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    good, loaded = dataset._load, []

    def load(i):
        # Both samples of pair 0 share its image, so both fail.
        if dataset.samples[i][0] == 0:
            raise ZeroDivisionError
        loaded.append(i)
        return good(i)

    monkeypatch.setattr(dataset, "_load", load)
    assert "labels" in dataset[1]
    assert loaded == [2]                       # the first sample of pair 1
    assert "labels" in dataset[7] and loaded[-1] == 7
    monkeypatch.setattr(dataset, "_load", lambda i: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        dataset[0]


def test_the_last_pair_falls_back_to_the_first(data):
    _, _, dataset = build(data)
    assert dataset.pair_starts == [0, 2, 4, 6, 8]
    assert dataset.pair_starts[dataset.samples[7][0] + 1] % len(dataset) == 0


def test_blank_lines_are_skipped(data):
    path = data / "train.jsonl"
    path.write_text(path.read_text() + "\n\n")
    assert len(build(data)[2].pairs) == 4


def test_collator_pads_on_the_right(data):
    _, _, dataset = build(data)
    short = dataset[0]
    long = {**dataset[1], "input_ids": torch.cat([dataset[1]["input_ids"], torch.tensor([[9]])], 1),
            "labels": torch.cat([dataset[1]["labels"], torch.tensor([[9]])], 1)}
    if "mm_token_type_ids" in long:
        long["mm_token_type_ids"] = torch.cat(
            [long["mm_token_type_ids"], torch.tensor([[0]])], 1)
    batch = Collator(0)([short, long])
    assert batch["input_ids"].shape == (2, 18)
    assert batch["attention_mask"].sum(1).tolist() == [17, 18]
    assert batch["labels"][0, -1] == IGNORE_INDEX
    assert batch["gt_pose9"].shape == (2, 9)
    assert batch["image_grid_thw"].shape == (2, 3)


def test_pose_loss_trains_only_the_head_and_text_loss_trains_all_of_the_backbone(data):
    model, processor, dataset = build(data)
    batch = batch_of(processor, dataset)
    assert all(p.requires_grad for p in model.parameters())

    outputs = model(**batch)
    assert outputs["loss"] == outputs["lm_loss"] + outputs["fm_loss"]
    outputs["loss"].backward()
    # Only the output layer: it starts at zero, which blocks gradients to the rest.
    assert model.flow_head.action_out.weight.grad.abs().sum() > 0
    grads = {n: p.grad for n, p in model.backbone.named_parameters()}
    # lime_v1 trained the vision tower too.
    assert any(g is not None and g.abs().sum() > 0 for n, g in grads.items() if "visual" in n)
    assert any(g is not None and g.abs().sum() > 0
               for n, g in grads.items() if "language_model" in n)

    # The pose loss alone reaches no backbone parameter.
    model.zero_grad()
    head = next(model.flow_head.parameters())
    pose = batch["gt_pose9"]
    with last_layer_outputs(model.backbone) as outputs:
        model.backbone(**{k: v for k, v in batch.items() if k != "gt_pose9"})
    prediction = model.flow_head(outputs[0], torch.zeros_like(pose), torch.zeros(2))
    torch.nn.functional.mse_loss(prediction, pose).backward()
    assert head.grad is not None
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.backbone.parameters())


def test_head_conditions_on_the_tensor_before_the_final_norm(data, monkeypatch):
    model, processor, dataset = build(data)
    model.eval()
    batch = batch_of(processor, dataset)
    seen = {}
    forward = model.flow_head.forward

    def spy(hidden, *args, **kwargs):
        seen["hidden"] = hidden
        return forward(hidden, *args, **kwargs)

    monkeypatch.setattr(model.flow_head, "forward", spy)
    with torch.no_grad():
        model(**batch)
        inputs = {k: v for k, v in batch.items() if k not in ("gt_pose9", "labels")}
        normed = model.backbone.model(**inputs).last_hidden_state
    text_model = model.backbone.model.language_model
    assert torch.allclose(text_model.norm(seen["hidden"]), normed, atol=1e-5)
    assert not torch.allclose(seen["hidden"], normed, atol=1e-3)


def test_hidden_noise_is_relative_and_only_in_training(data, monkeypatch):
    model, processor, dataset = build(data)
    batch = batch_of(processor, dataset)
    seen = {}
    forward = model.flow_head.forward

    def spy(hidden, *args, **kwargs):
        seen.setdefault("hidden", []).append(hidden.detach())
        return forward(hidden, *args, **kwargs)

    monkeypatch.setattr(model.flow_head, "forward", spy)
    model.eval()
    model(**batch), model(**batch)
    clean = seen["hidden"][0]
    assert torch.equal(clean, seen["hidden"][1])

    model.train()
    model(**batch)
    ratio = (seen["hidden"][2] - clean).norm(dim=-1) / clean.norm(dim=-1)
    assert 0.002 < ratio.mean() < 0.05


def test_defaults_are_the_lime_v1_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr("train.arguments.world_size", lambda: 64)
    args = TrainingArguments(output_dir=str(tmp_path), train_file="x", pose_norm_stats="y",
                             use_cpu=True, bf16=False)
    assert args.learning_rate == 1e-5
    assert args.weight_decay == 0.1
    assert args.max_grad_norm == 1
    assert args.per_device_train_batch_size == 16
    assert args.global_batch_size == 2048
    assert args.gradient_accumulation_steps == 2
    assert args.num_train_epochs == 1
    assert args.lambda_fm == 1.0
    assert args.hidden_noise == 0.01
    assert (args.min_pixels, args.max_pixels) == (784, 200704)
    assert str(args.lr_scheduler_type).endswith("cosine".upper()) or "cosine" in str(
        args.lr_scheduler_type)
    assert getattr(args, "warmup_ratio", args.warmup_steps) == 0.03


@pytest.mark.parametrize("gpus, per_device, steps", [(1, 16, 128), (8, 16, 16), (8, 8, 32),
                                                     (64, 16, 2), (512, 16, 1)])
def test_accumulation_keeps_the_global_batch(gpus, per_device, steps):
    assert accumulation_steps(2048, per_device, gpus) == steps


def test_a_batch_that_doesnt_divide_is_rounded_and_reported(caplog):
    assert accumulation_steps(2048, 16, 6) == 21     # 2016 samples
    assert "gives a batch of 2016, not 2048" in caplog.text


def test_global_batch_follows_the_gpu_count(tmp_path, monkeypatch):
    def args(**kwargs):
        return TrainingArguments(output_dir=str(tmp_path), train_file="x", pose_norm_stats="y",
                                 use_cpu=True, bf16=False, **kwargs)

    assert args().gradient_accumulation_steps == 128
    monkeypatch.setattr("train.arguments.world_size", lambda: 8)
    assert args(per_device_train_batch_size=8).gradient_accumulation_steps == 32
    assert args(global_batch_size=0, gradient_accumulation_steps=3).gradient_accumulation_steps == 3


def test_ignored_accumulation_steps_are_reported_and_warmup_ratio_works(tmp_path, caplog):
    args = TrainingArguments(output_dir=str(tmp_path), train_file="x", pose_norm_stats="y",
                             use_cpu=True, bf16=False, gradient_accumulation_steps=4,
                             **({"warmup_ratio": 0.1} if hasattr(TrainingArguments, "warmup_ratio")
                                else {}))
    assert args.gradient_accumulation_steps == 128
    assert "pass --global_batch_size 0" in caplog.text
    assert getattr(args, "warmup_ratio", 0.1) == 0.1


def test_required_paths_are_checked(tmp_path):
    with pytest.raises(ValueError, match="train_file"):
        TrainingArguments(output_dir=str(tmp_path), pose_norm_stats="y", use_cpu=True, bf16=False)


def run_training(data, output_dir, max_steps, resume=None):
    torch.manual_seed(0)
    model, processor, dataset = build(data)
    args = TrainingArguments(
        output_dir=str(output_dir), train_file="x", pose_norm_stats=str(data / "stats.json"),
        use_cpu=True, bf16=False, per_device_train_batch_size=2, max_steps=max_steps,
        global_batch_size=0, gradient_accumulation_steps=2,
        dataloader_num_workers=0, save_steps=2, learning_rate=1e-3, logging_steps=1,
        gradient_checkpointing=False, disable_tqdm=True)
    trainer = LIMETrainer(model=model, args=args, processing_class=processor,
                          train_dataset=dataset, data_collator=Collator(0),
                          head_config=HEAD_CONFIG, pose_stats_path=data / "stats.json")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer.train(resume_from_checkpoint=resume)
    return trainer, before


def test_training_runs_logs_both_losses_and_saves_a_loadable_checkpoint(data, tmp_path):
    trainer, before = run_training(data, tmp_path / "run", max_steps=2)
    model = trainer.model
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    assert any("visual" in k for k in changed)
    assert any("flow_head" in k for k in changed)

    logs = [e for e in trainer.state.log_history if "loss" in e]
    assert {"lm_loss", "fm_loss"} <= set(logs[0])

    checkpoint = tmp_path / "run" / "checkpoint-2"
    # Everything LIME.from_pretrained reads, in the format it reads.
    for name in (*CHECKPOINT_FILES, "preprocessor_config.json"):
        assert (checkpoint / name).is_file(), name
    assert json.loads((checkpoint / "flow_head_config.json").read_text()) == HEAD_CONFIG
    with safe_open(checkpoint / "flow_head.safetensors", "pt") as f:
        assert f.metadata() == {"step": "2"}
    head = FlowMatchingPoseHead(**HEAD_CONFIG)
    head.load_state_dict(load_file(checkpoint / "flow_head.safetensors"), strict=True)
    assert torch.equal(head.vlm_proj.weight, model.flow_head.vlm_proj.weight)
    saved = type(model.backbone).from_pretrained(checkpoint)
    name, value = next(iter(model.backbone.named_parameters()))
    assert torch.equal(dict(saved.named_parameters())[name], value)


def test_gradient_accumulation_sums_instead_of_averaging(data, tmp_path):
    # Trainer reports the undivided micro-batch losses, so a step logs their sum.
    trainer, _ = run_training(data, tmp_path / "run", max_steps=1)
    assert trainer.model_accepts_loss_kwargs
    entry = next(e for e in trainer.state.log_history if "loss" in e)
    assert entry["loss"] > entry["lm_loss"] + entry["fm_loss"] * 0.5


def test_resuming_reproduces_an_uninterrupted_run(data, tmp_path):
    whole, _ = run_training(data, tmp_path / "run", max_steps=4)
    expected = whole.model.flow_head.vlm_proj.weight.clone()
    resumed, _ = run_training(data, tmp_path / "run", max_steps=4,
                              resume=str(tmp_path / "run" / "checkpoint-2"))
    assert resumed.state.global_step == 4
    assert torch.allclose(resumed.model.flow_head.vlm_proj.weight, expected, atol=1e-6)
