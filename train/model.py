"""The backbone and flow head as one module, with the joint training loss.

    loss = language-model cross-entropy on the observation-gain text
           + lambda_fm * MSE(head output, standardized pose)

The head's `detach_vlm` flag stops the pose loss at its own input, so the backbone is
trained by the text loss alone. The head predicts the clean pose (`predict_x`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from lime_camera.models.backbone import last_layer_outputs
from lime_camera.pose import PoseNorm


class TrainingModel(nn.Module):
    # With this set, Trainer doesn't divide the loss by the gradient accumulation steps,
    # so gradients add up over them instead of averaging. lime_v1 was trained this way:
    # its forward took **kwargs, which sets the same behaviour implicitly.
    accepts_loss_kwargs = True

    def __init__(self, backbone, flow_head, pose_norm: PoseNorm, lambda_fm: float = 1.0,
                 hidden_noise: float = 0.01):
        super().__init__()
        self.backbone = backbone
        self.flow_head = flow_head
        self.lambda_fm = lambda_fm
        self.hidden_noise = hidden_noise
        self.config = backbone.config    # Trainer and DeepSpeed read this.
        self.register_buffer(
            "pose_mean", torch.tensor(pose_norm.mean, dtype=torch.float32).view(1, -1))
        self.register_buffer(
            "pose_std", torch.tensor(pose_norm.std, dtype=torch.float32).view(1, -1))

    def gradient_checkpointing_enable(self, *args, **kwargs):
        self.backbone.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        self.backbone.gradient_checkpointing_disable()

    def forward(self, gt_pose9: torch.Tensor, **backbone_inputs) -> dict:
        with last_layer_outputs(self.backbone) as outputs:
            lm_loss = self.backbone(**backbone_inputs).loss
        hidden = outputs[0]

        # Make the head robust to small changes in the hidden states, per token, with an
        # expected L2 norm of hidden_noise * ||h||.
        if self.training and self.hidden_noise > 0:
            norm = hidden.detach().norm(dim=-1, keepdim=True)
            scale = self.hidden_noise * norm / hidden.size(-1) ** 0.5
            hidden = hidden + torch.randn_like(hidden) * scale

        # Under DeepSpeed the head is bf16 too, so take the type from its parameters.
        head = next(self.flow_head.parameters())
        pose = gt_pose9.to(device=head.device, dtype=head.dtype)
        pose = (pose - self.pose_mean.to(pose)) / self.pose_std.to(pose)
        noise = torch.randn_like(pose)
        t = torch.rand(pose.size(0), device=head.device, dtype=head.dtype)
        x_t = (1.0 - t.view(-1, 1)) * noise + t.view(-1, 1) * pose
        padding = backbone_inputs["attention_mask"].to(head.device) == 0
        prediction = self.flow_head(hidden.to(device=head.device, dtype=head.dtype), x_t, t,
                                    kv_padding_mask=padding)
        fm_loss = F.mse_loss(prediction, pose)
        return {"loss": lm_loss + self.lambda_fm * fm_loss,
                "lm_loss": lm_loss.detach(), "fm_loss": fm_loss.detach()}
