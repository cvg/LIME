# Training LIME

`python -m train` fine-tunes [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
into LIME. The backbone learns to write the observation-gain text for an image and an
intent, and the pose head learns the target camera pose from the backbone's hidden states.
The defaults are the recipe of the released `lime_v1` weights, and any
[`transformers.TrainingArguments`](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments)
flag overrides them.

The training data isn't released yet. [Data format](#data-format) describes what a
training file has to look like.

## Setup

In the environment from the main [README](../README.md#setup):

```bash
pip install -e ".[train]"      # DeepSpeed 0.18.9
# Optional: compiles for several minutes and needs a CUDA toolkit.
pip install --no-build-isolation flash-attn==2.7.4.post1
```

Without FlashAttention-2, add `--attn_implementation sdpa` to the commands below.

## Run

From the repository root, on one machine with 8 GPUs:

```bash
torchrun --nproc_per_node 8 -m train \
    --deepspeed train/zero3.json \
    --train_file /path/to/train.jsonl \
    --pose_norm_stats weights/lime_v1/pose_norm_stats.json \
    --output_dir outputs/lime
```

Set `--nproc_per_node` to your number of GPUs. Add `--max_steps 5` for a quick check, and
`--report_to wandb --run_name <name>` to log to Weights & Biases.

**The batch doesn't depend on the number of GPUs.** Every optimizer step sees 2048 samples
(`--global_batch_size`), and `gradient_accumulation_steps` is set to make up the difference:
16 on 8 GPUs at 16 samples per GPU, 32 at 8 per GPU. If the numbers don't divide evenly, the
closest batch is used and a warning says which. To set `--gradient_accumulation_steps`
yourself, also pass `--global_batch_size 0`.

**Memory.** All 4.4B parameters train. DeepSpeed ZeRO-3 splits their bf16 weights and
gradients, fp32 master weights and Adam state, about 71 GB in all, evenly across the GPUs.
Each GPU also needs about 0.6 GB of activations per sample at the default image size, a few
GB for DeepSpeed's buffers, and room for its share of the step's images: `Trainer` moves all
2048 to the GPUs before running the step, about 4.7 MB each. As a guide:

| GPUs | `--per_device_train_batch_size` | Memory per GPU |
|---|---|---|
| 8 × 40 GB or more | 16 (default) | about 24 GB |
| 8 × 24 GB | 8 | about 19 GB |
| 4 × 40 GB or more | 16 | about 33 GB |
| 2 × 80 GB | 16 | about 54 GB |

If you run out of memory, lower `--per_device_train_batch_size`; the batch stays 2048.

**One GPU** has to hold all 71 GB of training state, the activations, and the step's 2048
images, about 10 GB, so it needs roughly 100 GB of memory or more. Run it without `torchrun`
and DeepSpeed, choosing the GPU if the machine has several:

```bash
CUDA_VISIBLE_DEVICES=0 python -m train \
    --train_file /path/to/train.jsonl \
    --pose_norm_stats weights/lime_v1/pose_norm_stats.json \
    --output_dir outputs/lime
```

On a smaller GPU, DeepSpeed can move the fp32 weights and Adam state, about 53 GB, to CPU
memory, though the step's images still take about 10 GB on the GPU: add `"offload_optimizer": {"device": "cpu", "pin_memory": true}` under
`zero_optimization` in `train/zero3.json`, and run the 8-GPU command with
`--nproc_per_node 1`. This needs well over 64 GB of RAM and `ninja`, and the run must go from
start to finish: resuming it gives different weights than an uninterrupted run. The shipped
config resumes correctly.

**Outputs.** A checkpoint is saved every 200 steps and the last 6 are kept. Each includes the
optimizer state, so it's several times the size of the final model. Every checkpoint, and
the final `--output_dir`, loads with `LIME.from_pretrained`. A run that finds a
`checkpoint-*` folder in `--output_dir` resumes from the newest one, so use a new folder for
a fresh run, and rerun the same command to continue after an interruption. To resume from a
particular checkpoint, pass `--resume_from_checkpoint <folder>`.

## Data format

The training file is JSONL, with one line per image pair: a start frame, and an end frame
that shows what the intent was after. For example, this pair from the training data:

![The start and end frames of a training pair](../assets/training_pair.jpg)
*Left, the start frame: the only image the model sees. Right, the end frame: training uses
only its pose. Both frames come from a publicly available house-tour video and are shown
only to illustrate the data format.*

is this line, formatted here over several lines:

```json
{"image": "scene_0001/rgb/frame_0296.png",
 "gain": "Kitchen island sink and faucet now fully visible in the center of the island, with the kitchen sink and cabinets beyond. The kitchen island countertop is seen closer, with the faucet and sink details distinguishable.",
 "start_pose_w2c": [0.99987007, 0.00583058, -0.01502819, 3.695e-05, 0.10635202, -0.02354896, 0.33264437],
 "end_pose_w2c": [0.99744377, 0.00285945, 0.07057112, 0.01083836, -0.0635195, 0.14462498, -1.00258231],
 "intents": [{"t": "see what is beyond the kitchen island"}, {"t": "look closer at the kitchen island"}]}
```

| Field | What it is |
|---|---|
| `image` | The start frame, the only image the model sees. A relative path is resolved from the folder holding the JSONL file. |
| `gain` | The observation-gain text: what moving to the end view reveals. The model learns to write it after the intent. |
| `start_pose_w2c`, `end_pose_w2c` | World-to-camera poses of the two frames, `[qw, qx, qy, qz, tx, ty, tz]`: a unit quaternion, real part first, then the translation in metres. Camera axes follow OpenCV: x right, y down, z forward. The world frame can be anything, as long as both poses share it. |
| `intents` | One or more `{"t": "..."}`. Each intent is its own training sample, with the pair's image, `gain` and poses. |

Other fields in a line are ignored.

**The pose target.** Training computes the end camera's pose in the start camera's frame,

```
T_rel = T_start_w2c @ inv(T_end_w2c)
```

and stores it as 9 numbers: the translation, then the first two columns of the rotation
matrix. It's rounded to 2 decimals, as for `lime_v1`. For the example above, `T_rel` moves
the camera 1.33 m forward and 0.17 m up, and turns it about 10° left:
`[-0.01, -0.17, 1.33, 0.99, -0.02, 0.17, 0.02, 1.0, 0.01]`.
`lime_camera/pose.py` has the conversions.

**Pose statistics.** The head predicts standardized poses: each of the 9 numbers minus its
mean, divided by its standard deviation. `--pose_norm_stats` is a JSON file with them, and
it's copied into every checkpoint so inference can undo the standardization. To train as
`lime_v1` did, use `weights/lime_v1/pose_norm_stats.json`. For data whose poses are
distributed differently, compute the mean and standard deviation of the 9-D targets over
your training file and write them in the same format:

```json
{"mean": [-0.0063, -0.0384, 0.5137, 0.5568, 0.0054, -0.0012, 0.0037, 0.8981, 0.093],
 "std": [0.7457, 0.3684, 1.0083, 0.5905, 0.2359, 0.5344, 0.2335, 0.1915, 0.3058],
 "std_floor": 0.01}
```

Any standard deviation below `std_floor` is raised to it.

**Images** are resized to between 784 and 200,704 pixels (`--min_pixels`, `--max_pixels`),
keeping their aspect ratio. A 4:3 image becomes 512 × 384, or 192 image tokens. The checkpoint
keeps these limits, and inference needs the same ones.

## The recipe

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-4B-Instruct` (`--base_model`) |
| Trained | every parameter, including the vision tower |
| Loss | cross-entropy on the `gain` text, plus 1.0 × (`--lambda_fm`) the flow-matching loss on the standardized pose |
| Pose head | 6 layers, 8 heads, width 512; predicts the clean pose |
| Optimizer | AdamW, learning rate 1e-5, weight decay 0.1, gradient clipping at 1.0 |
| Schedule | 3% linear warmup, then cosine decay, for one epoch |
| Batch | 2048 samples per step, 16 per GPU |
| Precision | bf16, with DeepSpeed ZeRO-3, gradient checkpointing and FlashAttention-2 |

**Details the released weights depend on.** Keep these to reproduce `lime_v1`:

- The pose loss is detached from the backbone, so only the text loss trains the backbone.
- The head reads the last decoder layer's output before the final norm, as at inference.
- During training only, the head's input gets Gaussian noise of 1% of its norm
  (`--hidden_noise`).
- The loss isn't divided by the accumulation steps, so gradients add up over them. The
  logged `loss` is about `gradient_accumulation_steps` × (`lm_loss` + `fm_loss`).
- Stay on `transformers` 4.57.x and DeepSpeed 0.18.9. A checkpoint saved on `transformers`
  5.x can't be loaded on 4.57, and DeepSpeed 0.19 changed how it casts to bf16.

## Tests

```bash
pytest tests/test_train.py                                    # tiny random model, no GPU
LIME_CHECKPOINT=weights/lime_v1 pytest tests/test_integration.py
```

The second also checks, on the released weights, that training sees the same tokens and
hidden states as inference.

## Layout

| Path | What it is |
|---|---|
| `train/__main__.py` | entry point: loads the base model, builds the head, trains |
| `train/arguments.py` | the settings and their defaults |
| `train/dataset.py` | the training file, per-intent samples, batching |
| `train/model.py` | the backbone and head as one module, with the joint loss |
| `train/trainer.py` | `Trainer` with per-loss logging and loadable checkpoints |
| `train/zero3.json` | the DeepSpeed config |
