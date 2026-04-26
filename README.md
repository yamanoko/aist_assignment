# lerobot-augment

GenAug / ROSIE-style **visual data augmentation for [LeRobot v2](https://huggingface.co/docs/lerobot)
datasets**, designed to run on a single 6 GB-VRAM GPU.

Given a LeRobot v2 dataset on disk, this tool:

1. Generates augmentation prompts via a local quantized LLM (Qwen2.5 + llama.cpp).
2. Detects the target object in each video with **GroundingDINO**.
3. Tracks per-frame masks across the video with **SAM2**.
4. Inpaints each frame with **Stable Diffusion** (SD1.5 / SD2 inpainting).
5. Re-encodes the augmented videos and emits a new LeRobot v2 dataset that
   contains the original episodes **plus** the augmented ones. Robot trajectory
   data (state / action / timestamp) is byte-identical to the source — only the
   pixels inside the mask change.

The tool is fully offline at run time (after one-time model download), runs
the same code on Linux and Windows, and ships a low-VRAM profile that works
on a 6 GB GPU.

---

## Status

Initial implementation (v0.1.x). All four pipeline stages are wired with
production model wrappers (Qwen, GroundingDINO, SAM2, SD inpainting) and a
full Fakes-only test suite that runs in ~20 s with no GPU required.

See `.steering/20260426-initial-implementation/tasklist.md` for current
progress and `docs/` for the design.

---

## Documentation

- `docs/product-requirements.md` — what we are building and why.
- `docs/functional-design.md` — components, data model, sequence diagrams.
- `docs/architecture.md` — tech stack, models, VRAM profiles.
- `docs/repository-structure.md` — directory layout.
- `docs/development-guidelines.md` — coding / test / git conventions.
- `docs/glossary.md` — ubiquitous language.

---

## Hardware profiles

The pipeline ships three pre-tuned `vram_profile` settings. Defaults are
applied automatically when you set `vram_profile: <name>` in your config.

| profile | target VRAM | LLM | Seg | Inpaint |
|---|---|---|---|---|
| `low` (default) | ~6 GB | Qwen2.5-3B GGUF Q4 (CPU) | GroundingDINO-tiny + SAM2-tiny | SD 1.5 inpainting + slicing + CPU offload |
| `mid` | 12-16 GB | Qwen2.5-7B GGUF Q4 | GroundingDINO-tiny + SAM2 base+ | SD 2 inpainting + slicing |
| `high` | 24 GB+ | Qwen2.5-7B GGUF Q5 | GroundingDINO + SAM2 large | SD 2 inpainting, full quality |

Stages always load **one model at a time** — Stage 1 (LLM) ends before
Stage 2 (GroundingDINO + SAM2) starts, etc.

---

## Setup

### Prerequisites

- Python 3.10 / 3.11 / 3.12
- For GPU inference: NVIDIA driver supporting CUDA 12.1+
- ~30 GB free disk for downloaded models if you use all three profiles;
  ~7 GB for `low` only.

### 1. Clone and create a venv

#### Linux (Ubuntu 22.04+)

```bash
git clone <REPO_URL> lerobot-augment
cd lerobot-augment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
```

#### Windows 11 (PowerShell)

```powershell
git clone <REPO_URL> lerobot-augment
cd lerobot-augment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip wheel setuptools
```

#### Windows 11 (Git Bash)

```bash
git clone <REPO_URL> lerobot-augment
cd lerobot-augment
python -m venv .venv
source .venv/Scripts/activate
pip install --upgrade pip wheel setuptools
```

### 2. Install the project

```bash
pip install -e ".[dev]"     # core + dev tools (no torch, no diffusers)
pip install -e ".[ml]"      # heavy ML stack (torch, diffusers, transformers, llama-cpp-python, sam2)
```

The `[ml]` extra leaves the **CUDA wheel choice to you**, so the same
`pyproject.toml` works on CPU-only CI, Linux GPU boxes, and Windows GPU boxes.

#### CUDA-specific wheel notes

- **PyTorch (CUDA 12.1)** — install before `[ml]` if you want GPU:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```
- **llama-cpp-python with CUDA** — needs an env var at install time:
  ```bash
  CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-binary llama-cpp-python
  ```
  On Windows, set the env var with `setx CMAKE_ARGS "-DGGML_CUDA=on"` and reopen
  the shell, or use prebuilt wheels from a third-party index.
- **SAM2** — install from GitHub (the package isn't on PyPI under that name):
  ```bash
  pip install git+https://github.com/facebookresearch/sam2.git
  ```
  On Windows, SAM2's CUDA build expects MSVC + CUDA toolkit. **WSL2 is the
  smoothest path on Windows for SAM2.**

### 3. Run the test suite

This works on any machine with no GPU and no model weights — Fakes are
injected for every model.

```bash
pytest -m "not slow"
```

You should see ~87 tests passing in ~20 s.

### 4. Download models (one-time)

```bash
python scripts/download_models.py --profile low            # ~7 GB
python scripts/download_models.py --profile low --check    # verify presence
```

Pass `--component qwen,sam2` to fetch a subset, or `--profile mid` for the
heavier models.

By default models land in `./models/` (gitignored). Override the destination
in `configs/default.yaml` (`models.qwen.gguf_path`, `models.seg.sam2_ckpt`,
`models.model_dir`) to put them on a different drive.

---

## Usage

### Quick start

```bash
# 1. Edit configs/default.yaml and set:
#       input_dataset_root  -> your LeRobot v2 dataset path
#       output_dataset_root -> where the augmented dataset will be written
#       target_object_text  -> e.g. "white paper cup"
#
# 2. Smoke run on a single episode with a single prompt:
#    (override range.max_episodes and num_prompts on the command line via a
#    second --config layer if you prefer)

python -m lerobot_augment run --config configs/default.yaml
```

### Subcommands

```bash
python -m lerobot_augment prompts  --config configs/default.yaml   # Stage 1 only
python -m lerobot_augment masks    --config configs/default.yaml   # Stage 2 only
python -m lerobot_augment inpaint  --config configs/default.yaml   # Stage 3 only
python -m lerobot_augment assemble --config configs/default.yaml   # Stage 4 only
python -m lerobot_augment run      --config configs/default.yaml   # all four

# Re-runs short-circuit on `work/state.json`. Force regeneration with:
python -m lerobot_augment run --config configs/default.yaml --force
```

### Switching VRAM profiles

```bash
# 12-16 GB GPU
python -m lerobot_augment run \
  --config configs/default.yaml \
  --config configs/profile_mid.yaml

# 24 GB+ GPU
python -m lerobot_augment run \
  --config configs/default.yaml \
  --config configs/profile_high.yaml
```

Later `--config` files override earlier ones.

### Inspect a dataset

```bash
python scripts/inspect_dataset.py --root <dataset_path>
python scripts/inspect_dataset.py --root <dataset_path> --json
```

Prints `info.json` totals, the camera list, the columns of the first episode's
parquet, and (most importantly) cross-checks every `episodes.jsonl` row
against the on-disk parquet + mp4 files.

---

## What lands on disk

```
<output_dataset_root>/
  meta/
    info.json           # totals recomputed from physical files
    episodes.jsonl      # original rows + augmented rows appended
    tasks.jsonl         # original tasks + one new task per augmented episode
  data/chunk-XXX/
    episode_NNNNNN.parquet     # original (copied) and augmented (remapped indices)
  videos/chunk-XXX/observation.images.<cam>/
    episode_NNNNNN.mp4         # original (copied) and augmented (inpainted)

work/                          # intermediate artifacts (gitignored)
  prompts.json                 # Stage 1 output (human-editable)
  masks/episode_NNNNNN/<cam>/  # Stage 2 per-frame PNGs
  inpainted_videos/.../*.mp4   # Stage 3 outputs
  skipped.jsonl                # episodes Stage 2 couldn't segment
  state.json                   # which stages completed
  run.jsonl                    # structured log
```

---

## Verification (per acceptance criteria)

- **AC-08**: `pytest -m "not slow"` runs the full Stage 1→4 pipeline against a
  synthetic dataset using Fake models. **No GPU required.**
- **AC-09**: `python scripts/download_models.py --profile low --check` prints
  presence of every weight file.
- **AC-10**: `python scripts/inspect_dataset.py --root <output>` cross-checks
  parquet + mp4 + meta totals.
- **AC-13**: No personal absolute paths in the repo. Verify with:
  ```bash
  rg -n -i "C:\\\\Users\\\\|/home/[a-z]+/" -g '!work/' -g '!models/' -g '!.git/'
  ```

---

## Troubleshooting

- **`CUDA out of memory` during Stage 3**
  Switch to `vram_profile: low` (or override `inpaint.enable_model_cpu_offload: true`).
  The pipeline auto-degrades on the first OOM (force CPU offload + slicing) and
  skips a single frame on the second; if it still OOMs, lower
  `inpaint.resolution` (e.g. to 384) or `inpaint.num_inference_steps`.

- **GroundingDINO returns no bbox for many episodes**
  Lower `models.seg.box_thr` (default 0.30) and `models.seg.text_thr` (default
  0.25). Or refine `target_object_text` (e.g. `"white paper cup on the table"`).

- **`llama-cpp-python` install fails on Windows**
  Use a prebuilt wheel from `https://abetlen.github.io/llama-cpp-python/whl/`
  matching your Python and CUDA versions, or run inside WSL2.

- **`sam2` install fails on Windows**
  Use WSL2. The `sam2` package's CUDA components don't build cleanly with MSVC
  out-of-the-box.

- **First run downloads many GBs**
  HuggingFace is fetching SD inpainting (~5 GB) and GroundingDINO-tiny
  (~700 MB) on first use. Pre-fetch with `scripts/download_models.py` and set
  `HF_HUB_OFFLINE=1` for fully offline runs afterwards.

---

## Licenses

- This project: **Apache-2.0** (see `LICENSE`).
- **Qwen2.5** weights: see model card on HuggingFace (Qwen License terms).
- **GroundingDINO**: Apache-2.0.
- **SAM2.1**: Apache-2.0.
- **Stable Diffusion 1.5 inpainting**: CreativeML Open RAIL-M (note use
  restrictions before redistributing outputs).
- **Stable Diffusion 2 inpainting**: CreativeML Open RAIL++-M.
- **LeRobot datasets**: each dataset has its own license; this tool does not
  redistribute source datasets.

You are responsible for complying with each model's license when running the
pipeline and when distributing the resulting augmented dataset.
