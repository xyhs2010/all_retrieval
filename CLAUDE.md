# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository overview

This repo has two parts:

1. A minimal Python + C++/CUDA extension skeleton (`csrc/`, `src/all_retrieval/`, `tests/`, `CMakeLists.txt`, `pyproject.toml`).
2. A large experimental research workspace under `exam/` for analyzing Qwen3.5-35B-A3B MoE retrieval/FFN behavior on `data/` (a symlink to `/root/autodl-tmp/data`). Most active work is under `exam/fitlog/`.

The repo uses the interpreter at `.venv/bin/python`. Heavy experiment artifacts, model data, and local Claude settings are gitignored.

## Commands

Build/install the extension (editable; auto rebuilds C++/CUDA changes on import):

```bash
.venv/bin/python -m pip install -e .
```

Override CUDA architecture (default is 86 / RTX 3090):

```bash
.venv/bin/python -m pip install -e . --no-build-isolation \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89
```

Run the smoke test:

```bash
.venv/bin/python tests/test_ops.py
```

Run experiment scripts directly, e.g.:

```bash
.venv/bin/python exam/fitlog/exam4.py --help
.venv/bin/python exam/fitlog/eval_checkpoints.py --sample7 --val8 --ckpt <checkpoint_dir>
```

`exam/log` and `data/log` were renamed to `exam/fitlog` and `data/fitlog`; all scripts use the new paths.

## C++/CUDA extension

- `csrc/ops.h` stays lightweight (only `ATen/core/Tensor.h`) because it is included by `ops.cu`; including `torch/extension.h` in nvcc is very slow.
- `ops.cpp` does shape/dtype/device validation and CPU/CUDA dispatch.
- `ops.cu` implements kernels with `AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, ...)`, makes inputs contiguous, and launches on the current CUDA stream with `C10_CUDA_KERNEL_LAUNCH_CHECK`.
- `bindings.cpp` exposes the pybind module `_C`; `src/all_retrieval/__init__.py` is the thin Python wrapper.
- `CMakeLists.txt` locates PyTorch via the active Python interpreter and pybind11 via `python -m pybind11 --cmakedir`.

## Research experiments (`exam/`)

`exam/plan.md` maps each subdirectory to its experiment track. Each track has an `exam.md` describing numbered experiments (`exam0`, `exam1`, ...); scripts, logs, and result JSONs live beside it. Common tracks:

- `exam/moe_as_ivf`, `exam/one_layer_sparse_loss`, `exam/ivf_inference`, `exam/lm_linear`, `exam/tune`, `exam/softmax`, `exam/grad` — earlier tracks on layer-39 MoE/FFN/retrieval behavior.
- `exam/fitlog/` — current track: approximating `log(gate_proj·x)` with a linear `gate_proj1·x + bias`, sparse FFN replacement, and finetuning (exam0–exam7, exam40).

### fitlog data conventions

- Model: `data/model/Qwen3.5-35B-A3B` (~72GB bf16); layer 39 FFN weights are read via safetensors index (`model.language_model.layers.39.mlp.*`).
- Layer 39 is `full_attention`; layer 38/37/36 are linear attention (full attention layers are indices 3, 7, ..., 39).
- `data/text/tokens*.npy` hold 4096-token samples. Extensions: `tokens135`, `tokens199`, `tokens327`, `tokens455`, `tokens738`; `tokens_val8.npy` is a separate 8-sample validation set. Sample 7 is the held-out validation sample; val9 = sample 7 + the 8 validation samples.
- Precomputed teacher/input caches live under `data/fitlog/exam0`, `exam2`, `exam4/cache`, and `exam40`: e.g. layer-39 inputs `x_layer39_*.npy`, h_mid caches, layer-38 `h_in38_*` / `z39_*`, and normal final hidden `z_more128b.npy`.
- `data/fitlog/exam0_all/gate1_proj.npy` + `bias.npy` are the fitted layer-39 exam0 params; `data/fitlog/exam4/layer_38/` holds layer-38 equivalents. `data/fitlog/exam40/layer_XX/{a0,bias,scale}.npy` hold the analytic per-layer init for the 40-layer pipeline.

### fitlog model/experiment code

- `exam/fitlog/exam0_all.py` — GPU all-neuron weighted ridge/prior fit of `log(a)`; exports `fit_batch`, reused by layer-38 fitting. Prior regularization shrinks `w` toward local linearization `w0 = g/a0`; numerical safeguards (centered Gram, symmetrization, ridge floor) are required for low-activation neurons.
- `exam/fitlog/exam1.py` — sparse FFN `exp(w)` top1% + closed-form global scale + diff ridge fit; evaluation uses `exam/softmax/exam0_eval.py`'s `eval_hidden` / cached sample0.
- `exam/fitlog/exam2.py`, `exam2_aux.py`, `exam2_capture_h.py` — single-layer layer-39 sparse FFN finetune of `s_gate/s_router/bias/scale`, with CE/KL, EMA, wd, cosine, checkpoint/resume and optional extra val8. `exam2.py` is the plain CE version; `exam2_aux.py` adds KD/aux loss.
- `exam/fitlog/exam3.py` — per-expert rank-1 correction (`up_c/down_c`) init from diff, then joint CE finetune.
- `exam/fitlog/exam4.py` — main suffix training framework for replacing layers 38+39 (or a layer range) with sparse FFN. Supports `--scheme A/B`, `--softmax-topk`, router-weight training, LoRA (`--lora-r`), `--init38`, `--init-state`, `--seq-len`, `--train-eval-n`, `--select-top1`, checkpoint save/load, CE+KD, and train/val9 evaluation. It loads cached layer-38 inputs and runs layer 38 (linear attention) + layer 39 (`self_attn` full attention) with gradient checkpointing.
- `exam/fitlog/exam5` / `exam6` functionality is implemented as flags in `exam4.py` (`--train-router`, `--lora-r`, etc.), not separate scripts. Wrapper scripts used for sweeps were temporary.
- `exam/fitlog/exam7.py` — layer-39 single-layer fast token-level finetune with `--softmax-all` or `--softmax-topk` (selected top1% by logit) weight modes, scale reinit, router/LoRA, KD, and val9/train_sub metrics.
- `exam/fitlog/exam40_prep.py`, `exam40_capture_z.py`, `exam40.py` — 40-layer full-model pipeline targeting a 96GB GPU: prep analytic `a0/bias/scale` per layer, capture normal final hidden z for teacher KD, and generalized layer-loop sparse training with per-layer checkpointing and train/val evaluation.
- Evaluation helpers: `eval_checkpoints.py` (sample7 + val8 top1/mean/soft for exam2/3/4 checkpoints, optional normal baseline), `eval_scale_sweep.py` (scale sweep on a checkpoint).

### Practical conventions

- Model weights/teachers are frozen; training scripts use `torch.no_grad()`/`inference_mode` for eval and set `model.config._experts_implementation = "eager"` and `use_kernels=False` when loading the HF model.
- Sparse FFN logits use `s_gate * gate_proj1·x + s_router * router_weight_broadcast·x + bias`; top1% selection is `round(256*512*0.01)` (or configured `--top-pct`). `exp(w)` weights include a closed-form scale; softmax-topk weights require reinitializing scale on the training data.
- Validation splits are kept fixed: sample 7 plus 8 unseen samples (`tokens_val8`), reported as val9; train subset metrics use fixed training samples for monitoring train performance.
- Long runs are usually launched in the background with logs in `exam/fitlog/` and result JSONs copied per tag; checkpoints are saved under `data/fitlog/...`. `data/` is writable via the absolute symlink target `/root/autodl-tmp/data` (allowed in `.claude/settings.local.json`).
