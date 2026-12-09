# VLM_Decoder_PaliGemma2

**PaliGemma 2 3B (224) fine-tuned on synthetic VQA - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). VLM repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Architecture

Prefix-LM decoder: SigLIP-So400m vision encoder, linear projector, Gemma 2 2B language decoder (`PaliGemmaForConditionalGeneration`, gated checkpoint `google/paligemma2-3b-pt-224`). Image and prompt tokens attend bidirectionally; the answer is passed as the processor's `suffix` and decoded causally.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**SoC-VQA** (generated, `code/synthworld.py`): 384 x 384 Level-1 scenes, 7 question families with exact answers (count, exist, color, shape - non-relational; left/right, nearest, farthest - relational), one-word answers, exact match after lower-casing. Train: 10,000 scenes x 7 questions sampled on the fly; test: 200 unseen scenes x 7 = 1,400 questions (the first 280 every 100 steps, all 1,400 at the budgets). Training: `code/train_vqa.py`, effective batch 8, AdamW (wd 0), 100 warm-up steps then constant LR (LoRA 2e-4, full 2e-5), grad-norm clip 1.0, 3,000 steps; the 1,000-step budget is the checkpoint of the same run. Generation stops at the end-of-turn token used in training.

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results (SoC-VQA, mean of seeds; range in brackets)

| Model | Fine-tuning | Seeds | Zero-shot (step 0) | Exact match, 1,000 steps | Exact match, 3,000 steps (range) | Relational | Non-relational | Delta (3,000 - zero-shot) | Peak on the 280-question curve (step) | Drop after peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PaliGemma 2 3B | LoRA r=16 (language model), base bf16 | 3 | 0.425 | 0.740 (0.124) | 0.820 (0.026) | 0.683 | 0.923 | +0.395 | 0.873 (2000) | 0.046 |

Exact match per question family at 3,000 steps:

| Model | count | exist | color | shape | leftright | nearest | farthest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PaliGemma 2 3B | 0.933 | 0.967 | 0.885 | 0.907 | 0.898 | 0.568 | 0.583 |

**Finding.** PaliGemma 2 3B: zero-shot 0.425 -> 0.820 after 3,000 steps (relational 0.683, non-relational 0.923). Relational questions stay below non-relational ones for every model.

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `paligemma2_3b_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 6.702 | 0.4 | PaliGemma 2 3B pt (gated, Gemma terms): prefix-LM, answer passed as processor `suffix` |

## Weights

Release **v1.0** (3 files, SHA-256 in `SHA256SUMS.txt`): `socvqa_paligemma2_3b_lora_3000_s777.safetensors`, `socvqa_paligemma2_3b_lora_3000_s778.safetensors`, `socvqa_paligemma2_3b_lora_3000_s779.safetensors`. LoRA files hold only the adapter tensors; full fine-tunes hold every parameter (fp32). The base model id, Hub revision and adapter settings are in the safetensors metadata.

```python
from safetensors import safe_open; from safetensors.torch import load_file
f = 'socvqa_paligemma2_3b_lora_3000_s777.safetensors'
meta = safe_open(f, 'pt').metadata()          # base_model, revision, mode, lora_* settings
from transformers import AutoModelForImageTextToText; from peft import LoraConfig, get_peft_model
m = AutoModelForImageTextToText.from_pretrained(meta['base_model'], revision=meta['revision'])
if meta['mode'] == 'lora':
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=meta['lora_target_modules']))
sd = load_file(f); params = dict(m.named_parameters())
assert set(sd) <= set(params); [params[k].data.copy_(v) for k, v in sd.items()]
```

**Licence.** Code and documentation of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). The fine-tuned weights follow the base model's licence (`licenses/MODEL_LICENSES.md`).

**Gemma.** Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms. The released weights are Model Derivatives of Gemma: by downloading or using them you agree to the Gemma Terms of Use (https://ai.google.dev/gemma/terms) and the Gemma Prohibited Use Policy (https://ai.google.dev/gemma/prohibited_use_policy), whose use restrictions (Section 3.2) apply to every recipient. The base model is gated: accept the terms on its Hugging Face page and log in (`hf auth login`) before loading. See `licenses/GEMMA_NOTICE.txt`.

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_hf.py --name paligemma2_3b --model google/paligemma2-3b-pt-224 --mode lora
python code/train_vqa.py --name vqa_paligemma2_3b_s777 --model google/paligemma2-3b-pt-224 --mode lora --seed 777 --steps 3000 --short 1000
```
Exact settings of every run: `results/runs/<run>/run_meta.json`.
