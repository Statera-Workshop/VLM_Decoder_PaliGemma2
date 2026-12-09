# Third-party code, weights and data

No third-party source code is copied into this repository. The model is loaded with **transformers 5.22**
(Apache-2.0) and adapted with **PEFT** (Apache-2.0); the scripts in `code/` call them unchanged.

| Component | Source | Licence |
| --- | --- | --- |
| Model implementation, processor | huggingface/transformers 5.22 | Apache-2.0 (`licenses/transformers_LICENSE.txt`) |
| LoRA | huggingface/peft | Apache-2.0 (`licenses/peft_LICENSE.txt`) |
| Base model weights | `google/paligemma2-3b-pt-224` (gated) | Gemma Terms of Use (`licenses/GEMMA_NOTICE.txt`) |

**Data.** SoC-VQA is generated locally by `code/synthworld.py`; nothing is downloaded or redistributed.

**Weights.** The released files are Model Derivatives of Gemma.
Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms.
Use of the released weights is subject to the use restrictions of the Gemma Terms of Use (Section 3.2) and the
Gemma Prohibited Use Policy; recipients who redistribute them must pass these on together with a copy of the terms.
