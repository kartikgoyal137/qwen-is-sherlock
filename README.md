# qwen-is-sherlock

Character post-training of **Qwen3.5-4B** into **Sherlock Holmes**, with a four-stage pipeline
(SFT → DPO → introspective SFT → GRPO) run on [Modal](https://modal.com), and a local chat website.

Results: [REPORT.md](REPORT.md). Per-stage details: [eval/results/](eval/results/).

## Pipeline

| Stage | What | Code |
|---|---|---|
| 0 | Character constitution, 248-item eval set, HER-RM-32B pairwise judge, baselines | `character/`, `eval/`, `pipeline/modal_eval.py` |
| 1 | LoRA SFT on 691 Holmes lines from the HER/CoSER literary dataset | `scripts/`, `pipeline/modal_sft.py` |
| 2 | DPO distillation: HER-32B (teacher, full constitution) vs student | `pipeline/stage2_dpo.py` |
| 3 | Introspective SFT: reflections + self-chats generated with the constitution, trained without it | `pipeline/stage3_introspection.py` |
| 4 | Iterative GRPO: HER-RM + "who said it" classifier + verifiable rewards, KL to Stage 3 | `pipeline/stage4_grpo.py` |

Shared Modal infrastructure (images, volumes, vLLM generation, judge): `pipeline/infra.py`.

## Setup

```bash
python -m venv venv && venv/bin/pip install modal fastapi uvicorn
venv/bin/modal setup
```

Data: download `ChengyuDu0123/HER-Dataset` (`HER_dataset_full_info.jsonl`) to `data/raw/her/` and the
Sherlock Holmes canon to `data/raw/canon/`. Processed training/eval data is included in `data/processed/`.

## Run

```bash
python scripts/extract_pair.py data/raw/her/HER_dataset_full_info.jsonl data/processed/holmes_watson
python scripts/build_pair_sft.py data/processed/holmes_watson
python eval/build_prompts.py

modal run pipeline/modal_eval.py --mode generate --run-name baseline_minimal --prompt-variant minimal
modal run pipeline/modal_sft.py --mode train --run-name sft_v1
modal run pipeline/stage2_dpo.py --mode prompts      # then responses, filter, train
modal run pipeline/stage3_introspection.py --mode generate   # then build; train with modal_sft.py
modal run pipeline/stage4_grpo.py --mode contexts    # then classifier, train --rounds 8
modal run pipeline/modal_eval.py --mode compare --run-a <run> --run-b <run>
modal run pipeline/drift_test.py --models a=/ckpt/...,b=/ckpt/...
```

## Chat website

The page and server run locally; replies come from a Modal GPU function.

```bash
modal deploy pipeline/chat_app.py
python web/server.py        # http://127.0.0.1:8000  (?mode=final or ?mode=base)
```

## Credits

HER dataset, HER-32B and HER-RM-32B: Du et al., *HER: Human-like Reasoning and Reinforcement Learning
for LLM Role-playing* (2026). Method after *Open Character Training* (Maiya et al., 2025).
Sherlock Holmes stories by Arthur Conan Doyle (public domain).
