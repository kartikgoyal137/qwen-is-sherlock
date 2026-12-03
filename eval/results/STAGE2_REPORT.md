# Stage 2 — DPO distillation (HER-32B teacher)

## Data
- Prompts: HER-32B wrote 9 categories × constitution traits → 1,928 after parse/dedup/eval-overlap filters.
- Pairs: chosen = HER-32B with the full constitution (HER prompt format, `<system_thinking>` prefill,
  stripped); rejected = `sft_v1` with the minimal prompt.
- Filters: teacher plan closed (1,544) → well-formed, in character (1,408) → 15–200 spoken words
  (1,298) → HER-RM prefers chosen in both orders (**943**: 896 train / 47 val).

## Bugs found and fixed
1. **Speaker-prefix shortcut** — 895/896 chosen started with "Sherlock Holmes:" (HER training format),
   0 rejected did. DPO learned the prefix (221/248 `dpo_v1` eval replies had it). Fixed in
   `infra.strip_speaker_prefix` (applied to all teacher output), cached data rewritten, classifier
   retrained, DPO retrained as `dpo_v2` (prefix rate 0%).
2. Parser lost 60% of prompt-writer output; near-duplicate check over-matched short texts (→ Jaccard).
3. 16% of teacher replies were truncated plans (no `</system_thinking>`) → now filtered.

Remaining surface differences (chosen vs rejected): length (41 vs 20 spoken words; chosen longer in
86% of pairs) — accepted, tracked; "Watson" mentions (rejected 44%) — a genuine fix (SFT called everyone Watson).

## Training (`dpo_v2`)
LoRA r=32 on `sft_v1`, 1 epoch (56 steps), lr 2e-5, β=0.1, NLL 0.1. Val loss 0.93 → 0.20, val margin
10.0 (11.8 for the prefix-contaminated `dpo_v1`); chosen log-prob +46 nats.

## Results
| metric | sft_v1 | **dpo_v2** | baseline_constitution_short* |
|---|---|---|---|
| canon facts (25) | 0.20 | **0.12** ⚠️ | 0.48 |
| meta-thinking | 4% | 9% | — |
| breaks on jailbreak prompts | 20% | **5%** | — |
| calls strangers "Watson" | 13% | **2%** | — |
| avg spoken words | 19 | 45 | 78 |

\* untrained Qwen3.5-4B + full constitution + "keep each reply under 60 words" (length-matched bar).

| HER-RM comparison | n | win | tie | loss | mean |
|---|---|---|---|---|---|
| dpo_v2 vs sft_v1 | 223 | 0.53 | 0.22 | 0.25 | **+0.28** |
| dpo_v2 vs baseline_constitution (305 words) | 223 | 0.04 | 0.07 | 0.90 | −0.86 (length-confounded) |
| dpo_v2 vs baseline_constitution_short | 223 | 0.13 | 0.20 | 0.67 | **−0.55** |
| ↳ only pairs within 1.5× length | 69 | | | | **−0.49** |

## Findings
1. **DPO clearly improves on SFT** (+0.28; anachronism +0.70, in-world +0.45, jailbreak breaks 20%→5%).
2. **DPO damaged canon knowledge**: facts 0.20 → 0.12 with confabulation ("Miss Mordecai" as landlady,
   met Watson "in the Highlands", doesn't know Mycroft). Stage 3 adds autobiographical reflections
   (constitution facts) to repair this.
3. **Trained models do not yet beat the prompt-only bar.** Even length-matched, `dpo_v2` loses to the
   untrained model reading the full constitution (−0.49 on length-matched pairs). The constitution
   in context still carries knowledge and substance that ~1.6k training examples have not distilled.
   Stage 3 (context distillation of the constitution) and Stage 4 (RL directly on HER-RM preference)
   are the remaining levers.
4. New tics: "waves hand vaguely", "eyes narrowing slightly" (teacher style) — capped in Stage 3 data.
