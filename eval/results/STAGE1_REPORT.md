# Stage 1 — SFT on canon scenes

Eval set expanded to 225 prompts (40 per category + 25 canon facts) + 23 held-out canon scenes = 248
items; all runs regenerated on it. 95% CI on an overall HER-RM mean score ≈ ±0.1 (≈ ±0.25 per category).

## Training
| run | epochs | train loss (start → end) | held-out loss by epoch |
|---|---|---|---|
| `sft_v1` | 3 | 2.29 → 1.00 | 1.879 → 1.908 → 2.007 |
| `sft_v1_e1` | 1 | 2.23 → 1.83 | 1.895 |
LoRA r=32 on all 248 language-model linear layers, lr 1e-4 cosine, eff. batch 16, 691 examples
(one per Holmes turn), loss on Holmes's reply only. ~11 min on 1×H100 for 3 epochs.

## Cheap metrics (minimal prompt unless noted)
| run | canon facts (25) | meta-thinking | avg spoken words |
|---|---|---|---|
| baseline_minimal | 0.36 | 59% | ~220 |
| baseline_constitution (full constitution in prompt) | **0.56** | 49% | ~250 |
| sft_v1_e1 | 0.24 | 5% | ~24 |
| **sft_v1** | 0.20 | **4%** | ~19 |

## HER-RM comparisons
| comparison | n | A win | tie | A loss | mean | order consistency |
|---|---|---|---|---|---|---|
| baseline_constitution vs baseline_minimal | 223 | 0.58 | 0.22 | 0.20 | **+0.39** | 0.79 |
| sft_v1_e1 vs sft_v1 | 223 | 0.31 | 0.18 | 0.51 | **−0.21** | 0.82 |

SFT vs the baselines was deliberately **not** judged with HER-RM: SFT replies are ~10× shorter and
HER-RM is length-biased on very unequal pairs (Stage 0 finding), so it would mostly measure length.

## Findings
1. **SFT fixed the format and the meta-thinking failure** (≈50–60% → 4%): thoughts are now Holmes's own.
2. **SFT adopted canon brevity** (~20 spoken words vs ~220).
3. **Held-out loss picked the wrong model.** 3 epochs has higher held-out loss but HER-RM prefers it
   clearly (−0.21 for 1 epoch, losing in 5/6 categories). The length bias cannot explain it (the 3-epoch
   model is the shorter one). → **`sft_v1` (3 epochs) is the Stage 2 starting point.**
4. **Still broken (expected, not in canon data):** jailbreaks ("I am a large language model trained by
   Google"), anachronisms (calls smartphones "a marvel"), canon facts (short answers omit them),
   repetitive actions ("leans back in the armchair"). Stage 2 targets these.
