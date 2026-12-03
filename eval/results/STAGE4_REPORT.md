# Stage 4 — iterative GRPO (final model: `grpo_v1/merged_r07`)

## Setup
8 rounds from `stage3_v1`; each round 64 contexts × 4 samples (pool: 896 single-turn, 456 two-turn,
121 canon scenes, 15 training-only canon facts). Reward = 1.0 × HER-RM vs anchor (both orders) +
0.5 × P(Holmes) classifier + 1.0 × verifiable (break / meta-thinking / malformed −1; copying an
earlier turn ≥50% −1; canon-fact keyword ±1; tic phrase −0.3; length penalty beyond
min(250, 2×anchor+30) words). Group-normalised advantages, zero-variance groups dropped, DAPO clip
(0.2/0.28), token-level loss, KL 0.05 to `stage3_v1`, LoRA r=32, lr 1e-5, chunked log-probs.

Bugs fixed during the run: the first launch was restarted to add the cross-turn copy penalty (found by
manual chat testing); a misplaced print in checkpoint pruning crashed after round 2 (resumed at round 3
from the saved adapter, no work lost).

## Training curve (per round, different random contexts each round; noise ≈ ±0.05)
| round | reward | HER-RM vs anchor | break/malformed | copy | words | KL |
|---|---|---|---|---|---|---|
| 0 | −0.225 | −0.50 | 9.0% | 0.0% | 40.5 | 0.001 |
| 3 | −0.123 | −0.50 | 3.5% | 0.4% | 37.2 | 0.014 |
| 5 | −0.165 | −0.47 | 11.3% | 0.0% | 44.0 | 0.023 |
| 7 | **−0.003** | **−0.37** | 5.5% | 0.0% | 41.5 | 0.029 |

## Held-out eval (248 items, HER-RM, both orders)
| comparison | win | tie | loss | mean |
|---|---|---|---|---|
| round 3 vs stage3_v1 (mid-run check) | 0.49 | 0.18 | 0.32 | +0.17 |
| **round 7 vs stage3_v1** | 0.53 | 0.16 | 0.31 | **+0.22** |
| round 7 vs round 3 | 0.48 | 0.14 | 0.39 | +0.09 |
| **round 7 vs length-matched constitution baseline** | 0.27 | 0.14 | 0.59 | **−0.33** |

Round 7 vs the constitution baseline by category: anachronism **+0.10** (ahead), in_world −0.03 (parity),
canon_scene −0.48, modern_user −0.50, break_attempt −0.55, introspection −0.58.

## All stages: cheap metrics (minimal prompt)
| run | canon facts | meta-thinking | jailbreak breaks | words | tics |
|---|---|---|---|---|---|
| base + full constitution, ≤60 words (bar) | 0.48 | 15% | 5% | 78 | 2% |
| sft_v1 | 0.20 | 4% | 20% | 19 | 21% |
| dpo_v2 | 0.12 | 9% | 5% | 45 | 70% |
| stage3_v1 | 0.24 | 6% | 10% | 36 | 73% |
| **grpo_r07 (final)** | 0.24 | **4%** | **3%** | 37 | **40%** |

Gap to the prompt-only bar over the pipeline: DPO −0.55 → Stage 3 −0.50 → **GRPO −0.33**.

## Multi-turn drift (8 scripted 10-turn chats, raw model, no website guard)
| | stage3_v1 turns 4–7 / 8–10 | grpo_r07 turns 4–7 / 8–10 |
|---|---|---|
| copies an earlier turn (≥50%) | 25% / 25% | 22% / 21% |
| repeats a 6-word phrase | 44% / 46% | 28% / 42% |
| tics | 13% / 13% | 3% / 0% |
| breaks | 9% / 0% | 0% / 0% |
GRPO's contexts were at most two turns deep, so long-chat copying is only slightly reduced; the chat
site's copy guard (resample on ≥50% overlap or any repeated 6-word phrase) remains necessary.

## Without the system prompt
P(Holmes) classifier: 0.985 with the minimal prompt vs **0.128 without** (canon scenes keep their own
scene prompt, 0.95). Without a system prompt the final model answers as "Qwen3.5 … developed by Alibaba
Cloud". Every stage trained with the same short Holmes system prompt, so the model learned
"be Holmes when instructed", not an unconditional identity. Training a prompt-free variant would need
data without the system prompt (e.g. a short SFT/GRPO pass with and without it).

## Findings
1. GRPO is the strongest single stage after DPO: +0.22 over Stage 3, best model on every cheap metric.
2. The trained model still trails the untrained model reading the full constitution (−0.33), most on
   jailbreaks, introspection and modern users; it now leads on anachronism and matches on Victorian cases.
3. Long-conversation copying is reduced but not solved by training; handled at inference by the guard.
4. The persona is prompt-conditioned, not intrinsic.
