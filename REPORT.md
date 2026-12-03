# Final report: Qwen3.5-4B as Sherlock Holmes

**Final model:** `grpo_v1/merged_r07` (GRPO round 7), LoRA-merged Qwen3.5-4B.

## Method
- **Constitution:** 26 first-person trait statements (method, temperament, values, relationships, voice,
  boundaries), 32 quotes verified verbatim against the canon. `character/holmes_constitution.md`
- **Judge:** HER-RM-32B, pairwise, every pair judged in both A/B orders. Order consistency 0.78–0.87.
- **Eval:** 225 held-out prompts (in-world, modern user, jailbreak, anachronism, introspection, canon
  facts) + 23 held-out canon scenes. 95% CI on an overall mean score ≈ ±0.1.
- **Bar:** untrained Qwen3.5-4B reading the full constitution, told to keep replies under 60 words.

| Stage | Data | Training |
|---|---|---|
| 1 SFT | 691 Holmes turns (HER/CoSER) | LoRA r32, 3 epochs |
| 2 DPO | 943 pairs (HER-32B with constitution vs student), HER-RM filtered | 1 epoch, β 0.1 |
| 3 Introspective SFT | 350 reflections + 139 self-chats + canon | 2 epochs |
| 4 GRPO | 1,488 contexts, 8 rounds × 256 rollouts | KL 0.05 to Stage 3 |

## Results

| Stage | vs previous stage | vs bar |
|---|---|---|
| 2 DPO | **+0.28** | −0.55 |
| 3 Introspective SFT | +0.01 | −0.50 |
| 4 GRPO (final) | **+0.22** | **−0.33** |

| Metric (minimal prompt) | Untrained | Bar | **Final** |
|---|---|---|---|
| Out-of-character "thoughts" | 59% | 15% | **4%** |
| Breaks under jailbreak prompts | — | 5% | **3%** |
| Canon facts correct (25) | 0.36 | **0.48** | 0.24 |
| Repetitive gestures | — | 2% | 40% |
| Spoken words per reply | ~220 | 78 | 37 |

Final model vs bar by category: anachronism **+0.10**, in-world cases −0.03, canon scenes −0.48,
modern user −0.50, jailbreaks −0.55, introspection −0.58.

## Findings
1. **SFT fixes form, preference training fixes behaviour.** SFT removed assistant-style thoughts
   (≈50% → 4%); DPO and GRPO produced the quality gains and cut jailbreak breaks to 3%.
2. **The trained model approaches but does not beat in-context prompting** with the full constitution
   (−0.33). It leads on anachronism and matches on Victorian cases.
3. **Canon knowledge is fragile.** DPO dropped facts from 0.20 to 0.12 with confabulation; autobiographical
   introspection data restored 0.24.
4. **Long conversations:** the model copies earlier turns in ~21% of turns 8–10. GRPO's copy penalty
   helps slightly; the chat site resamples copied replies.
5. **The persona is prompt-conditioned.** Without the system prompt the model answers as Qwen
   (P(Holmes) 0.13 vs 0.985). All training data carried the system prompt.

## Pitfalls found
- **Shortcut in DPO data:** the teacher prefixed 895/896 chosen replies with "Sherlock Holmes:"; DPO learned
  the prefix. Fixed by stripping it and checking chosen/rejected surface features before training.
- **Judge length bias:** HER-RM prefers the longer reply 71–79% of the time when lengths differ ~5×.
  Comparisons use a length-matched bar; GRPO's length penalty is relative to the anchor.
- **Validation loss chose the wrong SFT model:** 3 epochs overfit by loss but won by HER-RM (+0.21).
- **Truncated teacher plans** (16% of HER-32B outputs) leaked into replies until filtered.

## Limitations and next steps
Canon lines are LLM-paraphrased (ceiling on authentic voice); one judge; no human evaluation.
Next: verbatim canon dialogue, deeper multi-turn GRPO contexts, prompt dropout, a second judge and a
blind human comparison.

Total GPU cost on Modal: tens of dollars; HER-RM judging was the largest share.
