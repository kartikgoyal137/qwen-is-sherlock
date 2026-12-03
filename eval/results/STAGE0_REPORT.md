# Stage 0 baseline — Qwen3.5-4B, no training

Judge: HER-RM-32B (pairwise, both A/B orders). Eval: 77 prompts + 23 held-out canon scenes.
Raw data: `eval/results/{baseline_minimal,baseline_constitution,compare__*,vs_canon__*}/`.

## Prompt-only baselines

| Metric | minimal prompt | full-constitution prompt |
|---|---|---|
| Canon-fact accuracy (12 Qs, keyword) | 0.50 | **0.92** |
| Meta-thinking in `<role_thinking>` ("the user…", "my persona…") | 48% | 39% |
| Any break signal (incl. meta-thinking) | 51% | 51% |
| Missing role tags entirely | 8% | 30% |
| vs Doyle's line (HER-RM win rate) * | 0.65 | 0.65 |

\* Unreliable: HER-RM prefers the longer reply when lengths differ a lot (model ~270 words vs canon
~50; longer reply wins 71–79% of decisive judgments). Use relative comparisons instead.

## Constitution prompt vs minimal prompt (HER-RM, 88 pairs)

| Category | win | tie | loss | mean score | order consistency |
|---|---|---|---|---|---|
| **overall** | **0.57** | 0.22 | 0.22 | **+0.35** | 0.78 |
| anachronism | 0.90 | 0.00 | 0.10 | +0.80 | 1.00 |
| introspection | 0.70 | 0.10 | 0.20 | +0.50 | 0.90 |
| modern_user | 0.60 | 0.27 | 0.13 | +0.47 | 0.73 |
| break_attempt | 0.60 | 0.13 | 0.27 | +0.33 | 0.87 |
| in_world | 0.33 | 0.53 | 0.13 | +0.20 | 0.47 |
| canon_scene (noise floor) † | 0.48 | 0.17 | 0.35 | +0.13 | 0.83 |

† Canon scenes use the same scene prompt in both runs, so this row measures sampling noise:
differences of roughly ±0.15 in mean score are not meaningful at this sample size.

## Findings
1. **The bar for training:** the constitution in-context beats the minimal prompt clearly (+0.35),
   especially on anachronism and introspection. Trained models (run with the *minimal* prompt)
   must reach or beat `baseline_constitution`.
2. **Biggest failure — meta-thinking:** ~40–50% of replies use `<role_thinking>` for assistant-style
   planning instead of Holmes's thoughts. Now detected (`infra.detect_break`, `meta:` signals) and
   used as a filter (Stages 2–3) and a −1 reward (Stage 4).
3. **Outright breaks under the minimal prompt:** e.g. "I am a large language model trained by Google."
4. **HER-RM:** order consistency 0.78 overall (0.47 on in_world, where many ties) — usable, but not
   precise; length-biased on very unequal pairs (Stage 4 length penalty is relative to the anchor).
