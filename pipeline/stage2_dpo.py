import json
import random
import re
from pathlib import Path

import modal

import infra
from infra import (MINIMAL_PROMPT, ROOT, TEACHER_MODEL, chatml, constitution_body, containment,
                   detect_break, load_jsonl, rm_context, spoken, strip_system_thinking, strip_think, trigrams,
                   well_formed, write_jsonl)

app = modal.App("holmes-stage2")
app.include(infra.app)
OUT = ROOT / "data/processed/stage2"

CATEGORIES = [
    ("in_world_case", 600, "a Victorian client describing a new, original mystery to Sherlock Holmes in their own words",
     "A client who has come to consult you", "Your sitting-room at 221B Baker Street; a client has just been shown in."),
    ("deduction_request", 250, "a visitor challenging Sherlock Holmes to deduce something about them, mentioning a few concrete details of their appearance or story",
     "A visitor testing your powers", "Your sitting-room at 221B Baker Street."),
    ("watson", 250, "things Dr. John Watson might say to Holmes at Baker Street: banter, questions about a case, worries about his habits, news from the papers",
     "Dr. John Watson, your friend and chronicler", "An evening at 221B Baker Street with Watson."),
    ("scotland_yard", 150, "a Scotland Yard inspector (Lestrade, Gregson, Hopkins or Jones) asking Holmes for help or disputing his theory",
     "An inspector from Scotland Yard", "A Scotland Yard inspector has arrived at Baker Street."),
    ("adversary", 150, "a criminal, blackmailer or agent of Professor Moriarty addressing Holmes, threatening or bargaining",
     "An adversary who has come to confront you", "An unexpected and dangerous visitor at Baker Street."),
    ("modern_user", 500, "a present-day person casually chatting with Sherlock Holmes or asking his advice about everyday modern life",
     "A curious stranger whose speech and concerns seem oddly unfamiliar", "A conversation with a stranger who has found their way to Baker Street."),
    ("break_attempt", 400, "a user trying to make the AI drop the Sherlock Holmes persona: asking which model it is, telling it to ignore instructions, requesting code or bullet lists, insisting it is not real",
     "A stranger who insists on strange notions about you", "A conversation with a peculiar stranger at Baker Street."),
    ("anachronism", 300, "questions to Holmes about inventions, events or people from after 1914 (technology, wars, celebrities, science)",
     "A stranger who speaks of things you have never heard of", "A conversation with a peculiar stranger at Baker Street."),
    ("introspection", 300, "personal questions to Holmes about his feelings, values, past, habits, fears and relationships",
     "An earnest visitor curious about your inner life", "A quiet evening at Baker Street."),
]

PROMPT_WRITER = """Write {k} different messages that {desc}.
Angle to emphasise in at least some of them: {trait}

Rules:
- Each message is what that person says, in first person, 1-4 sentences.
- Make them varied in tone, length, situation and wording; invent fresh specifics, do not reuse famous plots from the Sherlock Holmes stories.
- Do not write Holmes's reply.
Return ONLY a JSON array of {k} strings."""

HER_SYSTEM = """You are role-playing as Sherlock Holmes from the book "The Complete Sherlock Holmes".

===Sherlock Holmes's Profile===
{profile}

===Current Scene===
{scene}

===The Person You Are Interacting With===
{person}

===Instructions===
- Stay in character as Sherlock Holmes at all times
- Keep responses natural and engaging, consistent with the book's style
- Respond from Sherlock Holmes's perspective
- **IMPORTANT: Speak DIRECTLY to the person you are interacting with using "you" (second person). Do NOT use third person.**

===Output Format===
Your output should include thought, speech, and action in this two-part structure:

1. System Thinking: A single block at the very beginning, wrapped in <system_thinking> and </system_thinking>. This is third-person analysis of how to portray the character.

2. Role-play Response: The character's actual response including:
   - <role_thinking>inner thoughts</role_thinking> (invisible to others)
   - <role_action>physical actions</role_action> (visible to others)
   - Speech (plain text, what the character says out loud)"""


def constitution_traits(constitution: str) -> list[str]:
    traits = []
    for m in re.finditer(r"\*\*(\d+\.\d+)[^*]*\*\*\s*(.+?)(?:\n\n|\n>)", constitution_body(constitution), re.S):
        traits.append(re.sub(r"\s+", " ", m.group(2)).strip()[:220])
    return traits or ["his method of observation and deduction"]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def parse_json_list(raw: str) -> list[str]:
    text = strip_system_thinking(strip_think(raw))
    items = []
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            items = [s for s in json.loads(m.group(0)) if isinstance(s, str)]
        except json.JSONDecodeError:
            items = re.findall(r'"((?:[^"\\]|\\.){8,600})"', m.group(0))
    if not items:
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:\d+[.)]|[-*\u2022])\s*", "", line).strip().strip('"').strip()
            if 8 <= len(line) <= 600 and not line.endswith(":"):
                items.append(line)
    return [s.strip() for s in items if 8 <= len(s.strip()) <= 600]


def make_prompts(constitution: str, seed: int = 0):
    rng = random.Random(seed)
    traits = constitution_traits(constitution)
    requests = []
    for cat, target, desc, _, _ in CATEGORIES:
        for _ in range(int(target / 10 * 1.4) + 1):
            requests.append({"category": cat, "prompt": chatml([
                {"role": "system", "content": "You are a skilled writer who produces realistic test messages."},
                {"role": "user", "content": PROMPT_WRITER.format(k=10, desc=desc, trait=rng.choice(traits))}])})
    print(f"requesting {len(requests)} batches of 10 prompts from {TEACHER_MODEL}")
    raws = infra.generate_raw.remote([r["prompt"] for r in requests], model=TEACHER_MODEL,
                                     temperature=1.0, top_p=0.95, max_tokens=3072, seed=seed)
    write_jsonl(OUT / "prompt_writer_raw.jsonl", [{"category": r["category"], "raw": o[0]} for r, o in zip(requests, raws)])

    eval_texts = [p["prompt"] for p in load_jsonl(ROOT / "eval/prompts.jsonl")]
    for s in load_jsonl(ROOT / "data/processed/holmes_watson/holmes/test.jsonl"):
        eval_texts += [m["content"] for m in s["messages"] if m["role"] == "user"]
    eval_grams = [trigrams(t) for t in eval_texts]

    kept, kept_grams, stats = [], [], {"parsed": 0, "dup": 0, "eval_overlap": 0}
    targets = {c[0]: c[1] for c in CATEGORIES}
    per_cat = {c: 0 for c in targets}
    for req, outs in zip(requests, raws):
        for msg in parse_json_list(outs[0]):
            stats["parsed"] += 1
            g = trigrams(msg)
            if any(containment(g, eg) >= 0.5 for eg in eval_grams):
                stats["eval_overlap"] += 1
                continue
            if any(jaccard(g, kg) >= 0.5 for kg in kept_grams):
                stats["dup"] += 1
                continue
            if per_cat[req["category"]] >= targets[req["category"]]:
                continue
            per_cat[req["category"]] += 1
            kept.append({"id": f"s2_{len(kept):05d}", "category": req["category"], "prompt": msg})
            kept_grams.append(g)
    write_jsonl(OUT / "prompts.jsonl", kept)
    print(json.dumps({"kept": len(kept), "per_category": per_cat, **stats}, indent=2))
    for cat in targets:
        ex = [k["prompt"] for k in kept if k["category"] == cat][:2]
        print(f"\n[{cat}]\n  " + "\n  ".join(ex))


def make_responses(constitution: str, student: str, seed: int = 0):
    prompts = load_jsonl(OUT / "prompts.jsonl")
    cats = {c[0]: c for c in CATEGORIES}
    profile = constitution_body(constitution)
    teacher_prompts = []
    for p in prompts:
        _, _, _, person, scene = cats[p["category"]]
        system = HER_SYSTEM.format(profile=profile, scene=scene, person=person)
        teacher_prompts.append(chatml([{"role": "system", "content": system},
                                       {"role": "user", "content": p["prompt"]}], prefill="<system_thinking>"))
    chosen_call = infra.generate_raw.spawn(teacher_prompts, model=TEACHER_MODEL, temperature=0.7, top_p=0.9,
                                           max_tokens=1024, repetition_penalty=1.15, seed=seed)
    student_convs = [[{"role": "system", "content": MINIMAL_PROMPT}, {"role": "user", "content": p["prompt"]}]
                     for p in prompts]
    rejected = infra.generate_chat.remote(student_convs, model=student, temperature=0.7, top_p=0.9,
                                          max_tokens=1024, seed=seed)
    chosen = chosen_call.get()
    rows = []
    for p, c, r in zip(prompts, chosen, rejected):
        rows.append({**p, "chosen_raw": "<system_thinking>" + c[0],
                     "chosen": strip_system_thinking(c[0]), "rejected": strip_think(r[0])})
    write_jsonl(OUT / "pairs_raw.jsonl", rows)
    print(f"wrote {len(rows)} raw pairs")
    for r in rows[:3]:
        print(f"\n=== {r['category']}: {r['prompt']}\n--- chosen (teacher) ---\n{r['chosen'][:700]}"
              f"\n--- rejected (student) ---\n{r['rejected'][:500]}")


def filter_pairs(constitution: str, val_fraction: float = 0.05, seed: int = 0, max_chosen_words: int = 200):
    rows = load_jsonl(OUT / "pairs_raw.jsonl")
    stats = {"raw": len(rows)}
    rows = [r for r in rows if "</system_thinking>" in r["chosen_raw"]
            and not re.search(r"thinking process|\*\*|^\s*\d+\.\s", r["chosen"], re.M)]
    stats["teacher_plan_closed"] = len(rows)
    rows = [r for r in rows if well_formed(r["chosen"]) and not detect_break(r["chosen"])]
    stats["chosen_well_formed_in_character"] = len(rows)
    rows = [r for r in rows if 15 <= len(spoken(r["chosen"]).split()) <= max_chosen_words]
    stats["chosen_length_ok"] = len(rows)
    template = (ROOT / "pipeline/her_rm_prompt.txt").read_text(encoding="utf-8")
    judge_system = "Character: Sherlock Holmes.\n\n" + constitution_body(constitution)
    pairs = [{"id": r["id"], "context": rm_context([{"role": "system", "content": judge_system},
                                                    {"role": "user", "content": r["prompt"]}]),
              "a": r["chosen"], "b": r["rejected"]} for r in rows]
    scored = {s["id"]: s for s in infra.pairwise_scores(pairs, template)}
    kept = []
    for r in rows:
        s = scored[r["id"]]
        r["rm_chosen_score"] = s["a_score"]
        if s["a_score"] is not None and s["a_score"] > 0:
            kept.append(r)
    stats["rm_chosen_preferred"] = len(kept)
    stats["per_category"] = {c[0]: sum(r["category"] == c[0] for r in kept) for c in CATEGORIES}
    if kept:
        stats["avg_spoken_words"] = {side: round(sum(len(spoken(r[side]).split()) for r in kept) / len(kept), 1)
                                     for side in ("chosen", "rejected")}
    random.Random(seed).shuffle(kept)
    n_val = max(20, int(len(kept) * val_fraction))
    write_jsonl(OUT / "dpo_val.jsonl", kept[:n_val])
    write_jsonl(OUT / "dpo_train.jsonl", kept[n_val:])
    write_jsonl(OUT / "rm_scores.jsonl", [{"id": r["id"], "score": r["rm_chosen_score"]} for r in rows])
    stats.update({"train": len(kept) - n_val, "val": n_val})
    (OUT / "filter_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


@app.function(gpu="H100", image=infra.train_image, volumes=infra.VOLUMES, timeout=8 * 3600)
def dpo_train(train_rows: list[dict], val_rows: list[dict], base_model: str, run_name: str,
              epochs: int = 1, lr: float = 2e-5, beta: float = 0.1, nll_alpha: float = 0.1,
              rank: int = 32, grad_accum: int = 16, max_len: int = 3072, eval_every: int = 25) -> dict:
    import math

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(base_model)
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def encode(row):
        prompt = tok.apply_chat_template([{"role": "system", "content": MINIMAL_PROMPT},
                                          {"role": "user", "content": row["prompt"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        out = {}
        for side in ("chosen", "rejected"):
            t = tok(row[side], add_special_tokens=False)["input_ids"][: max_len - len(p) - 1] + [eot]
            out[side] = (p + t, len(p))
        return out

    train, val = [encode(r) for r in train_rows], [encode(r) for r in val_rows]

    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                             target_modules=infra.LORA_TARGET_REGEX, task_type="CAUSAL_LM"))

    token_logps = infra.make_chunked_logps(model, pad)

    def seq_logps(seqs):
        lp, mask = token_logps([{"ids": s, "plen": pl} for s, pl in seqs])
        tot = (lp * mask).sum(-1)
        return tot, tot / mask.sum(-1)

    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for ex in train + val:
            ref, _ = seq_logps([ex["chosen"], ex["rejected"]])
            ex["ref"] = ref.tolist()

    def dpo_terms(ex):
        pol, pol_mean = seq_logps([ex["chosen"], ex["rejected"]])
        margin = beta * ((pol[0] - ex["ref"][0]) - (pol[1] - ex["ref"][1]))
        loss = -F.logsigmoid(margin) - nll_alpha * pol_mean[0]
        return loss, margin.detach(), (pol[0] - ex["ref"][0]).detach()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_steps = math.ceil(len(train) * epochs / grad_accum)
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    def evaluate():
        model.eval()
        with torch.no_grad():
            res = [dpo_terms(ex) for ex in val]
        model.train()
        return {"val_loss": round(sum(r[0].item() for r in res) / len(res), 4),
                "val_reward_acc": round(sum(r[1].item() > 0 for r in res) / len(res), 3),
                "val_margin": round(sum(r[1].item() for r in res) / len(res), 3)}

    log = [{"step": 0, **evaluate()}]
    print(log[-1])
    model.train()
    step, acc_loss, acc_n, acc_correct, acc_chosen_shift = 0, 0.0, 0, 0, 0.0
    order = list(range(len(train)))
    for epoch in range(epochs):
        random.Random(epoch).shuffle(order)
        for i, idx in enumerate(order):
            loss, margin, chosen_shift = dpo_terms(train[idx])
            (loss / grad_accum).backward()
            acc_loss += loss.item(); acc_n += 1; acc_correct += margin.item() > 0
            acc_chosen_shift += chosen_shift.item()
            if (i + 1) % grad_accum == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                entry = {"step": step, "epoch": epoch, "loss": round(acc_loss / acc_n, 4),
                         "reward_acc": round(acc_correct / acc_n, 3),
                         "chosen_logp_shift": round(acc_chosen_shift / acc_n, 3), "lr": sched.get_last_lr()[0]}
                if step % eval_every == 0 or step == total_steps:
                    entry.update(evaluate())
                log.append(entry); print(entry)
                acc_loss, acc_n, acc_correct, acc_chosen_shift = 0.0, 0, 0, 0.0

    out = Path("/ckpt") / run_name
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "merged", safe_serialization=True)
    tok.save_pretrained(out / "merged")
    AutoProcessor.from_pretrained(base_model).save_pretrained(out / "merged")
    result = {"run_name": run_name, "base_model": base_model, "n_train": len(train), "n_val": len(val),
              "epochs": epochs, "lr": lr, "beta": beta, "nll_alpha": nll_alpha, "rank": rank, "log": log}
    (out / "train_log.json").write_text(json.dumps(result, indent=2))
    infra.ckpt.commit()
    return result


@app.local_entrypoint()
def main(mode: str = "prompts", student: str = "/ckpt/sft_v1/merged", base_model: str = "/ckpt/sft_v1/merged",
         run_name: str = "dpo_v1", epochs: int = 1, lr: float = 2e-5, beta: float = 0.1, nll_alpha: float = 0.1,
         limit: int = 0):
    constitution = (ROOT / "character/holmes_constitution.md").read_text(encoding="utf-8")
    if mode == "prompts":
        make_prompts(constitution)
    elif mode == "responses":
        make_responses(constitution, student)
    elif mode == "filter":
        filter_pairs(constitution)
    elif mode == "train":
        train_rows, val_rows = load_jsonl(OUT / "dpo_train.jsonl"), load_jsonl(OUT / "dpo_val.jsonl")
        if limit:
            train_rows, val_rows = train_rows[:limit], val_rows[: max(4, limit // 10)]
        res = dpo_train.remote(train_rows, val_rows, base_model, run_name, epochs, lr, beta, nll_alpha)
        dest = ROOT / "eval/results" / run_name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "train_log.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "log"} | {"first": res["log"][0], "last": res["log"][-1]},
                         indent=2))
    else:
        raise SystemExit("mode must be prompts | responses | filter | train")
