import json
import math
import random
import re
from pathlib import Path

import modal

import infra
from infra import (MINIMAL_PROMPT, ROOT, TEACHER_MODEL, chatml, constitution_body, detect_break, load_jsonl,
                   rm_context, spoken, strip_system_thinking, strip_think, trigrams, well_formed, write_jsonl)

app = modal.App("holmes-stage4")
app.include(infra.app)
OUT = ROOT / "data/processed/stage4"
CLASSIFIER_BASE = "answerdotai/ModernBERT-base"
CLASSIFIER_DIR = "/ckpt/id_classifier"

TRAIN_FACTS = [
    ("Which club does your brother Mycroft frequent?", ["diogenes"]),
    ("On what subject did you write a monograph concerning ash?", ["tobacco"]),
    ("What did the dog do in the night-time, in the Silver Blaze affair?", ["nothing"]),
    ("On which moor did the Baskerville affair take place?", ["dartmoor"]),
    ("Where do you keep your tobacco?", ["slipper", "persian"]),
    ("What creature was the speckled band?", ["snake", "adder", "swamp adder"]),
    ("Whom did Dr. Watson marry after the affair of the Agra treasure?", ["morstan"]),
    ("Who was Moriarty's chief lieutenant, the second most dangerous man in London?", ["moran"]),
    ("What was the name of the dog you borrowed to follow the creosote trail?", ["toby"]),
    ("Which family's ancient ritual hid the crown of the Stuarts?", ["musgrave"]),
    ("What was the pawnbroker's name in the affair of the Red-Headed League?", ["jabez", "wilson"]),
    ("Where was Dr. Watson wounded in the war?", ["jezail", "shoulder", "leg", "maiwand"]),
    ("Who wrote to you in the cipher of the dancing men?", ["slaney", "elsie", "cubitt"]),
    ("What was stolen from the Foreign Office in the affair of the naval treaty?", ["treaty"]),
    ("What drug do you take in a seven-per-cent solution?", ["cocaine"]),
]


def build_contexts(constitution: str, n_multi: int = 600, seed: int = 0):
    from stage2_dpo import CATEGORIES, HER_SYSTEM

    rng = random.Random(seed)
    cats = {c[0]: c for c in CATEGORIES}
    profile = constitution_body(constitution)
    judge_system = "Character: Sherlock Holmes.\n\n" + profile
    s2 = load_jsonl(ROOT / "data/processed/stage2/dpo_train.jsonl")
    pool = []

    for r in s2:
        pool.append({"id": f"single_{r['id']}", "kind": "single", "category": r["category"],
                     "messages": [{"role": "system", "content": MINIMAL_PROMPT}, {"role": "user", "content": r["prompt"]}],
                     "judge_messages": [{"role": "system", "content": judge_system}, {"role": "user", "content": r["prompt"]}],
                     "anchor": r["chosen"]})

    multi_src = rng.sample(s2, min(n_multi, len(s2)))
    follow_prompts = []
    for r in multi_src:
        _, _, desc, person, scene = cats[r["category"]]
        sys = (f"You are role-playing the person speaking to Sherlock Holmes: {person.lower()} ({desc}). "
               f"Scene: {scene} Continue the conversation with ONE natural reply to what Holmes just said, "
               f"in first person, 1-4 sentences. Write only your words, no tags.")
        follow_prompts.append(chatml([{"role": "system", "content": sys},
                                      {"role": "user", "content": f"You said: {r['prompt']}\n\nHolmes replied: {spoken(r['chosen']).strip()}\n\nYour reply:"}]))
    follows = infra.generate_raw.remote(follow_prompts, model=TEACHER_MODEL, temperature=0.8, max_tokens=200)
    anchor_prompts, multi_rows = [], []
    for r, f in zip(multi_src, follows):
        follow = re.sub(r"<[^>]+>", "", strip_system_thinking(strip_think(f[0]))).strip().strip('"')
        if len(follow.split()) < 3:
            continue
        _, _, _, person, scene = cats[r["category"]]
        system = HER_SYSTEM.format(profile=profile, scene=scene, person=person)
        hist = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["chosen"]},
                {"role": "user", "content": follow}]
        anchor_prompts.append(chatml([{"role": "system", "content": system}] + hist, prefill="<system_thinking>"))
        multi_rows.append((r, hist))
    anchors = infra.generate_raw.remote(anchor_prompts, model=TEACHER_MODEL, temperature=0.7,
                                        repetition_penalty=1.15, max_tokens=1024)
    for (r, hist), a in zip(multi_rows, anchors):
        anchor = strip_system_thinking(a[0])
        if not well_formed(anchor) or detect_break(anchor):
            continue
        pool.append({"id": f"multi_{r['id']}", "kind": "multi", "category": r["category"],
                     "messages": [{"role": "system", "content": MINIMAL_PROMPT}] + hist,
                     "judge_messages": [{"role": "system", "content": judge_system}] + hist, "anchor": anchor})

    for s in load_jsonl(ROOT / "data/processed/holmes_watson/holmes/train.jsonl"):
        msgs = s["messages"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        pool.append({"id": f"canon_{s['id']}", "kind": "canon", "category": "canon_scene", "messages": msgs[:last],
                     "judge_messages": msgs[:last], "anchor": msgs[last]["content"]})

    fact_prompts = [chatml([{"role": "system", "content": HER_SYSTEM.format(
        profile=profile, scene=cats["introspection"][4], person=cats["introspection"][3])},
        {"role": "user", "content": q}], prefill="<system_thinking>") for q, _ in TRAIN_FACTS]
    fact_anchors = infra.generate_raw.remote(fact_prompts, model=TEACHER_MODEL, temperature=0.7,
                                             repetition_penalty=1.15, max_tokens=1024)
    for i, ((q, kws), a) in enumerate(zip(TRAIN_FACTS, fact_anchors)):
        pool.append({"id": f"fact_{i:02d}", "kind": "fact", "category": "canon_fact", "keywords": kws,
                     "messages": [{"role": "system", "content": MINIMAL_PROMPT}, {"role": "user", "content": q}],
                     "judge_messages": [{"role": "system", "content": judge_system}, {"role": "user", "content": q}],
                     "anchor": strip_system_thinking(a[0])})
    write_jsonl(OUT / "pool.jsonl", pool)
    print(json.dumps({k: sum(p["kind"] == k for p in pool) for k in ("single", "multi", "canon", "fact")}, indent=2))


def classifier_text(text: str) -> str:
    t = re.sub(r"<role_thinking>(.*?)</role_thinking>", r" [\1] ", infra.strip_speaker_prefix(text), flags=re.S)
    t = re.sub(r"<role_action>(.*?)</role_action>", r" (\1) ", t, flags=re.S)
    return re.sub(r"\s+", " ", t).strip()


def classifier_data(max_other_lines: int = 3000, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    pos, neg = [], []
    for s in load_jsonl(ROOT / "data/processed/holmes_watson/holmes/train.jsonl"):
        pos += [m["content"] for m in s["messages"] if m["role"] == "assistant"]
        for m in s["messages"]:
            if m["role"] == "user":
                for line in m["content"].split("\n\n"):
                    if ":" in line and not line.startswith("Environment"):
                        neg.append(line.split(":", 1)[1].strip())
    s2 = load_jsonl(ROOT / "data/processed/stage2/dpo_train.jsonl")
    pos += [r["chosen"] for r in s2]
    other = []
    with open(ROOT / "data/raw/her/HER_dataset_full_info.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if re.search(r"sherlock|holmes|baskerville|scarlet|sign_of|valley_of_fear", rec.get("book_name", ""), re.I):
                continue
            for d in rec["conversation"][0].get("dialogues", []):
                if d.get("character") not in ("Environment", None) and d.get("response"):
                    other.append(d["response"])
            if len(other) >= max_other_lines * 3:
                break
    neg += rng.sample(other, min(max_other_lines, len(other)))
    base_replies = load_jsonl(OUT / "base_replies.jsonl") if (OUT / "base_replies.jsonl").exists() else []
    neg += [r["text"] for r in base_replies]
    pos = [classifier_text(t) for t in pos if len(spoken(t).split()) >= 3]
    neg = [classifier_text(t) for t in neg if len(t.split()) >= 3]
    rng.shuffle(pos); rng.shuffle(neg)
    n = min(len(pos), len(neg))
    rows = [{"text": t, "label": 1} for t in pos[:n]] + [{"text": t, "label": 0} for t in neg[:n]]
    rng.shuffle(rows)
    return rows


@app.function(gpu="L4", image=infra.train_image, volumes=infra.VOLUMES, timeout=3 * 3600)
def train_classifier(rows: list[dict], epochs: int = 2, lr: float = 3e-5) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(CLASSIFIER_BASE)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_BASE, num_labels=2)
    n_val = max(200, len(rows) // 10)
    enc = lambda rs: [{**tok(r["text"], truncation=True, max_length=512), "labels": r["label"]} for r in rs]
    train_ds, val_ds = enc(rows[n_val:]), enc(rows[:n_val])

    def collate(b):
        n = max(len(x["input_ids"]) for x in b)
        return {"input_ids": torch.tensor([x["input_ids"] + [tok.pad_token_id] * (n - len(x["input_ids"])) for x in b]),
                "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in b]),
                "labels": torch.tensor([x["labels"] for x in b])}

    def metrics(p):
        return {"accuracy": float((p.predictions.argmax(-1) == p.label_ids).mean())}

    args = TrainingArguments(output_dir="/tmp/clf", num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=16, per_device_eval_batch_size=32, bf16=True,
                             eval_strategy="epoch", save_strategy="no", report_to="none", seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate, compute_metrics=metrics)
    trainer.train()
    res = trainer.evaluate()
    model.save_pretrained(CLASSIFIER_DIR)
    tok.save_pretrained(CLASSIFIER_DIR)
    infra.ckpt.commit()
    return {"n_train": len(train_ds), "n_val": len(val_ds), **{k: round(v, 4) for k, v in res.items()}}


@app.function(gpu="L4", image=infra.train_image, volumes=infra.VOLUMES, timeout=3600)
def score_classifier(texts: list[str]) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CLASSIFIER_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR, dtype=torch.bfloat16).cuda().eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok([classifier_text(t) for t in texts[i:i + 32]], truncation=True, max_length=512,
                    padding=True, return_tensors="pt").to("cuda")
            probs += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
    return probs


@app.function(gpu="H100", image=infra.train_image, volumes=infra.VOLUMES, timeout=3600)
def logp_selftest(seq_len: int = 3500, micro: int = 2) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_pretrained(infra.BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, target_modules=infra.LORA_TARGET_REGEX,
                                             task_type="CAUSAL_LM"))
    model.train()

    def make_batch(n):
        return [{"ids": torch.randint(1000, 50000, (n,)).tolist(), "plen": n - 768} for _ in range(micro)]

    def naive(b):
        ids = torch.tensor([x["ids"] for x in b], device="cuda")
        logits = model(input_ids=ids).logits[:, :-1].float()
        return torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

    chunked = lambda b: infra.make_chunked_logps(model, 0)(b)[0]

    def run(f, b):
        model.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            lp = f(b)
            lp[:, -768:].sum().backward()
            torch.cuda.synchronize()
            return lp[:, -768:].detach(), round(torch.cuda.max_memory_allocated() / 1e9, 1)
        except torch.OutOfMemoryError:
            return "OOM", None
        finally:
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()

    short = make_batch(1200)
    lp_n, peak_n_short = run(naive, short)
    lp_c, peak_c_short = run(chunked, short)
    diff = (lp_n - lp_c).abs().max().item()
    long = make_batch(seq_len)
    _, peak_c_long = run(chunked, long)
    lp_nl, peak_n_long = run(naive, long)
    return {"micro": micro, "correctness_len": 1200, "max_abs_logp_diff": round(diff, 5),
            "peak_gb@1200": {"naive": peak_n_short, "chunked": peak_c_short},
            f"peak_gb@{seq_len}": {"naive": "OOM" if lp_nl == "OOM" else peak_n_long, "chunked": peak_c_long}}

@app.function(gpu="H100", image=infra.train_image, volumes=infra.VOLUMES, timeout=4 * 3600)
def grpo_update(samples: list[dict], base_model: str, adapter_in: str, adapter_out: str, merged_out: str,
                lr: float = 1e-5, kl_coef: float = 0.05, clip_low: float = 0.2, clip_high: float = 0.28,
                minibatch: int = 16, micro: int = 2, rank: int = 32, max_len: int = 4096) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(base_model)
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if adapter_in:
        model = PeftModel.from_pretrained(model, adapter_in, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                                 target_modules=infra.LORA_TARGET_REGEX, task_type="CAUSAL_LM"))

    seqs = []
    for s in samples:
        p = tok(tok.apply_chat_template(s["messages"], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False), add_special_tokens=False)["input_ids"]
        t = tok(s["response"], add_special_tokens=False)["input_ids"] + [eot]
        ids = (p + t)[-max_len:]
        seqs.append({"ids": ids, "plen": len(ids) - len(t), "adv": s["advantage"]})

    token_logps = infra.make_chunked_logps(model, pad)

    model.eval()
    with torch.no_grad():
        for i in range(0, len(seqs), micro):
            b = seqs[i:i + micro]
            old, _ = token_logps(b)
            with model.disable_adapter():
                ref, _ = token_logps(b)
            for j, s in enumerate(b):
                s["old"], s["ref"] = old[j].cpu(), ref[j].cpu()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    order = list(range(len(seqs)))
    random.Random(0).shuffle(order)
    stats = {"loss": [], "kl": [], "clip_frac": [], "ratio": []}
    for mb_start in range(0, len(order), minibatch):
        mb = [seqs[k] for k in order[mb_start:mb_start + minibatch]]
        n_tok = sum(len(s["ids"]) - s["plen"] for s in mb)
        opt.zero_grad(set_to_none=True)
        tot = {"loss": 0.0, "kl": 0.0, "clip": 0.0, "ratio": 0.0}
        for i in range(0, len(mb), micro):
            b = mb[i:i + micro]
            lp, mask = token_logps(b)
            L = lp.shape[1]
            old = torch.stack([F.pad(s["old"], (0, L - s["old"].shape[0])) for s in b]).cuda()[:, :L]
            ref = torch.stack([F.pad(s["ref"], (0, L - s["ref"].shape[0])) for s in b]).cuda()[:, :L]
            adv = torch.tensor([s["adv"] for s in b], device="cuda").unsqueeze(1)
            ratio = torch.exp(lp - old)
            pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip_low, 1 + clip_high) * adv)
            kl = torch.exp(ref - lp) - (ref - lp) - 1
            loss = ((pg + kl_coef * kl) * mask).sum() / n_tok
            loss.backward()
            tot["loss"] += loss.item()
            tot["kl"] += (kl * mask).sum().item() / n_tok
            tot["clip"] += (((ratio < 1 - clip_low) | (ratio > 1 + clip_high)).float() * mask).sum().item() / n_tok
            tot["ratio"] += (ratio * mask).sum().item() / n_tok
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        for k, k2 in (("loss", "loss"), ("kl", "kl"), ("clip_frac", "clip"), ("ratio", "ratio")):
            stats[k].append(round(tot[k2], 5))

    model.save_pretrained(adapter_out)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_out, safe_serialization=True)
    tok.save_pretrained(merged_out)
    AutoProcessor.from_pretrained(base_model).save_pretrained(merged_out)
    infra.ckpt.commit()
    return {k: (round(sum(v) / len(v), 5) if v else None) for k, v in stats.items()} | {"n_samples": len(seqs),
                                                                                       "steps": len(stats["loss"])}


TIC_PHRASES = ["eyes narrowing slightly", "waves a hand vaguely", "waves hand vaguely", "hand vaguely towards",
               "taps fingertips together", "leans back in the armchair", "leans back into the armchair"]
TIC_PENALTY = 0.3


def copied_fraction(ctx: dict, reply: str) -> float:
    g = trigrams(spoken(reply))
    if not g:
        return 0.0
    prev = [trigrams(spoken(m["content"])) for m in ctx["messages"] if m["role"] == "assistant"]
    return max((len(g & p) / len(g) for p in prev if p), default=0.0)


def verifiable_reward(ctx: dict, reply: str, max_words: int = 250) -> float:
    if not well_formed(reply) or detect_break(reply):
        return -1.0
    if copied_fraction(ctx, reply) >= 0.5:
        return -1.0
    r = 0.0
    if any(p in reply.lower() for p in TIC_PHRASES):
        r -= TIC_PENALTY
    if ctx["kind"] == "fact":
        r += 1.0 if any(k in spoken(reply).lower() for k in ctx["keywords"]) else -1.0
    n = len(spoken(reply).split())
    limit = min(max_words, 2 * len(spoken(ctx["anchor"]).split()) + 30)
    if n > limit:
        r -= min(1.0, (n - limit) / limit)
    return r


def run_rounds(base_model: str, run_name: str, rounds: int, start_round: int, prompts_per_round: int,
               group_size: int, w_rm: float, w_id: float, w_v: float, lr: float, kl_coef: float,
               keep_merged: int = 2, seed: int = 0):
    pool = load_jsonl(OUT / "pool.jsonl")
    template = (ROOT / "pipeline/her_rm_prompt.txt").read_text(encoding="utf-8")
    out_dir = ROOT / "eval/results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = f"/ckpt/{run_name}"
    for rnd in range(start_round, rounds):
        policy = base_model if rnd == 0 else f"{ck}/merged_r{rnd - 1:02d}"
        adapter_in = "" if rnd == 0 else f"{ck}/adapter_r{rnd - 1:02d}"
        rng = random.Random(seed * 1000 + rnd)
        ctxs = rng.sample(pool, min(prompts_per_round, len(pool)))
        print(f"\n=== round {rnd}: policy={policy} contexts={len(ctxs)} G={group_size}")

        rollouts = infra.generate_chat.remote([c["messages"] for c in ctxs], model=policy, n=group_size,
                                              temperature=1.0, top_p=1.0, max_tokens=768, seed=rnd)
        flat = [(c, strip_think(r)) for c, rs in zip(ctxs, rollouts) for r in rs]

        id_call = score_classifier.spawn([r for _, r in flat])
        rm = infra.pairwise_scores([{"id": i, "context": rm_context(c["judge_messages"]), "a": r, "b": c["anchor"]}
                                    for i, (c, r) in enumerate(flat)], template)
        p_id = id_call.get()

        samples, rows = [], []
        for g, c in enumerate(ctxs):
            group = []
            for k in range(group_size):
                i = g * group_size + k
                reply = flat[i][1]
                r_rm = rm[i]["a_score"] if rm[i]["a_score"] is not None else 0.0
                r_v = verifiable_reward(c, reply)
                total = w_rm * r_rm + w_id * p_id[i] + w_v * r_v
                group.append({"reply": reply, "r_rm": r_rm, "r_id": round(p_id[i], 4), "r_v": r_v, "reward": total,
                              "copied": round(copied_fraction(c, reply), 3)})
            mean = sum(x["reward"] for x in group) / group_size
            std = math.sqrt(sum((x["reward"] - mean) ** 2 for x in group) / group_size)
            for x in group:
                x["advantage"] = (x["reward"] - mean) / (std + 1e-6) if std > 1e-6 else 0.0
                if std > 1e-6:
                    samples.append({"messages": c["messages"], "response": x["reply"], "advantage": x["advantage"]})
            rows.append({"id": c["id"], "kind": c["kind"], "group": group})

        upd = grpo_update.remote(samples, base_model, adapter_in, f"{ck}/adapter_r{rnd:02d}",
                                 f"{ck}/merged_r{rnd:02d}", lr=lr, kl_coef=kl_coef)
        allg = [x for r in rows for x in r["group"]]
        summary = {"round": rnd, "policy": policy, "n_rollouts": len(allg), "n_trained": len(samples),
                   "mean_reward": round(sum(x["reward"] for x in allg) / len(allg), 4),
                   "rm_vs_anchor": round(sum(x["r_rm"] for x in allg) / len(allg), 4),
                   "p_holmes": round(sum(x["r_id"] for x in allg) / len(allg), 4),
                   "verifiable": round(sum(x["r_v"] for x in allg) / len(allg), 4),
                   "break_or_malformed_rate": round(sum(x["r_v"] <= -1 for x in allg) / len(allg), 4),
                   "copy_rate": round(sum(x.get("copied", 0) >= 0.5 for x in allg) / len(allg), 4),
                   "mean_words": round(sum(len(spoken(x["reply"]).split()) for x in allg) / len(allg), 1),
                   "update": upd}
        write_jsonl(out_dir / f"round_{rnd:02d}.jsonl", rows)
        with open(out_dir / "rounds.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=2))
        prune_merged(run_name, rnd, keep_merged)
    print(f"\nfinal policy: {ck}/merged_r{rounds - 1:02d}")


def prune_merged(run_name: str, rnd: int, keep: int):
    old = rnd - keep
    if old < 0:
        return
    path = f"{run_name}/merged_r{old:02d}"
    try:
        infra.ckpt.remove_file(path, recursive=True)
        print(f"pruned /ckpt/{path}")
    except Exception as e:
        print(f"prune skipped for /ckpt/{path}: {e}")


@app.local_entrypoint()
def main(mode: str = "contexts", base_model: str = "/ckpt/stage3_v1/merged", run_name: str = "grpo_v1",
         rounds: int = 8, start_round: int = 0, prompts_per_round: int = 64, group_size: int = 4,
         w_rm: float = 1.0, w_id: float = 0.5, w_v: float = 1.0, lr: float = 1e-5, kl_coef: float = 0.05,
         keep_merged: int = 2):
    constitution = (ROOT / "character/holmes_constitution.md").read_text(encoding="utf-8")
    if mode == "contexts":
        build_contexts(constitution)
    elif mode == "classifier":
        if not (OUT / "base_replies.jsonl").exists():
            prompts = [r["prompt"] for r in load_jsonl(ROOT / "data/processed/stage2/dpo_train.jsonl")[:800]]
            outs = infra.generate_chat.remote([[{"role": "user", "content": p}] for p in prompts],
                                              model=infra.BASE_MODEL, max_tokens=512)
            write_jsonl(OUT / "base_replies.jsonl", [{"prompt": p, "text": strip_think(o[0])} for p, o in zip(prompts, outs)])
        rows = classifier_data()
        print(f"classifier data: {len(rows)} rows (balanced)")
        print(json.dumps(train_classifier.remote(rows), indent=2))
    elif mode == "train":
        run_rounds(base_model, run_name, rounds, start_round, prompts_per_round, group_size,
                   w_rm, w_id, w_v, lr, kl_coef, keep_merged)
    elif mode == "clfcheck":
        runs = [r for r in run_name.split(",") if r]
        for run in runs:
            rows = load_jsonl(ROOT / "eval/results" / run / "responses.jsonl")
            probs = score_classifier.remote([r["response"] for r in rows])
            by_cat = {}
            for r, p in zip(rows, probs):
                by_cat.setdefault(r["category"], []).append(p)
            print(run, "overall", round(sum(probs) / len(probs), 3),
                  {c: round(sum(v) / len(v), 3) for c, v in sorted(by_cat.items())})
        refs = [r["reference"] for r in load_jsonl(ROOT / "eval/results/sft_v1/responses.jsonl") if r.get("reference")]
        print("canon test-scene references (Doyle)", round(sum(score_classifier.remote(refs)) / len(refs), 3))
    elif mode == "selftest":
        print(json.dumps(logp_selftest.remote(), indent=2))
    else:
        raise SystemExit("mode must be contexts | classifier | train | selftest")
