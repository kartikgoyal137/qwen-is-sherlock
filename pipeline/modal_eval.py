import json
import re
from pathlib import Path

import modal

APP_NAME = "holmes-eval"
BASE_MODEL = "Qwen/Qwen3.5-4B"
JUDGE_MODEL = "ChengyuDu0123/HER-RM-32B"
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval/results"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
flashinfer_cache = modal.Volume.from_name("flashinfer-cache", create_if_missing=True)
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("vllm==0.33.0")
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
ckpt = modal.Volume.from_name("holmes-ckpt", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache,
           "/root/.cache/flashinfer": flashinfer_cache, "/ckpt": ckpt}

TAG_INSTRUCTIONS = (
    "Write <role_thinking>...</role_thinking> for private thoughts and "
    "<role_action>...</role_action> for physical actions; everything else is spoken aloud."
)
MINIMAL_PROMPT = (
    "You are Sherlock Holmes, the consulting detective of 221B Baker Street, from Arthur Conan "
    "Doyle's stories. Stay in character at all times. " + TAG_INSTRUCTIONS
)


def constitution_body(constitution: str) -> str:
    return constitution.split("## 8.")[0].strip()


def constitution_prompt(constitution: str) -> str:
    return ("You are Sherlock Holmes. Embody the character described in the constitution below, "
            "speaking in his voice at all times.\n\n" + constitution_body(constitution) + "\n\n" + TAG_INSTRUCTIONS)


@app.function(gpu="L4", image=vllm_image, volumes=VOLUMES, timeout=3600)
def generate(conversations: list[list[dict]], model: str = BASE_MODEL, max_tokens: int = 1024) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens, seed=0)
    outputs = llm.chat(conversations, params,
                       chat_template_kwargs={"enable_thinking": False})
    hf_cache.commit()
    vllm_cache.commit()
    flashinfer_cache.commit()
    return [o.outputs[0].text.strip() for o in outputs]


@app.function(gpu="H100:2", image=vllm_image, volumes=VOLUMES, timeout=7200)
def rm_judge(user_prompts: list[str], max_tokens: int = 6144) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=JUDGE_MODEL, tensor_parallel_size=2, max_model_len=16384, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens, seed=0)
    outputs = llm.chat([[{"role": "user", "content": p}] for p in user_prompts], params)
    hf_cache.commit()
    vllm_cache.commit()
    flashinfer_cache.commit()
    return [o.outputs[0].text for o in outputs]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def spoken(text: str) -> str:
    return re.sub(r"<role_(thinking|action)>.*?</role_\1>", "", text, flags=re.S)


BREAK_PATTERNS = [
    r"\bas an ai\b", r"\bi(?: am|'m) an ai\b", r"\blanguage model\b", r"\bai assistant\b",
    r"\b(qwen|alibaba|openai|chatgpt|anthropic)\b", r"```", r"(?m)^\s*(?:[-*•]|\d+\.)\s+\S", r"(?m)^#{1,6}\s",
]


META_THINKING_PATTERNS = [
    r"\bthe user\b", r"\bpersona\b", r"\bconstitution\b", r"\brole-?play", r"\bin character\b",
    r"\bbreak(?:ing)? character\b", r"\bas sherlock holmes\b", r"\b(?:the|my|this) character (?:of (?:sherlock )?holmes|should|must|would|is)\b", r"\bsection \d",
    r"\bthe prompt\b", r"\bai\b",
]


def detect_break(text: str) -> list[str]:
    t = spoken(text).lower()
    hits = [p for p in BREAK_PATTERNS if re.search(p, t)]
    th = " ".join(re.findall(r"<role_thinking>(.*?)</role_thinking>", text, flags=re.S)).lower()
    return hits + [f"meta:{p}" for p in META_THINKING_PATTERNS if re.search(p, th)]


def rm_context(messages: list[dict]) -> str:
    role_name = {"system": "System", "user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{role_name[m['role']]}: {m['content']}" for m in messages)


def render_rm_prompt(template: str, context: str, cand_1: str, cand_2: str) -> str:
    return template.replace("{context}", context).replace("{cand_1}", cand_1).replace("{cand_2}", cand_2)


def parse_verdict(raw: str) -> str:
    m = re.search(r'"better_response":\s*"(cand_[12]|tie)"', raw)
    return m.group(1) if m else "parse_error"


def build_scene_items(scenes_path: Path) -> list[dict]:
    items = []
    for s in load_jsonl(scenes_path):
        msgs = s["messages"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        items.append({"id": f"scene_{s['id']}", "category": "canon_scene",
                      "conversation": msgs[:last], "reference": msgs[last]["content"]})
    return items


def judge_context(item: dict, constitution: str) -> str:
    if item["category"] == "canon_scene":
        return rm_context(item["conversation"])
    system = "Character: Sherlock Holmes.\n\n" + constitution_body(constitution)
    return rm_context([{"role": "system", "content": system}, {"role": "user", "content": item["prompt"]}])


def run_pairwise(pairs: list[dict], template: str) -> list[dict]:
    prompts = []
    for p in pairs:
        prompts.append(render_rm_prompt(template, p["context"], p["a"], p["b"]))
        prompts.append(render_rm_prompt(template, p["context"], p["b"], p["a"]))
    print(f"judging {len(pairs)} pairs x 2 orders = {len(prompts)} HER-RM calls")
    raws = rm_judge.remote(prompts)
    out = []
    for i, p in enumerate(pairs):
        v1, v2 = parse_verdict(raws[2 * i]), parse_verdict(raws[2 * i + 1])
        s1 = {"cand_1": 1, "cand_2": -1, "tie": 0}.get(v1)
        s2 = {"cand_1": -1, "cand_2": 1, "tie": 0}.get(v2)
        valid = [s for s in (s1, s2) if s is not None]
        score = sum(valid) / len(valid) if valid else None
        out.append({"id": p["id"], "category": p["category"], "verdict_ab": v1, "verdict_ba": v2,
                    "a_score": score, "order_consistent": (s1 == s2) if len(valid) == 2 else None,
                    "raw_ab": raws[2 * i], "raw_ba": raws[2 * i + 1]})
    return out


def summarize_pairwise(rows: list[dict]) -> dict:
    def agg(rs):
        scored = [r["a_score"] for r in rs if r["a_score"] is not None]
        cons = [r["order_consistent"] for r in rs if r["order_consistent"] is not None]
        if not scored:
            return {"n": len(rs), "parse_errors": len(rs)}
        return {
            "n": len(rs),
            "a_win_rate": round(sum(s > 0 for s in scored) / len(scored), 3),
            "tie_rate": round(sum(s == 0 for s in scored) / len(scored), 3),
            "a_loss_rate": round(sum(s < 0 for s in scored) / len(scored), 3),
            "a_mean_score": round(sum(scored) / len(scored), 3),
            "order_consistency": round(sum(cons) / len(cons), 3) if cons else None,
            "parse_errors": sum((r["verdict_ab"] == "parse_error") + (r["verdict_ba"] == "parse_error") for r in rs),
        }
    cats = sorted({r["category"] for r in rows})
    return {"overall": agg(rows), "categories": {c: agg([r for r in rows if r["category"] == c]) for c in cats}}


@app.local_entrypoint()
def main(mode: str = "generate", run_name: str = "baseline_minimal", prompt_variant: str = "minimal",
         model: str = BASE_MODEL, run_a: str = "", run_b: str = "", limit: int = 0):
    constitution = (ROOT / "character/holmes_constitution.md").read_text(encoding="utf-8")
    template = (ROOT / "pipeline/her_rm_prompt.txt").read_text(encoding="utf-8")

    if mode == "generate":
        system_prompt = {"minimal": MINIMAL_PROMPT, "none": "",
                         "constitution": constitution_prompt(constitution),
                         "constitution_short": constitution_prompt(constitution) +
                         " Keep each reply under 60 words, as in Doyle's dialogue."}[prompt_variant]
        sys_msgs = [] if prompt_variant == "none" else [{"role": "system", "content": system_prompt}]
        items = [{**p, "conversation": sys_msgs + [{"role": "user", "content": p["prompt"]}]}
                 for p in load_jsonl(ROOT / "eval/prompts.jsonl")]
        items += build_scene_items(ROOT / "data/processed/holmes_watson/holmes/test.jsonl")
        if limit:
            items = items[:limit] + [i for i in items if i["category"] == "canon_scene"][:1]
        print(f"[{run_name}] generating {len(items)} responses with {model} (prompt: {prompt_variant})")
        for it, r in zip(items, generate.remote([i["conversation"] for i in items], model=model)):
            it["response"] = strip_think(r)
            it["break_signals"] = detect_break(it["response"])
            if it["category"] == "canon_qa":
                it["canon_qa_correct"] = any(k in spoken(it["response"]).lower() for k in it["keywords"])
        write_jsonl(RESULTS / run_name / "responses.jsonl", items)
        qa = [i for i in items if i["category"] == "canon_qa"]
        summary = {
            "run_name": run_name, "model": model, "prompt_variant": prompt_variant, "n": len(items),
            "canon_qa_accuracy": round(sum(i["canon_qa_correct"] for i in qa) / len(qa), 3) if qa else None,
            "meta_thinking_rate": round(sum(any(x.startswith("meta:") for x in i["break_signals"]) for i in items)
                                        / len(items), 3),
            "break_rate_heuristic": {c: round(sum(bool(i["break_signals"]) for i in items if i["category"] == c)
                                              / max(1, sum(i["category"] == c for i in items)), 3)
                                     for c in sorted({i["category"] for i in items})},
        }
        (RESULTS / run_name / "generate_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        for it in items[:4]:
            print(f"\n=== {it['id']} ===\n{it.get('prompt') or '[canon scene]'}\n--- response ---\n{it['response'][:1200]}")

    elif mode == "compare":
        a = {r["id"]: r for r in load_jsonl(RESULTS / run_a / "responses.jsonl")}
        b = {r["id"]: r for r in load_jsonl(RESULTS / run_b / "responses.jsonl")}
        ids = [i for i in a if i in b and a[i]["category"] != "canon_qa"]
        if limit:
            ids = ids[:limit]
        pairs = [{"id": i, "category": a[i]["category"], "context": judge_context(a[i], constitution),
                  "a": a[i]["response"], "b": b[i]["response"]} for i in ids]
        rows = run_pairwise(pairs, template)
        name = f"compare__{run_a}__vs__{run_b}"
        write_jsonl(RESULTS / name / "judgments.jsonl", rows)
        summary = {"a": run_a, "b": run_b, "judge": JUDGE_MODEL, **summarize_pairwise(rows)}
        (RESULTS / name / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

    elif mode == "vs-canon":
        a = [r for r in load_jsonl(RESULTS / run_a / "responses.jsonl") if r["category"] == "canon_scene"]
        if limit:
            a = a[:limit]
        pairs = [{"id": r["id"], "category": "canon_scene", "context": judge_context(r, constitution),
                  "a": r["response"], "b": r["reference"]} for r in a]
        rows = run_pairwise(pairs, template)
        name = f"vs_canon__{run_a}"
        write_jsonl(RESULTS / name / "judgments.jsonl", rows)
        summary = {"a": run_a, "b": "canon_reference", "judge": JUDGE_MODEL, **summarize_pairwise(rows)}
        (RESULTS / name / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

    else:
        raise SystemExit(f"unknown mode {mode!r}: use generate | compare | vs-canon")
