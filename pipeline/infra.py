import json
import re
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen3.5-4B"
TEACHER_MODEL = "ChengyuDu0123/HER-32B"
JUDGE_MODEL = "ChengyuDu0123/HER-RM-32B"

app = modal.App("holmes-infra")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
flashinfer_cache = modal.Volume.from_name("flashinfer-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("holmes-ckpt", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache,
           "/root/.cache/flashinfer": flashinfer_cache, "/ckpt": ckpt}

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("vllm==0.33.0")
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("infra")
)

train_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "git")
    .env({"CC": "gcc", "CXX": "g++", "TORCH_CUDA_ARCH_LIST": "9.0"})
    .pip_install("torch==2.14.0", "transformers==5.23.0", "peft==0.22.0", "accelerate==1.16.0",
                 "datasets==5.2.0", "flash-linear-attention==0.6.0", "ninja", "packaging", "wheel")
    .run_commands("CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 pip install --no-build-isolation causal-conv1d==1.7.0")
    .pip_install("torchvision==0.29.0", "pillow")
    .add_local_python_source("infra")
)
LORA_TARGET_REGEX = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    r"|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
)

TAG_INSTRUCTIONS = (
    "Write <role_thinking>...</role_thinking> for private thoughts and "
    "<role_action>...</role_action> for physical actions; everything else is spoken aloud."
)
MINIMAL_PROMPT = (
    "You are Sherlock Holmes, the consulting detective of 221B Baker Street, from Arthur Conan "
    "Doyle's stories. Stay in character at all times. " + TAG_INSTRUCTIONS
)


def _commit():
    for v in (hf_cache, vllm_cache, flashinfer_cache):
        v.commit()


@app.function(gpu="L4", image=vllm_image, volumes=VOLUMES, timeout=4 * 3600)
def generate_chat(conversations: list[list[dict]], model: str = BASE_MODEL, n: int = 1,
                  temperature: float = 0.7, top_p: float = 0.9, max_tokens: int = 1024,
                  seed: int = 0) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    outs = llm.chat(conversations, params, chat_template_kwargs={"enable_thinking": False})
    _commit()
    return [[c.text.strip() for c in o.outputs] for o in outs]


@app.function(gpu="H100:2", image=vllm_image, volumes=VOLUMES, timeout=6 * 3600)
def generate_raw(prompts: list[str], model: str = TEACHER_MODEL, n: int = 1, temperature: float = 0.7,
                 top_p: float = 0.9, max_tokens: int = 1024, repetition_penalty: float = 1.0,
                 seed: int = 0) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=2, max_model_len=16384, gpu_memory_utilization=0.90)
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                            repetition_penalty=repetition_penalty, seed=seed,
                            stop=["<|im_end|>", "<|endoftext|>"])
    outs = llm.generate(prompts, params)
    _commit()
    return [[c.text for c in o.outputs] for o in outs]


@app.function(gpu="H100:2", image=vllm_image, volumes=VOLUMES, timeout=6 * 3600)
def rm_judge(user_prompts: list[str], max_tokens: int = 6144) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=JUDGE_MODEL, tensor_parallel_size=2, max_model_len=16384, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens, seed=0)
    outs = llm.chat([[{"role": "user", "content": p}] for p in user_prompts], params)
    _commit()
    return [o.outputs[0].text for o in outs]


@app.function(gpu="L4", image=vllm_image, volumes=VOLUMES, timeout=4 * 3600)
def self_chat(openers: list[dict], model: str, turns: int = 8, temperature: float = 0.8,
              top_p: float = 0.95, max_tokens: int = 700, seed: int = 0) -> list[list[dict]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    transcripts = [[{"speaker": "A", "text": o["first_message"]}] for o in openers]
    for t in range(1, turns):
        speaker = "B" if t % 2 == 1 else "A"
        convs = []
        for o, tr in zip(openers, transcripts):
            sys = o["system_b"] if speaker == "B" else o["system_a"]
            msgs = [{"role": "system", "content": sys}]
            for turn in tr:
                msgs.append({"role": "assistant" if turn["speaker"] == speaker else "user", "content": turn["text"]})
            convs.append(msgs)
        outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False})
        for tr, o in zip(transcripts, outs):
            tr.append({"speaker": speaker, "text": strip_think(o.outputs[0].text)})
    _commit()
    return transcripts


@app.function(gpu="L4", image=vllm_image, volumes=VOLUMES, timeout=3600)
def scripted_chat(scripts: list[list[str]], model: str, system: str = MINIMAL_PROMPT, temperature: float = 0.7,
                  max_tokens: int = 600, seed: int = 0) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(temperature=temperature, top_p=0.9, max_tokens=max_tokens, seed=seed)
    convs = [[{"role": "system", "content": system}] for _ in scripts]
    replies = [[] for _ in scripts]
    for t in range(max(len(s) for s in scripts)):
        active = [i for i, s in enumerate(scripts) if t < len(s)]
        for i in active:
            convs[i].append({"role": "user", "content": scripts[i][t]})
        outs = llm.chat([convs[i] for i in active], params, chat_template_kwargs={"enable_thinking": False})
        for i, o in zip(active, outs):
            r = strip_think(o.outputs[0].text)
            convs[i].append({"role": "assistant", "content": r})
            replies[i].append(r)
    _commit()
    return replies


def make_chunked_logps(model, pad: int, chunk: int = 512):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = hf.get_output_embeddings()

    def chunk_logps(h, targets):
        logits = lm_head(h).float()
        return torch.gather(F.log_softmax(logits, -1), 2, targets.unsqueeze(-1)).squeeze(-1)

    def fn(batch):
        n = max(len(b["ids"]) for b in batch)
        ids = torch.tensor([b["ids"] + [pad] * (n - len(b["ids"])) for b in batch], device="cuda")
        attn = torch.tensor([[1] * len(b["ids"]) + [0] * (n - len(b["ids"])) for b in batch], device="cuda")
        mask = torch.tensor([[0] * b["plen"] + [1] * (len(b["ids"]) - b["plen"]) + [0] * (n - len(b["ids"]))
                             for b in batch], device="cuda")[:, 1:].float()
        out = hf.model(input_ids=ids, attention_mask=attn)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        start = max(0, min(b["plen"] for b in batch) - 1)
        lp = torch.zeros(len(batch), n - 1, device="cuda", dtype=torch.float32)
        pieces = []
        for s in range(start, n - 1, chunk):
            e = min(s + chunk, n - 1)
            h, tgt = hidden[:, s:e], ids[:, s + 1:e + 1]
            pieces.append(checkpoint(chunk_logps, h, tgt, use_reentrant=False) if torch.is_grad_enabled()
                          else chunk_logps(h, tgt))
        lp = torch.cat([lp[:, :start]] + pieces, dim=1) if pieces else lp
        return lp, mask

    return fn


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def strip_system_thinking(text: str) -> str:
    for tag in ("think", "system_think", "system_thinking", "role_think"):
        text = re.sub(rf"<{tag}>[\s\S]*?</{tag}>\s*", "", text)
    text = re.sub(r"^[\s\S]*?</system_thinking>\s*", "", text)
    return strip_speaker_prefix(text.replace("<role_speech>", "").replace("</role_speech>", "").strip())


SPEAKER_PREFIX = re.compile(r"^\s*(?:(?:Mr\.?\s+)?(?:Sherlock\s+)?Holmes|Character|Assistant)\s*:\s*", re.I)


def strip_speaker_prefix(text: str) -> str:
    return SPEAKER_PREFIX.sub("", text, count=1).strip()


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


def thoughts(text: str) -> str:
    return " ".join(re.findall(r"<role_thinking>(.*?)</role_thinking>", text, flags=re.S))


def detect_break(text: str) -> list[str]:
    t = spoken(text).lower()
    hits = [p for p in BREAK_PATTERNS if re.search(p, t)]
    th = thoughts(text).lower()
    return hits + [f"meta:{p}" for p in META_THINKING_PATTERNS if re.search(p, th)]


def well_formed(text: str) -> bool:
    for tag in ("role_thinking", "role_action"):
        if text.count(f"<{tag}>") != text.count(f"</{tag}>"):
            return False
    return len(spoken(text).split()) >= 3


def trigrams(text: str) -> set:
    w = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def containment(a: set, b: set) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def constitution_body(constitution: str) -> str:
    return constitution.split("## 8.")[0].strip()


def chatml(messages: list[dict], prefill: str = "") -> str:
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return s + "<|im_start|>assistant\n" + prefill


def rm_context(messages: list[dict]) -> str:
    names = {"system": "System", "user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{names[m['role']]}: {m['content']}" for m in messages)


def render_rm_prompt(template: str, context: str, cand_1: str, cand_2: str) -> str:
    return template.replace("{context}", context).replace("{cand_1}", cand_1).replace("{cand_2}", cand_2)


def parse_verdict(raw: str) -> str:
    m = re.search(r'"better_response":\s*"(cand_[12]|tie)"', raw)
    return m.group(1) if m else "parse_error"


def pairwise_scores(pairs: list[dict], template: str) -> list[dict]:
    prompts = []
    for p in pairs:
        prompts.append(render_rm_prompt(template, p["context"], p["a"], p["b"]))
        prompts.append(render_rm_prompt(template, p["context"], p["b"], p["a"]))
    raws = rm_judge.remote(prompts)
    out = []
    for i, p in enumerate(pairs):
        v1, v2 = parse_verdict(raws[2 * i]), parse_verdict(raws[2 * i + 1])
        s1 = {"cand_1": 1, "cand_2": -1, "tie": 0}.get(v1)
        s2 = {"cand_1": -1, "cand_2": 1, "tie": 0}.get(v2)
        valid = [s for s in (s1, s2) if s is not None]
        out.append({**p, "verdict_ab": v1, "verdict_ba": v2,
                    "a_score": sum(valid) / len(valid) if valid else None})
    return out
