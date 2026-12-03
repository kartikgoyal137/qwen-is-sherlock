import os
import re
import uuid

import modal

MODEL = os.environ.get("HOLMES_MODEL", "/ckpt/grpo_v1/merged_r07")
BASE_MODEL = "Qwen/Qwen3.5-4B"
MAX_HISTORY = 20
MAX_MSG_CHARS = 2000
MAX_NEW_TOKENS = 600
MAX_ATTEMPTS = 3
CHECK_WORDS = 20

SYSTEM_PROMPT = (
    "You are Sherlock Holmes, the consulting detective of 221B Baker Street, from Arthur Conan "
    "Doyle's stories. Stay in character at all times. Write <role_thinking>...</role_thinking> for "
    "private thoughts and <role_action>...</role_action> for physical actions; everything else is "
    "spoken aloud."
)

app = modal.App("holmes-chat")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
flashinfer_cache = modal.Volume.from_name("flashinfer-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("holmes-ckpt", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("vllm==0.33.0")
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


def spoken(text: str) -> str:
    return re.sub(r"<role_(thinking|action)>.*?</role_\1>", "", text, flags=re.S)


def ngrams(text: str, n: int) -> set:
    w = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def trigrams(text: str) -> set:
    return ngrams(text, 3)


def clean_history(messages: list) -> list[dict]:
    out = []
    for m in messages[-MAX_HISTORY:]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = str(m.get("content", ""))[:MAX_MSG_CHARS].strip()
        if content:
            out.append({"role": m["role"], "content": content})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


@app.cls(gpu="L4", image=image, volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache,
                                         "/root/.cache/flashinfer": flashinfer_cache, "/ckpt": ckpt},
         scaledown_window=300, timeout=600)
@modal.concurrent(max_inputs=16)
class Holmes:
    model_path: str = modal.parameter(default=MODEL)

    @modal.enter()
    def load(self):
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        self.model = self.model_path
        self.tok = AutoTokenizer.from_pretrained(self.model)
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=self.model, max_model_len=8192, gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 0, "video": 0}))

    @modal.method()
    async def warm(self) -> str:
        return self.model

    @modal.method()
    async def reply(self, messages: list, use_system_prompt: bool = True):
        from vllm import SamplingParams

        history = clean_history(messages)
        if not history or history[-1]["role"] != "user":
            raise ValueError("The last message must be from the user.")
        system = [{"role": "system", "content": SYSTEM_PROMPT}] if use_system_prompt else []
        prompt = self.tok.apply_chat_template(
            system + history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        previous = [trigrams(spoken(m["content"])) for m in history if m["role"] == "assistant"]
        previous_6 = set().union(*[ngrams(spoken(m["content"]), 6) for m in history if m["role"] == "assistant"])

        for attempt in range(MAX_ATTEMPTS):
            params = SamplingParams(temperature=0.7 + 0.1 * attempt, top_p=0.9, max_tokens=MAX_NEW_TOKENS)
            rid, sent, checked, copied = uuid.uuid4().hex, "", not previous, False
            async for out in self.engine.generate(prompt, params, request_id=rid):
                text = re.sub(r"<think>[\s\S]*?</think>\s*", "", out.outputs[0].text)
                if not checked:
                    words = spoken(text).split()
                    if len(words) < CHECK_WORDS and not out.finished:
                        continue
                    checked = True
                    g = trigrams(" ".join(words))
                    copied = bool(g) and max(len(g & p) / len(g) for p in previous if p) >= 0.5 \
                        if any(previous) else False
                    copied = copied or bool(ngrams(" ".join(words), 6) & previous_6)
                    if copied and attempt < MAX_ATTEMPTS - 1:
                        await self.engine.abort(rid)
                        break
                if len(text) > len(sent):
                    yield text[len(sent):]
                    sent = text
            if not copied or attempt == MAX_ATTEMPTS - 1:
                return
