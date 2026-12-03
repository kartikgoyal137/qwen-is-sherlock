import json
import re
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3.5-4B"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/holmes_watson/holmes"

app = modal.App("holmes-sft")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("holmes-ckpt", create_if_missing=True)

train_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "git")
    .env({"CC": "gcc", "CXX": "g++", "TORCH_CUDA_ARCH_LIST": "9.0"})
    .pip_install(
        "torch==2.14.0", "transformers==5.23.0", "peft==0.22.0", "accelerate==1.16.0",
        "datasets==5.2.0", "flash-linear-attention==0.6.0", "ninja", "packaging", "wheel",
    )
    .run_commands("CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 pip install --no-build-isolation causal-conv1d==1.7.0")
    .pip_install("torchvision==0.29.0", "pillow")
)

LORA_TARGET_REGEX = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    r"|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
)
MAX_LEN = 4096


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_examples(tokenizer, scenes: list[dict]) -> list[dict]:
    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    examples = []
    for s in scenes:
        msgs = s["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt = tokenizer.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(m["content"], add_special_tokens=False)["input_ids"] + [eot]
            ids = p_ids + t_ids
            if len(ids) > MAX_LEN:
                ids = ids[-MAX_LEN:]
                p_len = MAX_LEN - len(t_ids)
            else:
                p_len = len(p_ids)
            examples.append({"input_ids": ids, "labels": [-100] * p_len + t_ids})
    return examples


def load_model_and_tokenizer(base_model: str = BASE_MODEL):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
    return model, tok


@app.function(gpu="H100", image=train_image, volumes={"/root/.cache/huggingface": hf_cache, "/ckpt": ckpt},
              timeout=1800)
def probe(train_scenes: list[dict]) -> dict:
    import importlib.util
    import time

    import torch
    from peft import LoraConfig, get_peft_model

    model, tok = load_model_and_tokenizer()
    linear_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    matched = [n for n in linear_names if re.fullmatch(LORA_TARGET_REGEX, n)]
    lm_linear = [n for n in linear_names if "language_model" in n]
    suffixes = sorted({n.split(".")[-1] for n in lm_linear})
    unmatched_suffixes = sorted({n.split(".")[-1] for n in lm_linear if n not in matched})

    exs = build_examples(tok, train_scenes[:3])
    prompt_tail = tok.decode(exs[0]["input_ids"][: exs[0]["labels"].index(next(x for x in exs[0]["labels"] if x != -100))][-40:])
    target_text = tok.decode([t for t in exs[0]["labels"] if t != -100])

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                                             target_modules=LORA_TARGET_REGEX, task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    batch = exs[0]
    ids = torch.tensor([batch["input_ids"]], device="cuda")
    labels = torch.tensor([batch["labels"]], device="cuda")
    step_seconds = []
    for _ in range(3):
        t0 = time.time()
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        torch.cuda.synchronize()
        step_seconds.append(round(time.time() - t0, 2))
    return {
        "fla_installed": importlib.util.find_spec("fla") is not None,
        "causal_conv1d_installed": importlib.util.find_spec("causal_conv1d") is not None,
        "fwd_bwd_seconds_per_step": step_seconds,
        "n_linear_language_model": len(lm_linear),
        "lm_linear_suffixes": suffixes,
        "n_lora_targets": len(matched),
        "unmatched_lm_suffixes": unmatched_suffixes,
        "trainable_params": trainable, "total_params": total,
        "prompt_tail": prompt_tail, "target_head": target_text[:200], "target_tail": target_text[-40:],
        "example_len": len(batch["input_ids"]), "step_loss": round(loss.item(), 4),
        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }


@app.function(gpu="H100", image=train_image, volumes={"/root/.cache/huggingface": hf_cache, "/ckpt": ckpt},
              timeout=4 * 3600)
def train(train_scenes: list[dict], test_scenes: list[dict], run_name: str, epochs: int = 3,
          lr: float = 1e-4, rank: int = 32, base_model: str = BASE_MODEL) -> dict:
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Trainer, TrainingArguments

    out = Path("/ckpt") / run_name
    model, tok = load_model_and_tokenizer(base_model)
    train_ex = build_examples(tok, train_scenes)
    eval_ex = build_examples(tok, test_scenes)
    random.Random(0).shuffle(train_ex)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGET_REGEX, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
        ids = torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch])
        labels = torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])
        attn = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}

    args = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=4,
        lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0, bf16=True,
        logging_steps=5, eval_strategy="epoch", save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ex, eval_dataset=eval_ex, data_collator=collate)
    trainer.train()

    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "merged", safe_serialization=True)
    tok.save_pretrained(out / "merged")
    AutoProcessor.from_pretrained(base_model).save_pretrained(out / "merged")
    log = {"run_name": run_name, "base_model": base_model, "n_train_examples": len(train_ex), "n_eval_examples": len(eval_ex),
           "epochs": epochs, "lr": lr, "rank": rank, "log_history": trainer.state.log_history}
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    ckpt.commit()
    return log


@app.function(image=train_image, volumes={"/root/.cache/huggingface": hf_cache, "/ckpt": ckpt}, timeout=1800)
def save_processor(merged_dir: str, base_model: str = BASE_MODEL) -> list[str]:
    from transformers import AutoProcessor

    AutoProcessor.from_pretrained(base_model).save_pretrained(merged_dir)
    ckpt.commit()
    return sorted(p.name for p in Path(merged_dir).iterdir())


@app.local_entrypoint()
def main(mode: str = "probe", run_name: str = "sft_v1", epochs: int = 3, lr: float = 1e-4, rank: int = 32,
         base_model: str = BASE_MODEL, data_dir: str = ""):
    data = ROOT / data_dir if data_dir else DATA
    train_scenes = load_jsonl(data / "train.jsonl")
    if mode == "probe":
        print(json.dumps(probe.remote(train_scenes), indent=2))
    elif mode == "train":
        log = train.remote(train_scenes, load_jsonl(data / "test.jsonl"), run_name, epochs, lr, rank, base_model)
        out = ROOT / "eval/results" / run_name
        out.mkdir(parents=True, exist_ok=True)
        (out / "train_log.json").write_text(json.dumps(log, indent=2))
        evals = [h for h in log["log_history"] if "eval_loss" in h]
        trains = [h for h in log["log_history"] if "loss" in h]
        print(json.dumps({"examples": log["n_train_examples"], "first_train_loss": trains[0]["loss"] if trains else None,
                          "last_train_loss": trains[-1]["loss"] if trains else None,
                          "eval_loss_by_epoch": [round(h["eval_loss"], 4) for h in evals]}, indent=2))
    elif mode == "fixproc":
        print(save_processor.remote(f"/ckpt/{run_name}/merged"))
    else:
        raise SystemExit("mode must be probe | train | fixproc")
