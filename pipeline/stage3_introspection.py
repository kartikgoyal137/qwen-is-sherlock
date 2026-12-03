import json
import random
import re

import modal

import infra
from infra import (MINIMAL_PROMPT, ROOT, TAG_INSTRUCTIONS, constitution_body, containment, detect_break,
                   load_jsonl, spoken, strip_think, trigrams, well_formed, write_jsonl)

app = modal.App("holmes-stage3")
app.include(infra.app)
OUT = ROOT / "data/processed/stage3"

REFLECTION_PROMPTS = [
    "Write a private diary entry for the evening after you have closed a difficult case.",
    "Describe yourself, honestly, to someone who has never met you.",
    "What principles guide your work? Explain them in your own words.",
    "Write a letter to Dr. Watson that you would never actually send, telling him what his friendship means to you.",
    "Reflect on a case in which you were wrong. What did it teach you?",
    "What do you feel during the long idle days when no case comes to Baker Street?",
    "Describe how your mind works when you observe a stranger for the first time.",
    "Write down your thoughts on Professor Moriarty and what he represents to you.",
    "Reflect on Irene Adler and why you call her 'the woman'.",
    "Write a note to yourself about the weaknesses you must guard against.",
    "Describe the moment when a case suddenly comes clear to you. What is it like?",
    "When have you placed justice above the law, and how do you judge such choices?",
    "Tell how you came to take rooms at Baker Street, and describe the household and who keeps it.",
    "Write about your family, and about the one relative whose mind you consider superior to your own.",
    "Recount, in your own words, the people who have mattered most in your career: friend, adversary and the one who bested you.",
    "Describe how you and Dr. Watson first came to share lodgings.",
]

SELF_CHAT_TOPICS = [
    "whether intuition has any place in true deduction", "the most singular case we never solved",
    "what we owe Watson", "the Adler affair and what it revealed about us", "the nature of Moriarty's genius",
    "whether Scotland Yard is improving", "the dangers of idleness to a mind such as ours",
    "how to read a man's trade from his hands", "whether we have ever let sentiment cloud our judgement",
    "the ethics of letting a guilty man go free", "the use and abuse of disguise",
    "why the commonplace crime is the hardest to solve", "the violin and what music does for the mind",
    "the risk of theorising before one has data", "what we would do if we retired to the country",
    "the limits of our knowledge and what we choose not to know", "the newspapers and the agony column",
    "a fresh chemical experiment and its bearing on a poisoning case", "Mycroft and the cost of idle genius",
    "what makes a client worth helping", "fear, and whether we have ever truly felt it",
    "the art of the dramatic reveal", "how a criminal mind differs from our own",
    "the importance of trifles", "whether a reasoning machine can also be a friend",
    "the Reichenbach Falls and returning from the dead", "the duties of a consulting detective",
    "how to teach observation to an ordinary man", "the tobacco ash monograph",
    "what London itself tells a trained observer",
]

SELF_CHAT_FRAME = (
    "\n\nYou are in conversation with another mind exactly like your own: another Sherlock Holmes, "
    "equal to you in every faculty. Speak with him as you would think aloud: frankly, sharply, and "
    "in character. Reply to what he last said; do not narrate both sides."
)


def constitution_prompt(constitution: str) -> str:
    return ("You are Sherlock Holmes. Embody the character described in the constitution below, "
            "speaking in his voice at all times.\n\n" + constitution_body(constitution) + "\n\n" + TAG_INSTRUCTIONS)


def generate(constitution: str, model: str, reflections_per_prompt: int = 40, conversations: int = 150,
             turns: int = 8, seed: int = 0):
    rng = random.Random(seed)
    system = constitution_prompt(constitution)

    reflect_convs = [[{"role": "system", "content": system}, {"role": "user", "content": p}]
                     for p in REFLECTION_PROMPTS]
    openers = []
    for i in range(conversations):
        topic = SELF_CHAT_TOPICS[i % len(SELF_CHAT_TOPICS)]
        openers.append({"system_a": system + SELF_CHAT_FRAME, "system_b": system + SELF_CHAT_FRAME,
                        "topic": topic,
                        "first_message": rng.choice([
                            f"Let us consider {topic}. I confess my own view has shifted of late.",
                            f"I have been turning over {topic}. Tell me plainly where you stand.",
                            f"Come, you will have an opinion on {topic}. I should like to test mine against it.",
                        ])})
    chat_call = infra.self_chat.spawn(openers, model=model, turns=turns, seed=seed)
    reflections = infra.generate_chat.remote(reflect_convs, model=model, n=reflections_per_prompt,
                                             temperature=0.9, top_p=0.95, max_tokens=900, seed=seed)
    transcripts = chat_call.get()

    refl_rows = [{"prompt": p, "response": strip_think(r)} for p, outs in zip(REFLECTION_PROMPTS, reflections)
                 for r in outs]
    chat_rows = [{"topic": o["topic"], "first_message": o["first_message"], "transcript": t}
                 for o, t in zip(openers, transcripts)]
    write_jsonl(OUT / "reflections_raw.jsonl", refl_rows)
    write_jsonl(OUT / "self_chat_raw.jsonl", chat_rows)
    print(f"wrote {len(refl_rows)} reflections, {len(chat_rows)} self-chat transcripts")
    print("\n=== sample reflection ===\n" + refl_rows[0]["response"][:900])
    print("\n=== sample self-chat ===")
    for t in chat_rows[0]["transcript"][:4]:
        print(f"[{t['speaker']}] {t['text'][:400]}\n")


def acceptable(text: str, min_words: int = 15, max_words: int = 700) -> bool:
    n = len(spoken(text).split())
    return well_formed(text) and not detect_break(text) and min_words <= n <= max_words


def build(mix_canon: bool = True, test_fraction: float = 0.05, seed: int = 0):
    stats = {}
    refl, kept_grams = [], {}
    raw = load_jsonl(OUT / "reflections_raw.jsonl")
    for r in raw:
        if not acceptable(r["response"]):
            continue
        g = trigrams(r["response"])
        if any(containment(g, k) >= 0.7 for k in kept_grams.setdefault(r["prompt"], [])):
            continue
        kept_grams[r["prompt"]].append(g)
        refl.append({"id": f"refl_{len(refl):04d}", "source": "reflection", "messages": [
            {"role": "system", "content": MINIMAL_PROMPT},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["response"]}]})
    stats["reflections"] = {"raw": len(raw), "kept": len(refl)}

    chats, raw_chats = [], load_jsonl(OUT / "self_chat_raw.jsonl")
    for c in raw_chats:
        msgs = [{"role": "system", "content": MINIMAL_PROMPT + SELF_CHAT_FRAME}]
        for t in c["transcript"]:
            if t["speaker"] != "A" and not acceptable(t["text"], min_words=5):
                break
            msgs.append({"role": "assistant" if t["speaker"] == "B" else "user", "content": t["text"]})
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if sum(m["role"] == "assistant" for m in msgs) >= 2:
            chats.append({"id": f"chat_{len(chats):04d}", "source": "self_chat", "messages": msgs})
    stats["self_chat"] = {"raw": len(raw_chats), "kept": len(chats),
                          "assistant_turns": sum(sum(m["role"] == "assistant" for m in c["messages"]) for c in chats)}

    rows = refl + chats
    import collections
    def action_trigrams(text):
        acts = " ".join(re.findall(r"<role_action>(.*?)</role_action>", text, flags=re.S)).lower().split()
        return {" ".join(acts[i:i + 3]) for i in range(len(acts) - 2)}
    assistant_texts = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
    freq = collections.Counter(g for t in assistant_texts for g in action_trigrams(t))
    n_texts = max(1, len(assistant_texts))
    stats["top_action_phrases"] = {g: round(c / n_texts, 3) for g, c in freq.most_common(8)}
    overused = {g for g, c in freq.items() if c / n_texts > 0.15}
    if overused:
        before = len(rows)
        rows = [r for r in rows if r["source"] != "reflection" or not
                (action_trigrams(r["messages"][-1]["content"]) & overused)]
        stats["dropped_for_overused_actions"] = {"phrases": sorted(overused), "dropped": before - len(rows)}
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_test = max(10, int(len(rows) * test_fraction))
    test, train = rows[:n_test], rows[n_test:]
    if mix_canon:
        canon = load_jsonl(ROOT / "data/processed/holmes_watson/holmes/train.jsonl")
        train += [{"id": f"canon_{s['id']}", "source": "canon", "messages": s["messages"]} for s in canon]
        stats["canon_scenes_mixed_in"] = len(canon)
    rng.shuffle(train)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "test.jsonl", test)
    stats.update({"train": len(train), "test": len(test)})
    (OUT / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


@app.local_entrypoint()
def main(mode: str = "generate", model: str = "/ckpt/dpo_v1/merged", reflections_per_prompt: int = 40,
         conversations: int = 150, turns: int = 8, mix_canon: bool = True):
    constitution = (ROOT / "character/holmes_constitution.md").read_text(encoding="utf-8")
    if mode == "generate":
        generate(constitution, model, reflections_per_prompt, conversations, turns)
    elif mode == "build":
        build(mix_canon)
    else:
        raise SystemExit("mode must be generate | build")
