import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HOLMES, WATSON = "Sherlock Holmes", "Dr. John Watson"
CANON = {
    "Sherlock Holmes": HOLMES,
    "Dr. John Watson": WATSON,
    "Dr. Watson": WATSON,
    "John Watson": WATSON,
    "Major John Hamish Watson": WATSON,
    "Watson": WATSON,
}
TARGETS = {"holmes": HOLMES, "watson": WATSON}
DUP_THRESHOLD = 0.5
TEST_FRACTION = 0.15

TAG = re.compile(r"<(role_thinking|role_action|system_thinking)>.*?</\1>", re.S)


def spoken(text):
    return re.sub(r"\W+", " ", TAG.sub("", text or "")).strip().lower()


def trigrams(scene):
    words = " ".join(spoken(d["text"]) for d in scene["turns"]).split()
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def containment(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def chapter_key(rec):
    key = re.sub(r"\W+", " ", rec.get("chapter", "")).strip().lower()
    return re.sub(r"^(adventure|chapter|part)\s+[ivxlc\d]+\s+", "", key)


def to_scene(rec):
    conv = rec["conversation"][0]
    turns = []
    for d in conv.get("dialogues", []):
        text = d.get("response") or d.get("origin_response") or ""
        if not text.strip():
            continue
        name = CANON.get(d["character"], d["character"])
        turns.append({"speaker": name, "text": text.strip()})
    return {
        "id": rec.get("trace_id_book_chapter"),
        "book": rec["book_name"],
        "chapter": rec.get("chapter", ""),
        "chapter_key": chapter_key(rec),
        "scenario": conv.get("scenario") or conv.get("orig_scenario") or "",
        "profiles": rec.get("character_datasets", {}),
        "turns": turns,
    }


def profile_for(scene, target):
    for raw_name, p in scene["profiles"].items():
        if CANON.get(raw_name) == target:
            return p
    return {}


def system_prompt(scene, target):
    p = profile_for(scene, target)
    parts = [f"You are {target} from Arthur Conan Doyle's Sherlock Holmes stories."]
    if p.get("enhanced_character_profile"):
        parts.append("**Character Profile**\n" + p["enhanced_character_profile"])
    if p.get("enhanced_background"):
        parts.append("**Background**\n" + p["enhanced_background"])
    if p.get("enhanced_motivation"):
        parts.append("**Current Motivation**\n" + p["enhanced_motivation"])
    if scene["scenario"]:
        parts.append("**Scenario**\n" + scene["scenario"])
    parts.append(
        "Stay in character. Write <role_thinking>...</role_thinking> for private thoughts and "
        "<role_action>...</role_action> for physical actions; everything else is spoken aloud."
    )
    return "\n\n".join(parts)


def to_sample(scene, target):
    messages = [{"role": "system", "content": system_prompt(scene, target)}]
    buffer = []
    n_assistant = 0
    for t in scene["turns"]:
        if t["speaker"] == target:
            if buffer:
                messages.append({"role": "user", "content": "\n\n".join(buffer)})
                buffer = []
            elif messages[-1]["role"] == "assistant":
                messages[-1]["content"] += "\n\n" + t["text"]
                n_assistant += 1
                continue
            else:
                messages.append({"role": "user", "content": "(The scene begins.)"})
            messages.append({"role": "assistant", "content": t["text"]})
            n_assistant += 1
        else:
            visible = re.sub(r"<role_thinking>.*?</role_thinking>", "", t["text"], flags=re.S).strip()
            if visible:
                buffer.append(f"{t['speaker']}: {visible}")
    if n_assistant == 0:
        return None
    return {"id": scene["id"], "book": scene["book"], "chapter": scene["chapter"], "messages": messages}


def is_test(chapter_key):
    h = int(hashlib.sha1(chapter_key.encode()).hexdigest(), 16)
    return (h % 1000) / 1000 < TEST_FRACTION


def main(base):
    base = Path(base)
    scenes = [to_scene(json.loads(l)) for l in open(base / "records.jsonl", encoding="utf-8")]
    scenes = [s for s in scenes if s["turns"]]

    def pair_lines(s):
        return sum(t["speaker"] in (HOLMES, WATSON) for t in s["turns"])

    kept, dropped, kept_grams = [], [], []
    for s in sorted(scenes, key=pair_lines, reverse=True):
        grams = trigrams(s)
        dup_of = next((k for k, kg in zip(kept, kept_grams) if containment(grams, kg) >= DUP_THRESHOLD), None)
        if dup_of:
            dropped.append({"id": s["id"], "duplicate_of": dup_of["id"]})
        else:
            kept.append(s)
            kept_grams.append(grams)

    report = {"scenes_in": len(scenes), "scenes_kept": len(kept), "scenes_dropped_as_duplicates": len(dropped)}
    for key, target in TARGETS.items():
        out = base / key
        out.mkdir(exist_ok=True)
        counts = collections.Counter()
        with open(out / "train.jsonl", "w", encoding="utf-8") as ftr, open(out / "test.jsonl", "w", encoding="utf-8") as fte:
            for s in kept:
                sample = to_sample(s, target)
                if not sample:
                    continue
                split = "test" if is_test(s["chapter_key"]) else "train"
                (fte if split == "test" else ftr).write(json.dumps(sample, ensure_ascii=False) + "\n")
                lines = sum(t["speaker"] == target for t in s["turns"])
                words = sum(len(spoken(t["text"]).split()) for t in s["turns"] if t["speaker"] == target)
                counts[f"{split}_samples"] += 1
                counts[f"{split}_lines"] += lines
                counts[f"{split}_spoken_words"] += words
        report[key] = dict(counts)

    with open(base / "pair_eval_scenes.jsonl", "w", encoding="utf-8") as f:
        n = 0
        for s in kept:
            speakers = {t["speaker"] for t in s["turns"]}
            if HOLMES in speakers and WATSON in speakers and is_test(s["chapter_key"]):
                f.write(json.dumps({k: s[k] for k in ("id", "book", "chapter", "scenario", "turns")}, ensure_ascii=False) + "\n")
                n += 1
        report["pair_eval_scenes"] = n
    report["test_chapters"] = sorted({s["chapter"] for s in kept if is_test(s["chapter_key"])})
    report["dropped"] = dropped
    (base / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
