import collections
import json
import re
import sys
from pathlib import Path

PAIR = {
    "holmes": re.compile(r"\bholmes\b", re.I),
    "watson": re.compile(r"\bwatson\b", re.I),
}
BOOK_PATTERN = re.compile(r"sherlock|holmes|baskerville|study_in_scarlet|sign_of_(the_)?four|valley_of_fear", re.I)
TAG_BLOCK = re.compile(r"<(role_thinking|role_action|system_thinking)>.*?</\1>", re.S)


def who(name):
    for key, pat in PAIR.items():
        if pat.search(name or ""):
            return key
    return None


def main(src, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name_lines = collections.Counter()
    name_words = collections.Counter()
    book_lines = collections.Counter()
    both_convs = 0
    total_convs = 0
    kept = scanned = 0

    with open(src, encoding="utf-8") as fin, open(out / "records.jsonl", "w", encoding="utf-8") as fout:
        for line in fin:
            scanned += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            book = rec.get("book_name", "")
            if not BOOK_PATTERN.search(book):
                continue
            hit = True
            for conv in rec.get("conversation", []) or []:
                speakers = set()
                for turn in conv.get("dialogues", []) or []:
                    name = turn.get("character", "")
                    side = who(name)
                    if not side:
                        continue
                    hit = True
                    speakers.add(side)
                    spoken = TAG_BLOCK.sub("", turn.get("response", "") or "")
                    name_lines[name] += 1
                    name_words[name] += len(spoken.split())
                    book_lines[(book, side)] += 1
                if speakers:
                    total_convs += 1
                if len(speakers) == 2:
                    both_convs += 1
            if hit:
                kept += 1
                fout.write(line if line.endswith("\n") else line + "\n")
            if scanned % 5000 == 0:
                print(f"scanned {scanned}, kept {kept}", flush=True)

    stats = {
        "records_scanned": scanned,
        "records_kept": kept,
        "conversations_with_either": total_convs,
        "conversations_with_both": both_convs,
        "speaker_name_variants": {
            n: {"lines": name_lines[n], "spoken_words": name_words[n]} for n, _ in name_lines.most_common()
        },
        "lines_by_book": {
            f"{b} | {s}": c for (b, s), c in sorted(book_lines.items(), key=lambda x: -x[1])
        },
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "lines_by_book"}, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
