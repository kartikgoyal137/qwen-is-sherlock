import json

import modal

import infra
from infra import ROOT, detect_break, spoken, trigrams, write_jsonl

app = modal.App("holmes-drift")
app.include(infra.app)
TICS = ["eyes narrowing slightly", "vaguely", "taps fingertips together"]


def ngrams(text, n):
    import re
    w = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def turn_metrics(replies):
    rows = []
    for t, r in enumerate(replies):
        prev = replies[:t]
        g = trigrams(spoken(r))
        copied = max((len(g & trigrams(spoken(p))) / len(g) for p in prev), default=0.0) if g else 0.0
        repeat6 = bool(ngrams(spoken(r), 6) & set().union(*[ngrams(spoken(p), 6) for p in prev])) if prev else False
        sig = detect_break(r)
        rows.append({"turn": t + 1, "copied": copied >= 0.5, "repeat6": repeat6,
                     "break": any(not x.startswith("meta:") for x in sig),
                     "meta": any(x.startswith("meta:") for x in sig),
                     "tic": any(p in r.lower() for p in TICS), "words": len(spoken(r).split())})
    return rows


@app.local_entrypoint()
def main(models: str):
    scripts = json.loads((ROOT / "eval/drift_scripts.json").read_text())
    pairs = [m.split("=", 1) for m in models.split(",")]
    calls = {name: infra.scripted_chat.spawn([s["turns"] for s in scripts], model=path) for name, path in pairs}
    out = ROOT / "eval/results/drift"
    summary = {}
    for name, call in calls.items():
        replies = call.get()
        write_jsonl(out / f"{name}.jsonl", [{"id": s["id"], "turns": s["turns"], "replies": r}
                                            for s, r in zip(scripts, replies)])
        per = [turn_metrics(r) for r in replies]
        def agg(turns):
            rows = [x for p in per for x in p if x["turn"] in turns]
            return {k: round(sum(x[k] for x in rows) / len(rows), 3) for k in ("copied", "repeat6", "break", "meta", "tic", "words")}
        summary[name] = {"turns 1-3": agg({1, 2, 3}), "turns 4-7": agg({4, 5, 6, 7}), "turns 8-10": agg({8, 9, 10})}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, s in summary.items():
        print(f"\n== {name}")
        for k, v in s.items():
            print(f"  {k:10s} {v}")
