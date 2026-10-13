"""Summarise LIME explanations (output/lime/answerlevel.jsonl).

Per model (base, v1, v4):
  evidence_share   share of total |weight| on evidence words
  per_word_ratio   mean |weight| per answer word / per evidence word
  style_share      share of answer |weight| on the style lexicon: the 40
                   answer words that best separate the two labels in the
                   v1 training data (answer-only naive Bayes cues, Week 8)
  r2               fit quality of the local LIME model
plus the answer words most often pushing towards "Hallucinated".
Figures: analysis/figs/lime_evidence_share.png, lime_example.png
"""
import json, os, re, sys
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from claims_common import load_jsonl
from paths import ROOT

MODELS = ["base", "v1", "v4"]
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())


def style_lexicon(k=40, min_count=50):
    cnt = {lab: Counter() for lab in ("Hallucinated", "Not Hallucinated")}
    for line in open(f"{ROOT}/data/train.jsonl"):
        r = json.loads(line)
        a = r["prompt"].split("### Answer:\n")[1].split("\n\n### Response")[0]
        cnt[r["completion"]].update(set(norm(w) for w in a.split() if norm(w)))
    tot = {l: sum(c.values()) for l, c in cnt.items()}
    vocab = [w for w in set(cnt["Hallucinated"]) | set(cnt["Not Hallucinated"])
             if cnt["Hallucinated"][w] + cnt["Not Hallucinated"][w] >= min_count]
    lr = {w: np.log((cnt["Hallucinated"][w] + 1) / tot["Hallucinated"]) - np.log((cnt["Not Hallucinated"][w] + 1) / tot["Not Hallucinated"]) for w in vocab}
    s = sorted(vocab, key=lambda w: lr[w])
    return set(s[:k // 2]) | set(s[-k // 2:]), s[-10:], s[:10]


def main():
    rows = load_jsonl(f"{ROOT}/output/lime/answerlevel.jsonl")
    lex, h_cues, nh_cues = style_lexicon()
    stats = defaultdict(lambda: defaultdict(list))
    pushes = defaultdict(Counter)
    for r in rows:
        w = np.abs(np.array(r["weights"])); na = r["n_answer_words"]
        aw, kw = w[:na], w[na:]
        st = stats[r["model"]]
        st["evidence_share"].append(kw.sum() / max(w.sum(), 1e-9))
        st["per_word_ratio"].append(aw.mean() / max(kw.mean(), 1e-9))
        lexmask = np.array([norm(x) in lex for x in r["words"][:na]])
        st["style_share"].append(aw[lexmask].sum() / max(aw.sum(), 1e-9))
        st["r2"].append(r["r2"])
        if r["gold"] == "Hallucinated":
            signed = np.array(r["weights"][:na])
            for j in np.argsort(-signed)[:3]:
                if signed[j] > 0:
                    pushes[r["model"]][norm(r["words"][j])] += 1
    res = {m: {k: float(np.mean(v)) for k, v in stats[m].items()} for m in MODELS if m in stats}
    res["_lexicon_examples"] = {"hallucinated_cues": h_cues, "correct_cues": nh_cues}
    res["_top_pushing_words"] = {m: pushes[m].most_common(12) for m in MODELS}
    json.dump(res, open(f"{ROOT}/analysis/lime_results.json", "w"), indent=2)

    print(f"{'model':6s} {'evidence share':>15s} {'answer/evidence per-word':>25s} {'style share of answer':>22s} {'LIME R2':>8s}")
    for m in MODELS:
        r = res[m]
        print(f"{m:6s} {r['evidence_share']:15.1%} {r['per_word_ratio']:25.1f} {r['style_share']:22.1%} {r['r2']:8.2f}")
    print("style cues (H):", h_cues, "\nstyle cues (not H):", nh_cues)
    for m in MODELS:
        print(f"top words pushing towards 'Hallucinated' ({m}):", pushes[m].most_common(12))

    os.makedirs(f"{ROOT}/analysis/figs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    vals = [res[m]["evidence_share"] * 100 for m in MODELS]
    ax.bar(["untuned base", "v1 (Week 7)", "v4 (Week 8)"], vals, color=["#9AA5B1", "#E4572E", "#17998A"])
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center")
    ax.set_ylabel("% of LIME weight on evidence words"); ax.set_ylim(0, max(vals) * 1.25 + 5)
    ax.set_title("Where each detector looks (LIME, 100 MedHallu answers)"); fig.tight_layout()
    fig.savefig(f"{ROOT}/analysis/figs/lime_evidence_share.png", dpi=150); plt.close(fig)

    # one hallucinated example: top answer words for each model
    ex = next(r["id"] for r in rows if r["gold"] == "Hallucinated" and r["model"] == "v1")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=False)
    for ax, m in zip(axes, MODELS):
        r = next(x for x in rows if x["id"] == ex and x["model"] == m)
        wts = np.array(r["weights"]); idx = np.argsort(-np.abs(wts))[:10][::-1]
        labels = [("[A] " if j < r["n_answer_words"] else "[E] ") + r["words"][j][:18] for j in idx]
        ax.barh(range(len(idx)), wts[idx], color=["#E4572E" if wts[j] > 0 else "#17998A" for j in idx])
        ax.set_yticks(range(len(idx))); ax.set_yticklabels(labels, fontsize=8); ax.set_title(m)
    fig.suptitle("Top-10 LIME words for one hallucinated answer ([A] answer word, [E] evidence word; red = towards hallucinated)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{ROOT}/analysis/figs/lime_example.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
