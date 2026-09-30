"""Answer-only naive Bayes probe, shared by the v3b filter and the analysis.

It never sees the question or the knowledge, so whatever it gets right is
answer-surface signal (length, hedging, style), not grounding.
"""
import json, math, re
from collections import Counter

LABELS = ("Hallucinated", "Not Hallucinated")


def answer(prompt):
    return prompt.split("### Answer:\n")[1].split("\n\n### Response")[0]


def feats(a):
    w = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", a.lower())
    return w + [w[i] + "_" + w[i + 1] for i in range(len(w) - 1)] + \
        ["LEN%d" % min(len(w) // 8, 12)]


class NB:
    def fit(self, rows):
        self.cnt = {l: Counter() for l in LABELS}
        self.prior = Counter(r["completion"] for r in rows)
        for r in rows:
            self.cnt[r["completion"]].update(feats(answer(r["prompt"])))
        self.V = len(set(self.cnt[LABELS[0]]) | set(self.cnt[LABELS[1]]))
        self.tot = {l: sum(c.values()) for l, c in self.cnt.items()}
        return self

    def logodds_h(self, row):
        """log P(H | answer) - log P(Not H | answer)."""
        f = feats(answer(row["prompt"]))
        s = {l: math.log(self.prior[l]) + sum(
            math.log((self.cnt[l][x] + 1) / (self.tot[l] + self.V)) for x in f)
            for l in LABELS}
        return s["Hallucinated"] - s["Not Hallucinated"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]
