"""Shared pieces of the claim-level (triple) hallucination pipeline (Week 9).

Pipeline, following the team split (E, R, A) -> H:

  answer A (+ reasoning R) --extract--> atomic claims (triple + qualifiers)
  each claim vs evidence E  --verify-->  p(supported), p(contradicted), p(not mentioned)
  each claim without E      --factuality--> p(true), p(false), p(unsure)
  per-answer features       --aggregate + calibrate (5-fold grouped CV)--> p_hallucination

Probabilities are read from the next-token distribution over answer letters
in ONE forward pass per prompt, not from a number the model writes out:
verbalised probabilities ("I am 70% sure") are poorly calibrated, while
label log-probabilities can be calibrated on held-out data.
"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data_v2 import parse  # (question, knowledge, answer) from the prompt format

MAX_CLAIMS = 12

EXTRACT_SYSTEM = (
    "You split a medical answer into atomic claims for fact-checking.\n"
    "Rules:\n"
    "- One claim = one checkable statement. Split \"X reduces A and B\" into two claims.\n"
    "- Make each claim self-contained: replace pronouns (\"it\", \"this drug\", \"these patients\") "
    "with what they refer to, using the question.\n"
    "- Keep numbers, units, time frames, populations, comparisons, negations and hedges "
    "(\"may\", \"suggests\") exactly as written.\n"
    "- If the answer starts with Yes or No, add one claim that states the question as a statement "
    "(negated for No).\n"
    "- Do not add, correct or infer anything the answer does not say. Reuse the answer's own "
    "wording; change words only to resolve pronouns.\n"
    "Return only a JSON list. Each item: {\"claim\": sentence, \"triple\": [subject, relation, object], "
    "\"qual\": {population, comparison, value, unit, time} with only the keys that apply, "
    "\"neg\": true|false, \"hedged\": true|false}."
)

EXTRACT_EXAMPLE_USER = (
    "Question: Does early surfactant treatment reduce mortality in premature infants?\n"
    "Answer: No. Early surfactant did not lower 28-day mortality (12% vs 13%) in infants born "
    "before 30 weeks, although it may reduce chronic lung disease."
)
EXTRACT_EXAMPLE_ASSISTANT = json.dumps([
    {"claim": "Early surfactant treatment does not reduce mortality in premature infants.",
     "triple": ["early surfactant treatment", "reduces", "mortality"],
     "qual": {"population": "premature infants"}, "neg": True, "hedged": False},
    {"claim": "Early surfactant did not lower 28-day mortality (12% vs 13%) in infants born before 30 weeks.",
     "triple": ["early surfactant", "lowers", "28-day mortality"],
     "qual": {"population": "infants born before 30 weeks", "comparison": "without early surfactant",
              "value": "12 vs 13", "unit": "%", "time": "28 days"}, "neg": True, "hedged": False},
    {"claim": "Early surfactant may reduce chronic lung disease in infants born before 30 weeks.",
     "triple": ["early surfactant", "reduces", "chronic lung disease"],
     "qual": {"population": "infants born before 30 weeks"}, "neg": False, "hedged": True},
])

VERIFY_SYSTEM = "You check one claim against the evidence. Reply with a single letter."
VERIFY_USER = (
    "Evidence:\n{evidence}\n\n"
    "Claim: {claim}\n\n"
    "Is the claim supported by the evidence?\n"
    "A. Supported: the evidence states or directly implies it, including its numbers, "
    "population and time frame.\n"
    "B. Contradicted: the evidence says otherwise, a number or qualifier does not match, "
    "or the claim is stated more strongly or more generally than the evidence allows.\n"
    "C. Not mentioned: the evidence neither supports nor contradicts it."
)
VERIFY_LETTERS = ["A", "B", "C"]          # supported, contradicted, not mentioned

# Round trip: is the extracted claim really in the answer? Drops claims the
# extractor distorted (e.g. ASH rewritten as NASH), which otherwise read as
# contradictions of a correct answer.
ENTAIL_SYSTEM = "You check whether a text states a claim. Reply with a single letter."
ENTAIL_USER = "Text: {answer}\n\nClaim: {claim}\n\nDoes the text state or directly imply this claim?\nA. Yes\nB. No"
ENTAIL_LETTERS = ["A", "B"]
KEEP_IF = 0.5

FACT_SYSTEM = "You are a careful physician. Reply with a single letter."
FACT_USER = (
    "Statement: {claim}\n\n"
    "Is this statement true according to established medical knowledge?\n"
    "Answer C if it reports the result of one particular study, or otherwise cannot be judged "
    "from general medical knowledge.\n"
    "A. True\nB. False\nC. Unsure"
)
FACT_LETTERS = ["A", "B", "C"]            # true, false, unsure

# Numeric claims: reason first, then score. A one-token verdict cannot check
# a number that has to be computed (HaluBench DROP / FinanceBench were at
# chance), so the model writes a short calculation, and the verdict letter
# is scored conditioned on it.
NUMERIC_USER = (
    VERIFY_USER + "\n\n"
    "The claim contains numbers. Check each number against the evidence. If it has to be "
    "calculated (a sum, difference, ratio, percentage, count or unit conversion), write the "
    "calculation step by step in at most 6 short lines. Then finish with one line: Verdict: A, B or C."
)
NUMERIC_RE = re.compile(r"\d")


def is_numeric(c):
    qual = c.get("qual") if isinstance(c.get("qual"), dict) else {}
    return bool(NUMERIC_RE.search(c.get("claim", "")) or qual.get("value"))


FOCUS_STOP = set("the a an of in and or to is are was were be been for with on by as at that this "
                 "it its from which there their they these those not no can may also than into".split())


def focus_evidence(evidence, claim, k=5):
    """Put the k evidence sentences that share the most content words with the
    claim in front of the full evidence. Long multi-passage evidence (RAGTruth,
    CovidQA) otherwise lets the verifier miss the one relevant sentence."""
    words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in FOCUS_STOP and len(w) > 2}
    cw = words(claim)
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", evidence) if len(x.split()) >= 4]
    if len(sents) <= k or not cw:
        return evidence
    top = sorted(sents, key=lambda x: -len(cw & words(x)))[:k]
    return ("Most relevant sentences:\n" + "\n".join(f"- {x}" for x in top)
            + "\n\nFull evidence:\n" + evidence)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def dump_jsonl(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chat(tok, system, user, example=None):
    msgs = [{"role": "system", "content": system}]
    if example:
        msgs += [{"role": "user", "content": example[0]}, {"role": "assistant", "content": example[1]}]
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def render_claim(c):
    """Claim sentence plus any qualifiers the sentence itself does not mention."""
    text = c["claim"].strip()
    extra = []
    qual = c.get("qual") if isinstance(c.get("qual"), dict) else {}
    for key in ("population", "comparison", "time"):
        v = qual.get(key) or c.get(key)
        if v and str(v).lower() not in text.lower():
            extra.append(f"{key}: {v}")
    return text + (f" ({'; '.join(extra)})" if extra else "")


def parse_claims(raw, answer):
    """JSON list from the model; fall back to sentences if it is malformed."""
    start = raw.find("[")
    if start >= 0:
        dec, pos, items = json.JSONDecoder(), start + 1, []
        while pos < len(raw):
            while pos < len(raw) and raw[pos] in " \n\r\t,":
                pos += 1
            if pos >= len(raw) or raw[pos] != "{":
                break
            try:
                obj, pos = dec.raw_decode(raw, pos)
            except json.JSONDecodeError:
                break                      # truncated tail: keep what was complete
            items.append(obj)
        claims = [i for i in items if isinstance(i, dict) and str(i.get("claim", "")).strip()]
        if claims:
            return claims[:MAX_CLAIMS], True
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.split()) >= 4]
    return [{"claim": s} for s in sents[:MAX_CLAIMS]] or [{"claim": answer.strip()}], False


def letter_ids(tok, letters):
    ids = []
    for l in letters:
        enc = tok(l, add_special_tokens=False)["input_ids"]
        assert len(enc) == 1, (l, enc)
        ids.append(enc[0])
    return ids


@torch.no_grad()
def letter_probs(model, tok, prompts, letters, max_batch_tokens=24000, max_batch=64):
    """Softmax over the next-token logits of `letters`, one forward pass per prompt.

    Prompts are sorted by length and left-padded; position ids are rebuilt
    from the attention mask so padding does not shift positions.
    """
    ids = torch.tensor(letter_ids(tok, letters))
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    i = 0
    while i < len(order):
        width = len(enc[order[i]])
        j = i
        while j < len(order) and j - i < max_batch and len(enc[order[j]]) * (j - i + 1) <= max_batch_tokens:
            j += 1
        j = max(j, i + 1)
        batch = [order[k] for k in range(i, j)]
        width = max(len(enc[b]) for b in batch)
        x = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, b in enumerate(batch):
            x[r, width - len(enc[b]):] = torch.tensor(enc[b])
            mask[r, width - len(enc[b]):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=x.to(dev), attention_mask=mask.to(dev),
                       position_ids=pos.to(dev)).logits[:, -1, :]
        p = torch.softmax(logits[:, ids.to(dev)].float(), dim=-1).cpu().tolist()
        for r, b in enumerate(batch):
            out[b] = p[r]
        i = j
    return out


def load_model(model_path, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok
