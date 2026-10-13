# Hallucination detection for medical QA (S3)

Fine-tuning Qwen3-8B (LoRA) to decide whether an answer is supported by a
knowledge passage, and finding out what such a detector really learns.

Author: Yiyan Fang · ANU MedicalAIAgent, epic MED-8 (S3 Citation & Hallucination)
Compute: NCI Gadi, `gpuhopper` (1× H200 141 GB per job), project `pp62`

## Summary

The Week 7 detector scored **99.4%** on MedHallu. Week 8 showed that this
number mostly measures writing style: in MedHallu every correct answer is a
human-written paper conclusion and every hallucinated answer is LLM-written,
so a model that never reads the knowledge already reaches 91%. Rebuilding
the training data step by step (v2 → v4) removed the shortcut, and the
detector now improves on benchmarks it was never trained on — but by far
less than 99% suggested, and it cannot check claims that need arithmetic.

Full write-up with every number, ablation and confidence interval:
[`analysis/FINDINGS.md`](analysis/FINDINGS.md).

## Main results

| model | training data | MedHallu clean¹ | MedHallu hard² | RAGTruth AUC | HaluBench AUC³ |
|---|---|---|---|---|---|
| untuned Qwen3-8B | – | 68.9% | 75.3% | 0.719 | 0.715 |
| v1 (Week 7) | MedHallu | 93.1% | 70.9% | 0.730 | 0.764 |
| v2 | + swapped real answers | 92.8% | 99.0% | 0.801 | 0.782 |
| v3 | + both answer types paraphrased | 97.2% ±0.3 (3 seeds) | 99.4% | 0.796 | 0.767 |
| **v4** | v3 data + RAGTruth train | 96.3% | 99.4% | 0.936⁴ | 0.775 |

¹ both answers rewritten by the same LLM, so writing style carries no signal.
² all answers human-written (answer-only probe: 50%).
³ never seen in training: DROP, FinanceBench, CovidQA, PubMedQA (MedHallu overlap removed).
⁴ in-domain for v4 (trained on RAGTruth); held-out for every other row.

On HaluBench, v2–v4 are within ~0.015 AUC of each other: most of the
transfer gain comes from v2. Numeric subsets stay weak for every model
(FinanceBench ≤ 0.70, DROP ≈ 0.51).

## Layout

```
code/        data preparation, training and evaluation (run on GPU nodes)
analysis/    diagnostics and reporting (CPU, seconds; run on a login node)
jobs/        PBS scripts, one per experiment
logs/        PBS stdout/stderr of every run, incl. resource usage   [not in git]
data*/       generated datasets                                    [not in git]
output/      LoRA adapters and evaluation JSONs                    [not in git]
```

Paths default to `/scratch/pp62/yf1199` and `/scratch/pp62/models/Qwen3-8B`
(`code/paths.py`). Elsewhere, set `MEDHALLU_ROOT` and `MEDHALLU_MODEL`.

## What each step is

| step | why | data script | job | output |
|---|---|---|---|---|
| v1 baseline | first fine-tuned detector | `code/prepare_data.py` | `jobs/train_v100.pbs` | `output/qwen3-8b-lora` |
| diagnosis | why 99.4%? | – | `jobs/ablation_v1.pbs` | `analysis/diagnose.py`, `answer_only_probe.py` |
| v2 | human style also under "hallucinated" | `code/prepare_data_v2.py` | `jobs/train_v2.pbs` | `output/qwen3-8b-lora-v2` |
| v3 | same author for both labels | `code/paraphrase.py` → `code/prepare_data_v3.py` | `jobs/paraphrase.pbs`, `jobs/train_v3*.pbs` | `output/qwen3-8b-lora-v3*` |
| v3b (dropped) | adversarial filtering vs the probe | `code/prepare_data_v3b.py` | `jobs/train_v3b.pbs` | `output/qwen3-8b-lora-v3b` |
| v3-full (dropped) | 4× MedHallu data | `DATA_V3_OUT=… code/prepare_data_v3.py` | `jobs/paraphrase_full.pbs`, `jobs/train_v3full.pbs` | `output/qwen3-8b-lora-v3full` |
| v4 | add data with no authorship cue | `code/prepare_ragtruth.py`, `code/prepare_data_v4.py` | `jobs/train_v4.pbs`, `jobs/train_v4rt.pbs` | `output/qwen3-8b-lora-v4` |
| held-out test | transfer to unseen data | `code/prepare_halubench.py` | `jobs/eval_halubench.pbs`, `jobs/eval_xdata.pbs` | `output/eval_*_on_*.json` |

Shared pieces: `code/train_lora.py` (LoRA training, loss on the label only),
`code/evaluate.py` (label log-likelihood scoring; per-type and per-example
output), `code/eval_ablation.py` (knowledge removed / swapped / off-question
answers), `code/nb_probe.py` (answer-only naive Bayes probe).

## Reproducing

```bash
cd /scratch/pp62/yf1199
module load python3/3.11.7
source /scratch/pp62/envs/medical-ai-py311/bin/activate   # versions: requirements.txt, output/*/env.txt

# 1. data (login node: needs internet for the HuggingFace downloads)
python3 code/prepare_data.py            # MedHallu -> data/
python3 code/prepare_data_v2.py         # -> data_v2/
python3 code/prepare_ragtruth.py        # needs data_ragtruth/{train,test}.parquet
python3 code/prepare_halubench.py       # needs data_halubench/test.parquet

# 2. GPU jobs (submit from this folder; scripts use #PBS -l wd)
qsub jobs/train_v2.pbs
qsub jobs/paraphrase.pbs                # then: python3 code/prepare_data_v3.py
qsub jobs/train_v3.pbs
python3 code/prepare_data_v4.py && qsub jobs/train_v4.pbs

# 3. tables (login node, seconds)
python3 analysis/final_report.py        # all models x all test sets
python3 analysis/bootstrap_ci.py v3     # paired bootstrap CIs vs a reference model
python3 analysis/style_check.py         # generator-style check on RAGTruth
```

Dataset sources: MedHallu (`UTAustin-AIHealth/MedHallu`), RAGTruth
(`wandb/RAGTruth-processed`, MIT), HaluBench (`PatronusAI/HaluBench`,
CC-BY-NC-2.0). Seeds are fixed (data 42; training `--seed`, default 42).

Resource use per job type and the next-phase estimate:
[`analysis/GADI_USAGE.md`](analysis/GADI_USAGE.md). A full train + evaluate
run costs 90–230 SU (≈ 1–2.5 GPU-hours).

## Limitations

- MedHallu keeps a content cue after paraphrasing (answer-only probe 78% on
  the clean slice); only new data removes it.
- The clean slice uses the Qwen3-8B paraphrase style that v3/v4 trained on.
- An answer-level yes/no classifier cannot point to the wrong claim and
  cannot verify computed numbers.
- Single run per configuration except v3 (3 seeds).

## Week 9 (MED-45): claim-level detection with probability output

Answer → atomic claims (triple + qualifiers) → each claim verified against the
evidence with label probabilities → numeric claims reason-then-score →
calibrated p_hallucination (5-fold grouped CV). Zero-shot claim checking
reaches **0.827 AUC on unseen HaluBench** (v4: 0.775; DROP 0.77 vs 0.50).
A claim verifier fine-tuned with 5-fold CV on RAGTruth gains in-domain
(0.878 claim AUC) but not on unseen data. Details, iterations and the
interface for the Confidence module: [`analysis/FINDINGS_WEEK9.md`](analysis/FINDINGS_WEEK9.md).

```bash
python3 code/claims_run.py --test data_halubench/test.jsonl --numeric-reasoning --focus --out output/claims/hb.jsonl
python3 analysis/claims_eval.py hb data_halubench/test.jsonl output/claims/hb.jsonl output/eval_v4_on_halubench.json
python3 analysis/claims_final.py        # all variants x all test sets
```
