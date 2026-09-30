"""LoRA fine-tuning for MedHallu hallucination detection.

Runs on both V100 (gpuvolta) and A100 (dgxa100): pass --precision fp16 for
V100, --precision bf16 for A100. The differences that matter:

  * V100 is compute capability 7.0 and has no bfloat16 hardware, so it must
    use fp16. fp16 has a far narrower exponent range than bf16, so gradients
    can overflow to inf or underflow to zero and the loss turns into NaN.
    Two guards are applied below: the LoRA parameters are kept in fp32 (only
    the frozen base weights are 16-bit), and gradients are clipped.

  * V100 has 32GB against A100's 80GB. Qwen3-8B is ~16GB in 16-bit, so on
    V100 the per-device batch size has to be 1 and the model is spread over
    two cards; on A100 it fits on one card with room for a larger batch.

Other choices, the same on both:

  * No 4-bit quantisation. bitsandbytes needs compute capability 7.5+ for
    NF4, so it is not even available on V100, and on A100 the memory it
    would save is not needed.

  * Loss is computed on the completion only. Prompt tokens are masked with
    -100, so the model is scored purely on whether it emits "Hallucinated" /
    "Not Hallucinated" rather than on reproducing the question and
    knowledge. With a ~400-token prompt and a 2-token answer, training on
    the full sequence would spend nearly all the gradient signal on the
    wrong thing.

  * Plain transformers Trainer rather than TRL's SFTTrainer, to avoid
    depending on TRL's fast-moving config API.
"""

import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

MAX_LENGTH = 1024


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_dataset(path, tokenizer, limit=None, max_length=MAX_LENGTH):
    """Tokenise prompt+completion, masking the prompt out of the loss."""
    rows = load_jsonl(path)
    if limit:
        rows = rows[:limit]

    features = {"input_ids": [], "attention_mask": [], "labels": []}
    n_truncated = 0

    for row in rows:
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(row["completion"] + tokenizer.eos_token,
                                   add_special_tokens=False)["input_ids"]

        # Truncate the PROMPT from the left when the pair is too long, so the
        # completion is never cut off. Knowledge passages vary a lot in
        # length, and losing the answer label would silently corrupt the
        # training signal for that example.
        overflow = len(prompt_ids) + len(completion_ids) - max_length
        if overflow > 0:
            prompt_ids = prompt_ids[overflow:]
            n_truncated += 1

        features["input_ids"].append(prompt_ids + completion_ids)
        features["attention_mask"].append([1] * (len(prompt_ids) + len(completion_ids)))
        features["labels"].append([-100] * len(prompt_ids) + completion_ids)

    print(f"{path}: {len(rows)} examples, {n_truncated} prompts truncated",
          flush=True)
    return Dataset.from_dict(features)


def collate(batch, pad_id):
    """Right-pad a batch; padding is masked out of attention and of loss."""
    width = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for b in batch:
        pad = width - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * pad)
        out["attention_mask"].append(b["attention_mask"] + [0] * pad)
        out["labels"].append(b["labels"] + [-100] * pad)
    return {k: torch.tensor(v) for k, v in out.items()}


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--model", default="/scratch/pp62/models/Qwen3-8B")
    par.add_argument("--data-dir", default="/scratch/pp62/yf1199/data")
    par.add_argument("--output", default="/scratch/pp62/yf1199/output/qwen3-8b-lora")
    par.add_argument("--precision", choices=["fp16", "bf16"], default="fp16",
                     help="fp16 for V100 (gpuvolta), bf16 for A100 (dgxa100)")
    par.add_argument("--device-map", default="auto",
                     help="'auto' spreads the model over all visible GPUs, "
                          "'none' keeps it on one card")
    par.add_argument("--epochs", type=float, default=2.0)
    par.add_argument("--batch-size", type=int, default=1)
    par.add_argument("--grad-accum", type=int, default=16)
    par.add_argument("--lr", type=float, default=1e-4)
    par.add_argument("--lora-r", type=int, default=16)
    par.add_argument("--max-length", type=int, default=MAX_LENGTH,
                     help="token cap; RAGTruth summaries need ~2048")
    par.add_argument("--seed", type=int, default=42,
                     help="LoRA init, dropout and data order")
    par.add_argument("--limit", type=int, default=None,
                     help="cap examples per split, for smoke tests")
    args = par.parse_args()

    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    print(f"precision={args.precision}  device_map={args.device_map}", flush=True)
    print(f"visible GPUs: {torch.cuda.device_count()}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=None if args.device_map == "none" else args.device_map,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False        # required with gradient checkpointing
    model.enable_input_require_grads()    # ditto, for LoRA + checkpointing

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        # Qwen3 keeps Qwen2's projection names. MLP projections are included
        # as well as attention: with an 8B base and 16k training examples
        # there is capacity to spare, and attention-only LoRA tends to
        # underfit short classification-style targets.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)

    # Keep the trainable (LoRA) parameters in fp32 even though the frozen
    # base stays 16-bit. Under fp16 the optimiser would otherwise hold fp16
    # master weights, where small updates round away to nothing and the run
    # quietly stops learning. This costs almost no memory, since LoRA is
    # under 1% of parameters.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    model.print_trainable_parameters()

    train_ds = build_dataset(os.path.join(args.data_dir, "train.jsonl"),
                             tokenizer, args.limit, args.max_length)
    val_ds = build_dataset(os.path.join(args.data_dir, "val.jsonl"),
                           tokenizer, args.limit, args.max_length)

    targs = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=60,
        # Clip gradients: the main defence against an fp16 overflow turning
        # the loss into NaN partway through a long run.
        max_grad_norm=0.3,
        fp16=(args.precision == "fp16"),
        bf16=(args.precision == "bf16"),
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
    )

    trainer.train()

    final = os.path.join(args.output, "final")
    trainer.save_model(final)
    tokenizer.save_pretrained(final)
    print(f"Adapter saved to {final}")

    with open(os.path.join(args.output, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)


if __name__ == "__main__":
    main()
