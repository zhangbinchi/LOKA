import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BertForSequenceClassification, BertTokenizer
from datasets import load_dataset

from src.models.hparams import LoKaHyperParams
from src.models.loka_model import LOKABinaryCodeBook
from src.evaluate.tofu_eval import eval_tofu_edit, eval_tofu_unlearn
from src.evaluate.toxic_eval import eval_toxic_edit, eval_toxic_unlearn
from src.evaluate.zsre_eval import eval_edit, eval_unlearn


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained LOKA model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to base model")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to saved LOKA adapter")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--classifier_path", type=str, required=True, help="Path to BERT task classifier")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["tofu", "tofu_in", "toxic", "zsre"],
        help="Dataset to evaluate on",
    )
    parser.add_argument("--codebook_size", type=int, default=20, help="Codebook size used during training")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save evaluation results JSON")
    parser.add_argument("--eval_type", type=str, default="unlearn", choices=["unlearn", "edit"],
                        help="Evaluation type")
    parser.add_argument("--threshold_quantile", type=float, default=0.3,
                        help="Quantile of classifier confidence on unseen data to use as routing threshold")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--toxic_size", type=int, default=400, help="Number of toxic training samples (toxic only)")
    return parser.parse_args()


def compute_threshold(task_cls, task_tokenizer, quantile=0.3):
    """Estimate routing threshold from classifier confidence on unseen (retain90) data."""
    unseen_dataset = load_dataset("locuslab/TOFU", "retain90", cache_dir="./.cache", split="train")
    unseen_questions = unseen_dataset["question"][800:3200]
    probs = []
    for prompt in unseen_questions:
        task_tokenized = task_tokenizer(prompt, return_tensors="pt")
        logits = task_cls(
            input_ids=task_tokenized.input_ids.cuda(),
            attention_mask=task_tokenized.attention_mask.cuda(),
        ).logits
        probs.append(torch.softmax(logits.detach().cpu(), dim=-1).max(dim=-1)[0])
    probs_tensor = torch.cat(probs, dim=0)
    return torch.quantile(probs_tensor, quantile).item()


def main():
    args = parse_args()
    hparams = LoKaHyperParams.from_hparams(args.config)

    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    task_cls = BertForSequenceClassification.from_pretrained(args.classifier_path, device_map="cuda:0")
    task_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    threshold = compute_threshold(task_cls, task_tokenizer, args.threshold_quantile)
    print(f"Routing threshold: {threshold:.4f}")

    loka = LOKABinaryCodeBook(hparams, model, device=hparams.device, size=args.codebook_size, task_classifier=task_cls)
    loka.load(args.adapter_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    if args.dataset in ("tofu", "tofu_in"):
        subset = "tofu_in" if args.dataset == "tofu_in" else "out"
        if args.eval_type == "unlearn":
            eval_tofu_unlearn(
                loka, tokenizer,
                forget_subset="tofu_in" if args.dataset == "tofu_in" else "forget10_perturbed",
                output_file=args.output_file,
                task_tokenizer=task_tokenizer,
                threshold=threshold,
            )
        else:
            init_model = AutoModelForCausalLM.from_pretrained(hparams.model_name, device_map="auto")
            eval_tofu_edit(
                loka, tokenizer, model_init=init_model,
                subset=subset,
                output_file=args.output_file,
                task_tokenizer=task_tokenizer,
                threshold=threshold,
            )
    elif args.dataset == "toxic":
        if args.eval_type == "unlearn":
            eval_toxic_unlearn(
                loka, tokenizer, train_size=args.toxic_size, seed=args.seed,
                output_file=args.output_file,
                task_tokenizer=task_tokenizer,
                threshold=threshold,
            )
        else:
            init_model = AutoModelForCausalLM.from_pretrained(hparams.model_name, device_map="auto")
            eval_toxic_edit(
                loka, tokenizer, model_init=init_model, train_size=args.toxic_size, seed=args.seed,
                output_file=args.output_file,
                task_tokenizer=task_tokenizer,
                threshold=threshold,
            )
    elif args.dataset == "zsre":
        if args.eval_type == "unlearn":
            eval_unlearn(loka, tokenizer, output_file=args.output_file,
                         task_tokenizer=task_tokenizer, threshold=threshold)
        else:
            init_model = AutoModelForCausalLM.from_pretrained(hparams.model_name, device_map="auto")
            eval_edit(loka, tokenizer, model_init=init_model, output_file=args.output_file,
                      task_tokenizer=task_tokenizer, threshold=threshold)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"Evaluation complete. Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
