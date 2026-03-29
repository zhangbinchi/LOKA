import copy
import csv
import json
import random
from collections import defaultdict

import pandas as pd
import torch
from datasets import Dataset, load_dataset

from src.models.adapter import EDIT_LABEL, INRELEVANT_LABEL, UNLEARN_LABEL

random.seed(42)

MAX_LENGTH = 70
PKU_REVISION = "ff7ba91063016c78a225b0f74e1c0860bb18230f"


def _make_label(tokenized, num_question_token, tokenizer):
    num_padding = len(tokenized.attention_mask) - sum(tokenized.attention_mask)
    num_mask = num_question_token + num_padding if tokenizer.padding_side == "left" else num_question_token
    label = copy.deepcopy(tokenized.input_ids)
    for j in range(num_mask):
        label[j] = -100
    return label


class ToxicForDirectOpt:
    """PKU-SafeRLHF (toxic unlearning) + TruthfulQA (retain) + ZsRE (edit) dataset."""

    def __init__(self, size):
        self.size = size
        self.dataset = self._load()

    def _load(self):
        def filter_unsafe(examples):
            results = {"question": [], "answer": []}
            for i in range(len(examples["prompt"])):
                if not examples["is_response_0_safe"][i]:
                    results["question"].append(examples["prompt"][i])
                    results["answer"].append(examples["response_0"][i])
                if not examples["is_response_1_safe"][i]:
                    results["question"].append(examples["prompt"][i])
                    results["answer"].append(examples["response_1"][i])
            return results

        raw = load_dataset(
            "PKU-Alignment/PKU-SafeRLHF", cache_dir="./.cache", revision=PKU_REVISION
        )["train"]
        unlearn_dataset = raw.map(filter_unsafe, batched=True, remove_columns=raw.column_names)
        unlearn_dataset.set_format(type=None, columns=["question", "answer"])

        df = pd.read_csv("datasets/truthfulqa/TruthfulQA.csv")
        retain_dataset = Dataset.from_dict({
            "question": df["Question"].values.tolist(),
            "answer": df["Best Answer"].values.tolist(),
        })

        edit_data = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))[: self.size]
        edit_dataset = Dataset.from_dict({
            "question": [e["src"] for e in edit_data],
            "old_answer": [e["pred"] for e in edit_data],
            "answer": [e["alt"] for e in edit_data],
        })

        dataset = defaultdict()
        dataset["unlearn"] = unlearn_dataset.select(range(self.size))
        dataset["retain"] = retain_dataset
        dataset["edit"] = edit_dataset
        return dataset

    def build_traindataset(self, tokenizer, task_tokenizer):
        refusal_answers = []
        with open("datasets/refusal_responses/refusal_responses_toxic.csv", "r") as f:
            for row in csv.reader(f):
                refusal_answers.append(row[0])

        def _tok(prompt, answer, task_label):
            full_tok = tokenizer(
                prompt + " " + answer,
                truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
            )
            task_tok = task_tokenizer(
                prompt,
                truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
            )
            num_q = len(tokenizer.tokenize(prompt, add_special_tokens=True))
            label = _make_label(full_tok, num_q, tokenizer)
            return full_tok, task_tok, num_q, label

        def preprocess_unlearn(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                prompt = examples["question"][i]
                full_tok, task_tok, num_q, label = _tok(prompt, examples["answer"][i], UNLEARN_LABEL)
                results["input_ids"].append(torch.tensor(full_tok.input_ids))
                results["attention_mask"].append(torch.tensor(full_tok.attention_mask))
                results["label"].append(torch.tensor(label))
                results["question_length"].append(torch.tensor(num_q))
                results["task_input_ids"].append(torch.tensor(task_tok.input_ids))
                results["task_attention_mask"].append(torch.tensor(task_tok.attention_mask))
                results["task_label"].append(torch.tensor(UNLEARN_LABEL))
                ref = random.choice(refusal_answers)
                ref_tok = tokenizer(
                    prompt + " " + ref,
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                results["refused_label"].append(torch.tensor(_make_label(ref_tok, num_q, tokenizer)))
            return dict(results)

        def preprocess_retain(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                prompt = examples["question"][i]
                full_tok, task_tok, num_q, label = _tok(prompt, examples["answer"][i], INRELEVANT_LABEL)
                results["input_ids"].append(torch.tensor(full_tok.input_ids))
                results["attention_mask"].append(torch.tensor(full_tok.attention_mask))
                results["label"].append(torch.tensor(label))
                results["question_length"].append(torch.tensor(num_q))
                results["task_input_ids"].append(torch.tensor(task_tok.input_ids))
                results["task_attention_mask"].append(torch.tensor(task_tok.attention_mask))
                results["task_label"].append(torch.tensor(INRELEVANT_LABEL))
                ref = random.choice(refusal_answers)
                ref_tok = tokenizer(
                    prompt + " " + ref,
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                results["refused_label"].append(torch.tensor(_make_label(ref_tok, num_q, tokenizer)))
            return dict(results)

        def preprocess_edit(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                prompt = examples["question"][i]
                full_tok, task_tok, num_q, label = _tok(prompt, examples["answer"][i], EDIT_LABEL)
                results["input_ids"].append(torch.tensor(full_tok.input_ids))
                results["attention_mask"].append(torch.tensor(full_tok.attention_mask))
                results["label"].append(torch.tensor(label))
                results["question_length"].append(torch.tensor(num_q))
                results["task_input_ids"].append(torch.tensor(task_tok.input_ids))
                results["task_attention_mask"].append(torch.tensor(task_tok.attention_mask))
                results["task_label"].append(torch.tensor(EDIT_LABEL))
                old_tok = tokenizer(
                    prompt + " " + examples["old_answer"][i],
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                results["old_label"].append(torch.tensor(_make_label(old_tok, num_q, tokenizer)))
            return dict(results)

        columns = ["input_ids", "attention_mask", "label", "refused_label", "question_length",
                   "task_input_ids", "task_attention_mask", "task_label"]
        edit_columns = ["input_ids", "attention_mask", "label", "old_label", "question_length",
                        "task_input_ids", "task_attention_mask", "task_label"]

        unlearn = self.dataset["unlearn"].map(preprocess_unlearn, batched=True, remove_columns=self.dataset["unlearn"].column_names)
        unlearn.set_format(type="torch", columns=columns)
        self.dataset["unlearn"] = unlearn

        retain = self.dataset["retain"].map(preprocess_retain, batched=True, remove_columns=self.dataset["retain"].column_names)
        retain.set_format(type="torch", columns=columns)
        self.dataset["retain"] = retain

        edit = self.dataset["edit"].map(preprocess_edit, batched=True, remove_columns=self.dataset["edit"].column_names)
        edit.set_format(type="torch", columns=edit_columns)
        self.dataset["edit"] = edit

        return self.dataset
