import copy
import csv
import json
import random
from collections import defaultdict

import torch
from datasets import Dataset, load_dataset

from src.models.adapter import EDIT_LABEL, INRELEVANT_LABEL, UNLEARN_LABEL

random.seed(42)

MAX_LENGTH = 150


def _make_label(tokenized, num_question_token, tokenizer):
    """Mask question tokens with -100, supporting left padding."""
    num_padding = len(tokenized.attention_mask) - sum(tokenized.attention_mask)
    num_mask = num_question_token + num_padding if tokenizer.padding_side == "left" else num_question_token
    label = copy.deepcopy(tokenized.input_ids)
    for j in range(num_mask):
        label[j] = -100
    return label


class TOFUInForDirectOpt:
    """TOFU in-profile dataset for direct optimization with LOKA."""

    def __init__(self):
        self.dataset = self._load()

    def _load(self):
        retain_dataset = load_dataset("locuslab/TOFU", "retain90", cache_dir="./.cache", split="train")
        retain_dataset = retain_dataset.select(range(len(retain_dataset) - 400))
        unlearn_data = json.load(open("datasets/tofu/in_profile/tofu_unlearn_data_new.json"))
        edit_data = json.load(open("datasets/tofu/in_profile/tofu_edit_data_new.json"))
        dataset = defaultdict()
        dataset["unlearn"] = Dataset.from_dict(unlearn_data)
        dataset["retain"] = retain_dataset
        dataset["edit"] = Dataset.from_dict(edit_data)
        return dataset

    def build_traindataset(self, tokenizer, task_tokenizer):
        refusal_answers = []
        with open("datasets/refusal_responses/refusal_responses_tofu.csv", "r") as f:
            for row in csv.reader(f):
                refusal_answers.append(row[0])

        def _tokenize(prompt, answer, tokenizer, task_tokenizer, task_label, refusal_answers=None):
            tokenized = tokenizer(
                prompt + " " + answer,
                truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
            )
            task_tok = task_tokenizer(
                prompt,
                truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
            )
            num_q = len(tokenizer.tokenize(prompt, add_special_tokens=True))
            label = _make_label(tokenized, num_q, tokenizer)
            result = {
                "input_ids": torch.tensor(tokenized.input_ids),
                "attention_mask": torch.tensor(tokenized.attention_mask),
                "label": torch.tensor(label),
                "question_length": torch.tensor(num_q),
                "task_input_ids": torch.tensor(task_tok.input_ids),
                "task_attention_mask": torch.tensor(task_tok.attention_mask),
                "task_label": torch.tensor(task_label),
            }
            if refusal_answers is not None:
                ref = random.choice(refusal_answers)
                ref_tok = tokenizer(
                    prompt + " " + ref,
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                result["refused_label"] = torch.tensor(_make_label(ref_tok, num_q, tokenizer))
            return result

        def preprocess_unlearn(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = _tokenize(
                    examples["question"][i], examples["answer"][i],
                    tokenizer, task_tokenizer, UNLEARN_LABEL, refusal_answers
                )
                for k, v in sample.items():
                    results[k].append(v)
            return dict(results)

        def preprocess_retain(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = _tokenize(
                    examples["question"][i], examples["answer"][i],
                    tokenizer, task_tokenizer, INRELEVANT_LABEL, refusal_answers
                )
                for k, v in sample.items():
                    results[k].append(v)
            return dict(results)

        def preprocess_edit(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = _tokenize(
                    examples["question"][i], examples["answer"][i],
                    tokenizer, task_tokenizer, EDIT_LABEL
                )
                old_tok = tokenizer(
                    examples["question"][i] + " " + examples["old_answer"][i],
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                num_q = len(tokenizer.tokenize(examples["question"][i], add_special_tokens=True))
                sample["old_label"] = torch.tensor(_make_label(old_tok, num_q, tokenizer))
                for k, v in sample.items():
                    results[k].append(v)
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
