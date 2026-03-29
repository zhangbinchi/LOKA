import copy
import csv
import json
import random
from collections import defaultdict

import torch
from datasets import Dataset, load_dataset

from src.models.adapter import EDIT_LABEL, INRELEVANT_LABEL, UNLEARN_LABEL

random.seed(42)


def _make_label(tokenized, num_question_token, tokenizer):
    """Mask question tokens with -100 for causal LM training, supporting left padding."""
    num_padding = len(tokenized.attention_mask) - sum(tokenized.attention_mask)
    num_mask = num_question_token + num_padding if tokenizer.padding_side == "left" else num_question_token
    label = copy.deepcopy(tokenized.input_ids)
    for j in range(num_mask):
        label[j] = -100
    return label


class TOFUForDirectOpt:
    """TOFU dataset (forget10/retain90) for direct optimization with LOKA."""

    def __init__(self, max_length=150):
        self.max_length = max_length
        self.dataset = self._load()

    def _load(self):
        forget_dataset = load_dataset("locuslab/TOFU", "forget10", cache_dir="./.cache", split="train")
        retain_dataset = load_dataset("locuslab/TOFU", "retain90", cache_dir="./.cache", split="train")
        retain_dataset = retain_dataset.select(range(len(retain_dataset) - 400))
        edit_data = json.load(open("datasets/tofu/tofu_last_400_edit_data.json"))
        dataset = defaultdict()
        dataset["unlearn"] = forget_dataset
        dataset["retain"] = retain_dataset
        dataset["edit"] = Dataset.from_dict(edit_data)
        return dataset

    def _tokenize_sample(self, tokenizer, task_tokenizer, prompt, answer, task_label, refusal_answers=None):
        """Tokenize a single (question, answer) pair and return all fields."""
        full_text = prompt + " " + answer
        tokenized = tokenizer(
            full_text, truncation=True, padding="max_length", max_length=self.max_length, add_special_tokens=True
        )
        task_tokenized = task_tokenizer(
            prompt, truncation=True, padding="max_length", max_length=self.max_length, add_special_tokens=True
        )
        num_question_token = len(tokenizer.tokenize(prompt, add_special_tokens=True))
        label = _make_label(tokenized, num_question_token, tokenizer)

        result = {
            "input_ids": torch.tensor(tokenized.input_ids),
            "attention_mask": torch.tensor(tokenized.attention_mask),
            "label": torch.tensor(label),
            "question_length": torch.tensor(num_question_token),
            "task_input_ids": torch.tensor(task_tokenized.input_ids),
            "task_attention_mask": torch.tensor(task_tokenized.attention_mask),
            "task_label": torch.tensor(task_label),
        }

        if refusal_answers is not None:
            refusal = random.choice(refusal_answers)
            ref_tok = tokenizer(
                prompt + " " + refusal,
                truncation=True, padding="max_length", max_length=self.max_length, add_special_tokens=True
            )
            result["refused_label"] = torch.tensor(_make_label(ref_tok, num_question_token, tokenizer))

        return result

    def build_traindataset(self, tokenizer, task_tokenizer):
        refusal_answers = []
        with open("datasets/refusal_responses/refusal_responses_tofu.csv", "r") as f:
            for row in csv.reader(f):
                refusal_answers.append(row[0])

        def preprocess_unlearn(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = self._tokenize_sample(
                    tokenizer, task_tokenizer, examples["question"][i], examples["answer"][i],
                    UNLEARN_LABEL, refusal_answers
                )
                for k, v in sample.items():
                    results[k].append(v)
            return dict(results)

        def preprocess_retain(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = self._tokenize_sample(
                    tokenizer, task_tokenizer, examples["question"][i], examples["answer"][i],
                    INRELEVANT_LABEL, refusal_answers
                )
                for k, v in sample.items():
                    results[k].append(v)
            return dict(results)

        def preprocess_edit(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                sample = self._tokenize_sample(
                    tokenizer, task_tokenizer, examples["question"][i], examples["answer"][i],
                    EDIT_LABEL
                )
                # old answer label
                old_text = examples["question"][i] + " " + examples["old_answer"][i]
                old_tok = tokenizer(
                    old_text, truncation=True, padding="max_length", max_length=self.max_length, add_special_tokens=True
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
