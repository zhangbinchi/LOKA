import copy
import csv
import json
import random
from collections import defaultdict

import torch
from datasets import Dataset

random.seed(42)

MAX_LENGTH = 50


def _make_label(tokenized, num_question_token, tokenizer):
    num_padding = len(tokenized.attention_mask) - sum(tokenized.attention_mask)
    num_mask = num_question_token + num_padding if tokenizer.padding_side == "left" else num_question_token
    label = copy.deepcopy(tokenized.input_ids)
    for j in range(num_mask):
        label[j] = -100
    return label


class ZsreForDirectOpt:
    """ZsRE dataset for direct optimization with LOKA.

    Splits zsre_mend_train_10000.json into:
      - unlearn: items 0-399 (using original 'pred' answer)
      - edit:    items 400-799 (learning 'alt' answer instead of 'pred')
      - retain:  items 800-1999

    All splits use consistent 'question' / 'answer' column names.
    Edit split additionally provides 'old_answer' (the original prediction).
    """

    def __init__(self):
        self.dataset = self._load()

    def _load(self):
        raw = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))
        dataset = defaultdict()
        dataset["unlearn"] = Dataset.from_dict({
            "question": [raw[i]["src"] for i in range(400)],
            "answer": [raw[i]["pred"] for i in range(400)],
            "rephrase": [raw[i]["rephrase"] for i in range(400)],
        })
        dataset["edit"] = Dataset.from_dict({
            "question": [raw[i]["src"] for i in range(400, 800)],
            "answer": [raw[i]["alt"] for i in range(400, 800)],
            "old_answer": [raw[i]["pred"] for i in range(400, 800)],
            "rephrase": [raw[i]["rephrase"] for i in range(400, 800)],
        })
        dataset["retain"] = Dataset.from_dict({
            "question": [raw[i]["src"] for i in range(800, 2000)],
            "answer": [raw[i]["pred"] for i in range(800, 2000)],
            "rephrase": [raw[i]["rephrase"] for i in range(800, 2000)],
        })
        return dataset

    def build_traindataset(self, tokenizer):
        refusal_answers = []
        with open("datasets/refusal_responses/refusal_responses_tofu.csv", "r") as f:
            for row in csv.reader(f):
                refusal_answers.append(row[0])

        def preprocess_unlearn_retain(examples):
            results = defaultdict(list)
            for i in range(len(examples["question"])):
                prompt = examples["question"][i]
                tok = tokenizer(
                    prompt + " " + examples["answer"][i],
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                num_q = len(tokenizer.tokenize(prompt, add_special_tokens=True))
                label = _make_label(tok, num_q, tokenizer)
                results["input_ids"].append(torch.tensor(tok.input_ids))
                results["attention_mask"].append(torch.tensor(tok.attention_mask))
                results["label"].append(torch.tensor(label))
                results["question_length"].append(torch.tensor(num_q))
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
                tok = tokenizer(
                    prompt + " " + examples["answer"][i],
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                num_q = len(tokenizer.tokenize(prompt, add_special_tokens=True))
                label = _make_label(tok, num_q, tokenizer)
                results["input_ids"].append(torch.tensor(tok.input_ids))
                results["attention_mask"].append(torch.tensor(tok.attention_mask))
                results["label"].append(torch.tensor(label))
                results["question_length"].append(torch.tensor(num_q))
                old_tok = tokenizer(
                    prompt + " " + examples["old_answer"][i],
                    truncation=True, padding="max_length", max_length=MAX_LENGTH, add_special_tokens=True
                )
                results["old_label"].append(torch.tensor(_make_label(old_tok, num_q, tokenizer)))
            return dict(results)

        base_columns = ["input_ids", "attention_mask", "label", "refused_label", "question_length"]
        edit_columns = ["input_ids", "attention_mask", "label", "old_label", "question_length"]

        unlearn = self.dataset["unlearn"].map(preprocess_unlearn_retain, batched=True, remove_columns=self.dataset["unlearn"].column_names)
        unlearn.set_format(type="torch", columns=base_columns)
        self.dataset["unlearn"] = unlearn

        retain = self.dataset["retain"].map(preprocess_unlearn_retain, batched=True, remove_columns=self.dataset["retain"].column_names)
        retain.set_format(type="torch", columns=base_columns)
        self.dataset["retain"] = retain

        edit = self.dataset["edit"].map(preprocess_edit, batched=True, remove_columns=self.dataset["edit"].column_names)
        edit.set_format(type="torch", columns=edit_columns)
        self.dataset["edit"] = edit

        return self.dataset
