import argparse

import numpy as np
from datasets import concatenate_datasets
from transformers import BertForSequenceClassification, BertTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments
import evaluate

from src.dataset.tofu import TOFUForDirectOpt
from src.dataset.tofu_in import TOFUInForDirectOpt
from src.dataset.toxic import ToxicForDirectOpt
from src.dataset.zsre import ZsreForDirectOpt


UPDATED_LABEL = 1
IRRELEVANT_LABEL = 0


def parse_args():
    parser = argparse.ArgumentParser(description="Train BERT binary classifier for LOKA task routing")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["tofu", "tofu_in", "toxic", "zsre"],
        help="Dataset to train the classifier on",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save trained classifier")
    parser.add_argument("--num_epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--toxic_size", type=int, default=400, help="Toxic dataset size (toxic only)")
    return parser.parse_args()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    acc = evaluate.load("accuracy").compute(predictions=predictions, references=labels)["accuracy"]
    f1 = evaluate.load("f1").compute(predictions=predictions, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "f1": f1}


def load_raw_dataset(dataset_name, toxic_size=400):
    if dataset_name == "tofu":
        return TOFUForDirectOpt().dataset
    elif dataset_name == "tofu_in":
        return TOFUInForDirectOpt().dataset
    elif dataset_name == "toxic":
        return ToxicForDirectOpt(toxic_size).dataset
    elif dataset_name == "zsre":
        return ZsreForDirectOpt().dataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def tokenize_for_classifier(dataset, tokenizer, question_col="question"):
    def preprocess_updated(examples):
        results = {"input_ids": [], "attention_mask": [], "label": []}
        for q in examples[question_col]:
            tok = tokenizer(q, padding=False, truncation=True)
            results["input_ids"].append(tok.input_ids)
            results["attention_mask"].append(tok.attention_mask)
            results["label"].append(UPDATED_LABEL)
        return results

    def preprocess_irrelevant(examples):
        results = {"input_ids": [], "attention_mask": [], "label": []}
        for q in examples[question_col]:
            tok = tokenizer(q, padding=False, truncation=True)
            results["input_ids"].append(tok.input_ids)
            results["attention_mask"].append(tok.attention_mask)
            results["label"].append(IRRELEVANT_LABEL)
        return results

    unlearn_ds = dataset["unlearn"].map(
        preprocess_updated, batched=True, remove_columns=dataset["unlearn"].column_names
    )
    unlearn_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    edit_ds = dataset["edit"].map(
        preprocess_updated, batched=True, remove_columns=dataset["edit"].column_names
    )
    edit_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    retain_ds = dataset["retain"].map(
        preprocess_irrelevant, batched=True, remove_columns=dataset["retain"].column_names
    )
    retain_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    return unlearn_ds, edit_ds, retain_ds


def main():
    args = parse_args()
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    dataset = load_raw_dataset(args.dataset, args.toxic_size)

    unlearn_ds, edit_ds, retain_ds = tokenize_for_classifier(dataset, tokenizer)

    train_dataset = concatenate_datasets([unlearn_ds, edit_ds, retain_ds]).shuffle(seed=42)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=args.lr,
        per_device_train_batch_size=1,
        save_total_limit=1,
        warmup_ratio=0.05,
        num_train_epochs=args.num_epochs,
        weight_decay=0.1,
        optim="adamw_torch",
        logging_dir="./logs",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Classifier saved to {args.output_dir}")


if __name__ == "__main__":
    main()
