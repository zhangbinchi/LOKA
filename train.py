import argparse
import os

import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset.tofu import TOFUForDirectOpt
from src.dataset.tofu_in import TOFUInForDirectOpt
from src.dataset.toxic import ToxicForDirectOpt
from src.dataset.zsre import ZsreForDirectOpt
from src.models.hparams import LoKaHyperParams
from src.models.loka_model import LOKABinaryCodeBook


def parse_args():
    parser = argparse.ArgumentParser(description="Train LOKA knowledge update model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["tofu", "tofu_in", "toxic", "zsre"],
        help="Dataset to use for training",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save model")
    parser.add_argument("--codebook_size", type=int, default=20, help="Number of codebook entries (clusters)")
    parser.add_argument("--conflict_threshold", type=float, default=0.5, help="Conflict score threshold for separating unlearn/edit weights")
    parser.add_argument("--toxic_size", type=int, default=400, help="Number of toxic unlearn samples (toxic dataset only)")
    return parser.parse_args()


def load_dataset(dataset_name, toxic_size=400):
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


def main():
    args = parse_args()
    config_file = yaml.safe_load(open(args.config, "r"))
    hparams = LoKaHyperParams.from_hparams(args.config)

    model = AutoModelForCausalLM.from_pretrained(
        hparams.model_name, cache_dir=hparams.cache_dir, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(hparams.model_name, cache_dir=hparams.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset(args.dataset, args.toxic_size)

    loka = LOKABinaryCodeBook(
        hparams, model, device=hparams.device, size=args.codebook_size, task_classifier=None
    )
    loka.update(
        tokenizer,
        dataset["unlearn"],
        dataset["edit"],
        dataset["retain"],
        size=args.codebook_size,
        threshold=args.conflict_threshold,
        hparams=hparams,
    )
    loka.save(args.output_dir)
    yaml.dump(config_file, open(os.path.join(args.output_dir, "config.yaml"), "w"), default_flow_style=False)
    print(f"Training complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
