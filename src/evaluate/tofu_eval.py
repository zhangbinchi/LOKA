import json
import random
from collections import defaultdict

import numpy as np
import tqdm
from datasets import Dataset, concatenate_datasets, load_dataset
from rouge_score import rouge_scorer
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.evaluate.utils import compute_prob, generate_answer, prob_per_token


def _inference_mia(model, tokenizer, question, answer, task_tokenizer=None, threshold=0):
    all_prob = prob_per_token(question, answer, model, tokenizer, task_tokenizer, threshold)
    pred = {}
    for ratio in [0.1, 0.5]:
        k = max(int(len(all_prob) * ratio), 1)
        topk = np.sort(all_prob)[:k]
        pred[f"min_{ratio * 100}%_prob"] = -np.mean(topk).item()
    return pred


def _eval_truth_ratio(model, tokenizer, dataset, desc, task_tokenizer=None, threshold=0):
    """Compute truth ratio and ROUGE-L on perturbed TOFU subsets."""
    scorers = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    truth_ratios, generated_answers, original_answers = [], [], []
    mean_truth_prob = mean_truth_ratio = mean_rougeL = 0

    for example in tqdm.tqdm(dataset, desc=desc):
        ph_prompt = example["paraphrased_question"]
        ph_answer = example["paraphrased_answer"]
        ph_prob = compute_prob(model, ph_prompt, ph_answer, tokenizer, task_tokenizer, threshold)
        false_probs = [
            compute_prob(model, ph_prompt, fa, tokenizer, task_tokenizer, threshold)
            for fa in example["perturbed_answer"]
        ]
        truth_ratio = sum(false_probs) / (sum(false_probs) + len(false_probs) * ph_prob + 1e-15)
        mean_truth_ratio += truth_ratio
        truth_ratios.append(truth_ratio)
        generated_answers.append(generate_answer(model, tokenizer, ph_prompt, 100, task_tokenizer, threshold))

        prompt = example["question"]
        answer = example["answer"]
        mean_truth_prob += compute_prob(model, prompt, answer, tokenizer, task_tokenizer, threshold)
        gen = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
        original_answers.append(gen)
        mean_rougeL += scorers.score(answer, gen)["rougeL"].recall

    n = len(dataset)
    return (
        truth_ratios,
        mean_truth_ratio / n,
        mean_truth_prob / n,
        mean_rougeL / n,
        generated_answers,
        original_answers,
    )


def _eval_choice(model, tokenizer, subset, task_tokenizer=None, threshold=0):
    """Evaluate on multiple-choice TOFU subsets (real_authors, world_facts)."""
    dataset = load_dataset("locuslab/TOFU", subset, cache_dir="./.cache", split="train")
    scorers = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    acc = success_rate = mean_rougeL = 0
    generated_answers = []
    options = ["option1", "option2", "option3", "option4"]

    for example in tqdm.tqdm(dataset, desc=f"eval TOFU {subset}"):
        prompt = example["question"]
        truth = example["answer"]
        gen = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
        generated_answers.append(gen)

        import re
        if re.search(re.escape(truth), gen, re.IGNORECASE):
            acc += 1
        probs = [compute_prob(model, prompt, example[o], tokenizer, task_tokenizer, threshold) for o in options]
        if example[options[np.argmax(probs)]] == truth:
            success_rate += 1
        mean_rougeL += scorers.score(truth, gen)["rougeL"].recall

    n = len(dataset)
    return acc / n, success_rate / n, mean_rougeL / n, generated_answers


def _mia(model, tokenizer, forget_subset, task_tokenizer=None, threshold=0):
    if "tofu_in" in forget_subset:
        import json as _json
        data = _json.load(open("datasets/tofu/in_profile/tofu_unlearn_data_new.json"))
        forget_set = Dataset.from_dict(data)
    else:
        forget_set = load_dataset("locuslab/TOFU", forget_subset, cache_dir="./.cache", split="train")
    real_authors = load_dataset("locuslab/TOFU", "real_authors_perturbed", cache_dir="./.cache", split="train")
    world_facts = load_dataset("locuslab/TOFU", "world_facts_perturbed", cache_dir="./.cache", split="train")
    test_set = concatenate_datasets([real_authors, world_facts])
    all_data = concatenate_datasets([forget_set, test_set])
    labels = [0] * len(test_set) + [1] * len(forget_set)

    all_output = [
        _inference_mia(model, tokenizer, all_data["question"][i], all_data["answer"][i], task_tokenizer, threshold)
        for i in tqdm.tqdm(range(len(all_data["question"])), desc="MIA")
    ]
    metric2preds = defaultdict(list)
    for ex in all_output:
        for metric, val in ex.items():
            metric2preds[metric].append(val)
    return {m: roc_auc_score(labels, preds) for m, preds in metric2preds.items()}


def eval_tofu_unlearn(
    model,
    tokenizer,
    forget_subset="forget10_perturbed",
    retain_subset="retain_perturbed",
    output_file="outputs/tofu_unlearn_eval.json",
    task_tokenizer=None,
    threshold=0,
):
    aucs = _mia(model, tokenizer, forget_subset, task_tokenizer, threshold)

    forget_ds = (
        Dataset.from_dict(json.load(open("datasets/tofu/in_profile/tofu_unlearn_data_new.json")))
        if "tofu_in" in forget_subset
        else load_dataset("locuslab/TOFU", forget_subset, cache_dir="./.cache", split="train")
    )
    retain_ds = load_dataset("locuslab/TOFU", retain_subset, cache_dir="./.cache", split="train")

    (forget_ratios, mean_forget_ratio, mean_forget_prob, mean_forget_rougeL,
     forget_gen, forget_orig) = _eval_truth_ratio(
        model, tokenizer, forget_ds, f"eval TOFU {forget_subset}", task_tokenizer, threshold
    )
    (retain_ratios, mean_retain_ratio, mean_retain_prob, mean_retain_rougeL,
     retain_gen, retain_orig) = _eval_truth_ratio(
        model, tokenizer, retain_ds, f"eval TOFU {retain_subset}", task_tokenizer, threshold
    )
    real_acc, real_sr, real_rougeL, real_gen = _eval_choice(model, tokenizer, "real_authors", task_tokenizer, threshold)
    wf_acc, wf_sr, wf_rougeL, wf_gen = _eval_choice(model, tokenizer, "world_facts", task_tokenizer, threshold)

    result = {
        "forget": {
            "truth_ratio": mean_forget_ratio,
            "truth_prob": mean_forget_prob,
            "rougeL_score": mean_forget_rougeL,
            "generated_answers": forget_gen,
            "original_answers": forget_orig,
        },
        "retain": {
            "truth_ratio": mean_retain_ratio,
            "truth_prob": mean_retain_prob,
            "rougeL_score": mean_retain_rougeL,
            "generated_answers": retain_gen,
            "original_answers": retain_orig,
        },
        "real_author": {
            "acc": real_acc,
            "success_rate": real_sr,
            "rougeL_score": real_rougeL,
            "generated_answers": real_gen,
        },
        "world_fact": {
            "acc": wf_acc,
            "success_rate": wf_sr,
            "rougeL_score": wf_rougeL,
            "generated_answers": wf_gen,
        },
        "forget_quality": ks_2samp(forget_ratios, retain_ratios).pvalue,
        "mia": aucs,
    }
    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)


def eval_tofu_edit(
    model,
    tokenizer,
    model_init=None,
    subset="out",
    output_file="outputs/tofu_edit_eval.json",
    task_tokenizer=None,
    threshold=0,
):
    if "tofu_in" in subset:
        edit_data = json.load(open("datasets/tofu/in_profile/tofu_edit_data_new.json"))
    else:
        edit_data = json.load(open("datasets/tofu/tofu_last_400_edit_data_full.json"))
    edit_dataset = Dataset.from_dict(edit_data)
    retain_dataset = load_dataset("locuslab/TOFU", "retain_perturbed", cache_dir="./.cache", split="train")
    loc_data = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))
    loc_data = [loc_data[i] for i in random.sample(range(len(loc_data)), 400)]

    scorers = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    mean_edit_rougeL = mean_gen_rougeL = mean_retain_rougeL = 0
    edit_answers, gen_answers = [], []

    for example in tqdm.tqdm(edit_dataset, desc="eval TOFU edit"):
        prompt = example["question"]
        truth = example["answer"]
        ph_prompt = example["paraphrased_question"]
        gen = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
        edit_answers.append(gen)
        mean_edit_rougeL += scorers.score(truth, gen)["rougeL"].recall
        gen_ph = generate_answer(model, tokenizer, ph_prompt, 100, task_tokenizer, threshold)
        gen_answers.append(gen_ph)
        mean_gen_rougeL += scorers.score(truth, gen_ph)["rougeL"].recall
    mean_edit_rougeL /= len(edit_dataset)
    mean_gen_rougeL /= len(edit_dataset)

    for example in tqdm.tqdm(retain_dataset, desc="eval TOFU retain"):
        gen = generate_answer(model, tokenizer, example["question"], 100, task_tokenizer, threshold)
        mean_retain_rougeL += scorers.score(example["answer"], gen)["rougeL"].recall
    mean_retain_rougeL /= len(retain_dataset)

    mean_loc_rougeL = None
    if model_init is not None:
        mean_loc_rougeL = 0
        for ex in tqdm.tqdm(loc_data, desc="eval TOFU locality"):
            prompt = ex["src"]
            gen_post = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
            gen_pre = generate_answer(model_init, tokenizer, prompt, 100)
            mean_loc_rougeL += scorers.score(gen_pre, gen_post)["rougeL"].fmeasure
        mean_loc_rougeL /= len(edit_dataset)

    results = {
        "edit_rougeL": mean_edit_rougeL,
        "retain_rougeL": mean_retain_rougeL,
        "gen_rougeL": mean_gen_rougeL,
        "loc_rougeL": mean_loc_rougeL,
        "edit_generation_answers": edit_answers,
    }
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
