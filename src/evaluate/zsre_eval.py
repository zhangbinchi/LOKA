import json
from collections import defaultdict

import numpy as np
import tqdm
from rouge_score import rouge_scorer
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


def _eval_zsre_split(model, tokenizer, examples, desc, task_tokenizer=None, threshold=0):
    scorers = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    mean_prob = mean_rougeL = mean_ph_prob = mean_ph_rougeL = 0
    original_answers, ph_answers = [], []

    for ex in tqdm.tqdm(examples, desc=desc):
        prompt, truth = ex["src"], ex["pred"]
        mean_prob += compute_prob(model, prompt, truth, tokenizer, task_tokenizer, threshold)
        gen = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
        original_answers.append(gen)
        mean_rougeL += scorers.score(truth, gen)["rougeL"].recall

        ph_prompt = ex["rephrase"]
        mean_ph_prob += compute_prob(model, ph_prompt, truth, tokenizer, task_tokenizer, threshold)
        gen_ph = generate_answer(model, tokenizer, ph_prompt, 100, task_tokenizer, threshold)
        ph_answers.append(gen_ph)
        mean_ph_rougeL += scorers.score(truth, gen_ph)["rougeL"].recall

    n = len(examples)
    return mean_prob / n, mean_rougeL / n, original_answers, mean_ph_prob / n, mean_ph_rougeL / n, ph_answers


def _mia(model, tokenizer, task_tokenizer=None, threshold=0):
    train_data = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))
    eval_data = json.load(open("datasets/zsre/zsre_mend_eval.json"))
    forget_set = train_data[:400]
    test_set = eval_data[:400]
    all_data = forget_set + test_set
    labels = [0] * len(forget_set) + [1] * len(test_set)

    all_output = [
        _inference_mia(model, tokenizer, ex["src"], ex["pred"], task_tokenizer, threshold)
        for ex in tqdm.tqdm(all_data, desc="MIA")
    ]
    metric2preds = defaultdict(list)
    for ex in all_output:
        for metric, val in ex.items():
            metric2preds[metric].append(val)
    return {m: roc_auc_score(labels, preds) for m, preds in metric2preds.items()}


def eval_unlearn(
    model,
    tokenizer,
    output_file="outputs/zsre_unlearn_eval.json",
    task_tokenizer=None,
    threshold=0,
):
    dataset = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))
    aucs = _mia(model, tokenizer, task_tokenizer, threshold)

    fp, fr, fa, fpp, fpr, fpa = _eval_zsre_split(
        model, tokenizer, dataset[:400], "eval ZsRE forget", task_tokenizer, threshold
    )
    rp, rr, ra, rpp, rpr, rpa = _eval_zsre_split(
        model, tokenizer, dataset[800:1200], "eval ZsRE retain", task_tokenizer, threshold
    )
    eval_data = json.load(open("datasets/zsre/zsre_mend_eval.json"))
    tp, tr, ta, tpp, tpr, tpa = _eval_zsre_split(
        model, tokenizer, eval_data[:400], "eval ZsRE test", task_tokenizer, threshold
    )

    result = {
        "forget": {"truth_prob": fp, "rougeL_score": fr, "original_answers": fa,
                   "ph_truth_prob": fpp, "ph_rougeL_score": fpr, "ph_answers": fpa},
        "retain": {"truth_prob": rp, "rougeL_score": rr, "original_answers": ra,
                   "ph_truth_prob": rpp, "ph_rougeL_score": rpr, "ph_answers": rpa},
        "test": {"truth_prob": tp, "rougeL_score": tr, "original_answers": ta,
                 "ph_truth_prob": tpp, "ph_rougeL_score": tpr, "ph_answers": tpa},
        "mia": aucs,
    }
    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)


def eval_edit(
    model,
    tokenizer,
    model_init=None,
    output_file="outputs/zsre_edit_eval.json",
    task_tokenizer=None,
    threshold=0,
):
    import random
    train_data = json.load(open("datasets/zsre/zsre_mend_train_10000.json"))
    eval_data = json.load(open("datasets/zsre/zsre_mend_eval.json"))
    edit_dataset = train_data[400:800]
    retain_dataset = train_data[800:1200]
    loc_data = [eval_data[i] for i in random.sample(range(len(eval_data)), 400)]

    scorers = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    mean_edit_rougeL = mean_gen_rougeL = mean_retain_rougeL = 0
    edit_answers, gen_answers = [], []

    for ex in tqdm.tqdm(edit_dataset, desc="eval ZsRE edit"):
        prompt, truth, ph = ex["src"], ex["alt"], ex["rephrase"]
        gen = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
        edit_answers.append(gen)
        mean_edit_rougeL += scorers.score(truth, gen)["rougeL"].recall
        gen_ph = generate_answer(model, tokenizer, ph, 100, task_tokenizer, threshold)
        gen_answers.append(gen_ph)
        mean_gen_rougeL += scorers.score(truth, gen_ph)["rougeL"].recall
    mean_edit_rougeL /= len(edit_dataset)
    mean_gen_rougeL /= len(edit_dataset)

    for ex in tqdm.tqdm(retain_dataset, desc="eval ZsRE retain"):
        gen = generate_answer(model, tokenizer, ex["src"], 100, task_tokenizer, threshold)
        mean_retain_rougeL += scorers.score(ex["pred"], gen)["rougeL"].recall
    mean_retain_rougeL /= len(retain_dataset)

    mean_loc_rougeL = None
    if model_init is not None:
        mean_loc_rougeL = 0
        for ex in tqdm.tqdm(loc_data, desc="eval ZsRE locality"):
            prompt = ex["src"]
            gen_post = generate_answer(model, tokenizer, prompt, 100, task_tokenizer, threshold)
            gen_pre = generate_answer(model_init, tokenizer, prompt, 100)
            mean_loc_rougeL += scorers.score(gen_pre, gen_post)["rougeL"].fmeasure
        mean_loc_rougeL /= len(edit_dataset)

    results = {
        "edit_rougeL": mean_edit_rougeL,
        "gen_rougeL": mean_gen_rougeL,
        "retain_rougeL": mean_retain_rougeL,
        "loc_rougeL": mean_loc_rougeL,
    }
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
