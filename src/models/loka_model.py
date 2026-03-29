import copy
import gc
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import Dataset
from sklearn.cluster import KMeans
from tqdm import tqdm

from src.models.adapter import LOKABiBookAdapter
from src.models.utils import (
    MinNormSolver,
    brackets_to_periods,
    gradient_normalizers,
    parent_module,
    prepare_input,
)


def get_batch_loss(output, label):
    shift_logits = output[..., :-1, :].contiguous()
    shift_labels = label[..., 1:].contiguous()
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    return loss_fn(shift_logits.transpose(-1, -2), shift_labels).sum(dim=-1)


def kl_loss(prob_p, prob_q):
    return -(prob_p * torch.log(prob_q + 1e-12)).sum(-1).mean()


class LOKABinaryCodeBook(torch.nn.Module):
    """LOKA model with KMeans-based binary codebook adapter.

    Wraps a causal LM with a LOKABiBookAdapter that routes token representations
    to cluster-specific weight matrices. Supports three-goal knowledge update:
    unlearning (NPO loss), editing (CE loss), and retaining (KL divergence).
    """

    def __init__(self, config, model, device, size, task_classifier=None):
        super().__init__()
        self.config = config
        self.model = model
        if hasattr(self.model.config, "hidden_act"):
            self.config.hidden_act = self.model.config.hidden_act
        elif hasattr(self.model.config, "activation_function"):
            self.config.hidden_act = self.model.config.activation_function
        self.device = device
        self.task_classifier = task_classifier

        layer = config.inner_params[0]
        suffixes = [".weight", ".bias"]
        self.layer = (
            layer.rsplit(".", 1)[0]
            if any(layer.endswith(x) for x in suffixes)
            else layer
        )
        self.layer_list = [brackets_to_periods(p) for p in config.inner_params]
        for _, p in self.model.named_parameters():
            p.requires_grad = False

        self.edit_module = parent_module(self.model, brackets_to_periods(self.layer))
        self.layer_name = self.layer.rsplit(".", 1)[-1]
        adapter_layer = getattr(self.edit_module, self.layer_name)
        if not isinstance(adapter_layer, LOKABiBookAdapter):
            setattr(
                self.edit_module,
                self.layer_name,
                LOKABiBookAdapter(config, adapter_layer, size=size),
            )
            print(f"Adapter inserted into {layer}")
        gc.collect()
        torch.cuda.empty_cache()

    def get_adapter_layer(self):
        adapter = getattr(self.edit_module, self.layer_name)
        assert isinstance(adapter, LOKABiBookAdapter)
        return adapter

    def to_device(self):
        self.get_adapter_layer().device = getattr(
            self.edit_module, self.layer_name
        ).device
        if self.task_classifier is not None:
            self.task_classifier.to(self.device)

    def save(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        self.model = self.model.cpu()
        torch.save(self.get_adapter_layer(), os.path.join(save_directory, "adapter.pth"))
        print(f"Model saved to: {save_directory}")

    def load(self, save_directory):
        dev = getattr(self.edit_module, self.layer_name).device
        adapter = torch.load(
            os.path.join(save_directory, "adapter.pth"), map_location=dev
        )
        setattr(self.edit_module, self.layer_name, adapter)
        self.get_adapter_layer().device = dev
        print(f"Model loaded from: {save_directory}")

    def generate(self, tokenizer, task_tokenizer, prompt, max_new_tokens, threshold=0.95):
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        task_inputs = task_tokenizer(prompt, return_tensors="pt").to(self.device)
        len_question = inputs.attention_mask.sum().item()

        logits = self.task_classifier(
            input_ids=task_inputs.input_ids,
            attention_mask=task_inputs.attention_mask,
        ).logits
        logits = torch.softmax(logits, dim=-1).detach()
        pos = logits.argmax().item()

        if logits.max().item() <= threshold:
            self.get_adapter_layer().label = 0
        else:
            self.get_adapter_layer().label = pos
            if pos == 1:
                # Capture embedding for codebook lookup
                self.get_adapter_layer().training = True
                new_weight = copy.deepcopy(self.get_adapter_layer().weight)
                new_weight.requires_grad = True
                self.get_adapter_layer().working_weight = new_weight
                self.get_adapter_layer().question_token_length = len_question
                _ = self.model(**inputs)
                self.get_adapter_layer().generation_emb = self.get_adapter_layer().working_emb

        self.get_adapter_layer().training = False
        self.get_adapter_layer().question_token_length = len_question
        self.get_adapter_layer().is_generation = True
        outputs = self.model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(outputs[0, len_question:], skip_special_tokens=True)

    def data_clustering(self, tokenizer, unlearn_data, edit_data, cluster_num, seed):
        """Cluster unlearn and edit samples by their hidden-state embeddings."""
        self.get_adapter_layer().label = 1
        self.get_adapter_layer().working_emb = None
        new_weight = copy.deepcopy(self.get_adapter_layer().weight)
        new_weight.requires_grad = True
        self.get_adapter_layer().working_weight = new_weight
        self.get_adapter_layer().training = True

        unlearn_embeddings = []
        for i in tqdm(range(len(unlearn_data)), desc="Clustering unlearn data"):
            inputs = prepare_input(
                unlearn_data["question"][i], unlearn_data["answer"][i], tokenizer, self.device
            )
            self.get_adapter_layer().question_token_length = len(
                tokenizer.tokenize(unlearn_data["question"][i], add_special_tokens=True)
            )
            _ = self.model(**inputs)
            unlearn_embeddings.append(self.get_adapter_layer().working_emb)

        edit_embeddings = []
        for i in tqdm(range(len(edit_data)), desc="Clustering edit data"):
            inputs = prepare_input(
                edit_data["question"][i], edit_data["answer"][i], tokenizer, self.device
            )
            self.get_adapter_layer().question_token_length = len(
                tokenizer.tokenize(edit_data["question"][i], add_special_tokens=True)
            )
            _ = self.model(**inputs)
            edit_embeddings.append(self.get_adapter_layer().working_emb)

        training_data = torch.cat(unlearn_embeddings + edit_embeddings, dim=0).numpy()
        kmeans = KMeans(
            n_clusters=cluster_num, init="k-means++", n_init=20, max_iter=500, random_state=seed
        )
        kmeans.fit(training_data)
        labels = kmeans.labels_.astype(int)
        return labels[: len(unlearn_embeddings)], labels[len(unlearn_embeddings) :], kmeans

    def _init_working_weight(self):
        self.get_adapter_layer().label = 1
        self.get_adapter_layer().working_emb = None
        new_weight = copy.deepcopy(self.get_adapter_layer().weight)
        new_weight.requires_grad = True
        self.get_adapter_layer().working_weight = new_weight
        self.get_adapter_layer().training = True

    def _kl_retain_loss(self, retain_inputs_list):
        retain_loss = 0
        for retain_inputs in retain_inputs_list:
            self.get_adapter_layer().label = 1
            self.get_adapter_layer().question_token_length = 0
            retain_out = self.model(**retain_inputs)
            with torch.no_grad():
                self.get_adapter_layer().label = 0
                ref_out = self.model(**retain_inputs)
            prob_p = torch.softmax(retain_out.logits, dim=-1)
            prob_q = torch.softmax(ref_out.logits, dim=-1)
            retain_loss += kl_loss(prob_p, prob_q)
        return retain_loss

    def _npo_forget_loss(self, unlearn_inputs, question_length):
        self.get_adapter_layer().label = 1
        self.get_adapter_layer().question_token_length = question_length
        outputs = self.model(**unlearn_inputs)
        current_loss = outputs.loss
        with torch.no_grad():
            self.get_adapter_layer().label = 0
            ref_outputs = self.model(**unlearn_inputs)
            ref_loss = ref_outputs.loss
        neg_log_ratios = current_loss - ref_loss
        return -F.logsigmoid(0.1 * neg_log_ratios).mean() * 2 / 0.1

    def _mgda_scales(self, unlearn_inputs, unlearn_qlen, edit_inputs, edit_qlen):
        """Compute MGDA loss scales and gradient cosine similarity for unlearn/edit.

        Returns (scales dict, cosine_similarity) where scales balance the two
        objectives and cosine_similarity measures their gradient alignment.
        """
        forget_loss = self._npo_forget_loss(unlearn_inputs, unlearn_qlen)
        forget_loss.backward()
        grad_u = self.get_adapter_layer().working_weight.grad.data.clone()
        self.get_adapter_layer().working_weight.grad = None

        self.get_adapter_layer().label = 1
        self.get_adapter_layer().question_token_length = edit_qlen
        edit_loss = self.model(**edit_inputs).loss
        edit_loss.backward()
        grad_e = self.get_adapter_layer().working_weight.grad.data.clone()
        self.get_adapter_layer().working_weight.grad = None

        grads = {"unlearn": [grad_u], "edit": [grad_e]}
        losses = {"unlearn": [forget_loss.item()], "edit": [edit_loss.item()]}
        gn = gradient_normalizers(grads, losses, "l2")
        for t in grads:
            grads[t][0] = grads[t][0] / gn[t]
        sol, _ = MinNormSolver.find_min_norm_element([grads[t][0].view(-1) for t in ["unlearn", "edit"]])
        scales = {"unlearn": float(sol[0]), "edit": float(sol[1])}

        scaled_u = (scales["unlearn"] * grads["unlearn"][0]).view(-1)
        scaled_e = (scales["edit"] * grads["edit"][0]).view(-1)
        cosine_sim = (torch.dot(scaled_u, scaled_e) / (torch.norm(scaled_u) * torch.norm(scaled_e))).item()
        return scales, cosine_sim

    def _estimate_conflict_ratio(self, unlearn_samples, edit_samples, tokenizer):
        """Pilot pass to estimate gradient conflict ratio (no weight updates).

        Returns the fraction of steps where gradients are aligned (cosine_sim > 0).
        A low ratio indicates high conflict between objectives.
        """
        self._init_working_weight()
        iter_num = max(len(unlearn_samples), len(edit_samples))
        positive = 0
        for j in range(iter_num):
            unl_idx = j % len(unlearn_samples)
            edt_idx = j % len(edit_samples)
            unlearn_inputs = prepare_input(
                unlearn_samples["question"][unl_idx], unlearn_samples["answer"][unl_idx], tokenizer, self.device
            )
            edit_inputs = prepare_input(
                edit_samples["question"][edt_idx], edit_samples["answer"][edt_idx], tokenizer, self.device
            )
            unlearn_qlen = len(tokenizer.tokenize(unlearn_samples["question"][unl_idx], add_special_tokens=True))
            edit_qlen = len(tokenizer.tokenize(edit_samples["question"][edt_idx], add_special_tokens=True))
            _, cosine_sim = self._mgda_scales(unlearn_inputs, unlearn_qlen, edit_inputs, edit_qlen)
            positive += int(cosine_sim > 0)
        return positive / iter_num

    def _collect_mean_embedding(self, samples, tokenizer):
        """Collect mean hidden-state embedding across all samples in a cluster."""
        embeddings = []
        for i in range(len(samples)):
            self.get_adapter_layer().question_token_length = len(
                tokenizer.tokenize(samples["question"][i], add_special_tokens=True)
            )
            with torch.no_grad():
                inputs = prepare_input(samples["question"][i], samples["answer"][i], tokenizer, self.device)
                _ = self.model(**inputs)
            embeddings.append(self.get_adapter_layer().working_emb)
        return torch.cat(embeddings, dim=0).mean(dim=0)

    def _train_task(self, task, samples, retain_data, tokenizer, hparams, num_retain):
        """Train a single-objective codebook weight and return (weight, mean_embedding).

        Args:
            task: "unlearn" (NPO loss) or "edit" (CE loss)
        """
        self._init_working_weight()
        lr = hparams.unlearn_lr if task == "unlearn" else hparams.edit_lr
        epochs = hparams.unlearn_epochs if task == "unlearn" else hparams.edit_epochs
        optimizer = torch.optim.AdamW([self.get_adapter_layer().working_weight], lr=lr, weight_decay=0.1)
        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(hparams.warmup_ratio * len(samples) * epochs),
            num_training_steps=len(samples) * epochs,
        )
        mean_emb = self._collect_mean_embedding(samples, tokenizer)
        for _ in tqdm(range(epochs), desc=f"{task} (conflict)"):
            for sample in samples.shuffle():
                retain_inputs_list = [
                    prepare_input(retain_data["question"][j], retain_data["answer"][j], tokenizer, self.device)
                    for j in random.sample(range(len(retain_data)), num_retain)
                ]
                inputs = prepare_input(sample["question"], sample["answer"], tokenizer, self.device)
                qlen = len(tokenizer.tokenize(sample["question"], add_special_tokens=True))
                optimizer.zero_grad()
                if task == "unlearn":
                    task_loss = self._npo_forget_loss(inputs, qlen)
                else:
                    self.get_adapter_layer().label = 1
                    self.get_adapter_layer().question_token_length = qlen
                    task_loss = self.model(**inputs).loss
                retain_loss = self._kl_retain_loss(retain_inputs_list)
                loss = task_loss + hparams.gamma * retain_loss / num_retain
                loss.backward()
                optimizer.step()
                scheduler.step()
        return self.get_adapter_layer().working_weight.detach().clone().cpu(), mean_emb

    def update(self, tokenizer, unlearn_data, edit_data, retain_data, size, threshold, hparams):
        """Train codebook entries per knowledge cluster.

        For each cluster:
        - Edit-only: train with CE loss + KL retain
        - Unlearn-only: train with NPO loss + KL retain
        - Mixed with high conflict: train separate unlearn/edit weights, store both
        - Mixed with low conflict: joint MGDA training, store single weight
        """
        num_retain = 3
        self.model.train()

        unlearn_cluster, edit_cluster, kmeans = self.data_clustering(
            tokenizer, unlearn_data, edit_data, size, hparams.seed
        )
        self.get_adapter_layer().cluster_model = kmeans

        unlearn_dict = {}
        for idx, label in enumerate(unlearn_cluster):
            unlearn_dict.setdefault(label, []).append(idx)
        edit_dict = {}
        for idx, label in enumerate(edit_cluster):
            edit_dict.setdefault(label, []).append(idx)
        for key in list(unlearn_dict):
            edit_dict.setdefault(key, [])
        for key in list(edit_dict):
            unlearn_dict.setdefault(key, [])

        print(f"Unlearn clusters: {unlearn_dict}")
        print(f"Edit clusters: {edit_dict}")

        for i, key in enumerate(unlearn_dict):
            unlearn_samples = (
                Dataset.from_dict(unlearn_data[unlearn_dict[key]])
                if unlearn_dict[key] else None
            )
            edit_samples = (
                Dataset.from_dict(edit_data[edit_dict[key]])
                if edit_dict[key] else None
            )
            new_query = key

            if unlearn_samples is None:
                # Edit-only cluster
                self._init_working_weight()
                optimizer = torch.optim.AdamW(
                    [self.get_adapter_layer().working_weight],
                    lr=hparams.edit_lr,
                    weight_decay=0.1,
                )
                scheduler = transformers.get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(hparams.warmup_ratio * len(edit_samples) * hparams.edit_epochs),
                    num_training_steps=len(edit_samples) * hparams.edit_epochs,
                )
                for _ in tqdm(range(hparams.edit_epochs), desc=f"Batch {i+1}/{len(unlearn_dict)}: edit-only"):
                    for sample in edit_samples.shuffle():
                        retain_inputs_list = [
                            prepare_input(retain_data["question"][j], retain_data["answer"][j], tokenizer, self.device)
                            for j in random.sample(range(len(retain_data)), num_retain)
                        ]
                        edit_inputs = prepare_input(sample["question"], sample["answer"], tokenizer, self.device)
                        optimizer.zero_grad()
                        self.get_adapter_layer().label = 1
                        self.get_adapter_layer().question_token_length = len(
                            tokenizer.tokenize(sample["question"], add_special_tokens=True)
                        )
                        edit_loss = self.model(**edit_inputs).loss
                        retain_loss = self._kl_retain_loss(retain_inputs_list)
                        loss = edit_loss + hparams.gamma * retain_loss / num_retain
                        loss.backward()
                        optimizer.step()
                        scheduler.step()

            elif edit_samples is None:
                # Unlearn-only cluster
                self._init_working_weight()
                optimizer = torch.optim.AdamW(
                    [self.get_adapter_layer().working_weight],
                    lr=hparams.unlearn_lr,
                    weight_decay=0.1,
                )
                scheduler = transformers.get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(hparams.warmup_ratio * len(unlearn_samples) * hparams.unlearn_epochs),
                    num_training_steps=len(unlearn_samples) * hparams.unlearn_epochs,
                )
                for _ in tqdm(range(hparams.unlearn_epochs), desc=f"Batch {i+1}/{len(unlearn_dict)}: unlearn-only"):
                    for sample in unlearn_samples.shuffle():
                        retain_inputs_list = [
                            prepare_input(retain_data["question"][j], retain_data["answer"][j], tokenizer, self.device)
                            for j in random.sample(range(len(retain_data)), num_retain)
                        ]
                        unlearn_inputs = prepare_input(sample["question"], sample["answer"], tokenizer, self.device)
                        question_length = len(tokenizer.tokenize(sample["question"], add_special_tokens=True))
                        optimizer.zero_grad()
                        forget_loss = self._npo_forget_loss(unlearn_inputs, question_length)
                        retain_loss = self._kl_retain_loss(retain_inputs_list)
                        loss = forget_loss + hparams.gamma * retain_loss / num_retain
                        loss.backward()
                        optimizer.step()
                        scheduler.step()

            else:
                # Mixed cluster: measure conflict, then choose training strategy
                conflict_ratio = self._estimate_conflict_ratio(unlearn_samples, edit_samples, tokenizer)
                high_conflict = conflict_ratio < threshold

                if high_conflict:
                    # Objectives conflict: train separate weights per objective
                    unlearn_weight, unlearn_emb = self._train_task(
                        "unlearn", unlearn_samples, retain_data, tokenizer, hparams, num_retain
                    )
                    edit_weight, edit_emb = self._train_task(
                        "edit", edit_samples, retain_data, tokenizer, hparams, num_retain
                    )
                    self.get_adapter_layer().codebook["key"].append(new_query)
                    self.get_adapter_layer().codebook["value"].append({
                        "embedding": [unlearn_emb, edit_emb],
                        "weight": [unlearn_weight, edit_weight],
                    })
                    continue

                # Objectives align: joint MGDA training with a single weight
                self._init_working_weight()
                iter_num = max(len(unlearn_samples), len(edit_samples))
                optimizer = torch.optim.AdamW(
                    [self.get_adapter_layer().working_weight], lr=hparams.update_lr, weight_decay=0.1
                )
                scheduler = transformers.get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(hparams.warmup_ratio * iter_num * hparams.update_epochs),
                    num_training_steps=iter_num * hparams.update_epochs,
                )
                for _ in tqdm(range(hparams.update_epochs), desc=f"Batch {i+1}/{len(unlearn_dict)}: joint MGDA"):
                    for j in range(iter_num):
                        unl_idx = j % len(unlearn_samples)
                        edt_idx = j % len(edit_samples)
                        retain_inputs_list = [
                            prepare_input(retain_data["question"][k], retain_data["answer"][k], tokenizer, self.device)
                            for k in random.sample(range(len(retain_data)), num_retain)
                        ]
                        unlearn_inputs = prepare_input(
                            unlearn_samples["question"][unl_idx], unlearn_samples["answer"][unl_idx], tokenizer, self.device
                        )
                        edit_inputs = prepare_input(
                            edit_samples["question"][edt_idx], edit_samples["answer"][edt_idx], tokenizer, self.device
                        )
                        unlearn_qlen = len(tokenizer.tokenize(unlearn_samples["question"][unl_idx], add_special_tokens=True))
                        edit_qlen = len(tokenizer.tokenize(edit_samples["question"][edt_idx], add_special_tokens=True))

                        scale, _ = self._mgda_scales(unlearn_inputs, unlearn_qlen, edit_inputs, edit_qlen)
                        optimizer.zero_grad()
                        forget_loss = self._npo_forget_loss(unlearn_inputs, unlearn_qlen)
                        self.get_adapter_layer().label = 1
                        self.get_adapter_layer().question_token_length = edit_qlen
                        edit_loss = self.model(**edit_inputs).loss
                        retain_loss = self._kl_retain_loss(retain_inputs_list)
                        loss = (
                            scale["unlearn"] * forget_loss
                            + scale["edit"] * edit_loss
                            + hparams.gamma * retain_loss / num_retain
                        )
                        loss.backward()
                        optimizer.step()
                        scheduler.step()

            self.get_adapter_layer().codebook["key"].append(new_query)
            self.get_adapter_layer().codebook["value"].append(
                self.get_adapter_layer().working_weight.detach().cpu()
            )
