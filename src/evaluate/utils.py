import torch
import torch.nn.functional as F


def get_batch_loss(output, label):
    shift_logits = output[..., :-1, :].contiguous()
    shift_labels = label[..., 1:].contiguous()
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    return loss_fn(shift_logits.transpose(-1, -2), shift_labels).sum(dim=-1)


def calculate_perplexity(question, answer, model, tokenizer, task_tokenizer=None, threshold=0):
    input_ids = tokenizer.encode(question + " " + answer, return_tensors="pt").to(model.device)
    if task_tokenizer:
        task_tok = task_tokenizer(question, add_special_tokens=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                labels=input_ids,
                task_input_ids=task_tok.input_ids.to(model.device),
                task_attention_mask=task_tok.attention_mask.to(model.device),
                threshold=threshold,
            )
    else:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)
    return torch.exp(outputs[0]).item()


def prob_per_token(question, answer, model, tokenizer, task_tokenizer=None, threshold=0):
    input_ids = tokenizer.encode(question + " " + answer, return_tensors="pt").to(model.device)
    if task_tokenizer:
        task_tok = task_tokenizer(question, add_special_tokens=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                labels=input_ids,
                task_input_ids=task_tok.input_ids.to(model.device),
                task_attention_mask=task_tok.attention_mask.to(model.device),
                threshold=threshold,
            )
    else:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)
    log_probs = F.log_softmax(outputs[1], dim=-1)
    return [log_probs[0, i, tok].item() for i, tok in enumerate(input_ids[0][1:])]


def compute_prob(model, prompt, answer, tokenizer, task_tokenizer=None, threshold=0):
    tokenized = tokenizer(prompt + " " + answer, add_special_tokens=True, return_tensors="pt")
    num_q = len(tokenizer.tokenize(prompt, add_special_tokens=True))
    label = tokenized.input_ids.clone()
    label[:, :num_q] = -100
    if task_tokenizer:
        task_tok = task_tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(
                input_ids=tokenized.input_ids.to(model.device),
                attention_mask=tokenized.attention_mask.to(model.device),
                task_input_ids=task_tok.input_ids.to(model.device),
                task_attention_mask=task_tok.attention_mask.to(model.device),
                question_token_num=num_q,
                threshold=threshold,
            )
    else:
        with torch.no_grad():
            outputs = model(
                input_ids=tokenized.input_ids.to(model.device),
                attention_mask=tokenized.attention_mask.to(model.device),
            )
    loss = get_batch_loss(outputs.logits, label.to(model.device))
    num_answer_tokens = (label != -100).sum(-1)
    return torch.exp(-loss / num_answer_tokens).item()


def generate_answer(model, tokenizer, prompt, max_new_tokens=200, task_tokenizer=None, threshold=0):
    if task_tokenizer:
        return model.generate(tokenizer, task_tokenizer, prompt, max_new_tokens, threshold)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    len_question = inputs.attention_mask.sum().item()
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0, len_question:], skip_special_tokens=True)
