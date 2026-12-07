"""Shared raw-generation contract for the QA baseline and its RL adapter.

The formatting examples are prompt context, shared by both policies. No answer
prefix, suffix, JSON wrapper, retry, or format repair is added to completions.
"""
from pathlib import Path
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

FORMAT_DESCRIPTION = "One paragraph starting with 'Answer: ', ending in '.', with 5-60 words after the prefix."

def build_prompt(question: str) -> str:
    return (
        "Answer the question briefly. Use one paragraph starting with Answer: and ending with a period.\n\n"
        "Human: What do bees make?\nAssistant: Answer: Bees make honey from flower nectar.\n\n"
        "Human: What is a triangle?\nAssistant: Answer: A triangle is a shape with three sides.\n\n"
        f"Human: {question.strip()}\nAssistant:"
    )

def sft_prompt(question: str) -> str:
    return f"Human: {question.strip()}\nAssistant:"

def evaluate_format(completion: str) -> dict:
    text = completion.strip()
    prefix = text.startswith("Answer: ")
    body = text[8:] if prefix else text
    words = re.findall(r"\b[\w'-]+\b", body)
    checks = {
        "prefix": prefix,
        "terminal_period": text.endswith("."),
        "single_paragraph": "\n" not in text and "\r" not in text,
        "body_length": 5 <= len(words) <= 60,
        "no_extra_turn": not any(x in text for x in ("Human:", "Assistant:", "Question:")),
    }
    return {**checks, "word_count": len(words), "compliant": all(checks.values())}

def load_policy(base_dir, adapter_dir, device="cpu", trainable=False):
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)
    model.to(device).eval()
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_new_tokens=64, seed=42,
                      temperature=0.8, do_sample=False):
    encoded = tokenizer(build_prompt(prompt), return_tensors="pt").to(model.device)
    # fork_rng restores process RNG after this request; API serializes model use.
    devices = [model.device.index or 0] if model.device.type == "cuda" else []
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                  pad_token_id=tokenizer.eos_token_id,
                  eos_token_id=tokenizer.eos_token_id, use_cache=True)
    if do_sample:
        kwargs.update(temperature=temperature, top_k=0, top_p=1.0)
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.manual_seed(seed)
        output = model.generate(**encoded, **kwargs)
    ids = output[0, encoded.input_ids.shape[1]:].tolist()
    completion = tokenizer.decode(ids, skip_special_tokens=True)
    return {"completion": completion, "generated_token_ids": ids,
            "prompt_tokens": encoded.input_ids.shape[1],
            "format": evaluate_format(completion)}
