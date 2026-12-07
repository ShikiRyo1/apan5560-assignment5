"""Load the exact public base plus the submitted adapters; return raw model output."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time

import torch

from helper_lib.rl_model import FORMAT_DESCRIPTION, build_prompt, generate_response, load_policy


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


class InferenceService:
    def __init__(self):
        torch.set_num_threads(max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "2")))))
        base_dir = Path(os.environ.get("GPT2_BASE_DIR", PROJECT / "models" / "gpt2"))
        adapter_root = Path(os.environ.get("A5_ADAPTER_ROOT", PROJECT / "models"))
        manifest = json.loads((PROJECT / "base_model_manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            path = base_dir / name
            if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
                raise RuntimeError(f"Missing or invalid pinned GPT-2 file: {name}")
        self.lock = threading.Lock()
        self.policies = {}
        self.forward_counts = {"sft": 0, "rl": 0}
        policy_info = {}
        for stage, directory in (("sft", "qa_base"), ("rl", "rl_format")):
            adapter_dir = adapter_root / directory
            weights = adapter_dir / "adapter_model.safetensors"
            config = adapter_dir / "adapter_config.json"
            training_record = adapter_dir / "training_metadata.json"
            if not weights.is_file() or not config.is_file() or not training_record.is_file():
                raise RuntimeError(f"Required trained adapter is missing: {adapter_dir}")
            training_metadata = json.loads(training_record.read_text(encoding="utf-8"))
            if training_metadata["base_model_sha256"] != manifest["files"]["model.safetensors"]["sha256"]:
                raise RuntimeError(f"Training base does not match the pinned inference base: {directory}")
            model, tokenizer = load_policy(base_dir, adapter_dir, device="cpu", trainable=False)
            model.eval()
            model.get_base_model().register_forward_pre_hook(self._counter_hook(stage))
            self.policies[stage] = (model, tokenizer)
            policy_info[stage] = {
                "adapter_directory": f"models/{directory}",
                "adapter_sha256": sha256(weights),
                "adapter_config_sha256": sha256(config),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "trainable_parameters_at_inference": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                "context_window": model.config.n_positions,
                "training_metadata": training_metadata,
            }
        if policy_info["rl"]["training_metadata"]["initial_adapter_sha256"] != policy_info["sft"]["adapter_sha256"]:
            raise RuntimeError("RL training provenance does not point to the bundled QA adapter.")
        self.loaded_model_names = list(self.policies)
        self.metadata = {
            "base_model": manifest["repository"],
            "base_revision": manifest["revision"],
            "base_weights_sha256": manifest["files"]["model.safetensors"]["sha256"],
            "base_files_verified": len(manifest["files"]),
            "device": "cpu",
            "policies": policy_info,
            "target_format": FORMAT_DESCRIPTION,
            "format_evaluation": "Checks use completion.strip() to ignore outer whitespace; returned completion is unchanged.",
            "prompt_template": build_prompt("{question}"),
            "same_prompt_template_for_both_policies": True,
            "output_postprocessing": "Tokenizer decoding only; no prefix/suffix insertion, repair, or retry.",
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "peft", "tokenizers", "safetensors", "fastapi")},
        }

    def _counter_hook(self, stage):
        def increment(module, args):
            self.forward_counts[stage] += 1
        return increment

    def generate(self, stage, prompt, max_new_tokens, do_sample, temperature, seed):
        model, tokenizer = self.policies[stage]
        prompt_tokens = len(tokenizer(build_prompt(prompt))["input_ids"])
        if prompt_tokens + max_new_tokens > model.config.n_positions:
            raise ValueError(
                f"Prompt template plus requested generation exceeds the {model.config.n_positions}-token context window. "
                "Use a shorter question or fewer new tokens."
            )
        # The shared lock protects fork_rng and the model-forward evidence across concurrent requests.
        with self.lock:
            before = self.forward_counts[stage]
            started = time.perf_counter()
            generated = generate_response(model, tokenizer, prompt, max_new_tokens=max_new_tokens,
                                          seed=seed, temperature=temperature, do_sample=do_sample)
            elapsed = time.perf_counter() - started
            forward_calls = self.forward_counts[stage] - before
        return {
            "generated_text": generated["completion"],
            **generated,
            "completion_tokens": len(generated["generated_token_ids"]),
            "stage": stage,
            "adapter_sha256": self.metadata["policies"][stage]["adapter_sha256"],
            "base_revision": self.metadata["base_revision"],
            "seed": seed,
            "do_sample": do_sample,
            "temperature": temperature if do_sample else None,
            "model_forward_calls": forward_calls,
            "inference_seconds": round(elapsed, 6),
        }
