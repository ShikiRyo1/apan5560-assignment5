# Module 9 question-answering adapter

This adapter was trained on 105 single-turn Nectar examples using an answer-only causal language modeling loss. The next stage starts from epoch 6, selected by validation answer loss. The server uses this checkpoint for `/generate_with_llm`.

Base model: [GPT-2](https://huggingface.co/openai-community/gpt2), revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The root README explains how to run it and compare the two policies.

Weight SHA-256: `cd6f25ae8309806aaae7df8e923f2ce97e31f2bf3e176abba3b6d97f601daee7`. Training metadata is in `training_metadata.json`; the original run records are in `../../evidence/sft/`.
