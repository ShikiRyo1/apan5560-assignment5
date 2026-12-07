# Assignment 5 reinforcement learning adapter

This is the adapter after on-policy reinforcement learning from the Module 9 QA checkpoint. The run completed 160 updates; step 160 was selected on the validation set. The server uses this checkpoint for `/generate_with_rl`.

Base model: [GPT-2](https://huggingface.co/openai-community/gpt2), revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The root README explains how to run it and compare the two policies.

Weight SHA-256: `22d3f35319f3ef83432791e65b3672152cb081c491f6ab03bb67e07376699ea6`. Training metadata is in `training_metadata.json`; the original run records are in `../../evidence/rl/`.
