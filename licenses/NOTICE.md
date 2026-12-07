# Third-party materials

The small QA files in `data/` are derived from [Berkeley-Nest / Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar). Its maintainers list the Apache License 2.0. This project selects single-turn examples, extracts the question and the best-ranked answer, and splits the selection for training and evaluation. Source row numbers and split checksums are recorded with the data. A copy of the Apache license is included in this directory.

The base language model and tokenizer come from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), whose model card lists the MIT license. The Docker build downloads the pinned upstream files and checks their contents before use. The two adapters were trained for this assignment.
