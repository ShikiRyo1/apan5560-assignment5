# Assignment 5 — Reinforcement learning for response format

This project extends the Module 9 GPT-2 question-answering API. It exposes the QA model before reinforcement learning at `/generate_with_llm` and the post-trained policy at `/generate_with_rl`. Both endpoints run the same fixed GPT-2 base with their respective submitted LoRA adapters. Both use the same prompt template. Responses are decoded model tokens: the API never inserts `Answer:`, appends a period, repairs a response, or retries until the format passes.

No previous Module 9 activity checkpoint was available locally. This submission therefore first reconstructs that activity with the specified pretrained `openai-community/gpt2` and real Nectar QA examples, using rank-16 LoRA updates, then initializes RL from that saved QA adapter. The public base weights remain frozen; the adapter parameters receive the supervised and policy-gradient updates.

The target format is one paragraph starting with `Answer: `, ending in a period, and containing 5–60 words after the prefix. **Only the format evaluator ignores leading/trailing whitespace using `completion.strip()`.** The API returns the original tokenizer-decoded completion, including any leading space or trailing newline. When independently comparing the format score, apply that same whitespace rule; do not confuse it with changing the returned text. Format compliance is reported separately from the raw completion. Following this format does not establish factual correctness or general question-answering quality.

## Run with Docker

Requirements: Docker Desktop or Docker Engine with Linux containers, an internet connection for the first build, and at least 4 GB of memory available to Docker. The supplied Compose file selects `linux/amd64` CPU execution; Apple Silicon can use Docker's amd64 emulation. No GPU, API key, Hugging Face login, or local Python installation is required for the server.

From this directory:

```bash
docker compose up --build -d
docker compose logs -f api
```

Wait for `Application startup complete`. Open [Swagger](http://127.0.0.1:8013/docs), [health](http://127.0.0.1:8013/health), or [model provenance](http://127.0.0.1:8013/models). If host port 8013 is occupied, change only `127.0.0.1:8013:8000` in `compose.yaml` to a free host port and use that port in the examples.

The build downloads approximately 523 MiB of public base weights plus Python dependencies. GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and all seven downloaded files are fixed by `base_model_manifest.json`; mismatched file sizes or SHA256 values fail the build. Python and uv container images are pinned by digest, and `uv.lock` pins the CPU inference dependencies. The two small trained adapters are included with the source package. No training dataset is needed to serve them.

After construction, the model files live inside the image. The server sets Hugging Face and Transformers offline mode, verifies the base files again at startup, loads both adapters from local paths, and runs as a non-root user. It does not mount a host model cache or download weights during a request.

Stop the server with:

```bash
docker compose down
```

## Query actual model inference

Bash or a compatible terminal:

```bash
curl -X POST http://127.0.0.1:8013/generate_with_rl \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Why is the sky blue?","max_new_tokens":64,"seed":42}'
```

Windows PowerShell:

```powershell
$body = @{prompt="Why is the sky blue?"; max_new_tokens=64; seed=42} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/generate_with_rl -ContentType 'application/json' -Body $body
```

Use the same request at `/generate_with_llm` to query the QA baseline. The Module 9 request fields remain accepted:

```json
{"start_word":"Why is the sky blue?","length":64}
```

Here `length` is an alias for the maximum number of **new tokens**, not characters or words. Do not supply both aliases of one field in the same request. `generated_text` and `completion` contain the same unmodified decoded continuation; the API does not echo the whole prompt as the answer.

|Field|Default and limits|
|---|---|
|`prompt` or `start_word`|Required nonblank string, at most 2,000 characters.|
|`max_new_tokens` or `length`|64; integer from 1 to 128. The prompt template plus output must also fit GPT-2's 1,024-token context.|
|`do_sample`|`false` for greedy decoding; `true` for probabilistic sampling.|
|`temperature`|1.0; finite number greater than 0 and no greater than 2. Applied only when sampling.|
|`seed`|42; integer from 0 to 2,147,483,647. Used for sampling replay on the same runtime.|

Unknown fields, conflicting aliases, invalid types, non-finite numbers, and excessive context return HTTP 422. A successful response also contains generated token IDs, input/output token counts, the adapter SHA256, base revision, the number of actual GPT-2 forward calls, and each format check. A noncompliant generated answer remains visible with `format.compliant=false`.

## Verify the deployed service

With the server running and Python available on the host:

```bash
python scripts/verify_http.py --base-url http://127.0.0.1:8013 --output results/api_http_verification.json
```

The script makes real HTTP requests to both models, checks checkpoint identities and actual forward calls, replays seeded sampling, compares classroom aliases, and tests malformed and out-of-range inputs. Its saved JSON includes the requests and raw responses. Startup or an HTTP 200 alone is not treated as evidence of RL training; training records and parameter changes are reviewed separately.

The final image passed **29/29 HTTP checks**, plus both-model inference in a separate `--network none` container. `evidence/deployment_verification.json` binds those checks to the final adapter hashes, image identity and runtime source hashes. The raw records are `results/api_http_verification.json` and `evidence/offline_api_smoke.json`; build and server logs are also retained under `evidence/`.

The fixed smoke-test question, “Why is the sky blue?”, received the raw RL completion `" Answer: The sky blue is a color that is often associated with flowers."`. It passes the declared format rule but does not correctly answer the question. This observed limitation is preserved in the raw records; the API checks and format scores must not be presented as factual QA accuracy.

To check that the built image serves both models without any network or host mount:

```bash
docker run --rm --network none apan5560-assignment5:local python -m scripts.verify_offline_container
```

This command starts its own API process inside the isolated container, queries both endpoints through container-local loopback, and prints the actual responses. The smoke checker stops only the process it started.

## Observed held-out results

The frozen adapters were compared on the same 32 held-out Nectar questions with the same prompt template and 64-token generation limit. These measurements used CUDA; the Docker checks above independently exercised CPU deployment. Full, unfiltered responses are saved in `evidence/evaluation/heldout_comparison.json`.

|Measure|QA baseline|After RL|
|---|---:|---:|
|Greedy format compliance|0/32|32/32|
|Seeded sampling format compliance, temperature 0.8|0/32|30/32|
|Mean content-word overlap F1|0.1875|0.1662|
|Held-out answer-token negative log likelihood|2.2862|2.3732|

The format objective improved on this fixed sample. Content overlap decreased and answer NLL increased; many responses remain incorrect, repetitive, or tautological. The RL model produced 31 distinct completions across 32 questions, with two possible copies of the prompt's triangle example. Distinct answers and overlap F1 do not establish factual accuracy. This is a bounded format-training experiment and is not a reliable factual QA service.

## Follow the training evidence from data to API

The dataset and small training records are included with the submission. They are not replaced by a claim that the server starts successfully.

|Step|Exact implementation and saved evidence|
|---|---|
|Real QA data|`scripts/prepare_nectar.py` selects Nectar rows; `data/dataset_manifest.json` records row selection, split counts and SHA256 values for `nectar_train.jsonl`, `nectar_validation.jsonl`, and `nectar_test.jsonl`. Each saved row retains its original row index and answer rank.|
|Module 9 QA fine-tuning|`scripts/train_policy.py:train_sft` loads the fixed GPT-2 base and the training JSONL, masks prompt/padding labels, and optimizes answer-token cross entropy. `evidence/sft/config.json`, `history.json`, and `summary.json` record the run. The selected QA adapter is `models/qa_base/adapter_model.safetensors`.|
|RL initialization and updates|`scripts/train_policy.py:train_rl` loads that QA adapter, samples new model completions, computes response rewards, and applies policy-gradient updates. `evidence/rl/config.json` records the initial adapter hash and objective; `history.json` and `rollouts.jsonl` record updates and sampled responses/rewards.|
|Selected RL artifact|`models/rl_format/adapter_model.safetensors` and its `training_metadata.json` identify the selected validation checkpoint. `evidence/rl/summary.json` records the artifact hash. Test responses are evaluated separately from training and checkpoint selection.|
|Actual deployed inference|`app/service.py` loads these two local adapter directories through `helper_lib/rl_model.py:load_policy`; both routes call `generate_response`. `/models` reports the weights loaded in this server, and each response carries the corresponding adapter hash and model-forward count.|

To repeat training, use a **separate project copy**, since these commands regenerate its adapter directories and run records. In a compatible Python 3.12 CUDA environment with torch 2.11.0, transformers 5.17.0, tokenizers 0.23.2, safetensors 0.8.0, PEFT 0.22.0, and accelerate 1.16.0:

```bash
python scripts/fetch_base_model.py --output models/gpt2
python -m scripts.train_policy sft --base models/gpt2 --device cuda --epochs 6
python -m scripts.train_policy rl --base models/gpt2 --device cuda --steps 160
```

Use the included data splits to reproduce the recorded data selection. A fresh dataset download is a separate operation, `python scripts/prepare_nectar.py --cache data/cache`, and should be checked against the saved manifest before attributing its results to this run. The saved configuration files, rather than command defaults, identify the actual experiments submitted. CPU training is possible with `--device cpu` but is substantially slower; serving the supplied adapters does not require retraining.

## Source and deployment map

|File or directory|Role|
|---|---|
|`helper_lib/rl_model.py`|Shared GPT-2/LoRA loading, identical inference prompt, raw generation, and format evaluation.|
|`models/qa_base/`|The QA baseline adapter used by `/generate_with_llm`.|
|`models/rl_format/`|The adapter after RL post-training used by `/generate_with_rl`.|
|`app/service.py`|Base-file integrity checks, one-time model loading, context limits, serialized seeded inference, and model identity.|
|`app/main.py`, `app/schemas.py`|FastAPI routes and validated current/classroom request schemas.|
|`base_model_manifest.json`, `scripts/fetch_base_model.py`|Public base revision, per-file hashes/sizes, and verified download.|
|`Dockerfile`, `compose.yaml`|CPU Docker deployment; no host mounts or runtime model downloads.|
|`pyproject.toml`, `uv.lock`|Authoritative locked Linux amd64 CPU inference environment.|
|`requirements.txt`|Hash-pinned export of the same inference lock; Docker uses `uv.lock`.|
|`scripts/verify_http.py`|Real-server inference and request-validation replay.|

The GPU training environment uses the CUDA build of the same torch version; the inference lock intentionally uses CPU torch for instructor portability. See the accompanying training report and saved run records for data provenance, the supervised-to-RL chain, reward definition, hyperparameters, adapter changes, and held-out results. Training artifacts and these API runtime checks answer different questions and should be reviewed together.
