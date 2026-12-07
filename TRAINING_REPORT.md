# Assignment 5 training result

Real policy-gradient training changed the submitted GPT-2 adapter and increased held-out format compliance from **0/32 to 32/32** under greedy decoding. It did **not** produce a reliable factual QA assistant: the content review found many wrong or unhelpful answers, and the two content metrics below worsened slightly. No output text was repaired to obtain the format score.

## Data and starting model

The Module 9 activity specifies pretrained `openai-community/gpt2` and the Nectar dataset. No prior activity checkpoint was available, so the QA stage was actually reconstructed first. The fixed public GPT-2 revision is `607a30d783dfa663caf39e06633721c8d4cfcd7e`; the submitted rank-16 LoRA adapters each contain 2,359,296 trained parameters (about 9.44 MB).

The delivered data contains **105 training, 32 validation, and 32 held-out test** QA pairs selected from actual public Nectar rows. Original rank-1 answers, row IDs, filters, exclusions, split seed, and file hashes are included. This is a small classroom subset, not full-dataset training. Split separation is by normalized question hash; related topics can occur across splits. See `evidence/LINEAGE.md` for the source-to-data-to-checkpoint-to-API chain.

## Actual updates

|Stage|Completed run|Observed result|
|---|---|---|
|QA supervised fine-tuning|6 epochs, 42 AdamW updates; batch 4, accumulation 4, LR 0.0002; answer-only next-token loss; maximum sequence 256|Validation answer NLL 2.40247 → 2.20623; epoch 6 selected.|
|REINFORCE post-training|160 AdamW updates, 1,280 sampled responses; batch 8, LR 0.00006; maximum 64 generated tokens, temperature 0.8|Validation format compliance 0/32 → 30/32; step 160 selected using validation format rate, then word overlap.|

Training ran on a local NVIDIA RTX 3070 with torch 2.11.0+cu128. The SFT loop took 17.78 seconds; the RL summary includes about six minutes of initialization, periodic validation, generation, and updates. These durations describe this machine, not a promised runtime on another computer. Dependencies, exact configuration, all epoch/update records, raw console logs, sampled RL completions and rewards, and checkpoint SHA256 values are saved under `evidence/`.

The chosen response format is one paragraph beginning `Answer: ` and ending with a period, with 5-60 words after the prefix and no extra conversation turn. The checker ignores surrounding whitespace; the API returns the unmodified decoded completion. Both policies receive the same fixed prompt and two generic examples.

The sequence reward gives 2 points for the exact prefix (0.6 for the partial word `Answer`), 0.4 for the terminal period, 0.3 each for one paragraph, valid length, and no extra turn, plus 2 points for satisfying all conditions. Content-word F1 against the original answer adds at most 1 point; excessive word repetition is penalized. A frozen SFT policy supplies a 0.02-weighted sampled sequence KL penalty. The optimizer uses a detached leave-one-out reward baseline and the sum of every valid generated token's log probability. The first EOS participates; padding after EOS does not. No formatted target answer is teacher-forced during RL.

## Held-out comparison

The same 32 test questions were held out from SFT, RL rewards, and checkpoint selection. Greedy decoding and one seeded sample per question were evaluated with maximum 64 new tokens. The sampling temperature was 0.8. Every raw response and token ID is retained in `evidence/evaluation/heldout_comparison.json`.

|Metric|QA before RL|After RL|
|---|---:|---:|
|Greedy format compliance|0/32 (0%)|32/32 (100%)|
|Seeded sampled format compliance|0/32 (0%)|30/32 (93.75%)|
|Content-word F1 against Nectar answer|0.1875|0.1662|
|Held-out answer-token NLL; lower is better|2.2862|2.3732|
|Distinct greedy completions|32/32|31/32|
|Identical token IDs on repeated sampled seed|Yes|Yes|

The two sampled RL failures lack a terminal period; they remain visible in the evidence. The content audit of all 32 greedy pairs is `evidence/evaluation/content_review.md`. It documents hallucinations, tautological answers, and copied prompt examples, including the limitations of model-generated Nectar references. The result supports **learning a response format**, not an improvement in factual accuracy or general reasoning. The test set is small, so 32/32 is an observed result for those questions and this decoding runtime, not a universal guarantee.

## Reproduce and inspect

```bash
python scripts/verify_policy_gradient.py
python scripts/verify_training_evidence.py --base models/gpt2
python scripts/evaluate_policy.py --base models/gpt2 --device cpu --output results/cpu_heldout_comparison.json
```

The gradient regression has 10 checks, including an exact enumerated policy gradient and the Module 11 last-scalar-broadcast failure mode. The training verifier checks data separation, stage lineage, finite and changed adapter tensors, all 160 steps/1,280 rollout records, source snapshots, and hashes; it can also verify the frozen public base. `TRAINING_EVIDENCE.json` pins the completed artifacts. CPU/container results can differ slightly from GPU decoding and are recorded separately rather than assumed identical.

For retraining commands and CPU Docker/API instructions, see `README.md`. Retrain in a separate copy so the submitted evidence remains intact.
