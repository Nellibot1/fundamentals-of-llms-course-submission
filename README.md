# Fundamentals of LLMs — Assignment 1

This repository contains my Assignment 1 submission for the Fundamentals of
Large Language Models course. I implemented and trained a small GPT-style
language model, then used controlled ablations to see which design choices
actually helped.

The main experiment compares a baseline with rotary positional embeddings
(RoPE) against a model without positional embeddings (NoPE). I also compared
the SiLU and GELU activation functions across three random seeds. In each
comparison, only one setting changes; the data, tokenizer, architecture and
training budget stay the same.

## Repository contents

- `assignment1/code/` contains the model, training code and helper scripts.
- `assignment1/configs/` contains the laptop and final training settings.
- `assignment1/tests/test_student.py` contains the executable student tests.
- `assignment1/tests/test_student.ipynb` explains the tests and shows the bug
  demonstration.
- `assignment1/prepare.sbatch` prepares the data and tokenizer on Slurm.
- `assignment1/train.sbatch` runs final training on the GSC cluster.
- `report-assets/comparisonAblation1.png` shows the activation comparison.
- `a1-nope-receipt.json` pins the exact submitted RoPE and NoPE models.
- `a1-receipt.json` records the earlier GELU experiment upload.

The training data and model checkpoints are intentionally not stored in this
GitHub repository because they are large. The submitted checkpoints, tokenizer,
settings, logs and saved source are available from the Hugging Face repositories
linked below.

## Models and ablations

An **ablation** changes or removes one part of a model while keeping the rest of
the experiment fixed. This makes the result easier to interpret than changing
several settings at once.

| Model | Activation | Position handling | Question being tested |
|---|---|---|---|
| Baseline | SiLU | RoPE | Reference model |
| NoPE ablation | SiLU | None | Does explicit position information help? |
| GELU ablation | GELU | RoPE | Does changing only the activation help? |

All three full-size models have **27,795,968 trainable parameters**. Neither
changing the activation nor removing RoPE changes the parameter count. The NoPE
model still has a causal mask, so it cannot look at future tokens, but it no
longer receives RoPE's direct signal about where tokens occur in the sequence.

## Results

Lower values are better for both metrics below. Validation loss is the average
next-token prediction error. Bits per byte (BPB) measures how efficiently the
model predicts the original text and is less dependent on how the tokenizer
splits text into tokens.

### Main result: RoPE versus NoPE

These are the best validation results from the submitted seed-67 runs. For both
models, the final checkpoint was also the best checkpoint.

| Model | Validation loss | Validation BPB | Change in BPB | Runtime |
|---|---:|---:|---:|---:|
| SiLU + RoPE baseline | **3.2516** | **1.3428** | — | 8 h 16 min |
| SiLU + NoPE | 3.3624 | 1.3886 | +0.0458 (+3.41%) | 7 h 43 min |

RoPE produced the better model. Removing it increased both validation loss and
BPB by about 3.4%, meaning that the NoPE model was less certain about unseen
text. The NoPE run finished around 33 minutes sooner because it skipped the
rotary calculations. Since this timing comes from only one run per model, it is
an observation rather than a reliable speed benchmark.

The validation loss continued to fall until the end of both runs. There was no
clear late-stage increase, so these runs do not show obvious overfitting within
the 500-million-token training budget.

### Activation check: SiLU versus GELU

The activation comparison was repeated with seeds 67, 68 and 69. The final
checkpoint was the best recorded checkpoint in every run.

| Seed | SiLU loss | GELU loss | SiLU BPB | GELU BPB | BPB difference |
|---:|---:|---:|---:|---:|---:|
| 67 | **3.2516** | 3.2682 | **1.3428** | 1.3497 | +0.0069 |
| 68 | **3.2584** | 3.2844 | **1.3457** | 1.3564 | +0.0107 |
| 69 | **3.2670** | 3.2726 | **1.3492** | 1.3515 | +0.0023 |
| Mean | **3.2590** | 3.2751 | **1.3459** | 1.3525 | +0.0066 |

SiLU was slightly better at every seed. Averaged over the three runs, GELU's
BPB was about 0.49% higher. This is a much smaller effect than removing RoPE,
but its direction was consistent across all three seeds.

![Training and validation comparison for the activation ablation](report-assets/comparisonAblation1.png)

## Overall experimental settings

The important settings were kept fixed between a baseline and its matching
ablation.

| Part | Setting |
|---|---|
| Architecture | Decoder-only transformer with pre-RMSNorm, causal self-attention, gated feed-forward layers, residual connections and tied input/output embeddings |
| Model size | 8 layers, 8 attention heads, width 512, 27,795,968 parameters |
| Context and vocabulary | 512-token context; byte-level BPE vocabulary of 4,096 tokens |
| Training objective | Predict the next token with cross-entropy loss |
| Training length | 30,518 updates; batch size 32; 16,384 tokens per update; 500,006,912 tokens in total |
| Optimizer | AdamW with betas 0.9 and 0.95, weight decay 0.1 and gradient clipping at norm 1.0 |
| Learning rate | Peak 0.001; 500 warm-up steps; cosine decay to 0.0001 |
| Evaluation | Before training, every 1,000 updates and after the final update; the complete validation split is scored |
| Main seed | 67; the activation check additionally used seeds 68 and 69 |
| Hardware | One NVIDIA GeForce RTX 2080 Ti, four CPU threads, CUDA and float32 precision |
| Software | Python 3.12.16, PyTorch 2.11.0+cu128 and NumPy 2.5.5 |

The data came from the provided FineWeb sample. Whole documents were assigned
with split seed 0. The training side contains 487,175 documents and 415,545,166
tokens. The validation side contains 53,866 documents and 45,822,626 tokens.
This is a 90/10 split, with no document overlap between the two sides.

The relatively large validation set gives a stable comparison across many kinds
of text, although it makes each evaluation slower. The 4,096-token byte-level
BPE tokenizer was trained only on training data, using a reproducibly selected
32 MiB subset containing 11,186 documents.

## Tests and bug demonstration

The tests are deliberately small and focused. Each one checks a behaviour that
is easy to reason about and catches a particular kind of mistake.

- **Can the model learn?** A tiny model sees the same two short sequences 100
  times. Its loss must fall below 10% of its starting value. This catches a
  missing backward pass, missing optimizer step or disconnected loss.
- **Does the GELU option work?** SiLU and GELU models receive identical weights.
  They must have the same number of parameters but produce different logits.
  This catches an activation setting that is silently ignored.
- **Does the NoPE option work?** RoPE and NoPE models also receive identical
  weights. Their output must match at position zero, where RoPE applies no
  rotation, and differ for a longer sequence. Their parameter counts must remain
  equal.
- **Are targets shifted correctly?** The expected input and next-token target
  sequences are written out explicitly. This catches the common off-by-one bug
  where a language model is accidentally trained to copy the current token.

For the bug demonstration, I temporarily changed target creation so that the
targets were identical to the inputs. The next-token test failed as expected.
After restoring the one-token shift, the test passed again. The failing and
passing outputs, together with the code change, are shown in
`assignment1/tests/test_student.ipynb`.

Run all four student tests from the repository root with:

```sh
python -B -m pytest assignment1/tests/test_student.py -q -p no:cacheprovider
```

## Set up the environment

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r assignment1/code/requirements.txt
```

PyTorch may require a different installation command for a CUDA GPU. In that
case, use the command recommended for your system on the
[PyTorch website](https://pytorch.org/get-started/locally/).

## Prepare the data

The raw course dataset is not included in this repository. On Slurm, prepare
the split, tokenizer and encoded files with:

```sh
mkdir -p logs
sbatch assignment1/prepare.sbatch /path/to/training-data.txt data/a1 0.1 0
```

Replace the first path with the location of the course training data.

## Run a small local check

The laptop configuration is a quick CPU check of the pipeline, not one of the
submitted final models:

```sh
python assignment1/code/train.py \
  --config assignment1/configs/laptop.json \
  --data data/a1/laptop \
  --out runs/laptop-baseline \
  --device cpu
```

## Train the final models on GSC

Run the RoPE baseline from the repository root with:

```sh
mkdir -p logs
sbatch assignment1/train.sbatch \
  data/a1/final runs/a1-baseline-seed67 \
  --activation silu --position-encoding rope --seed 67
```

Run the matching NoPE ablation with only the position setting changed:

```sh
sbatch --time=12:00:00 assignment1/train.sbatch \
  data/a1/final runs/a1-nope-seed67 \
  --activation silu --position-encoding nope --seed 67
```

Each completed run ends at step 30,518 after processing 500,006,912 training
tokens.

## Create a comparison plot

```sh
python assignment1/code/tools.py plot-runs \
  runs/a1-baseline-seed67 runs/a1-nope-seed67 \
  --out comparison-nope.png
```

## Submitted models

The seed-67 RoPE baseline and NoPE variant are stored in separate `baseline/`
and `variant/` directories in one public Hugging Face repository.

- Repository: [Janniella/llm-assignment1-nope](https://huggingface.co/Janniella/llm-assignment1-nope)
- Submitted revision: `9bde6319fbc8a8edfcabe49bb0e05db6df39681c`
- [Exact Hugging Face commit](https://huggingface.co/Janniella/llm-assignment1-nope/commit/9bde6319fbc8a8edfcabe49bb0e05db6df39681c)
- Upload receipt: [`a1-nope-receipt.json`](a1-nope-receipt.json)

The earlier GELU comparison remains available at
[Janniella/llm-assignment1](https://huggingface.co/Janniella/llm-assignment1),
with its original upload recorded in [`a1-receipt.json`](a1-receipt.json).
