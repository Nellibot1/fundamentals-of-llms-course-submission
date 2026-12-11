# Fundamentals of LLMs  Assignment 1

This repository contains my Assignment 1 submission for the Fundamentals of
Large Language Models course. I implemented and trained a small
language model, then removed its positional encoding to see the difference on performance.

The main experiment compares a baseline with rotary positional embeddings
(RoPE) against a model without positional embeddings (NoPE). I repeated both
models with three random seeds. In every comparison, only the position setting
changes, while the data, tokenizer, architecture and training budget stay the same.

## Repository contents

- `assignment1/code/` contains the model, training code and helper scripts.
- `assignment1/configs/` contains the laptop and final training settings.
- `assignment1/tests/test_student.py` contains the executable student tests.
- `assignment1/tests/test_student.ipynb` explains the tests and shows the bug
  demonstration.
- `assignment1/prepare.sbatch` prepares the data and tokenizer on Slurm.
- `assignment1/train.sbatch` runs final training on the GSC cluster.
- `a1-nope-receipt.json` pins the exact submitted RoPE and NoPE models.

The submitted checkpoints, tokenizer,
settings, logs and saved source are available at the Hugging Face repository
linked below.

## Models

An **ablation** changes or removes one part of a model while keeping the rest of
the experiment fixed. This makes the result easier to interpret than changing
several settings at once.

| Model | Position handling | Purpose |
|---|---|---|
| RoPE baseline | Rotary position information is added inside attention | Reference model |
| NoPE ablation | No position information is added | Shows what changes when RoPE is removed |

Both models have **27,795,968 trainable parameters**. Removing RoPE does not
remove any learned weights because RoPE itself has no trainable parameters.
NoPE also does not mean that the model can see the future: the causal mask is
still present. The only difference is that the NoPE model is no longer told
where a token sits in the sequence.

## Results

Lower values are better for both metrics below. Validation loss is the average
next-token prediction error. Bits per byte (BPB) measures how efficiently the
model predicts the original text indedependently from how the tokenizer
splits text into tokens.

### Main result: RoPE versus NoPE

I ran both models three times, using seeds 67, 68 and 69. 
The table includes every pair and the mean.

| Seed | RoPE loss | NoPE loss | RoPE BPB | NoPE BPB | BPB increase without RoPE |
|---:|---:|---:|---:|---:|---:|
| 67 | **3.2516** | 3.3624 | **1.3428** | 1.3886 | +0.0458 (+3.41%) |
| 68 | **3.2584** | 3.3712 | **1.3457** | 1.3922 | +0.0466 (+3.46%) |
| 69 | **3.2670** | 3.3620 | **1.3492** | 1.3884 | +0.0392 (+2.91%) |
| **Mean** | **3.2590** | **3.3652** | **1.3459** | **1.3897** | **+0.0439 (+3.26%)** |

RoPE performed better at every seed. On average, removing RoPE increased
validation loss by 0.1062 and BPB by 0.0439, or 3.26%. The BPB increase stayed
between 2.91% and 3.46% across the three runs. This makes the result much more
convincing than a single lucky or unlucky run.

This plot shows the complete seed 67 runs. Baseline is the RoPE model and
Modification is the NoPE model.

![RoPE baseline compared with the NoPE modification](report-assets/comparison-nope.png)

In plain terms, the NoPE models made more mistakes on text they had not trained
on. They finished faster in all three pairs, probably because they skipped the
rotary calculations.

| Seed | RoPE runtime | NoPE runtime | Time saved by NoPE |
|---:|---:|---:|---:|
| 67 | 8 h 16 min | 7 h 43 min | 33 min |
| 68 | 8 h 03 min | 7 h 26 min | 37 min |
| 69 | 8 h 26 min | 8 h 16 min | 10 min |
| **Mean** | **8 h 15 min** | **7 h 48 min** | **27 min** |

The final checkpoint was the best validation checkpoint in all six runs. There
was no late drop in validation performance, so the results do not show obvious
overfitting within the 500-million-token training budget.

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
| Seeds | Both RoPE and NoPE were run with seeds 67, 68 and 69 |
| Hardware | One NVIDIA GeForce RTX 2080 Ti, four CPU threads, CUDA and float32 precision |
| Software | Python 3.12.16, PyTorch 2.11.0+cu128 and NumPy 2.5.5 |

The data came from the provided FineWeb sample. Whole documents were assigned
with split seed 0. The training side contains 487,175 documents and 415,545,166
tokens. The validation side contains 53,866 documents and 45,822,626 tokens.
This is a 90/10 split, with no document overlap between the two sides.

The relatively large validation set gives a stable comparison across many kinds
of text, although it makes each evaluation slower. The 4,096-token byte-level
BPE tokenizer was trained only on training data, using a reproducibly selected
subset containing 11,186 documents.

## Tests and bug demonstration

I wrote three small tests. The first one checks whether the model can learn. I
give a tiny model the same two sequences one hundred times. Since it sees the
same examples again and again, it should be able to memorize them. I check that
the final loss is less than one tenth of the loss at the start. If the loss does
not go down, the gradients or the optimizer update may not be working. This
test shows that learning happens, but it does not prove that every part of the
model is correct.

The second test checks whether the NoPE option is actually used. I create one
RoPE model and one NoPE model, then give them exactly the same weights. They
must also have the same number of parameters because NoPE does not add a new
layer. At the first token, both models should give the same result because the
RoPE angle at position zero is zero. With several tokens, their results should
be different because only the RoPE model rotates its queries and keys. If the
longer outputs are still the same, the NoPE setting is probably being ignored.

The third test checks the training targets. A language model should predict the
token that comes next. For the sequence `[4, 7, 2, 9, 3]`, the input should be
`[4, 7, 2, 9]` and the targets should be `[7, 2, 9, 3]`. The test writes these
values out directly, so it can find a wrong slice or targets that simply copy
the inputs.

For the bug demonstration, I temporarily changed the target slice from
`tokens[:, 1:]` to `tokens[:, :-1]`. This made the model learn that `4` should
predict `4`, even though the next token is `7`. The target test failed and
showed the mistake. I restored `tokens[:, 1:]`, which starts the targets one
position later, and the test passed. The submitted code contains this correct
version, so the temporary bug is no longer present.

The failing and passing outputs, together with the code change, are shown in
`assignment1/tests/test_student.ipynb`.

Run the student test file from the repository root with:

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

Run all three matched RoPE and NoPE pairs from the repository root with:

```sh
mkdir -p logs
for seed in 67 68 69; do
  sbatch --time=12:00:00 assignment1/train.sbatch \
    data/a1/final "runs/a1-baseline-seed${seed}" \
    --position-encoding rope --seed "${seed}"

  sbatch --time=12:00:00 assignment1/train.sbatch \
    data/a1/final "runs/a1-nope-seed${seed}" \
    --position-encoding nope --seed "${seed}"
done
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
