# Fundamentals of LLMs — Assignment 1

This repository contains my submission for Assignment 1 of the Fundamentals of
Large Language Models course. I implemented and trained a small GPT-style
language model, then compared the original model, which uses the SiLU activation
function, with a variant that uses GELU.

The two models were trained with the same data, tokenizer, architecture, random
seed, and training budget. The activation function is the only intended
difference between them.

## Repository contents

- `assignment1/code/` contains the model, training code, and helper scripts.
- `assignment1/configs/` contains the laptop and final training settings.
- `assignment1/tests/test_student.py` contains the executable student tests.
- `assignment1/tests/test_student.ipynb` explains the tests and includes the bug
  demonstration.
- `assignment1/prepare.sbatch` prepares the data and tokenizer on a Slurm system.
- `assignment1/train.sbatch` runs final training on the GSC cluster.
- `report-assets/comparison.png` compares the two training runs.
- `report.pdf` is the final two-page report.
- `a1-receipt.json` records the exact Hugging Face upload used for submission.

The training data and model checkpoints are intentionally not stored in this
GitHub repository because they are large. The checkpoints, tokenizer, settings,
logs, and saved source are available in the Hugging Face repository linked
below.

## Set up the environment

Run the following commands from the root of this repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r assignment1/code/requirements.txt
```

PyTorch may require a different installation command when using a CUDA GPU. In
that case, use the installation command recommended for your machine on the
[PyTorch website](https://pytorch.org/get-started/locally/).

## Run the tests

The tests can be run from the repository root with:

```sh
python -B -m pytest assignment1/tests/test_student.py -q -p no:cacheprovider
```

The explanations and the bug demonstration can be read in
`assignment1/tests/test_student.ipynb`. To open it locally, install Jupyter and
start the notebook server:

```sh
python -m pip install jupyter
jupyter notebook assignment1/tests/test_student.ipynb
```

## Prepare the data

The raw course dataset is not included in this repository. On a Slurm system,
the data split, 4,096-token tokenizer, and encoded files can be prepared with:

```sh
mkdir -p logs
sbatch assignment1/prepare.sbatch /path/to/training-data.txt data/a1 0.1 0
```

This uses a validation fraction of `0.1` and split seed `0`. Replace the first
path with the location of the course training data.

## Run a small local training check

After preparing the data, a small CPU run can be started with:

```sh
python assignment1/code/train.py \
  --config assignment1/configs/laptop.json \
  --data data/a1/laptop \
  --out runs/laptop-baseline \
  --device cpu
```

The laptop run is only a quick check that the pipeline works. It is not one of
the submitted final models.

## Train the final models on GSC

The Slurm scripts expect the virtual environment and prepared data to be in the
repository root. Create the log directory and submit the baseline run with:

```sh
mkdir -p logs
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
```

Submit the GELU variant with the same settings and the activation override:

```sh
sbatch assignment1/train.sbatch \
  data/a1/final runs/a1-variant \
  --activation gelu
```

Each completed final run should end at step `30518` after processing
`500006912` training tokens.

## Create the comparison plot

After both runs finish, reproduce the comparison figure with:

```sh
python assignment1/code/tools.py plot-runs \
  runs/a1-baseline runs/a1-variant \
  --out comparison.png
```

## Trained models

The baseline and GELU variant are available together in one public Hugging Face
repository. They are stored in separate `baseline/` and `variant/` directories.

- Repository: [Janniella/llm-assignment1](https://huggingface.co/Janniella/llm-assignment1)
- Submitted revision: `cdab21ff81c21bc477f314dacaf1e44bae455551`
- [Exact Hugging Face commit](https://huggingface.co/Janniella/llm-assignment1/commit/cdab21ff81c21bc477f314dacaf1e44bae455551)
- Upload receipt: [`a1-receipt.json`](a1-receipt.json)

Once the receipt is present, the exact submitted revision can be downloaded and
verified with:

```sh
python assignment1/code/tools.py submission check \
  --receipt a1-receipt.json \
  --out models/a1-downloaded \
  --trust-code
```

The `--trust-code` option is used here only for this submission's own saved
Python source.
