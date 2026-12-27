# HypRAG ALBert: residual connections and width scaling

Code to reproduce the Stage 1 (masked-language-model) results for two residual connections in the
fully hyperbolic (Lorentz-model) ALBert encoder of HypRAG, each pre-trained at two widths, and to
evaluate them on GLUE. The four pre-trained models are published in
[`zimplex/hyprag-attnres-checkpoints`](https://huggingface.co/zimplex/hyprag-attnres-checkpoints).

Built on [`Graph-and-Geometric-Learning/HypRAG`](https://github.com/Graph-and-Geometric-Learning/HypRAG)
(itself derived from nomic-ai's `contrastors`); see `LICENSE` and `NOTICE`.

## Residual variants

| Name | `residual_type` | What the residual does |
|---|---|---|
| **LResNet** | `lresnet` | Lorentz residual: `x + w·f(x)` re-projected onto the hyperboloid, then the space-like part rescaled by `4·sqrt(hidden)`. |
| **TangentAttnRes** | `tangent_attn_res` | Every sublayer output (and the token embedding) is `logmap0`-mapped once; each residual is a learned softmax-weighted average of all previous tangent vectors, `expmap0`-mapped back. Starts as a uniform average; runs in native BF16. |

Widths (12 layers and 12 heads throughout, MLP width `4 × hidden`, BERT uncased vocabulary,
2048-token context):

| Scale | hidden | `initializer_range` | Configs |
|---|---|---|---|
| 1x | 756 | 0.02 | `configs/stage1/h756-lresnet.yaml`, `configs/stage1/h756-tangentattnres.yaml` |
| 2x | 1512 | 0.02/√2 ≈ 0.0141 | `configs/stage1/h1512-lresnet.yaml`, `configs/stage1/h1512-tangentattnres.yaml` |

The scripts refer to the four models as `h756-lresnet`, `h756-tangentattnres`, `h1512-lresnet` and
`h1512-tangentattnres`.

## Repository layout

```
hyprag/models/               ALBert config + model (MLM and sequence-classification heads)
hyprag/hyplib/               Lorentz manifold, exp/log maps, Lorentz layers and residuals
hyprag/trainer.py            DeepSpeed ZeRO-2 MLM trainer
hyprag/config.py             schema of the Stage 1 configs
train.py                     Stage 1 pre-training (torchrun)
run_glue.py                  one GLUE fine-tuning run (task, LR, seed)
configs/stage1/              the four Stage 1 configs
configs/deepspeed.json       ZeRO-2 / BF16 settings
scripts/
  check_env.py               environment + model smoke test
  download_checkpoints.py    published checkpoints, SHA-256 verified
  train_stage1.sh            pre-train one model
  glue_sweep.py              120-run GLUE sweep for one model
  aggregate_glue.py          mean ± std over seeds at the best LR
tests/                       CPU unit tests
```

## 1. Environment

All commands in this README are run from this directory (`cd HypRAG`).

Python 3.10 and a CUDA GPU. The versions below are the ones the results were produced with.

```bash
conda create -n hyprag python=3.10 -y
conda activate hyprag

# pick the wheel index for your CUDA driver
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# recommended: FlashAttention-2 (Ampere or newer; needs nvcc to build)
pip install flash-attn --no-build-isolation

python scripts/check_env.py          # should end with "ALL OK"
pytest tests                         # CPU unit tests, seconds
```

(`python -m venv` works just as well as conda.)

**Attention backend.** The models were trained with FlashAttention-2 (`attn_implementation:
"flash_attention_2"`). Where `flash-attn` is unavailable, `"sdpa"` computes the same attention with
`torch.nn.functional.scaled_dot_product_attention` on any hardware. It is not bitwise identical
(the kernels round differently in BF16), so prefer FlashAttention-2 when reproducing the results.
`run_glue.py` chooses automatically; for pre-training pass `--model_args.attn_implementation=sdpa`.

## 2. Data

### Pre-training corpus

`nomic-ai/nomic-bert-2048-pretraining-data`: English Wikipedia (2023) pre-tokenized with
`bert-base-uncased` into 2.65M sequences of 2048 tokens (~10 GB download, ~38 GB in the
HuggingFace cache). The configs pin the dataset revision, and it is downloaded on first use; set
`HF_HOME` to put the cache elsewhere. 1% is held out for validation (seed 42).

### GLUE

```bash
python run_glue.py --prepare_data
```

Downloads `nyu-mll/glue` (CoLA, SST-2, MRPC, STS-B, QQP, QNLI, RTE, MNLI) and the tokenizer into
the HuggingFace cache, so the fine-tuning runs can work offline.

### Published checkpoints

```bash
python scripts/download_checkpoints.py                 # all four -> checkpoints/<model>/
python scripts/download_checkpoints.py h756-lresnet    # or just some
```

Every `pytorch_model.bin` is checked against the SHA-256 in the hub repository's `manifest.json`.

## 3. Pre-training

```bash
bash scripts/train_stage1.sh <model>
# e.g.
bash scripts/train_stage1.sh h756-tangentattnres
```

Runs on all visible GPUs (restrict with `CUDA_VISIBLE_DEVICES`). Any config field can be
overridden by appending `--<section>.<field>=<value>` (e.g. `--train_args.wandb=true`).

| | |
|---|---|
| objective | MLM, 30% masking (15% for validation) |
| epochs | 40 of a 160-epoch cosine schedule |
| peak LR / warmup | 4e-4 / 500 updates |
| optimiser | AdamW, β = (0.9, 0.98), ε = 1e-6, weight decay 0.01 |
| sequences per update | 480 × 2048 tokens |
| gradient clipping | none |
| precision | BF16 (DeepSpeed ZeRO-2) |

The four configs are identical apart from `hidden_size`, `initializer_range` and `residual_type`.
The 480 sequences per update are fixed whatever the number of GPUs. Set `MICRO_BATCH` (sequences
per GPU per forward pass) to what fits in memory, and gradient accumulation covers the rest;
`#GPUs × MICRO_BATCH` must divide 480:

```bash
MICRO_BATCH=2 bash scripts/train_stage1.sh h1512-tangentattnres     # e.g. 8 GPUs: 8 x 2 x 30
```

Without `MICRO_BATCH` the config is used as written: a global micro-batch of 96 × 5 accumulation
steps, i.e. 3 sequences per GPU on 32 GPUs, which is how the published models were run on 180 GB
B200s. TangentAttnRes keeps every previous sublayer output for the backward pass, so it needs more
memory than LResNet; on 80 GB GPUs start with `MICRO_BATCH=1` at 2x. As with any change in GPU
count or micro-batch, runs are statistically but not bitwise equivalent.

Outputs go to `runs/<model>/` (or `OUTPUT_DIR`):

```
epoch_{9,19,29,39}_model/   standalone exports (config.json, pytorch_model.bin, tokenizer)
epoch_<N>/                  DeepSpeed state after epoch N (the three most recent are kept)
final_model/                export at the end of training (= epoch_39_model)
```

`final_model` corresponds to the published checkpoints. If a run is interrupted, re-run the same
command with `--train_args.checkpoint=runs/<model>/epoch_<N>` and it continues from epoch N+1.

To pre-train all four models:

```bash
for model in h756-lresnet h756-tangentattnres h1512-lresnet h1512-tangentattnres; do
  bash scripts/train_stage1.sh $model
done
```

**Multi-node.** Run the script once on each node with the same rendezvous settings:

```bash
NNODES=4 NODE_RANK=<0..3> MASTER_ADDR=<node 0 hostname> MASTER_PORT=29500 \
  bash scripts/train_stage1.sh h1512-tangentattnres
```

On clusters keep `TMPDIR` on node-local disk: with it on NFS, DataLoader workers print harmless
`OSError: [Errno 16] Device or resource busy: '.nfs…'` tracebacks when they exit.

## 4. GLUE fine-tuning

```bash
python scripts/glue_sweep.py --profile <model> --checkpoint <export> --run_root glue/<model>
# e.g. the published checkpoint
python scripts/glue_sweep.py --profile h756-tangentattnres \
  --checkpoint checkpoints/h756-tangentattnres --run_root glue/h756-tangentattnres
# or your own pre-training run
python scripts/glue_sweep.py --profile h756-tangentattnres \
  --checkpoint runs/h756-tangentattnres/final_model --run_root glue/h756-tangentattnres
```

Fine-tunes the checkpoint on every task × LR {1, 2, 3, 4, 5}e-5 × seed {0, 1, 2} = **120 runs**,
each for 3 epochs at sequence length 128, batch 32, weight decay 0.01 (none on biases, norms and
1-D tensors), 10% warmup then linear decay, gradient clipping 1.0 and BF16 autocast. Each run uses
one GPU. The script starts one worker per visible GPU (or `--gpus 0,1,...`) and divides the runs
between them.

The model is the pre-trained trunk plus a freshly initialised hyperbolic head on the `[CLS]` point:
the MLM head's Lorentz transform followed by a Lorentz MLR with one hyperplane per label (STS-B
regresses the signed distance). Segment ids are all zero, and there is no dropout. A run's score
is its dev metric after the last epoch (`final_result` in `results.json`). Metrics follow GLUE:
CoLA MCC; SST-2, QNLI, RTE and MNLI-matched accuracy; MRPC and QQP the mean of accuracy and F1;
STS-B the mean of Pearson and Spearman.

Outputs: `glue/<model>/cells/<task>/lr<LR>_seed<S>/{run.log,results.json}`. Finished runs are
skipped, so re-running the command after an interruption only redoes what is missing. To split
one sweep over several machines or cluster jobs, run the same command in each against a shared
filesystem: runs are claimed through lock files. After a job is killed hard, re-run once with
`--clear_locks` while nothing else is running.

`run_glue.py` refuses to start if the checkpoint does not match the requested model (width,
residual, initializer), so a mismatched pair fails at once. A single run:

```bash
python run_glue.py --checkpoint checkpoints/h756-lresnet --model_profile h756-lresnet \
  --task rte --learning_rate 2e-5 --seed 0 --output_dir glue/h756-lresnet/cells/rte/lr2e-5_seed0
```

## 5. Results table

```bash
python scripts/aggregate_glue.py glue/h756-lresnet glue/h756-tangentattnres \
  glue/h1512-lresnet glue/h1512-tangentattnres \
  --name "LResNet 1x" --name "TangentAttnRes 1x" --name "LResNet 2x" --name "TangentAttnRes 2x" \
  --output-md glue_results.md             # add --detail for the full LR x seed grid
```

For every model and task this averages each learning rate's score over the 3 seeds, picks the LR
with the highest mean, and reports that LR's mean ± std (population std) ×100. The GLUE average is
the unweighted mean over the 8 tasks. A coverage table lists how many runs finished per model.

## Compute

At 2x, a GLUE sweep is about 350 GPU-hours on L40S and roughly a third of that on H100/H200; QQP
and MNLI take most of the time. Disk: ~38 GB for the pre-training cache, ~1 GB for GLUE, ~0.4 GB
(1x) or ~1.2 GB (2x) per model export, plus ~3 GB (1x) or ~10 GB (2x) per DeepSpeed state.

## Running on a cluster

The scripts use only the GPUs they can see, so any scheduler can run them. For Slurm, for example:

```bash
sbatch --nodes=4 --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --time=48:00:00 \
  --wrap 'srun bash -c "NNODES=4 NODE_RANK=\$SLURM_NODEID MASTER_ADDR=$(hostname) \
          MICRO_BATCH=1 bash scripts/train_stage1.sh h1512-tangentattnres"'
sbatch --array=0-7 --gres=gpu:1 --time=24:00:00 \
  --wrap 'python scripts/glue_sweep.py --profile h756-lresnet --checkpoint checkpoints/h756-lresnet --run_root glue/h756-lresnet'
```

If a job hits its time limit, resubmit it: GLUE sweeps skip finished runs, and pre-training resumes
with `--train_args.checkpoint`.
