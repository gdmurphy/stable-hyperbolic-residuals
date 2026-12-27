# Hyperbolic BERT: residual connections and width scaling

Code to reproduce the GLUE results for four residual connections in a fully hyperbolic
(Lorentz-model) BERT, each pre-trained at three widths.

Built on [`thunlp/hyperbolic_llm`](https://github.com/thunlp/hyperbolic_llm) (itself derived from
NVIDIA's BERT for PyTorch); see `LICENSE` and `NOTICE`.

## Residual variants

| Name | `run_pretraining.py` / `run_glue.py` flag | What the residual does |
|---|---|---|
| **LResNet** | *(none)* | Original Lorentz residual of hyperbolic BERT. |
| **LAttnRes** | `--use_lattn_residual` | Softmax-weighted Lorentzian centroid over all previous sublayer outputs. |
| **TangentRes** | `--use_tangent_residual` | Parameter-free MERU-style residual: `expmap0(logmap0(x) + logmap0(f(x)))`. |
| **TangentAttnRes** | `--use_tangent_attn_residual` | LAttnRes computed in the tangent space at the origin: every sublayer output is `logmap0`-mapped once, softmax-weighted, averaged, and `expmap0`-mapped back. |

The scripts take the lowercase names `lresnet`, `lattnres`, `tangentres`, `tangentattnres`.

Widths (12 layers and 12 heads throughout, `intermediate = 4 × hidden`):

| Scale | Config | hidden | intermediate |
|---|---|---|---|
| 1x | `configs/bert_base_1x.json` | 768 | 3072 |
| 2x | `configs/bert_base_2x.json` | 1536 | 6144 |
| 4x | `configs/bert_base_4x.json` | 3072 | 12288 |

## Repository layout

```
modeling.py                  model, including the four residual variants
manifolds/, optim/           Lorentz manifold, Riemannian Adam
run_pretraining.py           two-phase MLM + NSP pre-training (torchrun / DDP)
run_glue.py                  GLUE fine-tuning and dev evaluation
create_pretraining_data.py   text shards -> HDF5 training instances
configs/                     1x / 2x / 4x model configs
vocab/vocab                  uncased BERT WordPiece vocabulary
scripts/
  check_env.py               environment + model smoke test
  prepare_pretraining_data.sh  Wikipedia -> text shards -> phase-1/2 HDF5
  prepare_glue_data.py       GLUE -> TSVs
  pretrain.sh                pre-train one model
  finetune_glue.sh           120-run GLUE sweep for one model
  summarize_glue.py          mean ± std over seeds at the best LR
```

## 1. Environment

All commands in this README are run from this directory (`cd hyperbolic-BERT`).

Python 3.11 and a CUDA GPU. The versions below are the ones the results were produced with.

```bash
conda create -n hyperbolic-bert python=3.11 -y
conda activate hyperbolic-bert

# torch 2.7.0 -- pick the wheel index for your CUDA driver (cu118 / cu126 / cu128)
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python scripts/check_env.py          # should end with "ALL OK"
```

(`python -m venv` works just as well as conda.) Keep `scipy==1.12.0`: `geoopt` 0.5.0 imports a
function that scipy 1.13 removed, which fails only at import time.

All paths default to `data/` and `outputs/` inside the repository. To put them elsewhere, set
`DATA_DIR` and `OUT_DIR` (and optionally `HF_HOME` for the HuggingFace download cache) before
running any script.

## 2. Data

### Pre-training corpus (English Wikipedia)

```bash
bash scripts/prepare_pretraining_data.sh
```

Downloads `wikimedia/wikipedia` snapshot `20231101.en` (~20 GB, into the HuggingFace cache),
writes 500 text shards, and converts them to HDF5 for both phases (lower-cased, 15% masking,
`dupe_factor 5`, seed 12345):

| | directory | size |
|---|---|---|
| text shards | `data/wiki/txt_shards/` | ~18 GB |
| phase 1 (seq 128, 20 predictions) | `data/wiki/hdf5_seq128_pred20/` | ~66 GB |
| phase 2 (seq 512, 80 predictions) | `data/wiki/hdf5_seq512_pred80/` | ~71 GB |

This is CPU-only work, roughly 20–40 core-hours in total. It runs `NUM_WORKERS` processes in
parallel (default: all cores); each needs up to ~8 GB of RAM, so set `NUM_WORKERS` to at most
RAM / 8 GB. To spread the HDF5 stage over several machines or cluster jobs, build the text shards
once and then give each job its own slice:

```bash
STAGE=text bash scripts/prepare_pretraining_data.sh
# then, on each of 10 machines/jobs (k = 0..9):
STAGE=hdf5 TASK_ID=k NUM_TASKS=10 bash scripts/prepare_pretraining_data.sh
```

The script is safe to re-run: finished files are skipped and writes are atomic.

### GLUE

```bash
python scripts/prepare_glue_data.py --output_root data/glue
```

Downloads `nyu-mll/glue` and writes train/dev TSVs for the 8 tasks (CoLA, SST-2, MRPC, STS-B,
QQP, QNLI, RTE, MNLI).

## 3. Pre-training

```bash
bash scripts/pretrain.sh <residual> <scale>
# e.g.
bash scripts/pretrain.sh tangentattnres 1x
```

Two phases on all visible GPUs (restrict with `CUDA_VISIBLE_DEVICES`):

| | phase 1 | phase 2 |
|---|---|---|
| sequence length / masked tokens | 128 / 20 | 512 / 80 |
| steps | 30,000 | 3,000 |
| peak LR (warmup 10%, linear decay) | 2e-3 | 2e-4 |
| global batch | 1024 | 1024 |

Shared settings: Riemannian Adam, weight decay 0.3, gradient clipping 1.0, fp32, seed 12439.
The global batch is fixed at 1024 whatever the number of GPUs: the per-GPU batch is set to
1024 / #GPUs and gradient accumulation covers the rest. If you run out of GPU memory, lower
`MICRO_BATCH_P1` / `MICRO_BATCH_P2` (defaults 32 / 8 at 1x, which fit a 48 GB GPU, and
16 / 4 at 2x and 4x, which were run on 180 GB B200s). That only changes the accumulation depth,
not the optimisation.

The final checkpoint is `outputs/pretrain/<residual>_<scale>/checkpoints/ckpt_33000.pt`, with the
training logs next to it. Checkpoints are written every 500 steps; if a run is interrupted,
re-run the same command and it resumes from the latest one.

To pre-train all 12 models:

```bash
for scale in 1x 2x 4x; do
  for residual in lresnet lattnres tangentres tangentattnres; do
    bash scripts/pretrain.sh $residual $scale
  done
done
```

**Multi-node.** Run the script once on each node with the same rendezvous settings:

```bash
NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<node 0 hostname> MASTER_PORT=29500 \
  bash scripts/pretrain.sh lattnres 4x
```

**Expected behaviour.** LResNet at 4x does not train (its MLM loss stays at ~8.1); that is part
of the result.

## 4. GLUE fine-tuning

```bash
bash scripts/finetune_glue.sh <residual> <scale>
# e.g.
bash scripts/finetune_glue.sh tangentattnres 1x
```

Fine-tunes the final pre-training checkpoint on every task × LR {1, 2, 3, 4, 5}e-5 × seed
{0, 1, 2} = **120 runs**, each for 3 epochs at sequence length 128, batch 32, weight decay 0.01,
10% warmup. Each run uses one GPU. The script starts one worker per visible GPU and divides the
runs between them. A different checkpoint can be passed as a third argument.

Each run's dev metric is evaluated several times per epoch, and the run's score is the best of
those evaluations (`best_result` in `results.json`). This is the same protocol as upstream
hyperbolic BERT and was used for the reported results.

Outputs: `outputs/glue/<residual>_<scale>/<task>/lr<LR>_seed<S>/{run.log,results.json}`.
Finished runs are skipped, so re-running the command after an interruption only redoes what is
missing. To split one sweep over several machines or cluster jobs:

```bash
# on each of 4 machines/jobs (k = 0..3), all writing to the same OUT_DIR:
NUM_JOBS=4 JOB_INDEX=k bash scripts/finetune_glue.sh lattnres 2x
```

`run_glue.py` refuses to start if the checkpoint does not match the requested width and residual,
so a mismatched pair fails at once instead of fine-tuning a partly random model.

## 5. Results table

```bash
python scripts/summarize_glue.py                # all models under outputs/glue
python scripts/summarize_glue.py --details      # plus the best LR and per-LR means per task
```

For every model and task this averages each learning rate's score over the 3 seeds, picks the LR
with the highest mean, and reports that LR's mean ± std (population std) ×100. The GLUE average is
the unweighted mean over the 8 tasks. The output is a markdown table; sweeps with missing runs
are marked `*` and listed on stderr.

## Compute

For reference, TangentAttnRes 1x pre-trained in 19 h (phase 1) + 9 h (phase 2) on 4× L40S
(~110 GPU-hours). 2x and 4x cost several times more per step. In a GLUE sweep, QQP and MNLI
take most of the time; at 4x a single QQP or MNLI run takes about 10 h on one H200.
Disk: ~155 GB for the pre-training data, plus checkpoints (the two most recent are kept per
model) and ~1 GB for GLUE.

## Running on a cluster

The scripts are plain bash and use only the GPUs they can see, so any scheduler can run them.
For Slurm, for example:

```bash
sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=48:00:00 \
  --wrap "bash scripts/pretrain.sh tangentattnres 2x"
sbatch --array=0-3 --gres=gpu:1 --time=24:00:00 \
  --wrap 'NUM_JOBS=4 JOB_INDEX=$SLURM_ARRAY_TASK_ID bash scripts/finetune_glue.sh tangentattnres 2x'
```

If a job hits its time limit, resubmit the same command: both scripts resume.
