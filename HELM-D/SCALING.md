# HELM-D scaling config: 8x width, 34 layers (6.09B params)

One training config for the HELM-D code in this directory: a hyperbolic decoder-only LLM with
the TangentAttnRes residual, scaled to 8x the width of the original 1x model and 34 layers deep.
This page covers only how to run that config. For the original 1x/2x residual grid, see
[`README.md`](README.md).

| | |
|---|---|
| Run name | `helm_d_8x_L34_tangentattnres` |
| Architecture | `L34_W3120_A48`: 34 layers, width 3120, 48 heads of dim 65, FFN 12,480 |
| Residual | TangentAttnRes (softmax-weighted midpoint of all earlier outputs, in the tangent space at the origin) |
| Parameters | **6,091,348,877** (800M of them in the token embedding and output head) |
| Tokenizer / vocab | Llama-3.1 (`meta-llama/Llama-3.1-8B`, gated), 128,256 |
| Data | English Wikipedia, one epoch |
| Batch | 128 sequences x 2,048 tokens per optimizer step (~262k tokens), 4,372 steps |
| Optimizer | AdamW (wd 0.01) + Riemannian Adam for the hyperbolic embedding, lr 4e-4, 3% warm-up, cosine to 10%, grad clip 1.0, bf16 |
| Extra flags | `--grad_checkpoint True` (the fp32 attention value centroid is on by default) |

All commands below are run from `HELM-D/`.

## 1. Environment

Python 3.10, NVIDIA GPUs with bf16, CUDA 12.x driver.

```bash
cd HELM-D
conda create -n tangentattnres python=3.10 -y
conda activate tangentattnres
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
huggingface-cli login            # or export HF_TOKEN=hf_...; the Llama-3.1 tokenizer is gated
```

Any recent torch 2.x with a matching CUDA wheel should work; 2.6.0 is the tested version.

## 2. Data

```bash
scripts/prep_data.sh train       # tokenized Wikipedia -> data/wiki_dataset
```

This streams about 6.4M articles and takes most of a day on a few CPU cores. It can't resume, so
run it somewhere it won't be interrupted (a CPU batch job is fine). The final dataset is about
68 GB, and the intermediate shards in `data/wiki_shards` take about as much again (delete them
afterwards). Set `DATA_DIR` to write elsewhere. Evaluation data (`scripts/prep_data.sh eval`) is
not needed to train.

## 3. Smoke test first

Memory for this config **has not been measured**, and it may not fit (section 6). Run a few
steps before committing GPUs for days. First adapt the script (section 4), then:

```bash
EXTRA_ARGS="--max_steps 3 --save_final False" sbatch scripts/train_8x_L34.sbatch
```

After optimizer steps 1 and 2, and every 50 steps after that, the `.out` log prints one line per
GPU:

```
[mem] step 2 rank 0: peak allocated <A> GiB, peak reserved <R> GiB
```

`peak reserved` is what has to fit on the GPU. If the job runs out of memory, see section 6. The
tqdm bar in the `.err` log shows `s/update`, which is the real step time on your hardware.

With `--save_final False` and `--max_steps` below 100, a smoke test writes no checkpoint, only
TensorBoard logs. Delete `$OUT_DIR/helm_d_8x_L34_tangentattnres` before the real run so the loss
curve starts clean.

## 4. Run it on Slurm

`scripts/train_8x_L34.sbatch` is a generic single-node template. Every cluster-specific line is
marked `ADAPT`:

| ADAPT line | What to set |
|---|---|
| `--gres` | GPUs per node, with type if the cluster needs it (`gpu:h200:8`, `gpu:a100:8`, ...) |
| `--partition`, `--account`, `--qos` | Whatever your cluster requires; uncomment `--account`/`--qos` if needed |
| `--time` | The partition's limit (longer runs are chained, see below) |
| `--cpus-per-task`, `--mem` | ~4 CPUs per GPU; host RAM of at least ~200 GB (a checkpoint is a ~73 GB object) |
| environment block | Activate the env from section 1 (`conda activate`, `module load`, container, ...), set `HF_TOKEN`/`HF_HOME` if needed |
| `DATA_PATH`, `OUT_DIR` | Where the data from section 2 is, and where checkpoints and logs go |

Then submit from `HELM-D/`:

```bash
sbatch scripts/train_8x_L34.sbatch
```

How it runs:

* **One node, one Slurm task.** `accelerate launch` starts one process per visible GPU (DDP).
  `NUM_GPUS` defaults to every GPU the job can see and must divide 128.
* **Fixed global batch.** `scripts/train.sh` sets gradient accumulation to `128 / NUM_GPUS`, so
  the batch, step count and LR schedule are the same on 2, 4 or 8 GPUs. Only the wall clock
  changes.
* **Checkpoints** go to `$OUT_DIR/helm_d_8x_L34_tangentattnres/ckpt/StepN.pt` at step 100 and
  then every 250 steps. Only the latest is kept. Each is about **73 GB** (fp32 weights plus both
  Adam moments), and the old one is deleted only after the new one is verified, so keep
  **~150 GB** free there.
* **Resuming is automatic.** Every launch uses `--resume_from auto`: it loads the latest
  `StepN.pt` and fast-forwards the data loader. A preempted or requeued job (`--requeue` is set)
  carries on, and a job that starts after the run has finished exits immediately.
* **Chain segments** when the run is longer than one job allows:

  ```bash
  j1=$(sbatch --parsable scripts/train_8x_L34.sbatch)
  j2=$(sbatch --parsable --dependency=afterany:$j1 scripts/train_8x_L34.sbatch)
  j3=$(sbatch --parsable --dependency=afterany:$j2 scripts/train_8x_L34.sbatch)
  ```

  Queue one more segment than you think you need; extras exit at once. Each segment boundary
  loses the steps since the last checkpoint (up to 250), so make `--time` comfortably longer than
  250 steps.
* **Logs:** stdout/stderr go to `logs/` (the tqdm bar and `[mem]` lines). TensorBoard goes to
  `$OUT_DIR/helm_d_8x_L34_tangentattnres/tb` (scalars `train/loss`, `train/grad_norm`,
  `train/lr_euc`).

Multi-node is not set up: `scripts/train.sh` launches on one machine. To extend it, replace its
`accelerate launch` line with a multi-node launch (`--num_machines`, `--machine_rank`,
`--main_process_ip` taken from the `SLURM_*` variables, one Slurm task per node).

## 5. Expected time (estimate)

This hasn't been measured for this config. The estimate scales the measured speed of the same
width at 6 layers on **2x H200**: **16.5 s/step** for `L6_W3120_A48`, which uses the same
residual and flags except `--grad_checkpoint`.

* About **1.7 s/step** of that is per-step overhead that doesn't grow with depth (embedding,
  output head, optimizer). This comes from comparing 6- and 24-layer runs at 4x width.
* That leaves **~2.5 s/step per layer**, so 34 layers give ~85 s/step.
* Activation checkpointing re-runs each block's forward pass in the backward pass, which adds
  roughly a third to the per-layer cost.

So on 2x H200, **if it fits**, expect roughly **110–115 s/step**. That's **~135–140 h
(~5.7 days)** for 4,372 steps, plus about an hour of checkpoint writes. Three 48 h segments would
leave very little margin, so queue four. With more GPUs on the node, step time should drop
roughly in proportion (8 GPUs: ~30 s/step, ~1.5 days).

## 6. Memory, and what to do if it doesn't fit

The rough budget per GPU with plain DDP: fp32 weights (4 B/param) + gradients (4 B) + AdamW
moments (8 B) come to **~91 GiB** for 6.09B params, before any activations. `--grad_checkpoint`
keeps activations to roughly the block inputs plus one block being recomputed, instead of all 34
blocks' worth. This config **may not fit on a 141 GB H200**, and it won't fit on 80 GB A100/H100.
The smoke test is how to find out.

If it runs out of memory, these levers leave the training recipe unchanged:

* **Shard the optimizer state (ZeRO-1).** Wrap the AdamW part of the optimizer in
  `torch.distributed.optim.ZeroRedundancyOptimizer`; it's built in `prepare_accelerator`
  (`helm/utils/train_util.py`). That divides the 8 B/param of Adam moments by the GPU count
  (8 GPUs: ~91 → ~56 GiB). The Riemannian Adam group holds only the token embedding and can stay
  as it is. Checkpoint saving must then call `consolidate_state_dict()` first.
* **Full sharding (FSDP / ZeRO-3)** through `accelerate`'s FSDP plugin also shards the weights
  and gradients. It needs care: FSDP flattens parameters, and the token embedding is a geoopt
  `ManifoldParameter` that Riemannian Adam must still recognise.
* **Don't lower `--max_batch_size` to save memory.** It's a packing parameter: every micro-batch
  is already one 2,048-token row per GPU.

## 7. What to watch

* **The first ~400 steps.** In earlier experiments with this code, a 24-layer model at 4x width
  diverged at lr 4e-4 between steps ~250 and 400, while the 6-layer 8x model trained cleanly.
  This config is deeper than either. If `train/loss` turns upward and `train/grad_norm` spikes,
  stop and restart from scratch with `--lr 2e-4`. Change it in the run's entry in `runs.py`, and
  use a fresh `OUT_DIR` (or delete the run directory), because a resume keeps the old schedule.
* **Reference curve.** The 6-layer 8x model (1.74B params) reached a smoothed loss of ~2.96 by
  step 1,450, matching what the 2x model (259M) reached only at the *end* of training (2.97).
* `--abort_on_nan` is on: a non-finite loss stops the job without saving, so the last checkpoint
  stays clean.

## Evaluation

```bash
scripts/prep_data.sh eval                          # eval corpora -> data/eval (a few minutes)
scripts/eval.sh helm_d_8x_L34_tangentattnres       # held-out perplexity of the latest checkpoint
```

`eval.py` builds the model from the run name. The two extra flags add no parameters, so the
checkpoint loads strictly. A 6B model needs a GPU with room for ~24 GB of fp32 weights plus
activations.

## Code changes for this config

| File | Change |
|---|---|
| `HELM-D/runs.py` | New run `helm_d_8x_L34_tangentattnres`; `python runs.py args helm_d_8x_L34_tangentattnres` prints its flags |
| `HELM-D/helm/modules/helm_d.py` | `grad_checkpoint`: per-block activation checkpointing (`torch.utils.checkpoint`, non-reentrant). The residual accumulator is passed in and handed back rather than mutated, so the recomputation is exact. Tested: identical loss and gradients for TangentAttnRes, LAttnRes, LResNet and TangentRes |
| `HELM-D/helm/hypercore/nn/attention/lorentz_former_conv.py` | `--attn_value_centroid_fp32` (default on): the attention-weighted Lorentzian centroid over the value vectors runs in fp32 with autocast off and is cast back afterwards. Scores, softmax and the head merge are unchanged. No new parameters. Pass `False` for the original all-bf16 path |
| `HELM-D/train.py`, `HELM-D/config/args.py` | The two flags above; `--max_steps` and `--save_final` for smoke tests; `[mem]` peak-memory log lines; DDP `gradient_as_bucket_view=True` (no second gradient copy, same numerics) |
| `HELM-D/eval.py` | Builds runs that specify their own `arch` |
| `HELM-D/scripts/train.sh` | `EXTRA_ARGS` passthrough |
| `HELM-D/scripts/train_8x_L34.sbatch` | The Slurm template above |
