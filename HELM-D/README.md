# HELM-D: residual connections and width scaling

Code to train and evaluate HELM-D with each residual connection, plus a Euclidean
DeepSeek-V3 control, at 1x and 2x scale, measured by held-out perplexity; and an ablation of
learned vs. uniform attention weights in LAttnRes and TangentAttnRes.

The code is based on HELM ([He et al., 2025](https://arxiv.org/abs/2505.24722),
[`Graph-and-Geometric-Learning/helm`](https://github.com/Graph-and-Geometric-Learning/helm));
see `LICENSE` and `NOTICE`. Nothing here is tied to a cluster or scheduler. Every step is a
plain shell script that uses whatever GPUs the machine has.

```
helm/modules/helm_d.py                 HELM-D decoder; residual chosen per model
helm/hypercore/nn/conv/conv_util_layers.py
                                       LResNet, space-like, Möbius, TangentRes, LAttnRes, TangentAttnRes
euc_deepseek.py                        Euclidean DeepSeek-V3 / DeepSeek-V3-AttnRes (model + training)
train.py                               HELM-D training
eval.py                                held-out perplexity for one checkpoint
runs.py                                the 20 runs: names and hyper-parameters
summarize.py                           prints the results tables from the eval JSONs
scripts/                               prep_data.sh, train.sh, eval.sh, run_all.sh
hyperattentive-kernels/                fused Triton kernels for the residuals (see below)
```

[`SCALING.md`](SCALING.md) covers a separate 6.09B-parameter config (8x width, 34 layers,
TangentAttnRes) and the options added to make it fit: `--grad_checkpoint`, the fp32 attention
value centroid, and `[mem]` peak-memory logging.

## 1. Environment

All commands in this README are run from this directory (`cd HELM-D`).

This needs Python 3.10, an NVIDIA GPU with bf16 support, and a CUDA 12.x driver.

```bash
conda create -n tangentattnres python=3.10 -y
conda activate tangentattnres
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The tokenizer is Llama-3.1's (`meta-llama/Llama-3.1-8B`), and that repo is gated. Request
access on its Hugging Face page, then do one of the following:

```bash
huggingface-cli login          # or: export HF_TOKEN=hf_...
```

## 2. Data

```bash
scripts/prep_data.sh           # training set + eval corpora, written under data/
```

* **Training data:** English Wikipedia (`wikimedia/wikipedia`, `20231101.en`), tokenized
  with the Llama-3.1 tokenizer and saved to `data/wiki_dataset`. The script streams about
  6.4M articles, so expect it to take the better part of a day on a few CPU cores. The
  final dataset is about 68 GB. The intermediate shards in `data/wiki_shards` take about
  as much again, so budget roughly 140 GB of disk; you can delete the shards afterwards. It cannot resume, so start it
  somewhere it won't be interrupted. `scripts/prep_data.sh train` builds only this part.
* **Eval data:** WikiText-103 (test), LAMBADA (OpenAI variant, test), and the first 500
  documents of C4 (`en`, validation) and of OpenWebText, saved to `data/eval`. This takes
  a few minutes. `scripts/prep_data.sh eval` builds only this part.

Set `DATA_DIR` to put everything somewhere other than `data/`.

## 3. Training

Each run has a name. Train one with:

```bash
scripts/train.sh helm_d_2x_tangentattnres
```

Train all 20 runs back to back, then evaluate them:

```bash
scripts/run_all.sh
```

| Model | 1x run | 2x run |
|---|---|---|
| DeepSeek-V3 | `euc_deepseek_1x` | `euc_deepseek_2x` |
| DeepSeek-V3-AttnRes | `euc_deepseek_1x_attnres` | `euc_deepseek_2x_attnres` |
| Möbius addition | `helm_d_1x_mobius` | `helm_d_2x_mobius` |
| Space-like addition | `helm_d_1x_spacelike` | `helm_d_2x_spacelike` |
| LResNet | `helm_d_1x_lresnet` | `helm_d_2x_lresnet` |
| TangentRes | `helm_d_1x_tangentres` | `helm_d_2x_tangentres` |
| LAttnRes | `helm_d_1x_lattnres` | `helm_d_2x_lattnres` |
| TangentAttnRes | `helm_d_1x_tangentattnres` | `helm_d_2x_tangentattnres` |
| LAttnRes, uniform weights | `helm_d_1x_lattnres_unif` | `helm_d_2x_lattnres_unif` |
| TangentAttnRes, uniform weights | `helm_d_1x_tangentattnres_unif` | `helm_d_2x_tangentattnres_unif` |

`python runs.py list` prints every run name. `python runs.py args <run>` prints the exact
flags a run uses.

**What the scripts do**

* **HELM-D:** the 1x model is `L6_W390_A6` (6 layers, width 390, 6 heads, FFN 1560, 115M
  params). The 2x model is `L6_W780_A12` (259M params). Both use `lr 4e-4` with 3% linear
  warm-up and cosine decay to 10%, AdamW (weight decay 0.01) plus Riemannian Adam for the
  hyperbolic embedding, gradient clipping at 1.0, and bf16.
* **Euclidean DeepSeek-V3:** at 1x, `dim/inter_dim/moe_inter_dim/n_heads` are
  384/1536/768/6 (124M params). At 2x they are 768/3072/1536/12 (298M params). It has 6
  layers (1 dense), 4 routed experts, 1 shared expert and 2 active experts.
* **Batch:** every run does one epoch: 4,372 optimizer steps, each on 128 sequences of
  2,048 tokens. `scripts/train.sh` detects the number of GPUs (`NUM_GPUS` overrides it) and
  sets gradient accumulation to `128 / NUM_GPUS`. The global batch, step count, and LR
  schedule therefore don't depend on the hardware. `NUM_GPUS` must divide 128.
* **Memory:** each GPU processes one 2,048-token sequence per micro-step. The original runs used
  2× H200 (141 GB). A 2x HELM-D run took about 5.5 h and a 1x run about 3.5–4 h there.
  Smaller GPUs work as long as one sequence of the 2x model fits.
* **Checkpoints:** saved to `outputs/<run>/ckpt/StepN.pt` at step 100 and every 250 steps
  after that. Only the latest is kept (about 1.4 GB at 1x, 2.9 GB at 2x). Re-running the
  same command resumes from the latest checkpoint and fast-forwards the data loader.
* **Logs:** TensorBoard logs go to `outputs/<run>/tb` (scalar `train/loss`).

Other environment variables: `DATA_PATH` (default `data/wiki_dataset`), `OUT_DIR` (default
`outputs`), and `PORT` (default 29500; change it to run two jobs on one machine).

The **Möbius** runs go non-finite at step 0, and training exits immediately without saving
(`--abort_on_nan`). This is expected, not a setup problem.

## 4. Evaluation

```bash
scripts/eval.sh                              # every run with a checkpoint, then prints the results tables
scripts/eval.sh helm_d_2x_tangentattnres     # specific runs
python summarize.py                          # reprint the tables from results/*.json
```

`eval.py` loads the latest checkpoint strictly: a size or residual mismatch is an error.
It reports token-level perplexity (the exponential of the mean per-token negative
log-likelihood under the Llama-3.1 tokenizer):

* **WikiText, C4, OpenWebText:** a sliding 2,048-token window with stride 1,024 over the
  concatenated text, capped at 400k tokens. Only the second half of each window is scored,
  except in the first window.
* **LAMBADA:** each passage is scored in full, for up to 2,000 passages.

A full sweep takes a few minutes per model on one GPU. Results go to `results/<run>.json`,
and `summarize.py` prints them as two tables.

The JSON field is called `byte_ppl` for historical reasons, but the values are per token.
They are comparable with each other, not with published byte-level perplexities.

## Fused Triton kernels

[`hyperattentive-kernels/`](hyperattentive-kernels/) has fused Triton forward and backward
kernels for LAttnRes, TangentAttnRes and TangentRes. They are drop-in replacements for the
PyTorch residuals here and in `../hyperbolic-BERT`. It also has the benchmarks and
correctness checks that compare them against those PyTorch references, and the measured
results (`results/`). Training and evaluation above do not use them.

Its benchmarks locate the reference code through environment variables. Within this
repository, run them from `hyperattentive-kernels/` with:

```bash
export HELM_ROOT=$(cd .. && pwd) HELM_PATH=$(cd .. && pwd)       # this HELM-D directory
export HYPERBOLIC_LLM_PATH=$(cd ../../hyperbolic-BERT && pwd)     # BERT reference
```

See its README for the kernels and the benchmark commands. Where those pass
`--config bert_base_2x.json`, use `--config $HYPERBOLIC_LLM_PATH/configs/bert_base_2x.json`
here.

## Memory-saving history

`--memory_saving_history True` (off by default) makes `lattnres` and `tangentattnres` store each layer output once and
recompute the stacked history in the backward pass. This removes the extra history memory, which otherwise grows
quadratically with depth, for about 2% more step time at 6 layers.

## Implementation notes

* **Residuals** are selected with `--residual {lresnet, spacelike, mobius, tangentres,
  lattnres, tangentattnres}`. `--uniform True` turns off the learnable scorer of the two
  attention-based residuals.
  * LAttnRes and TangentAttnRes keep a list with the token embedding and every attention
    and FFN output so far. Each of the 12 residual sites combines everything in that list.
  * TangentAttnRes stores each output's `logmap0` image once, when the output is produced.
  * Both score outputs with an `nn.Linear` initialised to zero, so the weights start
    uniform.
* **EucAttnRes** (DeepSeek-V3-AttnRes) scores each output as `<w_site, RMSNorm(o_j)>`,
  with `w` initialised to zero. It returns the softmax-weighted sum of the raw outputs.
* **Packing:** each micro-batch is one 2,048-token row built by concatenating 12 shuffled
  documents (`max_batch_size 4 × packing_ratio 3`) and truncating.
  * Labels at document boundaries are masked, but attention crosses documents.
  * The packing collator (vendored from LLM Foundry v0.20.0 in `helm/utils/packing.py`)
    resets `sequence_id`, so the intra-document attention mask is a no-op.
  * Keep `--max_batch_size 4`: it sets how many documents go into a row, not the memory
    use.
