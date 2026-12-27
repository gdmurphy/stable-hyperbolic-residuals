# stable-hyperbolic-residuals

Code to reproduce experiments on residual connections for hyperbolic neural networks.

| Directory | Contents |
|---|---|
| [`HELM-D/`](HELM-D/) | Dense hyperbolic LLM (HELM-D) with six residual connections (LResNet, space-like, Möbius, TangentRes, LAttnRes, TangentAttnRes, plus uniform-weight ablations) at 1x/2x width, and a Euclidean DeepSeek-V3 / DeepSeek-V3-AttnRes control, trained on Wikipedia and evaluated by held-out perplexity. The fused Triton kernels for LAttnRes, TangentAttnRes and TangentRes (forward and backward, with benchmarks) are defined in [`HELM-D/hyperattentive-kernels/`](HELM-D/hyperattentive-kernels/). A 6.09B-parameter scaling config (8x width, 34 layers) is described in [`HELM-D/SCALING.md`](HELM-D/SCALING.md). See its README for setup and run instructions. |
| [`hyperbolic-BERT/`](hyperbolic-BERT/) | Fully hyperbolic BERT with four residual variants (LResNet, LAttnRes, TangentRes, TangentAttnRes) at 1x/2x/4x width, pre-trained on Wikipedia and evaluated on GLUE. See its README for setup and run instructions. |
| [`HypRAG/`](HypRAG/) | Fully hyperbolic ALBert encoder of HypRAG with two residual connections (LResNet, TangentAttnRes) at 1x/2x width, pre-trained with masked language modeling on Wikipedia and evaluated on GLUE. See its README for setup and run instructions. |
