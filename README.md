# Second Wind

**Give an old Tesla P40 a second wind: run diffusion transformers 3× faster, with the same picture.**

The Tesla P40 (Pascal, 2016) is a cheap 24 GB card, but it is weak at 16-bit floats, so image models run on it in slow 32-bit math. Its hidden strength is 8-bit integer math: on the matrix shapes inside Z-Image it measured **37.5–39.7 TOPS of INT8 against 8.8–9.5 TFLOPS of FP32, about 4×**. This ComfyUI node puts that INT8 speed to work.

| Tesla P40, Z-Image Turbo, 1024×1024, 8 steps | Time per picture | Speed |
| --- | --- | --- |
| Normal (FP32 math, FP8-stored weights) | 72.1 s | 1.0× |
| Second Wind, `int8_spike_split` | 36.1 s | 2.0× |
| Second Wind, `int8_spike_split+attention` | 31.6 s | 2.28× |
| **…with the spike columns cached** | **24.1 s** | **2.99×** |

**Same picture:** drawn from the same seed, 97.6% of the INT8 picture's lines fall within 3 pixels of the normal-math picture's lines. Two different seeds score 81%. With the attention kernel on as well, against the INT8 picture: SSIM 0.912 and 98.9% line match on a portrait, 0.815 and 98.4% on a landscape. Caching the spike columns changes no arithmetic at all, so the picture is bit-identical to the 31.6 s version.

> **Correction, December 2026.** Until now the node in this repo had no `+attention` option and never called `attn.py`, so
> nobody else could reproduce the last two rows of this table. That was our mistake. The option is now in the node, rebuilt on
> ComfyUI's attention hook. The times above were measured in November with the version that was never published, and have not
> been reproduced: the published version was measured on 24 December, below, and is slower than that.

**New: a faster attention kernel, on two cards.** In a standalone benchmark the kernel is now **1.43x faster on a Quadro
P5000 and 1.42x faster on a Tesla P40**, with the same error. It had been limited to two thread blocks per SM; storing
the values in 16 bits made room for a third, and fetching each batch of keys early hides the wait for memory. Predictions, results and the ideas that failed: [bench/README.md](bench/README.md).
Called from PyTorch with
preparation included, it is 1.38x and 1.33x. 

**Full pictures with the published node** (24 December 2026, Tesla P40, ComfyUI 0.50.0, Z-Image Turbo, 1024x1024, 8 steps,
seconds from request to saved file, one timed picture per mode after a warm-up):

| Mode | Seconds | Speed |
| --- | --- | --- |
| `off` | 67.4 | 1.00x |
| `int8_spike_split` | 40.6 | 1.66x |
| **`int8_spike_split+attention`** | **34.5** | **1.95x** |

ComfyUI also moved most of the model off the card and back for every picture in this test, which costs all three modes time and
is included. On the 16 GB Quadro P5000 `off` works, but both INT8 modes are blocked for now: the node keeps its own INT8 weights
next to ComfyUI's copy, and together they do not fit. Reproduce with `bench/setup_comfy.sh` and `bench/picture.py`.

![normal math vs INT8 vs INT8 with spike splitting](docs/compare.png)

## How it works

1. **Weights** are squeezed to 8 bits once, with one scale per output row, and cached on the GPU.
2. **Inputs** are squeezed to 8 bits on every call, with one scale per token, by a fused CUDA kernel. They are multiplied with `torch._int_mm` (INT8 × INT8 → INT32) and scaled back to float by a second fused kernel. Before fusing, the eight separate prep steps around each multiply ate most of the gain.
3. **INT8 attention** (`attn.py`). Our own flash-style CUDA kernel for Pascal: one block takes 64 queries, walks the keys 32 at a time, and keeps a running softmax per query, so the full query-by-key score table is never written to memory. Scores are computed with `__dp4a` (four byte-products per instruction). The keys are mean-centred first — softmax ignores a constant shift per query, so subtracting the average key changes nothing mathematically while removing the channel spikes that wreck 8-bit math. On the model's own saved attention inputs: **56.6 ms → 38.3 ms, 1.48×, with 0.73–1.53% error** (November's v2 kernel; v4 is now the default).
4. **Spike splitting.** A few input channels carry huge outliers, up to 84,000× the average in the feed-forward "down" layers. The node finds them during each layer's first three calls. From then on, those channels go through normal float math and the rest through INT8. This is the LLM.int8() decomposition idea (Dettmers et al., 2022) applied to an image model, and it halves the error in the worst layers.
5. **Those spike columns are cached on the GPU.** They have to be, and for a long time they were not — see below.

## The 6.9 seconds nobody was looking for

Spike splitting sends a handful of channels through float math. Pulling those channels out means slicing columns from the layer's weight matrix — and that slice was being taken from **host** memory and copied to the card on *every single call*, even though the channel list is fixed after the third call and never changes again.

A GPU trace of one picture made it obvious:

```
total GPU kernel time 38.6s
    9.67s  25.0% x1376   maxwell_igemm_int8_128x128_ldg4_nn
    8.40s  21.7% x256    attn_k2
    6.90s  17.9% x1474   Memcpy HtoD (Pageable -> Device)
```

1,474 host-to-device copies against 1,376 linear-layer calls: one per call, 17.9% of all GPU time, carrying bytes that were identical every time. Caching the transposed columns on the GPU on first use removed them completely — **38.6 s → 29.3 s of kernel time, 31.6 s → 24.1 s per picture, for no change in arithmetic and no change in the output.**

The lesson is not about INT8. We had spent days tuning kernels that were already fast, because kernels are the thing you think to look at. A profile found a fifth of the runtime being spent on nothing at all, in code none of us had reread since it was written.

## Where the time goes now (GPU trace, one picture)

| | Normal math | Second Wind |
| --- | --- | --- |
| Matrix layers | 48.8 s | 9.7 s (INT8 kernel) |
| Attention | 13.9 s | 8.4 s (`attn.py`) |
| Layer norm | — | 2.2 s |
| Squeeze and unsqueeze (fused kernels) | none | 2.5 s |
| Spike columns in FP32 (`sgemm`) | — | 1.6 s |
| Copying spike weights from the host | — | 6.9 s → **0** |
| **Total kernel time** | — | **29.3 s** |

**Attention is now the single biggest line that is still ours to fix**, at 28.8% of kernel time. We already know it is *not* arithmetic-bound: putting P·V in INT8 as well saved only 4.9 ms of a predicted 12 ms while costing 6.77% error, which says the kernel is waiting on memory or occupancy, not on multiply throughput. **Answered in December: it was occupancy.** See [bench/README.md](bench/README.md).

## Install

1. Copy this folder into `ComfyUI/custom_nodes/second-wind/`.
2. The fused kernels compile on first load. That needs `nvcc` and `ninja` (`pip install ninja` in ComfyUI's Python). If either is missing, the node falls back to a slower PyTorch path and says so in the log.
3. Start ComfyUI with `--force-fp32`, and load the model with `weight_dtype = fp8_e4m3fn`.
4. Put the **Second Wind: P40 INT8** node between the model loader and the sampler. Use mode `int8_spike_split+attention` for the full 3×, or `int8_spike_split` for the linear layers alone.

**Restart ComfyUI after updating this node.** Custom nodes are read once at startup, so copying a new file over the old one changes nothing until the process restarts — which also means a benchmark run after a hot copy is measuring the *old* code.

## What we tried that did not work

- **Token downsampling in attention (ToDo-style 2×2 key/value pooling).** 1.4× faster again, but it **smeared the linework into blocks**. Z-Image tags each token's position with RoPE before attention, and averaging four neighbours mixes up their position codes. The run with downsampling only in late steps scored 0.967 on our line-match metric and still looked bad. Lesson: judge by eye with side-by-side sheets, not by an edge-counting score.
- **Spike search on every call** improved accuracy but was slower (1.5×). Searching only in the first three calls and reusing the result kept the accuracy and the speed.
- **A 16-bit × 8-bit attention blend using `__dp2a`.** The idea was to keep the queries in 16 bits and buy accuracy for free. Measured 42.1 ms against the plain INT8 path's 38.3 ms — *slower* — with 12,607% error and 18% of tokens below 0.99 cosine similarity. Two bugs compounded: a missing divide by 127 made outputs 127× too large (hidden for a while by the model's own normalisation), and per-channel scaling of V broke the per-token softmax weighting. Correcting the scale still left it slower than plain INT8. The code is kept in `attn.py` as `int8_attention_dp2a`, clearly marked, because a negative result is still a result.
- **P·V in INT8.** Predicted to save about 12 ms; measured 4.9 ms, at 6.77% error with 19% of tokens below 0.99 cosine similarity. Rejected — but the number was worth having, because it is what proved the attention kernel is not arithmetic-bound.

## Limits

- Pictures were tested on one card (Tesla P40) and one model (Z-Image Turbo, which ComfyUI loads as `NextDiT`). The node patches every `torch.nn.Linear` in the diffusion model, so other DiT models may work, but they are untested.
- INT8 attention handles self-attention with 128-wide heads and no mask. Other calls fall back to ComfyUI's own code, and the
  log says so.
- INT8 draws a close sibling of the normal picture, not a bit-exact copy.
- The cached INT8 weights take about 6 GB of extra GPU memory, and ComfyUI holds that between runs: on a 24 GB card, expect roughly 8.6 GB resident once warm. The cached spike columns are a small addition on top of that.
- Disabling ECC on the card frees about 1 GB and some memory bandwidth. It needs a cold power cycle, not a reboot.

## Decoding: what 8-bit and 4-bit are actually worth on Pascal

The node above speeds up image generation, where the work is matrix-times-matrix. Generating text is a
different shape: each word reads every weight exactly once and multiplies it by a single vector. That is
matrix-times-vector, it is pure memory traffic, and it is where a 24 GB card from 2016 is interesting.

Measured on a P40 (227 GB/s of memory bandwidth, measured, against a rated 347), on Llama-7B layer shapes:

| GEMV kernel | time, 4096x4096 | achieved | error |
| --- | --- | --- | --- |
| FP32 | 329 us | 190 GB/s | — |
| **INT8** | **82 us** | **222 GB/s (97% of the card)** | 0.87% |
| INT4 (two per byte, group 128) | 125 us | 76 GB/s | 11.7% |

**INT8 decoding runs at 97% of this card's memory bandwidth.** There is nothing left to win there: the
corridor is full. For a 7B model that is roughly 32 tokens/second, and it is a hardware limit, not a
software one.

**INT4 is slower than INT8 on Pascal, and not for the reason we expected.** It is not short of bandwidth —
it uses 76 of 228 GB/s. The unpacking is the limit: every byte holds two weights, and masking, shifting,
sign-correcting and converting each one costs more instructions than the halved memory traffic saves. On
hardware with cheap integer-to-float paths this trade wins; on `sm_61` it loses. So 4-bit on Pascal is worth
having **only to make a model fit** (a 30B at 4 bits is ~15 GB and fits in 22.4; at 8 bits it is 30 GB and
does not), never for speed.

### The mistake that nearly hid this

Our first GEMV kernels gave one block per output row, and each block read the whole input vector from global
memory. With 4096 rows that is the input carried across 4096 times: 64 MB of traffic against 16 MB of INT8
weights. **The weights were never what filled the pipe**, so shrinking them changed nothing — INT8 measured
75 GB/s and INT4 measured 23, and both looked like failures of quantisation.

Staging the input vector in shared memory, and giving each block 8 rows to share that one copy, took INT8
from 75 GB/s to 222. The lesson is the same one the spike-column bug taught: *measure what is actually
crossing the bus before optimising what you assume is.*

## If you came here for text generation, use llama.cpp

Measured on this P40, against the card's 228 GB/s:

| | effective bandwidth | % of the card |
| --- | --- | --- |
| llama.cpp (`llama3.1:8b`, 1.9k context) | 195 GB/s | 86% |
| llama.cpp (`qwen3:14b`, 1.9k context) | 187 GB/s | 82% |
| our bare INT8 matrix-vector kernel | 222 GB/s | 97% |

Our number is a microbenchmark with no attention, no KV cache and no sampling; llama.cpp's is a whole model
end to end. **llama.cpp is already near this hardware's limit for text**, using Pascal-specific `__dp4a`
kernels it has had for years. We measured it rather than assume, and it won. Use it.

What it does *not* do on `sm_61` is quantise attention — its own Pascal notes record that `fast_fp16_available`
is false there, so attention runs in fp32. Measured cost: `qwen3:14b` drops 31% going from 1.9k to 15k tokens
of context. The INT8 attention kernel in `attn.py` is built for exactly that gap, if anyone wants to take it on.

**This node is for diffusion models**, where there is no equivalent. That is the gap it fills.

## Credits

Author: **Khai Bustos** ([github.com/KhaiB10](https://github.com/KhaiB10)), developed with Claude (Anthropic). Spike splitting follows *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (Dettmers et al., 2022). MIT license.
