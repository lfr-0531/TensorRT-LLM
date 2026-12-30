# Sparse Attention Development Guide

This guide is for contributors adding a new sparse attention algorithm
to TensorRT LLM. It walks through the framework hooks each algorithm
plugs into and the registration steps needed for the runtime to pick up
the new backend.

For the user-facing configuration surface, see
[Sparse Attention](../features/sparse-attention.md). For the design
rationale and high-level architecture diagrams, see the
[Sparse Attention tech blog][tech-blog].

[tech-blog]: ../blogs/tech_blog/blog17_Sparse_Attention_in_TensorRT-LLM.md

- [Two integration levels](#two-integration-levels)
- [Lowered sparse parameters](#lowered-sparse-parameters)
- [Framework-level sparse attention](#framework-level-sparse-attention)
  - [Prediction hooks](#prediction-hooks)
  - [AttentionOp behavior](#attentionop-behavior)
  - [Auxiliary memory pools](#auxiliary-memory-pools)
- [Adding a new framework-level algorithm](#adding-a-new-framework-level-algorithm)
  - [1. Configuration class](#1-configuration-class)
  - [2. Prediction module](#2-prediction-module)
  - [3. Auxiliary memory](#3-auxiliary-memory)
  - [4. Registration and dispatch](#4-registration-and-dispatch)
- [Kernel-level sparse attention](#kernel-level-sparse-attention)
- [Roadmap](#roadmap)

## Two integration levels

TensorRT LLM's sparse attention algorithms fall into two categories.

- **Framework-level**: the algorithm runs a *prediction* step that emits
  sparse indices. A hook-based implementation can pass those indices to the
  shared `AttentionOp`, while a dedicated backend can own prediction and
  sparse computation end to end. Examples: **RocketKV** (token-level prompt
  eviction plus page-level MHA/MQA/GQA decode selection), **DSA**
  (token-level MLA), **CSA2** (compressed sparse MLA with shared sources),
  and **MiniMax-M3** (block-level GQA).
- **Kernel-level**: sparsity is implemented entirely inside the
  attention kernel — there is no external prediction or gather step.
  The kernel decides what to skip from runtime values such as Softmax
  scores. Example: **Skip Softmax Attention (BLASST)**. The only
  framework dependency is `sparse_attention_config` plumbing for
  selecting the backend; everything else lives in the kernel.

This guide focuses primarily on the framework-level path. Kernel-level
algorithms reuse the same configuration surface but skip the prediction
and memory-management sections below.

## Lowered sparse parameters

Sparse attention has two configuration layers.

- **User-facing sparse configs** live in `tensorrt_llm/llmapi/llm_args.py`
  for LLM and `tensorrt_llm/visual_gen/sparse_attention.py` for
  VisualGen. They are the Python/YAML surface and may also merge data
  from checkpoint `config.json`.
- **Lowered sparse params** live under
  `tensorrt_llm/_torch/attention/backends/sparse/`. They are backend-owned
  runtime objects consumed by attention implementations and metadata
  builders.

The lowering boundary is intentional: `AttentionBackend` instances
should not keep or interpret user-facing config objects. Before an
attention backend is constructed, the model layer calls
`to_sparse_params(...)` on the user config. That method resolves
per-model, per-layer, checkpoint, and default values into an
algorithm-specific `SparseParams` dataclass, or returns `None` when the
algorithm should not apply to that layer. The resolved object is then
passed to `create_attention(..., sparse_params=...)` and stored on the
backend instance.

Algorithms that need sparse metadata, auxiliary buffers, or per-batch
runtime state also implement `to_sparse_metadata_params(...)`. This
returns an algorithm-specific `SparseMetadataParams` object for
`AttentionMetadata`, analogous to how `to_sparse_params(...)` returns
`SparseParams` for `AttentionBackend`. Keep them separate: metadata
params describe allocation and runtime metadata state, while sparse
params describe per-attention-layer kernel or prediction behavior.

When adding a new algorithm, define concrete parameter dataclasses next
to the backend implementation, implement the two lowering methods on the
public config class, and make backend code consume only the lowered
params.

## Framework-level sparse attention

Framework-level sparse attention primarily targets approaches that
leverage **token/sequence sparsity** — for many queries only a small
fraction of historical tokens meaningfully contribute to the output,
and the framework exploits that in a GPU-friendly, structured way. On
the shared `AttentionOp` integration path, the operator provides APIs
for both **sparse computation** and **sparse KV cache** and owns KV-cache
layout conversion, kernel dispatch, and page alignment. An algorithm
with a dedicated attention implementation can instead perform those
steps in its backend while still using the common sparse config,
metadata, cache-manager, and registry framework.

The shared `AttentionOp` path is built around three layers:

- **Prediction module** — generates `sparse_kv_indices` (which KV
  tokens to keep in cache) and `sparse_attn_indices` (which KV pages or
  tokens to attend to during compute).
- **`AttentionOp`** — consumes those indices via pre/post kernels and
  drives the core attention kernels. The op already understands
  page-level sparsity for MHA/MQA/GQA in the generation phase,
  token-level MQA/GQA and MLA sparsity in both phases, and token-level
  KV compression in the context phase for MHA/MQA/GQA.
- **Auxiliary memory subsystem** — manages any extra pools (KT cache,
  indexer K cache, …) alongside the main KV cache.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/media/sparse_attention_framework.png" alt="Framework support for sparse attention in TensorRT LLM" width="800">
</figure>
</div>
<p align="center"><sub><em>Figure 1: Framework support for sparse attention in TensorRT LLM.</em></sub></p>

Hook-based `TrtllmAttention` implementations supply `sparse_kv_predict` /
`sparse_attn_predict` returning typed `SparseKVPrediction` /
`SparseAttnPrediction` payloads that `prepare_sparse_runtime_params` lowers into
a single per-call `SparseRuntimeParams` carrier. Algorithms selecting token or
page indices reuse the shared `AttentionOp` stack (or dedicated sparse FMHA
libraries), while
algorithms selecting whole KV blocks populate
`SparseAttnPrediction.block_sparse_inputs` and execute on the generic
block-sparse FMHA described in the
[feature guide](../features/sparse-attention.md#block-sparse-mha-mqa-gqa) (or
the shared VisualGen CuTe DSL block-sparse executor). RocketKV's
`VanillaAttention` implementation instead uses per-request Python hooks. A
dedicated backend can implement sparse computation directly; MiniMax-M3's
default Triton backend follows this model. Different attention layers within a
model can use different backends, so sparse strategies can be mixed layer by
layer.

The current capability matrix is:

| Attention type | Context phase | Generation phase |
|---|---|---|
| MQA / GQA | sparse KV cache and sparse computation (token-level) | sparse computation (token- or page-level) |
| MHA | sparse KV cache | sparse computation (page-level) |
| MLA | sparse computation (token-level) | sparse computation (token-level) |
| Block-sparse MHA / MQA / GQA | sparse computation (block-level, contiguous Q/K/V without a KV cache) | sparse computation (block-level, paged) |

Dynamic generation-phase KV eviction is tracked as future work.

### CSA2 integration reference

| Integration | CSA2 implementation |
|---|---|
| Public config / lowering | `CSA2SparseAttentionConfig(algorithm="csa2")` → `CSA2Params`, `CSA2MetadataParams`; checkpoint-owned `CSA2Layout` |
| Registry | TRTLLM sparse backend → `CSA2TrtllmAttention`; cache manager → `CSA2CacheManager` (V2) |
| Module | Typed MLA adapter in `sparse/csa2/module.py`; compression, shared KV/index source routing and per-phase prediction |
| Metadata | `CSA2TrtllmMetadata`; SWA slots/visibility, owner page tables, compressor inputs, graph-stable index descriptors and query tiles |
| Compute | SM100-family trtllm-gen; SM90 FlashMLA BF16 and SM120/121 FlashInfer BF16 helpers |

CSA2 GLOBAL pages couple 288-byte main and 68-byte index records under one
physical lifecycle and `REQUIRED` reuse policy. Encoder SWA is `REQUIRED` or
`OPTIONAL` when Encoder recovery is enabled; eligible bounded Decoder replay
uses `PRIVATE` SWA. Replay planning must preserve GLOBAL publication and refresh
SWA read floors before attention. Graph capture owns its reserved buffers;
eager shape changes evict only uncaptured tiles/arenas.

The workspace contract has two parts: a complete-prefix index-gather rate
with `runtime_workspace_is_chunked_prefill_bounded=False`, and fixed native
index/radix arenas sized from serving batch, sequence and draft capacities.
The estimator conservatively reserves the full fixed capacity alongside the
profiled peak, covering a decode arena allocated after peak prefill. Do not
use an attended-KV admission cap to bound a graph arena.
See the [attention developer guide](../../../tensorrt_llm/_torch/attention/ATTENTION_DEVELOPER_GUIDE.md#23-backend-contract)
and [CSA2 implementation guide](../../../tensorrt_llm/_torch/attention/backends/sparse/csa2/README.md)
for ownership, hardware/shape limits, replay flags and accuracy validation.

### Prediction hooks

`TrtllmAttention`-based sparse backends expose two orthogonal prediction hooks
that algorithm-specific subclasses override:

```python
kv_pred = self.sparse_kv_predict(q, k, v, metadata, forward_args)      # -> Optional[SparseKVPrediction]
attn_pred = self.sparse_attn_predict(q, k, v, metadata, forward_args)  # -> Optional[SparseAttnPrediction]
```

`prepare_sparse_runtime_params` in `sparse/hooks.py` runs both hooks once per
call regardless of whether the backend carries `SparseParams`, and builds a
fresh per-call `SparseRuntimeParams` strictly from the typed prediction outputs
(`SparseKVPrediction` and `SparseAttnPrediction`), or returns the shared empty
`EMPTY_SPARSE_RUNTIME_PARAMS` singleton without allocating on dense calls so
reusing `forward_args` across layers never leaks stale sparse state. The core
forward assigns the returned carrier back to `forward_args.sparse_runtime_params`
before FMHA dispatch. All sparse routing state — token/page indices and offsets,
per-token KV lengths, auxiliary pool pointers, CTA limits, SkipSoftmax thresholds,
and `BlockSparseForwardInputs` — is returned explicitly through
`SparseAttnPrediction` instead of mutating `forward_args.sparse_runtime_params`
by side effect. `AttentionForwardArgs.sparse_backend_args` carries algorithm
inputs from the module to the backend, while
`AttentionForwardArgs.sparse_runtime_params` carries the complete lowered state
from the backend through FMHA dispatch to the selected FMHA library or
`AttentionOp`.

`SparseRuntimeParams` is a frozen dataclass that exposes runtime route
predicates (`has_sparse_kv()`, `has_sparse_attn_indices()`,
`has_block_sparse_inputs()`, `has_skip_softmax()`, `is_sparse()`).
`Fmha.is_supported()` centrally gates every FMHA library against declared
sparse capability flags (`supports_block_sparse_inputs`, `supports_sparse_kv`,
`supports_sparse_attn_indices`, `supports_skip_softmax`,
`supports_spcompress`) and checks `SparseRuntimeParams` plus
`metadata.num_sparse_topk` per call rather than static `attn.sparse_params`.
When both prediction hooks return `None` and `metadata.num_sparse_topk` is
zero, eligible dense FMHA libraries handle the call automatically (dense
layers, dense denoising timesteps, or short sequences), and SkipSoftmax
thresholds are scoped to active context/generation phases.

`SparseRuntimeParams.block_sparse_inputs` is the nested carrier for optional,
algorithm-neutral `BlockSparseForwardInputs`, which holds canonical BSR
(`block_indptr`/`block_indices`), a packed exact bitmask (`exact_block_bits`
with optional proxy summaries), or a dense block table (`block_table` plus
optional `block_counts`). Producers emit the route format native to their
target executor directly — `PrimsTSBlockSparseFmha` consumes BSR or packed
bitmask routes (using `kv_valid_bits` for partial-block masking), while
VisualGen's `execute_cute_block_sparse_attention` consumes dense block-table
routes (using `variable_block_sizes`) — without runtime format conversions.
`AttentionForwardArgs.sparse_runtime_params` defaults to the frozen
`EMPTY_SPARSE_RUNTIME_PARAMS` singleton; the core forward replaces it with the
carrier prepared for the current call without mutating any previous instance.

The default `sparse_attn_predict` runs even when the backend has no
`SparseParams`. It hands through `SparseBackendForwardArgs.block_sparse_inputs`
and `topk_indices`, and delegates threshold scheduling (such as SkipSoftmax) to
`SparseParams.predict_sparse_attn(forward_args, metadata)`. Modules that
predict routes before the core forward only need to place their payload in
`sparse_backend_args`. Algorithms that predict inside the backend override
`sparse_attn_predict`, read `q`, `k`, `v`, `metadata`, and `forward_args`, and
return `None` for dense phases.

The core contract owns this runtime transport and general block-sparse FMHA
execution. Algorithm integrations own their prediction policy, effective Q/K/V
preparation, and any post-processing around the normal core forward.

Different KV heads are allowed to emit different sparse index sets; Q
heads that map to the same KV head share the KV head's sparse pattern.

Algorithm implementations live under
`tensorrt_llm/_torch/attention/backends/sparse/`:

- `rocket/` — RocketKV backend, metadata, cache manager, parameters, and kernels.
- `dsa/` — DSA backend, indexer, metadata, cache manager, parameters, custom ops, and kernels.
- `deepseek_v4/` — DeepSeek-V4 backend, indexer, metadata, cache manager,
  parameters, module hooks, and index conversion kernels.
- `minimax_m3/` — MiniMax-M3 Triton and packaged block-sparse backends,
  indexer implementations, metadata, and `KVCacheManagerV2` integration.
- `skip_softmax/` — SkipSoftmax parameter parsing and runtime scheduler.
- `hooks.py` — typed MLA/Attention module adapters and common backend
  prediction orchestration.
- `registry.py` — backend, metadata, and cache-manager dispatch helpers.

### AttentionOp behavior

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/media/sparse_attention_op.png" alt="Sparse attention operator workflow in TensorRT LLM" width="800">
</figure>
</div>
<p align="center"><sub><em>Figure 2: Sparse attention operator workflow in TensorRT LLM.</em></sub></p>

For page-sparse MHA/MQA/GQA, the op runs `gatherKvPageOffsetsKernel`
before the generation-phase attention kernel. It takes the (potentially
unordered or finer-grained) sparse indices and maps them to ordered,
page-aligned KV cache offsets, also producing an updated per-head
effective KV length. The downstream attention kernel reads only those
pages.

Token-sparse MQA/GQA uses physical KV-cache token indices directly. It
supports packed context and generation computation, including a linear
sequence of draft tokens. Query heads in the same KV group share the KV
head's per-query token list.

After context attention, `updateSparseKvCacheAfterFmha` post-processes
the KV cache: it selects the important KV tokens and rewrites the
corresponding K/V vectors in place to shrink the cache. The indices
must be **sorted** so the in-place gather is safe; this preserves
compatibility with features such as chunked prefill at the cost of an
extra write.

For sparse MLA, the kernel consumes token-level indices directly, so
`gatherKvPageOffsetsKernel` is bypassed — both context and generation
phases are supported at token granularity. The sparse MLA path
currently expects **global** KV cache pool addresses with token-level
offsets, not request-local logical positions. MLA does not support the shared
`sparse_kv_indices` in-place compaction path. DeepSeek-V4's model-native
compressed-history pools use a separate cache path.

### Auxiliary memory pools

Two paths exist for managing auxiliary tensors today; new algorithms
should prefer **`KVCacheManagerV2`** when starting fresh.

- **`KVCacheManagerV2` (recommended for new work)**: Python-side,
  hierarchical, supports heterogeneous pools per layer with automatic
  coalescing within a lifecycle group. Adding an auxiliary pool only
  requires defining a per-layer `AttentionLayerConfig` and `BufferConfig`.
- **`KVCacheManager` (legacy path used by RocketKV/DSA today)**: either
  inherit from it at the Python level (RocketKV's `RocketKVCacheManager`),
  or integrate directly into the C++ `KVCacheManager` (DSA's indexer K
  cache). The Python path is faster to iterate on; the C++ path is
  required for KV cache reuse and disaggregated serving.

Note: algorithms that evict KV blocks generally cannot coexist with the
standard KV cache block reuse, because eviction changes block contents
per request. Low-rank-only approaches like DSA's indexer K cache can
still reuse blocks.

## Adding a new framework-level algorithm

The four steps below describe the hook-based `AttentionOp` integration
path. A dedicated backend reuses the configuration, auxiliary-memory,
and registration steps but owns its prediction and sparse computation
contracts. The order matches the natural development flow — config
first, then prediction, then memory, then registration.

### 1. Configuration class

Define a configuration class in `tensorrt_llm/llmapi/llm_args.py`
inheriting from `BaseSparseAttentionConfig`. Hold all user-tunable
parameters here and pick a unique `algorithm` discriminator literal.

```python
class MySparseAttentionConfig(BaseSparseAttentionConfig):
    algorithm: Literal["my_algo"] = "my_algo"
    topk: int = 64
    # ... other parameters
```

Add the new class to the discriminated `SparseAttentionConfig` union at
the bottom of the file.

### 2. Prediction module

Create a new backend class inheriting from `TrtllmAttention` in
`tensorrt_llm/_torch/attention/backends/sparse/`. Override one or both of the
two prediction hooks. A `VanillaAttention` implementation instead overrides
`_single_request_sparse_kv_predict` and
`_single_request_sparse_attn_predict` with its per-request Python contract.

**`sparse_kv_predict(self, q, k, v, metadata, forward_args) -> Optional[SparseKVPrediction]`**

- **Behavior**: return a `SparseKVPrediction` specifying the tokens to retain
  in the KV cache, or `None` if no KV eviction runs on this call.
- **Fields**:
  - `indices`: shape `(nHeads, nTokens)` — token indices on
    the sequence dimension, where `nHeads` is the number of KV heads
    and `nTokens` is the total selected tokens across the batch.
  - `offsets`: shape `(nBatch + 1)` — sample boundaries; the
    indices for head `h` and sample `n` are
    `indices[h, offsets[n]:offsets[n+1]]`.
- **Constraint**: indices must be **sorted** so the post-attention
  in-place gather (`updateSparseKvCacheAfterFmha`) is safe. The sort
  cost buys compatibility with chunked prefill and similar features.

**`sparse_attn_predict(self, q, k, v, metadata, forward_args) -> Optional[SparseAttnPrediction]`**

- **Behavior**: return a `SparseAttnPrediction` describing the sparse attention
  routing or kernel threshold parameters for the current call, or `None` for a
  dense call.
- **Fields**:
  - `indices`: optional backend-specific sparse token or block indices.
    Token-sparse MQA/GQA uses shape
    `(nKvHeads, nQueryTokens, topK)` with physical KV-pool token indices
    and no offsets. Page-sparse attention uses request-local block indices;
    the algorithm declares their block size through `indices_block_size` (or
    `SparseParams.indices_block_size`).
  - `offsets`: optional and backend-specific. RocketKV uses
    `(numGenerations + 1)` request boundaries for its flattened page
    selections. DeepSeek-V4 uses the field for secondary compressed-pool
    indices.
  - `kv_lens`, `aux_kv_cache_pool_ptr`, `max_num_ctas_per_seq_kv`: optional
    explicit runtime routing metadata (replaces side-effect mutations).
  - `threshold_scale_factor_prefill` / `threshold_scale_factor_decode`:
    optional dynamic kernel thresholds (e.g. SkipSoftmax).
  - `block_sparse_inputs`: optional `BlockSparseForwardInputs` carrying block
    geometry plus one route representation (BSR `block_indptr`/`block_indices`,
    packed `exact_block_bits` bitmask, or dense `block_table`/`block_counts`),
    optional K/V block summaries (`k_summary`, `v_summary` — arithmetic means
    over valid tokens excluding padding; do not pass V sums or pre-weight),
    and optional `kv_valid_bits` / `variable_block_sizes` for ragged tails.
- **Default**: hands through `SparseBackendForwardArgs.block_sparse_inputs` /
  `topk_indices` and calls `SparseParams.predict_sparse_attn(forward_args)`.
- **Constraint**: token-sparse MQA/GQA, page-sparse MHA/MQA/GQA, and
  block-sparse routes each have distinct layouts; match the selected kernel
  contract.

Prediction is on the critical path and can dominate latency in
low-latency scenarios. Plan for custom kernels (Triton or CUDA) rather
than relying on generic PyTorch ops.

### 3. Auxiliary memory

If the algorithm needs extra tensors beyond the main KV cache:

- **`KVCacheManagerV2` (preferred for new algorithms)**: define a
  per-layer `AttentionLayerConfig` and a `BufferConfig` for the
  auxiliary buffer; the V2 manager groups layers by lifecycle and
  coalesces buffers automatically. No C++ changes required.
- **Python-level custom manager (legacy `KVCacheManager`)**: subclass
  `KVCacheManager`, reuse `BlockManager` for the auxiliary pool, and
  override `get_cache_size_per_token` / `get_cache_bytes_per_token` so
  the runtime allocates enough GPU memory, plus
  `add_dummy_requests` / `prepare_resources` so the pool gets the right
  resources at request time. Easier to iterate; no KV cache reuse or
  disagg-serving.
- **C++ integrated manager**: extend the C++ `KVCacheManager` itself.
  Required for advanced features (KV cache reuse, disaggregated
  serving). Significantly higher implementation cost.

### 4. Registration and dispatch

- Register the new config and backend in
  `tensorrt_llm/_torch/attention/backends/sparse/registry.py`. Update executor
  wiring only when the algorithm requires behavior beyond the registry's
  generic dispatch.
- If the algorithm customizes module-layer behavior, implement and register a
  concrete `MLASparseHooks` or `AttentionSparseHooks` adapter from the
  algorithm's `module.py`.
- If your algorithm exposes new C++ parameters, plumb them through
  `cpp/tensorrt_llm/thop/attentionOp.cpp` and
  `cpp/tensorrt_llm/kernels/sparseAttentionKernels.h`.

## Kernel-level sparse attention

Kernel-level algorithms reuse the same `sparse_attention_config`
selection but bypass the prediction and memory-management hooks
entirely. Implementation lives inside the attention kernel; the only
framework wiring is:

- A new config subclass with its own `algorithm` discriminator.
- A lowered `SparseParams` object that carries the resolved kernel
  settings.
- A switch inside the attention backend, such as
  `_torch/attention/backends/trtllm.py` or an implementation under
  `_torch/attention/backends/fmha/`, that reads the lowered params and enables
  the kernel-side fast path.

Because the KV cache keeps the dense layout, the config subclass sets
`uses_dense_kv_cache = True`. The KV cache manager selection then treats the
model as a dense model: `use_kv_cache_manager_v2` selects V1 or V2, a model with
variable per-layer KV geometry always uses V2, and the dense V2 compatibility
rules apply. The algorithm still needs a branch in
`get_trtllm_sparse_attn_attention_backend`
(`_torch/attention/backends/sparse/registry.py`) that returns its attention
backend class.

Skip Softmax Attention follows this pattern — see the
[BLASST tech blog](../blogs/tech_blog/blog16_Accelerating_Long_Context_Inference_with_Skip_Softmax_Attention.md)
for the kernel-side specifics.

## Roadmap

- **Dynamic eviction in generation phase** — exploring block-level
  eviction as a compromise that keeps KV cache flexibility manageable.
- **Unified auxiliary memory management** — let custom auxiliary pools
  inherit KV-cache features (reuse, offloading) by default.
