# LL CFT dispatch: the compact counted kernel

An LSA-CFT dispatch kernel for small batches, used by default for groups of
up to 64 tokens per rank (`NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS`). Against the
default store path it is
15 to 33 % faster at one token per rank, 3 to 11 % faster at 32 and
level to 7 % faster at 64, at 8 and 16 ranks, for a 16 K NVFP4 top-16 shape,
BF16 and DeepSeek V4-Pro. It takes any top-k up to 16 and every payload form of the LSA-CFT
kernel. The choice is made for the whole group: every rank runs the compact
kernel when the threshold covers the per-rank capacity.

CFT stays opt-in; nothing changes with `NCCL_EP_LL_CFT` unset. The base
design (LSA rank-major CFT kernel, completion protocol, zero-copy output
binding) is [MR298](../298-ll-cft-lsa-dispatch/README.md).

## What is selected when

Everything is decided per dispatch call from the group and handle settings,
never from one rank's token count, so every rank of a dispatch runs the same
kernel. There is no new public API.

| Condition | Kernel |
|---|---|
| CFT off (default) | store path, unchanged |
| CFT on, compact shape, zero-copy output, capacity (`max_tokens_per_rank`) <= `NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS` and <= 4096 | compact counted kernel on every rank |
| CFT on, anything else the LSA-CFT kernel takes | general LSA-CFT kernel |

Compact shape (`ll_lsa_cft_compact_shape` in `device/ll_ep_adapter.cuh`), on
sm_100, sm_103 and sm_107:

| Property | Rule |
|---|---|
| Top-k | 1 to 16 |
| Ranks | up to 512 (one LSA team) |
| Experts | a multiple of the rank count |
| Payload | every form the LSA-CFT kernel takes: unquantized BF16/FP16 and forwarded scales (token and scale rows of a multiple of 16 bytes), any hidden size |

## Threshold

`NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS` defaults to 64: up to that size the
compact kernel is ahead of the store path and of the general kernel on every
measured shape (see Results). A value at or above the group capacity selects
the compact kernel on every rank, whatever each rank's own token count; ranks
with fewer tokens than the capacity are fine. A value of 0 keeps every rank
on the general kernel. The measurements below use 256 with a capacity equal
to the batch. Each kernel therefore receives only
its own form:

| | General kernel | Compact kernel |
|---|---|---|
| Routing header | 64, 80 and 144 bytes at top-6, 8 and 16 | 48, 64 and 112 bytes at top-6, 8 and 16, IDs and weights in separate planes |
| Completion | count published after the last payload completion | counted bytes; count published right after routing |

Main's general kernel used counted sends for sources of at most 128 tokens.
Counted sends now belong to the compact kernel only (the general kernel
always uses ordinary puts with late count publication since the previous
change of this series).

## Compact counted kernel

The general kernel is built for throughput: a fixed grid, several tokens per
CTA, per-destination token masks and prefix scans, a header batch, and counts
published after the last payload completion. At a handful of tokens that
fixed work is most of the dispatch time. The compact kernel removes it.

**Launch.** One 8-warp CTA per local token. The grid does not depend on the
dispatch SM budget.

**Send.** Each token CTA:

1. Warp 0 stages the payload (TMA), loads the token's routing row and
   reserves one slot at each destination rank. Grids of one to four tokens
   use deterministic slots instead of an atomic reservation.
2. Warp 0 builds the compact routing header (token id, uint16 expert ids,
   FP32 weights) and writes the self row of the output metadata.
3. The CTA that finishes routing last publishes the counts of the source
   before it issues its own puts; a one-token launch hands the publication
   to its last warp. The clear of the next bank's signal words is ordered
   before the count words at system scope: a peer may store its count of
   the next dispatch as soon as it has seen this one's, as on the store
   path. The clearing warps of every CTA issue that release and warp 0 joins
   them before the election; the publisher has its payload load outstanding
   and issues no fence, because a fence there waits for the load (about
   3 us). The one-token publishing warp and the control CTA of an empty
   source fence after they have joined their clearing warps.
4. Warp 0 issues the remote traffic as counted puts: header, token row and
   scale row. Token and scale rows go straight into the destination's
   output windows.
5. Warp 1 writes the self copy with a TMA store.
6. The other warps clear the next bank's signal words and receive.

Shared memory is one stage tile; transport state and the top-k packed
`(rank, slot)` words live in the tile's header padding. The kernel has no
static routing state.

**Receive.** One receive lane per source rank. It reads the source's count
word. For a compact source it waits until the cumulative counted-byte counter
reaches the previous target plus `tokens * message bytes`, acquires, and
writes the ID and weight rows from the compact headers. A warp writes one
row per iteration below 32 local tokens, four rows from 32 and eight rows
from 64 (top-k up to 8; fewer above).

**Unused rows.** The output contract is unchanged: every ID row at or beyond
a source's count is `-1` up to the group capacity. The general kernel writes
`-1` over every ID row in its send phase; the compact kernel has no such
pass, so the first receive warp of each source writes `-1` over that
source's unused rows after its count arrives. With one CTA per token, a
one-token dispatch on a capacity-4096 handle spends most of its time on that
fill (15 us); the tables below use a capacity equal to the batch.

**Empty source.** A rank with zero tokens still receives. It runs one control
CTA that publishes zero counts and performs the same receive.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `NCCL_EP_LL_CFT` | 0 | CFT dispatch (unchanged) |
| `NCCL_EP_LL_CFT_LSA` | 1 | LSA-CFT kernel (unchanged) |
| `NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS` | 64 (was 128) | largest group capacity (tokens per rank) that uses the compact counted kernel; 0 = off. Use the same value on every rank |

## Results

polyphe, GB200, one NVL72 rack (one LSA team): 8 ranks on two nodes and 16
ranks on four. Zero-copy output, capacity equal to the batch, random routing
(`--disable-token-dropping` only removes the `-1` entries, as on main),
dispatch only, 20 warm-up and 200 timed dispatches.

Values are the time of the dispatch kernel in microseconds: the per-kernel
CUPTI duration, mean over ranks, median of three runs. Every run passed
`--validate`.

| Column | Setting |
|---|---|
| store | default path (`NCCL_EP_LL_CFT` unset), main's library |
| main CFT | `NCCL_EP_LL_CFT=1` with main's library (unquantized tokens only) |
| general | `NCCL_EP_LL_CFT=1` |
| compact | `NCCL_EP_LL_CFT=1 NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS=256` |

The numbers come from a measurement copy of `ep_bench` that is not part of
this change; the `ep_bench` in the tree is main's. The copy starts all ranks
of a dispatch together, replays the warm-ups and the timed dispatches in one
CUDA graph and takes the kernel time from CUPTI under that graph. Without
the start barrier the times include the start skew between ranks.

Command for the 16 K NVFP4 shape, `T` tokens per rank (flags of main's
`ep_bench`):

```
ep_bench --algorithm ll --layout rm --hidden 16384 --tokens T --experts 512 --top-k 16 \
    --disable-token-dropping --topk-idx-int32 --expert-id-kind global --datatype bf16 \
    --dispatch-quantization scales-forward --scales-forward-token-dtype fp4x2 \
    --scales-forward-scale-dtype uint8 --zcopy --cuda-graph --dispatch-only \
    --dispatch-num-sms 152 --warmup 20 --iters 200 --validate
```

**16 K NVFP4**: hidden 16384 as packed FP4 with uint8 scales per 16 values
(9 KB per token), top-16, 512 experts.

| Tokens per rank | 8 ranks: store | general | compact | 16 ranks: store | general | compact |
|---|---|---|---|---|---|---|
| 1 | 11.67 | 13.92 | 7.77 | 12.43 | 15.57 | 10.59 |
| 8 | 11.81 | 13.83 | 11.35 | 12.58 | 15.53 | 12.32 |
| 16 | 12.01 | 13.91 | 12.19 | 13.31 | 15.88 | 12.61 |
| 32 | 13.37 | 14.62 | 12.97 | 15.59 | 19.16 | 13.85 |
| 64 | 16.09 | 17.58 | 16.12 | 19.99 | 22.65 | 20.05 |
| 128 | 21.57 | 23.66 | 24.65 | 28.55 | 31.38 | 31.80 |
| 256 | 32.67 | 34.86 | 40.88 | 46.07 | 49.62 | 55.43 |

**BF16**: hidden 7168 (14 KB per token), top-8, 384 experts.

| Tokens per rank | 8 ranks: store | main CFT | general | compact | 16 ranks: store | main CFT | general | compact |
|---|---|---|---|---|---|---|---|---|
| 1 | 11.34 | 13.54 | 13.09 | 7.70 | 11.73 | 14.72 | 14.30 | 9.63 |
| 8 | 11.47 | 16.34 | 13.28 | 11.33 | 12.07 | 18.03 | 14.75 | 11.21 |
| 16 | 11.71 | 16.20 | 13.44 | 12.18 | 12.66 | 17.49 | 14.27 | 11.55 |
| 32 | 13.37 | 17.62 | 14.12 | 12.62 | 14.61 | 18.23 | 17.02 | 13.48 |
| 64 | 16.44 | 19.38 | 17.80 | 15.36 | 18.95 | 21.87 | 21.19 | 18.33 |
| 128 | 22.80 | 24.74 | 24.22 | 24.40 | 27.64 | 30.48 | 29.66 | 29.01 |
| 256 | 36.02 | 39.13 | 37.90 | 40.58 | 44.14 | 48.83 | 47.22 | 49.97 |

**DeepSeek V4-Pro**: MXFP8, hidden 7168 (7.2 KB per token), top-6, 384
experts.

| Tokens per rank | 8 ranks: store | general | compact | 16 ranks: store | general | compact |
|---|---|---|---|---|---|---|
| 1 | 10.80 | 12.64 | 7.28 | 10.85 | 13.54 | 9.03 |
| 8 | 10.90 | 13.00 | 10.41 | 11.07 | 13.54 | 10.63 |
| 16 | 11.09 | 13.06 | 11.00 | 11.44 | 13.62 | 10.84 |
| 32 | 11.67 | 13.02 | 10.82 | 12.28 | 14.71 | 11.16 |
| 64 | 13.12 | 14.10 | 12.35 | 14.07 | 15.98 | 13.42 |
| 128 | 16.09 | 16.91 | 16.70 | 18.08 | 19.82 | 17.54 |
| 256 | 21.60 | 23.12 | 23.92 | 24.95 | 27.66 | 27.08 |
Against the store path the compact kernel is 15 to 33 % faster at one token,
1 to 7 % faster at 8, 3 to 11 % faster at 32 and level to 7 % faster at 64.
At 128 and 256 tokens it is between 25 % slower and 3 % faster. Against the
general kernel it is between 2.3 us ahead and 6.0 us behind there, and the
threshold alone does not hand such batches to the general kernel.

The general kernel is 5 to 25 % slower than the store path, so CFT with the
threshold at 0 does not pay at these sizes. For unquantized BF16 it is
2 to 20 % faster than main's CFT kernel.

## Validation

All of the following ran on this change on top of main `97495c2a`, unless noted.

- **Default threshold** (the variable unset, 64), 8 ranks: 19 of 19 cases of
  the regression below, the compact kernel on every rank up to a capacity
  of 64 and the general kernel above it; 62 of 62 `ep_bench --validate`
  runs from 1 to 4096 tokens per rank with zero-copy and staged output.
- **8-rank MPI regression** `test_ll_cft_recv_tail` (counts, payload,
  scales, IDs, weights, unused-row contract, routing updates, graph replays,
  canaries around every output). Per step the ranks carry R, 1, 0, R-1 and 2
  tokens, rotated from step to step. 55 of 55 cases pass: the compact kernel
  on every rank with capacities 33 to 4096 (one-, two- and zero-token ranks
  next to full ones), the general kernel on every rank with the threshold
  unset, 0 and below the capacity; top-k 1 to 16, hidden up to 16384, FP8
  with FP32 scales per 128, MXFP8, NVFP4 and BF16; BF16 routing weights.
- The same regression at **16 ranks**: 13 of 13 cases.
- The same regression above one rack, as one LSA team: at **128 ranks** (32
  nodes in 8 racks) 8 of 8 cases, seven with the compact kernel on every rank
  (capacities 64 to 4096; V3, V4-Pro, 16 K NVFP4 and BF16 shapes); at **256
  ranks** (64 nodes in 8 racks) 6 of 6 cases with 512 experts, four with the
  compact kernel on every rank.
  Both ran before the rebase onto main `97495c2a`, with explicit
  thresholds.
- **gtest suites** and the **compile-only instantiation matrix**
  `test_cft_dispatch_instantiations` pass; the matrix includes compact
  variants for 128 and 512 ranks.
- **With main's `ep_bench`** (the one in the tree): store, general and
  compact on NVFP4, MXFP8 and BF16 at 1, 32 and 256 tokens per rank, 22 of
  22 runs pass `--validate`.
- Not run with this change: teams of more than 256 ranks (the compact
  variants for 512 ranks are compiled only) and split SEND/RECV launches.

## Limits

- The default threshold of 64 covers groups with a capacity of up to 64
  tokens per rank. With CFT on and a larger capacity, or the threshold at 0,
  the general kernel runs. It is slower than the store path at these sizes.
- There is no bound on the send volume: with the threshold above its
  crossover, large batches of large rows are slower on the compact kernel
  than on the general one (see Results).
- A capacity above the threshold keeps every rank on the general kernel,
  even for a dispatch whose ranks all carry few tokens.
- A rank with a few tokens next to a much larger peer receives that peer's
  rows with its own few receive warps, and a large capacity leaves a long
  unused-row fill to them as well.
- The compact launch is specialized at compile time on values that follow the
  token count (exact grids of one to four tokens, rows per receive warp), so
  the first dispatch of a
  new batch-size class compiles a kernel variant on the dispatch path. The
  variants are cached afterwards.
- Zero-copy token and forwarded-scale outputs are bound from their allocation
  bases into one reserved endpoint range, so they have to be separate
  allocations.
- Top-k above 16 and expert counts that are not a multiple of the rank count
  always use the general kernel.
- In-kernel quantization (`NCCL_EP_DISP_QUANT_DS_FP8E3M4`) is not a CFT
  recipe.
- A CFT group still rejects zero-copy output for shapes the LSA-CFT kernel
  cannot take (partial tiles, forwarded rows that are not multiples of 16 bytes). Five
  `test_zero_copy` cases with 16-element rows therefore fail when that suite
  is run with `NCCL_EP_LL_CFT=1`, on main and with this change alike.
- The compile-only instantiation matrix and the 8-rank MPI regression are
  not wired into CI; the commands are in the file headers.
