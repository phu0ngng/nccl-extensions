# Low-Latency Lamport Combine: Small CTAs and Balanced Send (MR !417)

Follow-up to [MR401: Low-latency Lamport combine](../401-ll-combine-lamport/README.md). It changes how
the Lamport combine (`NCCL_EP_COMBINE_LSA=lamport`) is launched and how its send phase divides the work. The receive
protocol, the landing region and the round words of MR401 are untouched. The other LL combine kernels are not changed.

| Change | What | Switch |
| --- | --- | --- |
| Small CTAs | CTAs of 4 or 8 warps while the batch is small | automatic; `NCCL_EP_COMBINE_LAMPORT_CTA_WARPS` |
| Balanced send | Each destination rank's tokens split in 2 KB chunks over the CTAs of that rank | always on |
| Expert-independent grid | Grid from the SM budget, ranks and batch | automatic; `NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM` |

## Motivation

Small batches are latency-bound. At 1 token per rank only a few tens of expert channels carry any data, and the
MR401 launch gives each channel to a group of warps inside a large CTA. Two measurements on the MR401 kernel show
where the time goes.

### Setup

Pre-Mario (Vera Rubin, `sm_107`), 4 ranks on one node over NVLink, hidden 16384, top-k 16, 512 experts, BF16,
`ep_bench -a ll -L rm --zcopy`. Every run uses `EP_BENCH_HEADSYNC=1`, a cross-rank barrier before every dispatch and
combine, so ranks start each phase together and arrival skew is excluded. Timings are the kernel-only combine average
from CUPTI, median of three runs of 2000 iterations. Every point passes `ep_bench --validate`. The head-sync barrier
and the probe below are measurement tools and are not part of this change.

The probe, the Nsight data and the Pre-Mario results were taken with a grid of 512 CTAs (one per expert) in the small
shapes and the MR401 shape at 128 tokens and above. The final grid has the same warps per CTA at these batch sizes and
more CTAs (see [Launch shape](#launch-shape)).

### Where the time goes: per-CTA timestamps

A study-only instrumentation of the Lamport kernel stamped `globaltimer` at kernel entry, at the end of each warp's
send and at the end of each warp's receive, for the last 16 combines of a run, plus the SM id. Times below are
microseconds from the first CTA entering the kernel, rank 0, outlier rounds dropped. "Slowest send" is the longest time
a CTA needs to finish its sends, "last send" is the end of the send phase over all CTAs, and "receive tail" is
what remains until the last warp is done.

| Tokens | Shape | CTAs x warps | CTAs with work | Median send | Slowest send | Last send | Receive tail | Kernel body |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | MR401 | 171 x 30 | 7 | 0.90 | 6.43 | 7.07 | 2.66 | 9.68 |
| 1 | small CTAs | 512 x 4 | 4 | 0.58 | 5.70 | 5.79 | 2.48 | 8.22 |
| 1 | small CTAs + balanced | 512 x 4 | 63 | 0.51 | 1.89 | 1.98 | 2.24 | 4.22 |
| 32 | MR401 | 171 x 30 | 55 | 0.93 | 8.13 | 8.35 | 2.40 | 10.78 |
| 32 | small CTAs | 512 x 4 | 127 | 0.62 | 6.93 | 7.07 | 1.97 | 9.06 |
| 32 | small CTAs + balanced | 512 x 4 | 512 | 1.98 | 2.58 | 2.80 | 4.16 | 6.94 |
| 128 | MR401 | 171 x 30 | 171 | 10.40 | 13.22 | 13.57 | 4.11 | 17.66 |
| 128 | small CTAs + balanced | 171 x 30 | 171 | 10.11 | 13.18 | 13.49 | 3.55 | 17.04 |

- **The send phase is the imbalance.** At 32 tokens the median CTA finishes its sends in 0.93 us but the slowest takes
  8.13 us, about 9x. The CTAs with work are the CTAs whose expert channels were hit, and one channel's token (32 KB at
  this hidden size) is sent by one warp group alone. The receive tail is about 2.4 us regardless.
- **CTA start skew** (last CTA entry minus first) is 0.66 us for the MR401 shape and 0.35 to 0.37 us for small CTAs.

### Why the small CTAs are faster: Nsight Compute

`ncu` serializes a kernel that waits on its peer ranks, so only the sections that need a single replay pass could be
collected (a kernel replayed many times drifts out of step with its peers until the library's receive timeout fires on
every pass). Occupancy and SchedulerStats, rank mean, same runs as above:

| Metric | MR401, 1 token | small CTAs, 1 token | MR401, 32 tokens | small CTAs, 32 tokens |
| --- | ---: | ---: | ---: | ---: |
| Launch | 171 CTAs x 30 warps | 512 x 4 | 171 x 30 | 512 x 4 |
| CTAs that fit per SM (block limit, registers / shared memory) | 1 | 5 | 1 | 5 |
| Achieved active warps per SM | 29.97 | 5.20 | 29.98 | 9.24 |
| Achieved occupancy | 93.6% | 16.3% | 93.7% | 28.9% |
| Eligible warps per scheduler | 1.00 | 0.12 | 1.40 | 0.28 |
| Issue slots used | 43% | 11% | 60% | 26% |
| Cycles with no warp eligible | 57% | 89% | 40% | 74% |

In the MR401 shape every SM holds 30 resident warps, nearly all of them idle or polling, so the few warps that send
share the schedulers with them. Small CTAs keep 5 to 9 warps per SM, and a sending warp rarely competes for an issue
slot. This is consistent with the shorter send phase and the tighter start in the probe (5.79 against 7.07 us until
the last send ends, 1 token). It is an explanation from counters, not a proof: the stall-reason and memory sections
need several replay passes and could not be collected.

## Launch shape

MR401 launches one CTA per SM with `ceil(numExperts / numSMs)` expert groups in each, every group sending its own
expert channel with its own warps: 171 CTAs of 3 groups of 10 warps for 512 experts on 212 SMs. After the balanced
send (below) nothing in the Lamport kernel is done per expert, so `lamport_combine_shape`
(`device/ll_ep_adapter.cuh`) derives the launch from the combine SM budget (`numSMs`), the number of ranks and the
batch:

```text
ctasPerSm(w) = min(cap, 32 / w, smemLimit / (w * ringBytes + staticBytes))    // cap = 4
numCtas(w)   = align_down(numSMs * ctasPerSm(w), numRanks)                    // the same number of CTAs for every rank
w            = the first of 4, 8 with  numCtas(w) * w * 32 >= numCombinedTokens * hidden * elemBytes / 16
               otherwise 32, lowered until the send rings of one CTA fit the shared memory limit
```

- **Warps per CTA.** The smallest of 4 and 8 whose grid has a thread per 16-byte output vector; a larger batch gets
  one 32-warp CTA per SM.
- **SM budget, evenly split.** An SM holds at most 32 warps and at most `cap` CTAs. The grid is rounded down to a
  multiple of the rank count, so every destination rank owns `numCtas / numRanks` CTAs; at most `numRanks - 1` CTAs of
  the budget are left unused.
- **Shared memory.** The Lamport receive uses none, so a CTA only needs its send rings and skips the receive-group fit
  of `choose_combine_smem_config`. The resident CTAs of an SM must fit together; the host bounds them by the per-block
  opt-in limit, which is not larger than what an SM has.
- **Launch bound.** Several CTAs share an SM, so the JIT launch bound carries `minBlocksPerSm = ceil(numCtas /
  numSMs)` (`__launch_bounds__(threads, minBlocksPerSm)`) and the variant name gets a `_cps<n>` tag when it is above 1.
  The kernel needs its whole grid resident: a CTA that has finished its sends polls its peers, and a CTA that is not
  yet scheduled would never send.
- **Overrides.** `NCCL_EP_COMBINE_LAMPORT_CTA_WARPS=<n>` (1 to 32) forces the warps per CTA, 0 forces one 32-warp CTA
  per SM. `NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM=<n>` replaces the cap. Neither restores the MR401 kernel: the balanced
  send is always used.
- **What still reads the expert count.** The receive maps a top-k expert id to its source rank with the experts per
  rank (`expertId / numLocalExperts`). That is routing, not sizing: no loop bound, grid dimension or buffer of the
  Lamport combine depends on it.

Shapes at hidden 16384, BF16, 4 ranks, with the 227 KB opt-in shared memory limit. "512-CTA grid" is the grid of the
Pre-Mario measurements (512 experts):

| SMs | Tokens | 512-CTA grid | Final |
| ---: | ---: | --- | --- |
| 212 | 1 to 32 | 512 x 4 warps | 848 x 4 warps |
| 212 | 33 to 53 | 512 x 8 | 848 x 4 |
| 212 | 54 to 64 | 512 x 8 | 848 x 8 |
| 212 | 65 to 106 | 171 x 30 | 848 x 8 |
| 212 | 107 and above | 171 x 30 | 212 x 32 |
| 148 | 1 to 32 | 512 x 4 | 592 x 4 |
| 148 | 33 to 37 | 512 x 8 | 592 x 4 |
| 148 | 38 to 64 | 512 x 8 | 592 x 8 |
| 148 | 65 to 74 | 128 x 32 | 592 x 8 |
| 148 | 75 and above | 128 x 32 | 148 x 32 |

## Balanced send

The MR401 send gives each expert channel, and so each token it carries, to one group of warps. With small CTAs alone
that is one CTA and 4 warps, which is why the slowest send barely improves (6.43 to 5.70 us at 1 token). The balanced
send stops using the expert channel as the unit of work. Everything is derived from the CTA index, the number of CTAs
`numCtas` (the grid size, in CTAs, not SMs) and the number of ranks:

```text
dstRank      = ctaId * numRanks / numCtas             // destination rank r owns CTAs
                                                      //   [ceil(r*numCtas/numRanks), ceil((r+1)*numCtas/numRanks))
numRankCtas  = size of that block
worker       = warpId * numRankCtas + (ctaId - blockBegin)    // warp-major: neighbours fall in different CTAs
numWorkers   = numRankCtas * numWarps
kChunks      = hiddenBytes / 2 KB                     // 16 chunks per token at hidden 16384, BF16
numItems     = numRecvTokens(dstRank) * kChunks       // numRecvTokens = srcInfo[dstRank]
item e       = chunk (e % kChunks) of received token (e / kChunks), taken by worker (e % numWorkers)
```

A worker walks items `worker, worker + numWorkers, ...`, loads each 2 KB chunk by TMA into its stage ring and stores it
into the same slot as before, `(tokenIdx * topk + j) * slotBytes + chunk * 2 KB`, over NVLink. Slots, sentinels, the
round gate and the receive are those of MR401. Every worker gets `ceil(numItems / numWorkers)` or one chunk fewer,
whatever the expert distribution, and when there are fewer items than workers they fall in different CTAs.

Check against the probe at 4 ranks: at 1 token a rank returns about one token to each destination, 16 chunks, so 16
workers per destination are busy, one in each of 16 CTAs, 64 CTAs in total. The probe shows 63 to 64 CTAs with work. At
32 tokens there are 512 chunks per destination and 512 workers per destination, one chunk each, and all 512 CTAs are
busy.

- **Chunk size.** A chunk is one stage of the existing send ring (32 lanes x the send unroll x 16 bytes, 2 KB at an
  unroll of 4), so it reuses the staging buffer as is. Other sizes are not evaluated here.
- **Constraint.** `numCtas >= numRanks`, so that every rank has a block of CTAs. The host returns
  `ncclInvalidArgument` otherwise.
- **Effect.** The slowest send drops from 6.43 to 1.89 us at 1 token and from 8.13 to 2.58 us at 32 tokens (median
  CTA 0.93 to 1.98 us, so the spread falls from about 9x to 1.3x), and the end of the send phase from 7.07 to 1.98 us
  and from 8.35 to 2.80 us.
- **Cost.** More data is in flight at the end of the send, so the receive tail grows at 32 tokens (2.40 to 4.16 us).
  It is the largest part of what is left of the kernel at 32 tokens.
- **Large batches.** With one 32-warp CTA per SM the balanced send still applies, and the saving is small (see below).

## Results

### Small CTAs and balanced send (Pre-Mario, 512-CTA grid)

Kernel-only combine average in microseconds, Pre-Mario, hidden 16384, top-k 16, 512 experts, head-sync on, median of
three runs of 2000 iterations, all validated. "Small" is small CTAs alone, "Balanced" is small CTAs plus the balanced
send. Change is against MR401 (main).

| Ranks | Tokens | MR401 (us) | Small (us) | Balanced (us) | Small (change) | Balanced (change) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 12.28 | 10.61 | 6.96 | -13.6% | -43.3% |
| 4 | 4 | 12.81 | 11.25 | 7.06 | -12.2% | -44.9% |
| 4 | 16 | 13.21 | 11.60 | 8.07 | -12.2% | -38.9% |
| 4 | 32 | 13.49 | 11.81 | 9.90 | -12.5% | -26.6% |
| 4 | 64 | 14.35 | 13.14 | 13.00 | -8.4% | -9.4% |
| 4 | 128 | 20.85 | 20.84 | 20.46 | 0.0% | -1.9% |
| 4 | 256 | 35.36 | 35.40 | 34.53 | +0.1% | -2.3% |
| 4 | 1024 | 124.48 | 124.49 | 116.34 | 0.0% | -6.5% |
| 8 | 1 | 14.31 | 13.01 | 7.69 | -9.1% | -46.3% |
| 8 | 4 | 15.13 | 11.85 | 8.06 | -21.7% | -46.7% |
| 8 | 16 | 14.74 | 12.59 | 10.59 | -14.6% | -28.2% |
| 8 | 32 | 15.00 | 13.58 | 13.62 | -9.5% | -9.2% |
| 8 | 64 | 20.57 | 19.53 | 19.71 | -5.1% | -4.2% |
| 8 | 128 | 34.54 | 34.55 | 34.31 | 0.0% | -0.7% |
| 16 | 1 | 14.44 | 12.35 | 8.56 | -14.5% | -40.7% |
| 16 | 16 | 15.93 | 13.50 | 13.28 | -15.3% | -16.6% |
| 16 | 32 | 19.29 | 17.88 | 17.90 | -7.3% | -7.2% |
| 16 | 128 | 50.17 | 50.23 | 50.10 | +0.1% | -0.1% |
| 32 | 1 | 14.71 | 12.78 | 9.05 | -13.1% | -38.5% |
| 32 | 16 | 17.14 | 15.04 | 15.18 | -12.3% | -11.4% |
| 32 | 32 | 22.48 | 21.13 | 21.07 | -6.0% | -6.3% |

- **Balanced is never slower than MR401** at any point measured (EP4 to EP32, 1 to 128 tokens, and to 1024 tokens at
  EP4); the worst is -0.1%. The gain of the balanced send over small CTAs alone is large at small batches and gone by
  about 16 tokens at EP16 and EP32 and 32 tokens at EP8.
- **The same shape of gain as the MR:** at EP8 the change is -46% at 1 token (MR: -47%), -28% at 16 (-28%), -9% at 32
  (-9%) and neutral at 128, on a different GPU.
- **Against the other combines.** At every point above Lamport is faster than 2-sided and than the 1-sided combine
  (forced, with `NCCL_EP_COMBINE_LSA_1SIDED_THRESH=0`) up to 256 tokens. At EP4 the 1-sided combine is within 2% of the
  balanced Lamport at 1024 tokens (113.86 against 116.34 us).

### Expert-independent grid (GB200)

The final grid against the 512-CTA grid, both with the balanced send: GB200 (Polyphe, 148 SMs), eager mode, same
workload and method as above, all validated. The last column lowers the cap to 3 CTAs per SM
(`NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM=3`).

| Ranks | Tokens | 512-CTA grid (us) | Final (us) | Change | Final, cap 3 (us) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 7.04 | 6.85 | -2.7% | 7.02 |
| 4 | 32 | 11.81 | 11.82 | +0.1% | 11.85 |
| 4 | 64 | 17.12 | 17.41 | +1.7% | 17.11 |
| 4 | 128 | 28.55 | 28.68 | +0.5% | 28.68 |
| 8 | 1 | 8.06 | 8.11 | +0.6% | 8.08 |
| 8 | 32 | 17.97 | 18.12 | +0.8% | 18.34 |
| 8 | 64 | 28.51 | 28.53 | +0.1% | 28.47 |
| 8 | 128 | 51.13 | 51.33 | +0.4% | 51.30 |
| 32 | 1 | 9.45 | 9.45 | 0.0% | 9.47 |
| 32 | 32 | 29.46 | 29.23 | -0.8% | 30.08 |
| 32 | 64 | 54.65 | 51.43 | -5.9% | 50.95 |
| 32 | 128 | 96.00 | 95.98 | 0.0% | 95.98 |

- **The final grid is within 2% of the 512-CTA grid** at every point, and 5.9% faster at EP32 with 64 tokens.
- **Where it is slower it has more CTAs** of the same size (592 against 512 at EP4 and EP8, 148 and 144 against 128 at
  128 tokens); the largest cost is 0.29 us. At EP32 with 128 tokens both grids are 128 CTAs of 32 warps and the times
  are equal.
- **Cap of 4 against 3.** With 3 CTAs per SM the 4-warp grid no longer covers 32 tokens, and the 8-warp grid that
  replaces it is 1 to 3% slower at EP8 and EP32. The cap of 4 is kept.

## Limitations

- **Grid size.** The Lamport combine requires a CTA per rank: up to `numSMs` ranks with one CTA per SM, and up to
  `numSMs * ctasPerSm` in the small shapes. EP above 64 has not been run.
- **Residency.** The whole grid must be co-resident (see Launch shape). The launch bound guarantees it by registers and
  threads, and the host bounds the shared memory of an SM's CTAs.
- **Overlap with other kernels.** `ep_bench` times the combine alone. Small CTAs touch every SM with a few warps each;
  the effect on a combine that overlaps compute is not measured.
- **Receive tail.** The balanced send moves work into the receive at 32 tokens (2.40 to 4.16 us).
- **Measurement.** The Pre-Mario numbers (probe, Nsight, results) use the 512-CTA grid. The final grid is measured on
  GB200 only, at EP4, EP8 and EP32 and 1 to 128 tokens; its 212-SM shapes (848 CTAs) are not measured. The large-token
  (above 256 tokens, except EP4) and EP64 points are not in this document.
- **Nsight Compute.** Only single-pass sections could be collected (above).

## Validation

`ep_bench --validate` passes for the Lamport combine at every point of both result tables. The 2-sided and 1-sided
combines were validated the same way for the comparison on Pre-Mario.

## Further work

- Measure the final grid on a 212-SM GPU and tune it: the best (CTAs per SM, warps per CTA) over the batch size, the SM
  count and the rank count, with `NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM` and `NCCL_EP_COMBINE_LAMPORT_CTA_WARPS`.
- Re-evaluate the warps rule (4 or 8) against forced 16 and 32 warps at 64 to 256 tokens, and the 2 KB chunk size.
- Collect the large-token (up to 8192 tokens per rank) and EP64 points, and a multi-pass Nsight analysis of the stall
  reasons with the receive timeout raised.
- Measure the combine overlapped with compute.
