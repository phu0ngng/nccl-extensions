# HT EM Pull Dispatch + Push Combine Across LSA Teams (MR !397)

Follows [HT EM pull dispatch + push combine](../ht-em-pull-push/README.md),
which covers one LSA team. This document covers an EP group that spans
several LSA teams joined by RDMA (InfiniBand through GIN). It assumes only
the HT expert-major (EM) dispatch and combine API; the terms below are all
it uses.

## Terms

| Term | Meaning |
| :-- | :-- |
| LSA team | Ranks with NVLink load/store access to each other's memory. Here one node: by default on H100, and on GB300 NVL72 with `NCCL_MNNVL_CLIQUE_ID` set per node. `T` teams of `n` ranks each. |
| LSA rank | A rank's index inside its team, `0 .. n-1`. |
| Rail peer | The rank with the same LSA rank in another team (`ncclTeamRail`). Every byte between teams moves between rail peers. |
| Remote slot | Index `0 .. T-2` of another team as seen from this team (`rdma_remote_slot`). Per-team buffers have one entry per remote slot. |
| Chunk | `NCCL_EP_TOKENS_PER_CHUNK` consecutive tokens of one source rank, the unit of every RDMA signal, flag and counter. |
| Round | One dispatch or combine call. A round counter tells this call's flags from the last one's. |
| Pull/push | `HtEmMode::kPullPush` (`NCCL_EP_HT_PULL_PUSH=1`): the dispatch pulls rows over NVLink, the combine pushes them. |
| EM local-permute | `HtEmMode::kLocalPermute`, the other EM flow. It already runs across teams, with a permute kernel after dispatch and an unpermute kernel before combine. |
| Push/pull | Every other HT (high-throughput) flow, EM local-permute included. Its RDMA senders (`dispatch_N2N_warp`, the combine N2N sender) are what this design reuses. N2N: node to node, the RDMA leg. |
| GIN put / signal | GIN is the GPU-initiated network API. A put is a one-sided RDMA write, a signal a remote counter bump. A signal on the same context and peer lands after the puts before it. |
| Staging | `expert_input_token`: where the combine push writes partial rows over NVLink. |
| RED | `combine_gin_RED_tokens` at the rail peer: one team-reduced row per remote-source token, the source of the combine RDMA put. |
| Returned rows | `combine_gin_G2S_tokens` at the source: the rows the rail peers put back (G2S: GIN to staging). |
| Head / tail sync | Team-wide grid barriers at kernel start and end. After the tail barrier no teammate still reads this rank's buffers. |
| `CombineEpilogue` | The kernel after the combine (`combine_reduce`) that sums the staging rows and returned rows into the output. |

## Why

Pull/push used to require one LSA team: group creation rejected more than
one team (`rdma_team_size > 1`). A group spanning NVLink domains had to use
EM local-permute, which runs `local_permute_dup` after dispatch and
`local_permute_reduce` before combine on every call. Pull/push fuses both
into its kernels. This design keeps that saving across teams.

```text
EM local-permute:  dispatch -> permute -> [experts] -> unpermute -> combine
pull/push:         dispatch (+permute) -> [experts] -> combine (+unpermute)
                   -> CombineEpilogue
```

Requirements:
- Across teams, the dispatch kernel and the combine kernel each take at most
  1.03x the EM local-permute kernel (32 SMs, kernel alone).
- Reuse the push/pull path's RDMA machinery: the dispatch N2N send warp,
  GIN contexts, signals, the RDMA guard and the landing buffers. No new
  transport.
- EM local-permute, single-team pull/push and the flat layout keep their
  behavior.

**Source:** `nccl_ep/device/ht_ep.cuh` (`pull_rdma_roles`, `dispatch_pull`,
`pull_landed_slots`, `combine_push`, `combine_push_rdma_roles`,
`combine_push_n2n_inter_warp`, and `combine_reduce`, the kernel of
`CombineEpilogue`), `ht_ep_adapter.cuh` (`pull_rdma_send_blocks`,
`PullRemoteLanding`, `CombineRemoteRows`), `ht/ht_gin_signal_layout.cuh`
(`pull_rdma_token_ordered_tail`, `gin_dispatch_next_chunk`),
`jit/ht_dispatch_jit.cuh`, `jit/ht_combine_jit.cuh`, `nccl_ep/nccl_ep.cc`
(`setup_pull_landing`, group checks, GIN sizing).

## Topology: only rail peers cross teams

```text
  team A (NVLink)                   team B (NVLink)
  +---------------------+           +---------------------+
  | A0  A1  A2 ... An-1 |  <-GIN->  | B0  B1  B2 ... Bn-1 |
  +---------------------+           +---------------------+
  rail i: Ai and Bi are rail peers (same LSA rank), joined by GIN
```

A token on `A1` with an expert on `B3` crosses InfiniBand once, to the
rail peer, then NVLink inside team B. The combine returns it the same way
in reverse:

```text
dispatch:  A1 --GIN put--> B1 landing buffer --NVLink pull--> B3 expert slot
combine:   B3 --NVLink push--> B1 staging --reduce--> B1 RED
              --GIN put--> A1 returned rows --CombineEpilogue--> A1 output
```

A token routed to several ranks of team B crosses once: `B1` receives one
copy and every rank of team B pulls from it. On the way back, `B1` sums the
team's partials first, so one row per token and team crosses again.

Both directions use GIN put plus a per-chunk signal on the same context. A
GIN get has no remote signal, and a combine row exists only once the rail
peer has reduced it, so neither leg pulls over RDMA. Rows between ranks of
the same team (`A1 -> A3`) take the single-team path unchanged.

## Dispatch

### Warp roles

One cooperative kernel (`dispatch_pull`). Every block launches the same
warps; the send and wait warps act only in the first `SEND_BLOCKS` blocks:

```text
block b <  SEND_BLOCKS:  | pull warps ........ | pad | send warps | wait |
block b >= SEND_BLOCKS:  | pull warps ........ | pad | (send and wait warps exit at once) |
                                                       \__ pull_rdma_roles __/
```

`pad` is one warp that zero-fills the padding rows of each expert's slots,
as in one team.

- **Send warps** (`NCCL_EP_HT_DISPATCH_N2N_WARPS` per block, one *send
  channel* each) reuse `dispatch_N2N_warp` and put rows to the rail peers.
- **Wait warp** (one in each of the first `SEND_BLOCKS` blocks) turns the
  signals that arrive here into landing flags for the team. The wait warp
  of block `b` waits, in send order, for the chunks that send block `b` of
  each rail peer sends.
- **Pull warps** copy rows over NVLink into this rank's expert-major slots.

### Steps

`s` is a source rank in team A, `r` its rail peer in team B, and `e` any
rank of team B (`r` included).

```text
                 source s            rail peer r            rank e
                 team A              team B                 team B
                    |                    |                     |
  [1] send          |--GIN put rows----->| landing buffer      |
                    |--GIN signal c----->|                     |
  [2] wait          |                    | signal c arrived:   |
                    |                    | flag[A,c] = round   |
  [3] pull own      |                    |                     | own-team rows
                    |                    |                     | (NVLink)
  [4] pull landed   |                    |<---poll flag[A,c]---|
                    |                    |<---pull rows--------| into expert-
                    |                    |    (NVLink)         | major slots
```

1. **Send.** `s` puts each token once per remote team that needs it, into
   `r`'s landing buffer (layout below). A run of consecutive routed tokens
   inside an aligned group of 32 goes out as one put per row kind. The
   puts are aggregated (`ncclGinOptFlagsAggregateRequests`); the chunk
   signal is a plain op on the same context, so it rings the doorbell.
2. **Wait.** `r`'s wait warp waits for chunk `c`'s signal from team A, then
   stores the round number into the landing flag `[A, c]` in its own
   memory.
3. **Pull own-team rows**, as in one team, rotated by LSA rank
   (`pull_slot_range`).
4. **Pull landed rows.** Each pull warp polls the flag of the chunk that
   holds its row, in the memory of the teammate that received it, then
   copies the row over NVLink into its expert-major slot. The local permute
   is fused here: the row goes straight to its final slot.

A signaled forward dispatch places rows differently in steps 3 and 4: each
pulled row takes its expert's next row, so an expert's rows fill its tiles
in pull order, which can change from call to call. The dispatch rewrites
the handle's routing map to match, and the combine and backward follow it.

### Landing buffer and flags

Each rank's landing buffer has one entry per remote slot. Rows are indexed
by source token, so `s`'s token `t` always lands at row `t`, whatever its
routing:

```text
landing buffer of r (team B), T = 3 teams: remote slots for A and C

  slot 0 (team A):  token rows   [t = 0 .. max_tokens-1]   hidden bytes each
                    weight rows  [t = 0 .. max_tokens-1]   num_topk floats each (forward only)
                    scale rows   [t = 0 .. max_tokens-1]   scale bytes each (MXFP8)
  slot 1 (team C):  same three regions

landing flags of r:  [remote slot][chunk]   uint64, value = round
```

The source writes only the rows of routed tokens; the pull side reads only
those. The flag of chunk `c` covers tokens `[c * C, (c + 1) * C)` of `C`
tokens per chunk. A pull warp keeps the last flag it saw, so a run of rows
in one chunk polls once (`wait_landing`).

### Pull passes over landed rows

The rows this rank receives from each remote rank are sorted by source
token. With `W` pull warps in the grid, pass `j` takes rows
`[j * W, (j + 1) * W)` of every remote rank (`pull_landed_slots`), so early
passes need only early landing waves. `pull_slot_range` gives each warp one
contiguous run of the pass, rotated by LSA rank, so a run usually polls one
chunk flag.

```text
W = 4 pull warps, remote ranks R0 and R1
  pass 0:  R0 rows 0-3, R1 rows 0-3
           warp 0: R0 0,1   warp 1: R0 2,3   warp 2: R1 0,1   warp 3: R1 2,3
  pass 1:  R0 rows 4-7, R1 rows 4-7, same split
```

### Landing waves

A send channel walks its chunks in order: channel `k` of `K` sends chunks
`k, k + K, k + 2K, ...`. Only the first `SEND_BLOCKS` blocks send, so each
channel carries about four chunks (`kPullRdmaChunksPerChannel`) and the
rows land in about four waves. The pull of each wave overlaps the next
send. Sending from every block would put every chunk in flight at once and
land them all late. Without the token-ordered tail (below):

```text
time ->        wave 1        wave 2        wave 3        wave 4
send   ch 0:   c0            c4            c8            c12
       ch 1:   c1            c5            c9            c13
       ch 2:   c2            c6            c10           c14
       ch 3:   c3            c7            c11           c15
pull:                 pull wave 1   pull wave 2   pull wave 3   pull wave 4
```

**Token-ordered tail.** When the chunks fill whole rounds of the channels
(`pull_rdma_token_ordered_tail`: whole rounds, at least two and fewer than
`NCCL_EP_HT_DISPATCH_GIN_WINDOW`, and a channel count divisible by 4), the
last round goes out in two steps
(`gin_dispatch_next_chunk`). Step 1: its first three quarters, one chunk
per channel on the first three quarters of the channels. Step 2: its last
quarter, on the channels of the third quarter. Each step has fewer chunks
in flight, so it lands sooner, and the pull of step 1 overlaps step 2.
With `K = 8` channels and last-round chunks `t0 .. t7`:

```text
channel:      0    1    2    3    4    5    6    7
step 1:       t0   t1   t2   t3   t4   t5   -    -
step 2:                           t6   t7
```

Channels 4 and 5 carry one more chunk and channels 6 and 7 one fewer, so
each channel's signal ids and the GIN queue depth count one more.

Each launch picks `SEND_BLOCKS` from its dispatch block count. Group
creation applies the same formula to the smaller of the forward and
backward dispatch budgets, to size the signals and `ginQueueDepth`:

```text
SEND_BLOCKS        = min(ceil(max_chunks / (4 * send_warps)), dispatch_blocks)
chunks_per_channel = ceil(max_chunks / (SEND_BLOCKS * send_warps))
                     (+ 1 with the token-ordered tail)
ginQueueDepth      = min(chunks_per_channel, NCCL_EP_HT_DISPATCH_GIN_WINDOW)
                     * (3 * tokens_per_chunk + 1)

max_chunks = max_tokens_per_rank / tokens_per_chunk
send_warps = NCCL_EP_HT_DISPATCH_N2N_WARPS
3 * tokens_per_chunk + 1: up to 3 puts per token (token, weight and scale
                          rows) plus the chunk signal
```

## Combine

### Warp roles

One cooperative kernel (`combine_push`), then `CombineEpilogue`. Across
teams every block adds 8 reducer warps and one RDMA warp to its push warps:

```text
combine block:  | push warps ............. | 8 reducer warps | RDMA |
                                            \__ combine_push_rdma_roles _/
```

- **Push warps** sum each token's local expert copies and send the partial
  row by NVLink to where it is reduced.
- **Reducer warps** sum the team's partials of a chunk of remote-source
  tokens into RED.
- **RDMA warp** (`combine_push_n2n_inter_warp`) puts RED rows back to the
  source ranks and waits for the rows returned to this rank.

### Steps

Expert rank `e` in team B holds `K` expert copies of a token of source `s`
in team A. `r` is `s`'s rail peer in team B.

```text
                 rank e              rail peer r            source s
                 team B              team B                 team A
                    |                    |                     |
  [1] push          | sum K local        |                     |
                    | copies             |                     |
                    |--row (NVLink)----->| staging             |
                    |--counter[A,c]+1--->|                     |
  [2] reduce        |                    | count reached:      |
                    |                    | sum rows -> RED     |
  [3] RDMA          |                    |--GIN put RED rows-->| returned rows
                    |                    |--GIN signal c------>|
  [4] final sum     |                    |                     | CombineEpilogue
```

1. **Push.** `e`'s push warps reduce the `K` local copies, remote-source
   rows first. Each such row goes by TMA store over NVLink to `r`'s staging
   (layout below). Once the store completes, lane 0 adds 1 to `r`'s arrival
   counter of `[A, c]`. Own-team rows go straight to their source's
   staging, as in one team. A chunk-major return (below) stores rows
   directly instead and counts them in batches of 1 to 32 rows per warp,
   unless `NCCL_EP_HT_COMBINE_PUSH_STORE` keeps the TMA store.
2. **Reduce.** `r`'s reducer warps wait until a chunk's counter reaches the
   chunk's expected row count: the number of team B ranks each token hits,
   summed over the chunk's tokens (popcount of `rail_rank_mask`). They sum
   each token's rows into one RED row (`combine_gin_RED_tokens`) and reset
   the counter for the next round.
3. **RDMA.** Block `b` of `B` handles the (remote team, chunk) pairs
   `b, b + B, b + 2B, ...` of the `(T - 1) x max_chunks` list; its reducer
   warps reduce the same chunks and its RDMA warp sends them. Lane `w % 32` puts window `w`
   (`NCCL_EP_HT_COMBINE_RDMA_STREAMING_BATCH` tokens) as soon as the
   reducers have produced it, so the puts start before the chunk is done.
   The window's puts are aggregated and its last put rings the doorbell.
   Each block owns one GIN context and its chunks, as in the local-permute
   combine. After its chunks, the warp waits for the chunk signals of the
   rows the rail peers return to this rank (`combine_wait_rail_chunk`).
4. **Final sum.** `CombineEpilogue` at `s` adds the own-team staging rows
   and one returned row per remote team into the output.

The push warps run the tail barrier among themselves once their own rows
have landed, so they do not wait for the reducer and RDMA warps.

### Signaled combine: chunk-major return

With a `combine_signal`, the push walks the row in `P` hidden chunks, chunk
`p` once the producer flags it. When the chunks split the row exactly
(`combine_push_rail_passes`), steps 1 to 3 run once per chunk, a *rail
pass*: the push counts each row at `[p, A, c]` after its chunk `p`, the
reducers sum chunk `p` of the rows, and the RDMA warp puts it and signals
chunk `c` once per rail pass. So the return of chunk `p` overlaps the push
of chunk `p + 1` and the producer:

```text
producer:  chunk 0 ready   chunk 1 ready   ...
push:      push chunk 0    push chunk 1    ...
rail peer:                 reduce + put 0  reduce + put 1  ...
```

Otherwise (one chunk, or a partial last chunk) a row counts after its last
chunk and the return is one rail pass.

With several rail passes, each pass starts block-wide: one thread acquires
chunk `p`'s flag, and a named barrier lets all of the block's push warps
into the pass, warps without rows included, so the rail peers get the
chunks in order. With one rail pass each warp acquires the flag itself,
and a block that finds every flag ready walks row-major.

### Staging, RED and returned rows

```text
staging of r (expert_input_token), n ranks per team

  row ((team * tokens_per_rank) + t) * n + R
      team: the source's team (this team for own-team sources)
      t:    the source token
      R:    LSA rank of the pushing rank e

  team A, token 0:   [R=0][R=1]...[R=n-1]
  team A, token 1:   [R=0][R=1]...[R=n-1]
  ...
  team B, token 0:   ...                       (own-team partials)
  ...
  arrival counters:  [rail pass][team][chunk]   uint32, at the end of the mega buffer (single-team pull-count slot)

RED of r:            [remote slot][rail pass][token]   one reduced row slice, put source
returned rows of s:  [remote slot][rail pass][token]   combine_gin_G2S_tokens
```

A rail pass holds `1 / P` of each row, so with one rail pass these are
whole rows.

A source token hit by ranks `R = 1` and `R = 3` of team B fills two of its
`n` staging rows at `r`; the reducer sums those two
(`rank_mask_to_lanes`, `combine_sum_rows`).

## Ordering and synchronization

### Producer to consumer

In order, from writer to reader:

```text
dispatch: GIN put + signal (same QP) -> waitSignal -> st.release.sys flag
          -> teammate ld.acquire.sys + fence.proxy.async -> cp.async.bulk read

combine:  TMA store, tma_store_wait_complete, fence.proxy.async.global
          (chunk-major return: direct stores, __syncwarp, one per lane
          for a batch of 1 to 32 rows)
          -> red.release.sys.add counter
          -> reducer ld.acquire.sys -> RED stores, named barrier,
             st.release.cta streaming counter
          -> RDMA lane ld.acquire.cta -> GIN put -> chunk-done mbarrier
             (one rail pass only; the streaming counter covers the puts)
          -> chunk signal (same QP)
          -> s waitSignal (combine_wait_rail_chunk), kernel end
          -> CombineEpilogue reads the returned rows

signaled combine, from the wait on:
          -> s waitSignal (combine_wait_rail_chunk), __threadfence_system
          -> LSA tail barrier (combine_push_signaled_tail)
          -> elected block red.release.sys push_done
          -> reduce ld.relaxed.sys push_done + fence.acquire.sys
          -> the reduce reads the returned rows before the push ends
```

With several rail passes and direct stores the reduce does not wait for `push_done`. A
rank's landed word `c` (after the arrival counters) gains one quota per call, as
`push_done` does: once every teammate's blocks have pushed every chunk and, after the
reducers' last pass, the rail peers' rows of chunk `c` are back, or, for a word the call
did not count that way (a call with fewer passes, one-pass or TMA-stored rows), from the
elected tail block:

```text
push warps, after the last chunk:
                      fence.release.sys -> named barrier
                      -> red.release.sys landed[c] at every teammate, every c
reducer warp 0, after its last pass, for each pass c:
                      waitSignal (combine_wait_rail_chunk), fence
                      -> red.release.sys landed[c] at this rank
reduce:               ld.relaxed.sys landed[c] + fence.acquire.sys
                      -> sums the columns of chunk c
```

A warp sums up to two tokens chunk by chunk, so the reduce overlaps the push. Other
calls keep the single wait on `push_done`. The reducer counts the returned rows only
after its last pass: a wait between passes would hold each pass's puts until the rail
peers return the pass before, so the NIC would drain at every pass. The push warps then
count their rows once, after their last chunk: every word also needs the reducer's count,
which, when the block has rail rows, waits for the teammates' last chunk.

The GDAKI put releases at GPU scope before the NIC reads, so RED needs no
device fence per token.

### Round counters

Flags and signals only grow; a waiter compares against the value of its
round.

- **The dispatch round** (`expected_gin_flag_val`) counts dispatch calls,
  forward and backward. Landing flags and the dispatch guard hold it.
  Forward and backward dispatch share the landing flags, so both compare
  them against this one counter.
- **Per-pass signal counts** (`expected_tail_signal_val`). When the
  forward and backward dispatch grids differ (different SM budgets), each
  pass has its own signal ids and its own count
  (`dispatch_fwd_tail_signal_val`, `dispatch_bwd_tail_signal_val`), and
  waits for its own signals. When the grids match, both passes share the
  ids and the dispatch round. The wait warp waits on the pass count, then
  stores the dispatch round into the flag.
- **The combine round** (`combine_expected_gin_flag_val`) counts the
  combine chunk signals: each call adds its rail passes. The combine chunk
  signals and the combine guard hold it; the elected last block advances
  it at the tail.

```text
               signal ids              wait value                   flag value
fwd dispatch   fwd ids                 fwd count (= round if same)  dispatch round
bwd dispatch   bwd ids (fwd if same)   bwd count (= round if same)  dispatch round
```

Comparing a flag against a per-pass count would let a stale forward flag
pass a backward wait. `HtPullPushSplitBwdSmsTest` runs the backward
dispatch on a different SM budget to catch that.

### Guards: when a buffer may be reused

A sender may overwrite a rail peer's buffer only after that peer has
consumed the last round's rows from it. Each rank publishes a guard value
(a round number) into every rail peer's memory, and a sender of round `N`
waits until every rail peer's guard has reached `N - 1`. Dispatch and
combine have separate guard slots, each holding its own round:

```text
dispatch round N (dispatch_expected_gin_flag_val)
  send warps, head:  wait every rail peer's guard >= N-1, then put
  pull warps:        consume the landed rows of round N
  last block, after the team-wide tail barrier:
                     publish guard N  (no teammate still reads round N
                     landing rows)

combine round N (combine_expected_gin_flag_val)
  block 0 RDMA, head:  publish guard N-1  (CombineEpilogue of N-1 is done)
  every block:         wait every rail peer's guard >= N-1 (the peer has
                       received round N-1, so the NIC has read RED), then
                       reduce into RED and put
  kernel end, then CombineEpilogue reads the returned rows of round N
  (signaled: push_done or, chunk-gated, each plane's landed word, then
  the reduce reads them before the kernel end)
```

- **Dispatch guard.** The send warps wait for the rail peers' guard before
  their puts. The elected last block publishes this round's guard at the
  tail (`end_round`), as EM local-permute does.
- **Combine guard.** Block 0's RDMA warp publishes the previous round's
  guard at the head of the next call (`combine_push_rdma_guard`), and every
  block waits for the peers' guards before it writes RED and puts. It cannot be
  published at the tail, because `CombineEpilogue`, or with a combine signal
  the reduce, reads the returned rows after the tail barrier, and a
  chunk-gated reduce also before it.

### Residency and head/tail sync

- Pull and reduce warps spin on flags and counters that other blocks and
  GPUs write, so both kernels launch cooperatively with the full grid
  resident. If the preferred blocks per SM do not fit, the dispatch retries
  at one block per SM. A signaled push launches as a programmatic dependent
  instead, under the same full-residency check. A chunk-gated reduce spins
  on the landed words without a cooperative launch: the push that writes
  them is resident, and the reduce runs on the SMs it leaves.
- Head and tail sync stay fused into the kernels.

## Buffers

| Buffer | Role across teams |
| :-- | :-- |
| Dispatch landing buffer | `[token rows \| top-k weight rows \| scale rows]` per remote team, indexed by source token, read by teammates over NVLink |
| Dispatch landing flags | `[remote slot, chunk]`, set by the wait warp, polled by teammates |
| Combine staging (`expert_input_token`) | Own-team and rail-peer partials; `[rail pass, team, chunk]` arrival counters and one landed word per rail pass at the end of the mega buffer (the single-team pull-count region), zeroed once by the init memset |
| Rail rank masks (`rail_rank_mask`, handle) | `[source team, token]` LSA ranks of this team hit by the rail source's token, in the smallest unsigned word that holds the team; written by the scan, read by the reducer |
| Combine RED | One reduced row per token per team, the RDMA put source |
| Combine G2S tokens | Rows returned by the rail peers, `[remote slot, rail pass, token]`, read by `CombineEpilogue` |

## No EM local-permute or single-team kernel changes

EM local-permute, single-team pull/push and the flat layout run the same
kernels as before. The multi-team combine sender
(`combine_push_n2n_inter_warp`) and reducer row sum (`combine_sum_rows`) are
separate from the EM local-permute sender and the `combine_reduce` loop, so
those stay unchanged. Shared code gains only what the multi-team path selects
at compile time:
- the token-indexed landing and token-ordered tail of `dispatch_N2N_warp`;
- the top-k input of `fill_attn_to_rdma`;
- the `RdmaRoles`, `RdmaCfg` and `MultiTeam` template parameters of
  `dispatch_pull`, `combine_push` and `combine_reduce`, empty for one team;
- the `team` field of `decoded_src_t`, read only across teams;
- the body of `lsa_grid_tail_barrier` moves to `lsa_grid_tail_release`,
  shared with `lsa_grid_tail_barrier_named` (elected by
  `elect_last_block_named`);
- in `device_primitives.cuh`: `named_barrier_or`, u32 overloads of
  `ld_acquire_sys_global`, `ld_acquire_cta`, `st_release_cta` and
  `st_relaxed_sys_global`, and a u64 `st_release_sys_global`.

## Limits

Across teams, a violation returns `ncclInvalidUsage` or
`ncclInvalidArgument`:

- Expert-major layout and forward combine only. Fused metadata falls back to
  the scan path.
- No `NCCL_EP_OVERFLOW_DROP`: every rail peer waits for every row, so none
  may be dropped.
- No `NCCL_EP_HT_UNFUSED_SYNC`: only the fused tail publishes the RDMA
  guard and opens the next round.
- `num_topk` a multiple of 4 and at most the experts of one LSA team.
- `topk_weights` on every rank in the forward dispatch, including one that
  receives no tokens. Weights outside a registered window are copied into the
  group's prob staging, which teammates and the RDMA puts read. The check is
  per rank: a rank without them returns an error, and its peers can wait for
  it without a timeout.
- Dispatch and combine share `NCCL_EP_TOKENS_PER_CHUNK`.
- The combine's static shared memory grows with `(teams - 1) * max_chunks`;
  past 48 KiB it returns `ncclInvalidArgument`, so many teams with a small
  chunk need a larger chunk.
- The combine push walks its rows in a fixed order: no dynamic row claim
  and no load ring across teams.
- Dispatch and combine signals are forward only. A combine `tile_cols` is a
  multiple of the push tile, and `NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS`
  does not split the combine. Only chunks that split the row exactly
  return per rail pass; otherwise a row returns after its last chunk, and
  the reduce and RDMA leg across teams do not overlap the producer.

Also: up to 36 remote ranks are tested (EP40); the spins have no timeout.

## Tuning

- `NCCL_EP_TOKENS_PER_CHUNK` sets the landing waves (dispatch) and the
  arrival granularity (combine). The best chunk depends on the lane: 32 to
  128 for pull/push at 32 SMs.
- `NCCL_EP_HT_COMBINE_RDMA_STREAMING_BATCH` (compile time, default 8) is a
  divisor of 32 below 32 across teams, so a put window never straddles a word
  of the needed-token bits.
- The send-block count and the GIN queue depth follow the SM count and the
  chunk; nothing else needs setting.

## Impact

Pull/push over EM local-permute kernel time, below 1 is faster, each flow at
its lowest-total chunk from {32, 64, 96, 128, 256}. Dispatch and combine are
each kernel alone. The dispatch side adds EM local-permute's permute kernel;
the combine side adds its unpermute kernel and pull/push's `CombineEpilogue`;
total is all kernels of each flow. BF16, full mode, mean of 3 interleaved
items, every run validated. Measured at dded993a (H100) and bbeab911
(GB300). The head also narrows the handle's rank masks and moves the arrival
counters to the buffer end; same-node pairs show both at par (GB300 EP4,
EP16 and EP32, H100 EP8).

```text
ep_bench --algorithm ht --layout expert-major --tokens 4096 --hidden 7168 \
  --top-k 8 --experts 256 --warmup 500 --iters 100 --validate
NCCL_GIN_TYPE=3 NCCL_EP_COMM_SMS=32 NCCL_EP_TOKENS_PER_CHUNK=<chunk>
NCCL_EP_HT_PULL_PUSH=1 (pull/push) or 0 (EM local-permute)
GB300 only: NCCL_MNNVL_CLIQUE_ID=<node index> (one LSA team per node)
```

| GPU | Lane | Teams x GPUs | Dispatch | Combine | Dispatch side | Combine side | Total |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| H100 | EP8 | 2 x 4 | 0.81 | 0.93 | 0.68 | 0.84 | 0.76 |
| H100 | EP16 | 2 x 8 | 0.73 | 0.94 | 0.61 | 0.85 | 0.72 |
| H100 | EP32 | 4 x 8 | 0.80 | 0.99 | 0.74 | 0.94 | 0.83 |
| GB300 | EP8 | 2 x 4 | 0.85 | 0.78 | 0.71 | 0.72 | 0.72 |
| GB300 | EP16 | 4 x 4 | 0.93 | 0.95 | 0.85 | 0.91 | 0.88 |
| GB300 | EP32 | 8 x 4 | 0.93 | 1.01 | 0.88 | 0.98 | 0.93 |

EM local-permute does not finish at chunk 32 with 4 or more teams (Open
items), so H100 EP32 and GB300 EP16 and EP32 run it from chunk 64 up. The
GB300 EP32 combine is at par (within its 1.5% noise floor).

## Validation

- `ep_bench --validate`, both kernels: GB300 EP8, EP16, EP32 and EP40 (2 to
  10 teams), H100 EP8, EP16 and EP32.
- Pull/push across 4 teams (GB300 EP16) also validates at
  `NCCL_EP_TOKENS_PER_CHUNK=32`.
- MXFP8 dispatch across teams: `--dispatch-only` validated at GB300 and
  H100 EP16, and in CI.
- `tests/test_ht_pull_push_multi_team` checks that group creation rejects
  `NCCL_EP_OVERFLOW_DROP` and `NCCL_EP_HT_UNFUSED_SYNC`, and that dispatch
  and combine reject the flat layout and the backward combine, each with
  `ncclInvalidUsage`, that each forward round delivers its own rows and
  top-k weights from caller buffers outside a registered window, also with a
  rank that has no tokens, and that the backward dispatch delivers each row
  along the forward routing. It and `ep_bench_high_throughput_pull_push_multi_team`
  are 2-node CI entries; CI skips them on a cluster whose system file sets
  no `multinode_count`, as on eos. Their one-node twins,
  `test_ht_pull_push_multi_team_one_node` (unit.yml) and
  `ep_bench_high_throughput_pull_push_multi_team_one_node` (ep_bench.yml),
  run the same checks on four ranks in two LSA teams of two.

## Open items

- Backward combine, the flat layout, `NCCL_EP_OVERFLOW_DROP` and unfused sync
  across teams.
- EM local-permute's combine does not finish at chunk 32 with 4 or more
  teams (main's lane-0 RDMA sender); its fix is a separate change.
- Chunks above 256: some GB300 combine bests sit at 256.
