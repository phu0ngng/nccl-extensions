/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#ifndef NCCL_EP_HT_GIN_SIGNAL_LAYOUT_CUH_
#define NCCL_EP_HT_GIN_SIGNAL_LAYOUT_CUH_

#include "common.hpp"
#include "../ht_ep_configs.cuh"

namespace ht_gin_signals {

// The GIN context a channel's puts and signals ride on.
__forceinline__ __host__ __device__ int gin_channel_ctx(int channel, int channels) {
    return NCCL_EP_HT_RESERVED_GIN_GPU_CTXS + (channel % channels);
}

// Chunk ownership, shared by senders and receivers: chunk cidx is sent by channel
// cidx % channels, as that channel's (cidx / channels)-th chunk.
__forceinline__ __host__ __device__ int gin_warp_channel(int block, int warp, int warps_per_block) {
    return block * warps_per_block + warp;
}

__forceinline__ __host__ __device__ int gin_chunk_at(int channel, int ordinal, int channels) {
    return channel + ordinal * channels;
}

__forceinline__ __host__ __device__ int gin_channel_num_chunks(int channel, int channels, int num_chunks) {
    return channel < num_chunks ? nccl_ep::ceil_div(num_chunks - channel, channels) : 0;
}

__forceinline__ __host__ __device__ int gin_chunk_channel(int cidx, int channels) {
    return cidx % channels;
}

__forceinline__ __host__ __device__ int gin_chunk_ordinal(int cidx, int channels) {
    return cidx / channels;
}

struct gin_chunk_signal_t {
    int ctx_idx;      // GIN context to signal on / wait on
    unsigned sig_id;  // signal id within that context
};

__forceinline__ __host__ __device__ int gin_ids_per_channel(int num_chunks, int channels) {
    return nccl_ep::ceil_div(num_chunks, channels);
}

// Signals one phase needs per context: one id per (source team, chunk ordinal).
__forceinline__ __host__ __device__ int gin_signals_per_phase(int lsa_teams, int max_chunks_per_rank, int channels) {
    return channels > 0 ? (lsa_teams - 1) * gin_ids_per_channel(max_chunks_per_rank, channels) : 0;
}

__forceinline__ __host__ __device__ gin_chunk_signal_t
gin_split_chunk(int cidx, int channels, unsigned id_base) {
    gin_chunk_signal_t s;
    s.ctx_idx = gin_channel_ctx(gin_chunk_channel(cidx, channels), channels);
    s.sig_id = id_base + static_cast<unsigned>(gin_chunk_ordinal(cidx, channels));
    return s;
}

// Best explained via example. cidx = chunk idx, gcidx = global cidx,
// team_idx = the sending team's slot at this receiver.
// gcidx enumerates (cidx, team_idx) pairs in order as below for example LSA_TEAMS=4:
//  cidx0_team0, cidx0_team1, cidx0_team2, cidx1_team0, cidx1_team1 ...
// NBLOCKS=2, DISPATCH_N2N_WARPS=2 (4 warps), max_chunks_per_rank=4, receiver team = team 0:
//
//   warp 0 / gin_ctx_1              warp 1 / gin_ctx_2              warp 2 / gin_ctx_3              warp 3 / gin_ctx_4
//   gcidx team_idx gin_sig_idx      gcidx team_idx gin_sig_idx      gcidx team_idx gin_sig_idx      gcidx team_idx gin_sig_idx
//      0       0           0            3       0           0            6       0           0            9       0           0
//      1       1           1            4       1           1            7       1           1           10       1           1
//      2       2           2            5       2           2            8       2           2           11       2           2
//
// Each warp takes a contiguous run of 3: one chunk's worth of teams.
__forceinline__ __host__ __device__ gin_chunk_signal_t gin_dispatch_chunk_signal(
    int src_lteam, int dst_lteam, int cidx, int max_chunks_per_rank, int channels, unsigned signals_tail_base) {
    const int src_slot = src_lteam > dst_lteam ? src_lteam - 1 : src_lteam;
    const unsigned id_base =
        signals_tail_base + src_slot * gin_ids_per_channel(max_chunks_per_rank, channels);
    return gin_split_chunk(cidx, channels, id_base);
}

// Signal of the ordinal-th chunk that `channel` sends; ids are sized for num_chunks_for_ids chunks.
__forceinline__ __host__ __device__ gin_chunk_signal_t gin_dispatch_channel_signal(
    int src_lteam, int dst_lteam, int channel, int ordinal, int num_chunks_for_ids, int channels,
    unsigned signals_tail_base) {
    const int src_slot = src_lteam > dst_lteam ? src_lteam - 1 : src_lteam;
    gin_chunk_signal_t s;
    s.ctx_idx = gin_channel_ctx(channel, channels);
    s.sig_id = signals_tail_base + src_slot * gin_ids_per_channel(num_chunks_for_ids, channels) + ordinal;
    return s;
}

// Same enumeration as gin_dispatch_chunk_signal above.
// NBLOCKS=2, COMBINE_N2N_WARPS=1 (2 warps), receiver team = team 0:
//
//   warp 0 / gin_ctx_1              warp 1 / gin_ctx_2
//   gcidx team_idx gin_sig_idx      gcidx team_idx gin_sig_idx
//      0       0           0            1       1           0
//      2       2           1            3       0           1
//      4       1           2            5       2           2
//      6       0           3            7       1           3
//      8       2           4            9       0           4
//     10       1           5           11       2           5
__forceinline__ __host__ __device__ gin_chunk_signal_t
gin_combine_chunk_signal(int cidx, int channels, unsigned combine_signal_offset) {
    return gin_split_chunk(cidx, channels, combine_signal_offset);
}

// The token-ordered tail's second step sends the last 1/kPullRdmaTailParts of the last round.
constexpr int kPullRdmaTailParts = 4;

// Whether the pull-push dispatch RDMA leg of `channels` send channels sends its last round of chunks in token
// order (see gin_dispatch_next_chunk). Some channels then carry one more chunk, which must fit the GIN window.
// Needs whole rounds, at least two, of a channel count that kPullRdmaTailParts divides.
__host__ __device__ constexpr bool pull_rdma_token_ordered_tail(int channels, int max_chunks, int gin_window) {
    return channels % kPullRdmaTailParts == 0 && max_chunks % channels == 0 && max_chunks >= 2 * channels &&
           max_chunks / channels < gin_window;
}

// Chunk that send channel `channel` of CHANNELS sends after `cidx` (MAX_CHUNKS or more ends it): c, c + CHANNELS,
// ... With TOKEN_ORDERED_TAIL the last CHANNELS chunks go in two steps, the first three quarters on the first three
// quarters of the channels, then the last quarter on the third quarter's channels, so the pull of the first step
// overlaps the second.
template <bool TOKEN_ORDERED_TAIL, int CHANNELS, int MAX_CHUNKS>
__host__ __device__ __forceinline__ int gin_dispatch_next_chunk(int channel, int cidx) {
    static_assert(!TOKEN_ORDERED_TAIL ||
                      pull_rdma_token_ordered_tail(CHANNELS, MAX_CHUNKS, NCCL_EP_HT_DISPATCH_GIN_WINDOW),
                  "The token-ordered tail needs a shape of pull_rdma_token_ordered_tail.");
    if constexpr (!TOKEN_ORDERED_TAIL) {
        return cidx + CHANNELS;
    }
    constexpr int kSecondStep = CHANNELS / kPullRdmaTailParts;
    constexpr int kFirstStep = CHANNELS - kSecondStep;
    constexpr int kTail = MAX_CHUNKS - CHANNELS;
    if (cidx + CHANNELS < kTail) {
        return cidx + CHANNELS;
    }
    if (cidx < kTail) {
        return channel < kFirstStep ? kTail + channel : MAX_CHUNKS;
    }
    if (cidx == kTail + channel && channel >= kFirstStep - kSecondStep) {
        return kTail + channel + kSecondStep;
    }
    return MAX_CHUNKS;
}

// Number of chunks that send channel `channel` sends under gin_dispatch_next_chunk.
template <bool TOKEN_ORDERED_TAIL, int CHANNELS, int MAX_CHUNKS>
__host__ __device__ __forceinline__ int gin_dispatch_num_chunks(int channel) {
    if constexpr (!TOKEN_ORDERED_TAIL) {
        return gin_channel_num_chunks(channel, CHANNELS, MAX_CHUNKS);
    }
    constexpr int kSecondStep = CHANNELS / kPullRdmaTailParts;
    constexpr int kFirstStep = CHANNELS - kSecondStep;
    constexpr int kRounds = MAX_CHUNKS / CHANNELS - 1;
    const bool second_step = channel >= kFirstStep - kSecondStep && channel < kFirstStep;
    return kRounds + (channel < kFirstStep ? 1 : 0) + (second_step ? 1 : 0);
}

// The ordinal-th chunk that send channel `channel` sends under gin_dispatch_next_chunk.
template <bool TOKEN_ORDERED_TAIL, int CHANNELS, int MAX_CHUNKS>
__host__ __device__ __forceinline__ int gin_dispatch_chunk_at(int channel, int ordinal) {
    if constexpr (!TOKEN_ORDERED_TAIL) {
        return gin_chunk_at(channel, ordinal, CHANNELS);
    }
    constexpr int kSecondStep = CHANNELS / kPullRdmaTailParts;
    constexpr int kTail = MAX_CHUNKS - CHANNELS;
    constexpr int kRounds = MAX_CHUNKS / CHANNELS - 1;
    if (ordinal < kRounds) {
        return gin_chunk_at(channel, ordinal, CHANNELS);
    }
    return kTail + channel + (ordinal > kRounds ? kSecondStep : 0);
}

// Chunks the tail signal ids are sized for: a token-ordered tail adds one id per channel.
__forceinline__ __host__ __device__ constexpr int gin_dispatch_chunks_for_ids(
    bool token_ordered_tail, int num_chunks, int channels) {
    return token_ordered_tail ? num_chunks + channels : num_chunks;
}

// Send channel and ordinal of chunk cidx under gin_dispatch_next_chunk.
template <bool TOKEN_ORDERED_TAIL, int CHANNELS, int MAX_CHUNKS>
__host__ __device__ __forceinline__ void gin_dispatch_chunk_slot(int cidx, int& channel, int& ordinal) {
    constexpr int kTail = MAX_CHUNKS - CHANNELS;
    if constexpr (TOKEN_ORDERED_TAIL) {
        constexpr int kSecondStep = CHANNELS / kPullRdmaTailParts;
        constexpr int kFirstStep = CHANNELS - kSecondStep;
        if (cidx >= kTail) {
            const int step_pos = cidx - kTail;
            const bool second = step_pos >= kFirstStep;
            channel = second ? step_pos - kSecondStep : step_pos;
            ordinal = nccl_ep::ceil_div(kTail - channel, CHANNELS) + (second ? 1 : 0);
            return;
        }
    }
    channel = cidx % CHANNELS;
    ordinal = cidx / CHANNELS;
}

// Tail signal of chunk cidx of the src_lteam -> dst_lteam RDMA dispatch. A token-ordered tail adds one signal
// per channel (gin_dispatch_chunks_for_ids).
template <bool TOKEN_ORDERED_TAIL, int CHANNELS, int MAX_CHUNKS>
__host__ __device__ __forceinline__ gin_chunk_signal_t gin_dispatch_tail_signal(
    int src_lteam, int dst_lteam, int cidx, unsigned signals_tail_base) {
    if constexpr (!TOKEN_ORDERED_TAIL) {
        return gin_dispatch_chunk_signal(src_lteam, dst_lteam, cidx, MAX_CHUNKS, CHANNELS, signals_tail_base);
    }
    int channel = 0;
    int ordinal = 0;
    gin_dispatch_chunk_slot<TOKEN_ORDERED_TAIL, CHANNELS, MAX_CHUNKS>(cidx, channel, ordinal);
    return gin_dispatch_channel_signal(
        src_lteam, dst_lteam, channel, ordinal, gin_dispatch_chunks_for_ids(TOKEN_ORDERED_TAIL, MAX_CHUNKS, CHANNELS),
        CHANNELS, signals_tail_base);
}

}  // namespace ht_gin_signals

#endif  // NCCL_EP_HT_GIN_SIGNAL_LAYOUT_CUH_
