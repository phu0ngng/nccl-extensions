/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pull/push across LSA teams: overflow drop, unfused sync, the flat layout and the
 * backward combine return ncclInvalidUsage; forward dispatch delivers each round's
 * rows and top-k weights, also with a rank without tokens; backward dispatch follows
 * the forward routing. Skips with fewer than two LSA teams.
 */

#include <algorithm>
#include <iterator>
#include <utility>

#include "test_common.h"

// Across LSA teams num_topk must be a multiple of 4 and at most the experts of one team.
static constexpr int kPullPushTopK = 4;

class HtPullPushMultiTeamTest : public ::testing::Test {
protected:
    ncclEpGroup_t group_ = nullptr;
    int64_t* d_topk_ = nullptr;
    ncclEpTensor_t* topk_idx_ = nullptr;
    std::vector<void*> buffers_;
    std::vector<ncclEpTensor_t*> tensors_;

    // Backward dispatch SM budget (0: the forward one).
    unsigned int bwd_dispatch_sms_ = 0;

    ncclEpGroupConfig_t pull_push_config() const {
        ncclEpGroupConfig_t cfg = ep_test_group_config();
        cfg.ht_flow = NCCL_EP_HT_FLOW_PULL_PUSH;
        if (bwd_dispatch_sms_ != 0) {
            cfg.dispatch_num_sms = 2 * bwd_dispatch_sms_;
            cfg.dispatch_bwd_num_sms = bwd_dispatch_sms_;
        }
        return cfg;
    }

    // Top-k expert k of token i on rank r: kPullPushTopK distinct experts.
    static int topk_expert(int rank, int i, int k) {
        return ((rank * kNumTokens + i) % kNumExperts + k * (kNumExperts / kPullPushTopK)) % kNumExperts;
    }

    void SetUp() override {
        int64_t h_topk[kNumTokens * kPullPushTopK];
        for (int i = 0; i < kNumTokens; ++i) {
            for (int k = 0; k < kPullPushTopK; ++k) {
                h_topk[i * kPullPushTopK + k] = topk_expert(g_rank, i, k);
            }
        }
        CUDA_ASSERT(cudaMalloc(&d_topk_, sizeof(h_topk)));
        CUDA_ASSERT(cudaMemcpy(d_topk_, h_topk, sizeof(h_topk), cudaMemcpyHostToDevice));
        NCCL_ASSERT(epTensorCreate(&topk_idx_, 2, ncclInt64, d_topk_, kNumTokens, kPullPushTopK));
        ncclEpGroupConfig_t cfg = pull_push_config();
        NCCL_ASSERT(ncclEpCreateGroup(&group_, g_comm, &cfg));

        ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_EXPERT_MAJOR, kNumTokens);
        ASSERT_NE(handle, nullptr);
        const bool one_team = ncclEpHandle_test_getNRanksPerNode(handle) == g_nranks;
        NCCL_ASSERT(ncclEpHandleDestroy(handle));
        if (one_team) {
            GTEST_SKIP() << "needs at least two LSA teams";
        }
    }

    void TearDown() override {
        for (ncclEpTensor_t* t : tensors_) {
            ncclEpTensorDestroy(t);
        }
        for (void* p : buffers_) {
            cudaFree(p);
        }
        if (topk_idx_ != nullptr) {
            ncclEpTensorDestroy(topk_idx_);
        }
        if (d_topk_ != nullptr) {
            cudaFree(d_topk_);
        }
        if (group_ != nullptr) {
            ncclEpGroupDestroy(group_);
        }
    }

    // Handle over the first num_tokens tokens of this rank.
    ncclEpHandle_t make_handle(ncclEpLayout_t layout, int num_tokens) {
        ncclEpTensor_t* topk_idx = topk_idx_;
        if (num_tokens != kNumTokens) {
            EXPECT_EQ(epTensorCreate(&topk_idx, 2, ncclInt64, d_topk_, num_tokens, kPullPushTopK), ncclSuccess);
            tensors_.push_back(topk_idx);
        }
        ncclEpHandle_t handle = nullptr;
        EXPECT_EQ(ncclEpCreateHandle(&handle, group_, layout, topk_idx, nullptr, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        return handle;
    }

    // Zeroed device tensor, freed in TearDown.
    template <typename... Dims>
    ncclEpTensor_t* device_tensor(ncclDataType_t dtype, size_t elem_bytes, Dims... dims) {
        const size_t bytes = (static_cast<size_t>(dims) * ... * elem_bytes);
        void* data = nullptr;
        if (bytes > 0) {
            EXPECT_EQ(cudaMalloc(&data, bytes), cudaSuccess);
            EXPECT_EQ(cudaMemset(data, 0, bytes), cudaSuccess);
        }
        buffers_.push_back(data);
        ncclEpTensor_t* t = nullptr;
        EXPECT_EQ(epTensorCreate(&t, sizeof...(Dims), dtype, data, dims...), ncclSuccess);
        tensors_.push_back(t);
        return t;
    }

    // Value of every column of token i on rank r.
    static int token_value(int rank, int i) {
        return rank * kNumTokens + i + 1;
    }

    // Top-k weight k of the token with value v in round `round`, exact in fp32.
    static float topk_weight(int round, int v, int k) {
        return static_cast<float>(round * 1000 + v * kPullPushTopK + k);
    }

    // Forward dispatch of round `round` on handle; returns the received token and weight buffers.
    void forward_dispatch(
        ncclEpHandle_t handle, int round, void** recv_tokens, void** recv_weights, int num_tokens);
    // Errors in the received rows of round `round`: the received (token, weight) pairs must equal, with
    // multiplicity, the top-k positions routed to this rank. Rank 0 sends its first rank0_tokens tokens.
    int count_weight_errors(
        ncclEpHandle_t handle, void* recv_tokens, void* recv_weights, int round, int rank0_tokens);
    void check_backward_dispatch_follows_forward_routing();

    // Every rank sees the same config, so every rank fails before any device work.
    static void expect_group_rejected(const ncclEpGroupConfig_t& cfg) {
        ncclEpGroup_t group = nullptr;
        EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &cfg), ncclInvalidUsage);
        if (group != nullptr) {
            ncclEpGroupDestroy(group);
        }
    }
};

TEST_F(HtPullPushMultiTeamTest, CreateGroupRejectsOverflowDrop) {
    ncclEpGroupConfig_t cfg = pull_push_config();
    cfg.overflow_policy = NCCL_EP_OVERFLOW_DROP;
    expect_group_rejected(cfg);
}

TEST_F(HtPullPushMultiTeamTest, CreateGroupRejectsUnfusedSync) {
    ScopedEnvVar unfused("NCCL_EP_HT_UNFUSED_SYNC", "1");
    expect_group_rejected(pull_push_config());
}

TEST_F(HtPullPushMultiTeamTest, RejectsFlatLayout) {
    ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_FLAT, kNumTokens);
    ASSERT_NE(handle, nullptr);

    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kNumTokens, kHidden);
    d_in.topk_weights = device_tensor(ncclFloat32, sizeof(float), kNumTokens, kPullPushTopK);
    d_out.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kMaxRecvSlots, kHidden);
    d_out.topk_weights = device_tensor(ncclFloat32, sizeof(float), kMaxRecvSlots, kPullPushTopK);
    d_out.topk_idx = device_tensor(ncclInt64, sizeof(int64_t), kMaxRecvSlots, kPullPushTopK);
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    EXPECT_EQ(ncclEpDispatch(handle, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclInvalidUsage);

    ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
    c_in.tokens = d_out.tokens;
    c_out.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kNumTokens, kHidden);
    EXPECT_EQ(ncclEpCombine(handle, &c_in, &c_out, nullptr, g_stream), ncclInvalidUsage);
    NCCL_ASSERT(ncclEpHandleDestroy(handle));
}

TEST_F(HtPullPushMultiTeamTest, CombineRejectsBackward) {
    ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_EXPERT_MAJOR, kNumTokens);
    ASSERT_NE(handle, nullptr);

    ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
    c_in.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kMaxRecvSlots, kHidden);
    c_in.topk_weights = device_tensor(ncclFloat32, sizeof(float), kMaxRecvSlots);
    c_out.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kNumTokens, kHidden);
    c_out.topk_weights = device_tensor(ncclFloat32, sizeof(float), kNumTokens, kPullPushTopK);
    ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;
    ccfg.pass_direction = NCCL_EP_BWD_PASS;
    EXPECT_EQ(ncclEpCombine(handle, &c_in, &c_out, &ccfg, g_stream), ncclInvalidUsage);
    NCCL_ASSERT(ncclEpHandleDestroy(handle));
}

// Every forward dispatch delivers its own round's weights, also for rows that landed from another LSA team.
TEST_F(HtPullPushMultiTeamTest, ForwardDispatchDeliversEachRoundsWeights) {
    ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_EXPERT_MAJOR, kNumTokens);
    ASSERT_NE(handle, nullptr);
    for (int round = 1; round <= 3; ++round) {
        void* recv_tokens = nullptr;
        void* recv_weights = nullptr;
        forward_dispatch(handle, round, &recv_tokens, &recv_weights, kNumTokens);
        EXPECT_EQ(count_weight_errors(handle, recv_tokens, recv_weights, round, kNumTokens), 0)
            << "rank " << g_rank << " round " << round << " received wrong top-k weights";
    }
    NCCL_ASSERT(ncclEpHandleDestroy(handle));
}

// A rank without tokens passes empty inputs and still receives its peers' rows and weights.
TEST_F(HtPullPushMultiTeamTest, ForwardDispatchWithTokenlessRank) {
    const int num_tokens = g_rank == 0 ? 0 : kNumTokens;
    ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_EXPERT_MAJOR, num_tokens);
    ASSERT_NE(handle, nullptr);
    for (int round = 1; round <= 2; ++round) {
        void* recv_tokens = nullptr;
        void* recv_weights = nullptr;
        forward_dispatch(handle, round, &recv_tokens, &recv_weights, num_tokens);
        EXPECT_EQ(count_weight_errors(handle, recv_tokens, recv_weights, round, 0), 0)
            << "rank " << g_rank << " round " << round << " received wrong rows or top-k weights";
    }
    NCCL_ASSERT(ncclEpHandleDestroy(handle));
}

// Backward dispatch scatters new token values along the forward routing: each received row is its
// forward row plus the offset every source added.
TEST_F(HtPullPushMultiTeamTest, BackwardDispatchFollowsForwardRouting) {
    check_backward_dispatch_follows_forward_routing();
}

// Forward and backward dispatch with different SM budgets keep separate tail signal epochs.
class HtPullPushSplitBwdSmsTest : public HtPullPushMultiTeamTest {
protected:
    HtPullPushSplitBwdSmsTest() {
        bwd_dispatch_sms_ = 16;
    }
};

TEST_F(HtPullPushSplitBwdSmsTest, BackwardDispatchFollowsForwardRouting) {
    check_backward_dispatch_follows_forward_routing();
}

void HtPullPushMultiTeamTest::forward_dispatch(
    ncclEpHandle_t handle, int round, void** recv_tokens, void** recv_weights, int num_tokens) {
    std::vector<nv_bfloat16> h_tokens(num_tokens * kHidden);
    std::vector<float> h_weights(num_tokens * kPullPushTopK);
    for (int i = 0; i < num_tokens; ++i) {
        const int v = token_value(g_rank, i);
        for (int j = 0; j < kHidden; ++j) {
            h_tokens[i * kHidden + j] = __float2bfloat16(static_cast<float>(v));
        }
        for (int k = 0; k < kPullPushTopK; ++k) {
            h_weights[i * kPullPushTopK + k] = topk_weight(round, v, k);
        }
    }
    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), num_tokens, kHidden);
    CUDA_ASSERT(
        cudaMemcpy(buffers_.back(), h_tokens.data(), h_tokens.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    d_in.topk_weights = device_tensor(ncclFloat32, sizeof(float), num_tokens, kPullPushTopK);
    CUDA_ASSERT(
        cudaMemcpy(buffers_.back(), h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    d_out.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kMaxRecvSlots, kHidden);
    *recv_tokens = buffers_.back();
    d_out.topk_weights = device_tensor(ncclFloat32, sizeof(float), kMaxRecvSlots);
    *recv_weights = buffers_.back();
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    NCCL_ASSERT(ncclEpDispatch(handle, &d_in, &d_out, nullptr, &dcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(handle, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
}

int HtPullPushMultiTeamTest::count_weight_errors(
    ncclEpHandle_t handle, void* recv_tokens, void* recv_weights, int round, int rank0_tokens) {
    const int experts_per_rank = kNumExperts / g_nranks;
    std::vector<std::pair<int, float>> expected;
    for (int r = 0; r < g_nranks; ++r) {
        for (int i = 0; i < (r == 0 ? rank0_tokens : kNumTokens); ++i) {
            for (int k = 0; k < kPullPushTopK; ++k) {
                if (topk_expert(r, i, k) / experts_per_rank == g_rank) {
                    const int v = token_value(r, i);
                    expected.emplace_back(v, topk_weight(round, v, k));
                }
            }
        }
    }
    unsigned int num_recv = 0;
    EXPECT_EQ(ncclEpHandle_test_getNumRecvTokens(handle, &num_recv), ncclSuccess);
    EXPECT_EQ(num_recv, expected.size());
    std::vector<nv_bfloat16> h_tokens(num_recv * kHidden);
    std::vector<float> h_weights(num_recv);
    EXPECT_EQ(cudaMemcpy(h_tokens.data(), recv_tokens, h_tokens.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(h_weights.data(), recv_weights, h_weights.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<std::pair<int, float>> received;
    for (unsigned int s = 0; s < num_recv; ++s) {
        received.emplace_back(static_cast<int>(__bfloat162float(h_tokens[s * kHidden])), h_weights[s]);
    }
    std::sort(expected.begin(), expected.end());
    std::sort(received.begin(), received.end());
    std::vector<std::pair<int, float>> diff;
    std::set_symmetric_difference(received.begin(), received.end(), expected.begin(), expected.end(),
                                  std::back_inserter(diff));
    for (size_t e = 0; e < diff.size() && e < 8; ++e) {
        printf("[Rank %d] round %d unmatched row: token %d weight %.1f\n", g_rank, round, diff[e].first,
               diff[e].second);
    }
    return static_cast<int>(diff.size());
}

void HtPullPushMultiTeamTest::check_backward_dispatch_follows_forward_routing() {
    constexpr float kBackwardOffset = 100.0f;
    ncclEpHandle_t handle = make_handle(NCCL_EP_LAYOUT_EXPERT_MAJOR, kNumTokens);
    ASSERT_NE(handle, nullptr);

    void* fwd_recv = nullptr;
    void* fwd_weights = nullptr;
    forward_dispatch(handle, 1, &fwd_recv, &fwd_weights, kNumTokens);
    EXPECT_EQ(count_weight_errors(handle, fwd_recv, fwd_weights, 1, kNumTokens), 0)
        << "rank " << g_rank << " forward dispatch received wrong top-k weights";

    std::vector<nv_bfloat16> h_bwd(kNumTokens * kHidden);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(token_value(g_rank, i));
        for (int j = 0; j < kHidden; ++j) {
            h_bwd[i * kHidden + j] = __float2bfloat16(v + kBackwardOffset);
        }
    }

    ncclEpDispatchInputs_t b_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t b_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    b_in.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kNumTokens, kHidden);
    CUDA_ASSERT(cudaMemcpy(buffers_.back(), h_bwd.data(), h_bwd.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    b_out.tokens = device_tensor(ncclBfloat16, sizeof(nv_bfloat16), kMaxRecvSlots, kHidden);
    void* bwd_recv = buffers_.back();
    ncclEpDispatchConfig_t bcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    bcfg.pass_direction = NCCL_EP_BWD_PASS;
    NCCL_ASSERT(ncclEpDispatch(handle, &b_in, &b_out, nullptr, &bcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(handle, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(handle, &num_recv));
    ASSERT_GT(num_recv, 0u);
    std::vector<nv_bfloat16> h_fwd_recv(num_recv * kHidden);
    std::vector<nv_bfloat16> h_bwd_recv(num_recv * kHidden);
    CUDA_ASSERT(
        cudaMemcpy(h_fwd_recv.data(), fwd_recv, h_fwd_recv.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(
        cudaMemcpy(h_bwd_recv.data(), bwd_recv, h_bwd_recv.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    int errors = 0;
    for (size_t e = 0; e < h_fwd_recv.size(); ++e) {
        const float fwd = __bfloat162float(h_fwd_recv[e]);
        const float bwd = __bfloat162float(h_bwd_recv[e]);
        if (fwd < 1.0f || bwd != fwd + kBackwardOffset) {
            if (errors < 8) {
                printf("[Rank %d] row %zu col %zu: forward %.1f backward %.1f\n", g_rank, e / kHidden, e % kHidden, fwd,
                       bwd);
            }
            errors++;
        }
    }
    EXPECT_EQ(errors, 0) << "rank " << g_rank << " backward dispatch rows differ from forward rows plus the offset";
    NCCL_ASSERT(ncclEpHandleDestroy(handle));
}

int main(int argc, char* argv[]) {
    if (!ep_bootstrap(argc, argv, "te_ep_ht_pull_push_multi_team_uid")) {
        return 0;
    }
    int ret = RUN_ALL_TESTS();
    ep_teardown();
    return ret;
}
