// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// The five-card DeepSeek-V4.1 engine behind the interface run_dsv41_session() (src/main.cpp) uses, so that the drafters,
// samplers, guards and the prefix cache are the ones of the pipeline engine.
#pragma once
#include "deepseek_v41_model.hpp"
#include "dsv41_spec_hybrid.hpp"
#include "dsv41_tp5.hpp"
#include "dsv41_tp5_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace xe2 {

class DeepseekV41Tp5Pipe {
public:
    using PrefixSnap = DeepseekV41Tp5::Snapshot;
    struct Config { int vocab = DeepseekV41Tp5::kVocab, dspark_block_size = DeepseekV41Tp5::kDraft; };
    static constexpr int kMaxVerify = DeepseekV41Tp5::kRows;

    DeepseekV41Tp5Pipe(const std::string& dir, const Tp5Options& opt) : max_seq_(opt.max_seq_len), e_(dir, opt) {}

    const Config& config() const { return cfg_; }
    int max_seq_len() const { return max_seq_; }
    int num_stages() const { return DeepseekV41Tp5::kCards; }
    bool has_dspark() const { return e_.has_dspark(); }
    bool expert_offloading() const { return false; }
    bool yoco_compact() const { return false; }
    void save_hot_profile() {}
    void rollback(int) {}                                       // every cache is indexed by position
    void dspark_ingest_hidden(int, int) {}                      // a step stores its rows' draft context itself
    std::string describe() const { return e_.describe(); }
    std::string tier_stats() const { return e_.placement() + "; Engram rows from the SSD: " + e_.engram_stats(); }

    int forward(const std::vector<int32_t>& t, int pos, std::vector<float>* logits, bool all_logits = false) {
        e_.step(t.data(), (int)t.size(), pos);
        return outputs((int)t.size(), logits, all_logits);
    }
    const std::vector<int32_t>& last_row_argmax() const { return am_; }

    int prefill_from(const std::vector<int32_t>& prompt, int start, int chunk, std::vector<float>* logits, bool, std::function<bool()> abort, bool skip_output) {
        const int n = (int)prompt.size(), size = chunk > 0 ? chunk : 2048;
        try {
            if (!e_.prefill(prompt.data() + start, n - start, start, size, abort)) return -1;
        } catch (const DeepseekV41Tp5::PromptLost& e) {
            std::fprintf(stderr, "[tp5] %s. The prompt starts again from its first token.\n", e.what());
            if (!e_.prefill(prompt.data(), n, 0, size, abort)) return -1;
        }
        if (skip_output) return 0;
        const int row = e_.last_rows() - 1;
        if (logits) logits->resize((size_t)cfg_.vocab), e_.logits_row(row, logits->data());
        return e_.argmax(row);
    }

    PrefixSnap capture_prefix_snapshot() { return e_.snapshot(); }
    void restore_prefix_snapshot(const PrefixSnap& s) { e_.restore(s); }

    void dspark_propose(int next, int n_acc, int acc_start, int draft_k, const SamplingParams& sp, Sampler& sampler, bool greedy, std::vector<int>& out,
                        std::vector<std::vector<int>>& q_ids, std::vector<std::vector<float>>& q_probs) {
        out.clear(), q_ids.clear(), q_probs.clear();
        info_ = DsDsparkProposeInfo{};
        const int pos = acc_start + n_acc, B = cfg_.dspark_block_size, k = std::clamp(draft_k, 1, B);
        if (pos + B > max_seq_) return;
        // A drafted row costs 1.3 ms of a step and 0.3 ms to draft, a token about 6 ms: drafts less likely than 0.3 to be kept do not pay.
        const char* cum = std::getenv("XE_DSPARK_CONF_CUM");
        DsConfGate gate = ds_conf_gate(false, std::getenv("XE_DSPARK_CONF"), cum && *cum ? cum : "0.3", std::getenv("XE_DSPARK_CONF_TEMP"));
        e_.draft_begin(next, pos);
        info_.blocks = 1;
        int prev = next;
        for (int i = 0; i < k; ++i) {
            const bool need = gate.active() && gate.reads(i);
            float conf = 0.0f;
            e_.draft_row(i, prev, need ? &conf : nullptr);
            if (need && !gate.admit(i, conf)) { info_.gate_stopped = true; break; }
            const float* slice[DeepseekV41Tp5::kCards];
            for (int c = 0; c < DeepseekV41Tp5::kCards; ++c) slice[c] = e_.draft_logits(c);
            if (greedy) {
                float best = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < DeepseekV41Tp5::kCards; ++c) {
                    int at;
                    const float v = tp5_host::max_at(slice[c], DeepseekV41Tp5::kVocabSlice, at);
                    if (v > best) best = v, prev = c * DeepseekV41Tp5::kVocabSlice + at;
                }
            } else {
                constexpr int K = 64;
                float vals[K];
                int ids[K];
                const int n = tp5_host::top_k(slice, DeepseekV41Tp5::kCards, DeepseekV41Tp5::kVocabSlice, K, vals, ids);
                std::vector<int> qi;
                std::vector<float> qp;
                prev = sampler.sample_topk_with_probs(vals, ids, n, sp, qi, qp);
                q_ids.push_back(std::move(qi)), q_probs.push_back(std::move(qp));
            }
            out.push_back(prev);
        }
        info_.drafted = (int)out.size();
        info_.conf_known = gate.active();
        info_.cum = gate.cum;
    }
    const DsDsparkProposeInfo& dspark_last_info() const { return info_; }

private:
    int outputs(int n, std::vector<float>* logits, bool all) {
        am_.resize((size_t)n);
        for (int r = all ? 0 : n - 1; r < n; ++r) am_[(size_t)r] = e_.argmax(r);
        if (logits) {
            const int r0 = all ? 0 : n - 1;
            logits->resize((size_t)(n - r0) * cfg_.vocab);
            for (int r = r0; r < n; ++r) e_.logits_row(r, logits->data() + (size_t)(r - r0) * cfg_.vocab);
        }
        return am_.back();
    }
    Config cfg_;
    int max_seq_;
    DeepseekV41Tp5 e_;
    std::vector<int32_t> am_;
    DsDsparkProposeInfo info_;
};

}  // namespace xe2
