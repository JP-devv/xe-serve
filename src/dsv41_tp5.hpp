// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DeepSeek-V4.1-Flash (EXL3 mul1) resident on five Intel Arc Pro B70 cards: every layer runs on all cards at once.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Tp5Options {
    std::string kernel_dir = "kernels";
    std::vector<std::string> engram_dirs;
    int max_seq_len = 32768;
    int layers = 40;            // tests: run only the first layers
    bool timed = false;         // record launch timestamps (tests)
    bool timed_prefill = false;
    bool dspark = true;
    bool embed_vram = true;     // token embeddings on the cards when they fit
    bool keys8 = true;          // KV as k8v4: 8-bit keys beside the 4-bit values; false: the model's fp4 latents serve as both
};

class DeepseekV41Tp5 {
public:
    static constexpr int kCards = 5, kRows = 8, kVocab = 129280, kVocabSlice = kVocab / kCards, kH = 5120;
    // Environment of the compute driver: takes effect only before the process first calls zeInit.
    static void before_driver();
    DeepseekV41Tp5(const std::string& model_dir, const Tp5Options& opt);
    ~DeepseekV41Tp5();
    DeepseekV41Tp5(const DeepseekV41Tp5&) = delete;
    DeepseekV41Tp5& operator=(const DeepseekV41Tp5&) = delete;

    // Rows [pos0, pos0 + n) of the sequence, 1..kRows of them; everything at or after pos0 is overwritten, so going back
    // to an earlier position needs no other call. Logits stay readable until the next step.
    void step(const int32_t* tokens, int n, int pos0);
    // A prompt (or its continuation at pos0): fills the KV; the last token's logits are row last_rows() - 1 afterwards.
    // Returns false when `abort` asked to stop between two chunks. PromptLost: something did not finish; the engine is in order again, but
    // the next prefill must start at 0.
    struct PromptLost : std::runtime_error { using std::runtime_error::runtime_error; };
    bool prefill(const int32_t* tokens, int n, int pos0, int chunk = 2048, const std::function<bool()>& abort = {});
    int last_rows() const;
    const float* logits(int card, int row) const;        // [kVocabSlice] of tokens card * kVocabSlice + i
    void logits_row(int row, float* out) const;          // [kVocab]
    int argmax(int row) const;
    // DSpark: a block of kDraft rows after pos_next - 1 (whose steps must have run); draft_row(i, previous token) then
    // leaves row i's logits of each card's vocabulary slice, and the confidence logit when asked for.
    static constexpr int kDraft = 5;
    bool has_dspark() const;
    void draft_begin(int anchor, int pos_next);
    void draft_row(int i, int prev, float* conf);
    const float* draft_logits(int card) const;
    // Everything but the compressed KV (indexed by position, so still in place): the window rings, about 11 MB.
    struct Snapshot {
        std::vector<uint8_t> data;
        uint64_t bytes() const { return data.size(); }
    };
    Snapshot snapshot();
    void restore(const Snapshot& s);
    std::string describe() const;
    std::string engram_stats() const;
    std::string placement() const;      // what is on the cards and what stays in system memory
    // tests: the residual [4 * 5120] of a row after the last recorded layer, from one card
    void residual(int card, int row, std::vector<uint16_t>& out) const;
    void print_times() const;
    void print_prefill_times() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace xe2
