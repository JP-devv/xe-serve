// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host scans over the logit slices of the five-card DeepSeek-V4.1 engine.
#pragma once

namespace xe2::tp5_host {
// Largest value of v[0, n) and its first index.
float max_at(const float* v, int n, int& at);
// The K largest of `slices` slices of n values, best first (ties: lower id). Returns how many were finite.
int top_k(const float* const* slices, int n_slices, int n, int K, float* vals, int* ids);
}  // namespace xe2::tp5_host
