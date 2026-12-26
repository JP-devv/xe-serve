# DeepSeek-V4.1-Flash on five Arc Pro B70 (`--tp 5`)

`--tp 5` keeps the whole text model of the EXL3 2.25 bpw checkpoint on five B70 cards: all 40 layers, the token embeddings, the
output head and the DSpark layers. Only the Engram tables stay outside, on the SSD (their scales, 6 GB, are read into RAM). The
vision tower is not loaded: this engine is text only. All cards work on every token together (tensor parallel), so one stream
gets the speed of the whole box.

## Run it

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ONLY_STEMS=dsv41_tp5,dsv41_tp5_pre KERNEL_DEVS=bmg_g31 ./kernels/build_all.sh
./build/xe-serve --serve --model <exl3 dir> --engram-dir <dir with the Engram shards> \
    --tp 5 --devices all --max-seq 131072 --port 8000
```

* Loading takes about 50 s. One request runs at a time.
* DSpark drafting is on by default (`--dspark 0` turns it off and frees its memory).
* `--max-seq` up to about 143000 keeps everything on the cards. Beyond that, and up to 196608, the token embeddings (1.23 GiB)
  and DSpark's small embedding (63 MiB) stay in the mapped checkpoint file, 10 KB a token; the start log says which it is. The
  speed is the same. The cards are full either way: 50 to 250 MiB stay free on cards 0-3.
* The engine sets `ForcePreemptionMode=3` for the compute driver (unless the environment has it). The driver otherwise reserves
  184 MiB a card to save threads in the middle of a kernel.
* A prompt longer than `--max-seq` gets a 400 error; an answer that reaches it ends with `length`.
* A GPU process that exits while `nvtop` reads its fdinfo can hang the xe driver and the machine (seen once, Linux 7.0). A
  preloaded library that calls `prctl(PR_SET_DUMPABLE, 0)` keeps `nvtop` away from the server.
* Peer access between all five cards is required (resizable BAR, one PCIe switch or root complex).

## Measured (five B70, PCIe 4.0 switch, i7-13700K, stock clocks)

| What | Result |
|---|---|
| Decode, one token a step | 8.8 to 8.9 ms, about 113 tok/s |
| Decode with DSpark, greedy, test tool | 213 and 229 tok/s (3.7 and 4.0 tokens a round of 17.3 ms) |
| Decode with DSpark, over HTTP, answers of 30 tokens or more | 134 to 202 tok/s, by how predictable the text is |
| Prompt, 173k tokens, over HTTP (`--max-seq 196608`) | 6150 tok/s, 28.2 s to the first token |
| Prompt, 112k tokens | 6425 tok/s |

| Prompt | Engram rows from the SSD | Engram rows in the RAM cache |
|---|---|---|
| 22k tokens | 6270 tok/s | 6340 tok/s |
| 13k tokens | 6055 tok/s | 6185 tok/s |
| 8k tokens | 5720 tok/s | 5950 tok/s |
| 4k tokens | 5020 tok/s | 5320 tok/s |
| 2k tokens | 3900 tok/s | 4350 tok/s |

Over HTTP, first token included: 118.5k tokens 6380 tok/s, 17.9k 6340, 8.0k 5790, 5.6k 5420, 4.5k 4890, 2.5k 3700.

Over HTTP, prompts reach 5000 tok/s from about 5k tokens; in the test tool 4k is right on the line, and 2k stays below it. The last 2,400 or so rows of every prompt have to go through all 40 layers (the
rows before them stop at layer 20, which is exact: later layers only keep a window of 128 rows), a layer has about 1 ms of
transfers and waits that do not shrink with the rows, and the first Engram rows take 45 ms from the SSD.

Quality was compared with the pipeline engine (`--pp`) of this repository on the same checkpoint: the mean negative
log-likelihood of 255 prompt tokens is 0.842 against 0.839 (the top token agrees on 247 of 256 rows), and 47 of 48 greedy
tokens agree when both follow the same text. This is a small sample, not a benchmark suite.
Three facts hidden in 20k, 112k and 184k token prompts were all found. Beyond 2k tokens there is no comparison with the
pipeline engine, only such retrieval tests.

## Layout

* **Attention**: cards 0 to 3 hold 16 heads each. Card 4 holds none, which leaves it room for more expert tiles.
* **Experts**: the 2304 hidden columns are cut in 18 tiles of 128, 4 / 4 / 4 / 3 / 3 over the cards. Every card works on every
  expert; two sums a layer join the parts.
* **Sums, decode**: uncached stores into the other cards' memory. A word is its own flag, so there is no host in the loop.
* **Sums, prompts**: the copy engines carry the rows from card to card (26 GB/s out of every card at once, 2 us from one card's
  event to the next card's queue), and no thread waits for them. The attention runs in up to three slices of rows; the sum of one
  slice travels while the next is computed.
* **Embeddings**: each card holds some of the columns of every token and sends them to the others at the start of a step.
* **KV**: 4-bit E2M1 codes with one E4M3 scale per 16 values, 288 bytes for a key/value latent plus 68 for an index key. This is
  the model's own format, not a compression added here: DeepSeek's `inference/model.py` applies
  `fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)` before it writes `compress_kv_cache`, and trained with it.
  One latent serves as key and value. A cache with 8-bit keys and 4-bit values would hold the same numbers in more space:
  `tests/test_dsv41_tp5_kv_cpu.cpp` checks that for every code and scale. The 128-row windows are bf16.
* **Engram**: FP8 rows as published, read ahead of the layers that use them with io_uring, eight threads with a ring each (about
  36,000 rows of 256 bytes in 45 ms), behind a cache of a million rows.

## What is not bit-exact against the checkpoint

* The experts' sign / scale vectors are stored in 8 bits (sign and 7 bits of magnitude per 128 values). The error is about
  0.1 %, and it saves 250 MB a card.
* The experts of the three DSpark layers are requantised from 4 to 3 bits. They only propose tokens; every token is checked by
  the main model, so this can change the acceptance rate and not the output.

## Files

| File | Content |
|---|---|
| `src/dsv41_tp5.cpp` | loader, decode recordings, DSpark |
| `src/dsv41_tp5_prefill.inl` | prompt path |
| `src/dsv41_tp5_engram.hpp` | Engram reader |
| `src/dsv41_tp5_rt.hpp` | the engine's own small Level Zero layer |
| `src/dsv41_tp5_pipe.hpp` | the interface `src/main.cpp` uses |
| `kernels/dsv41_tp5.cl` | decode and card sums, 128 GRF |
| `kernels/dsv41_tp5_pre.cl`, `_exp.clh`, `_att.clh` | prompt kernels, 256 GRF |
| `tools/tp5_test.cpp`, `tools/tp5_ref.cpp` | comparison with the pipeline engine, rates, per-kernel times |

## Notes for whoever tunes this next

* No kernel may spill. A kernel with scratch memory, run once, made the wide prompt kernels up to three times slower for the
  rest of the process.
* "0 spills" is not enough. An array of accumulators that is indexed by a variable once lives in scratch memory, is written there
  at every step, and the build log does not mention it. Unrolled loops with constant indices made the expert kernels 40 % faster.
  Look for `per_thread_memory_buffers` in the `.ze_info` of the binary, or for `.ss[` in its disassembly.
* An uncached store of a large local buffer runs at 20 GB/s. Store as usual and let the event (host scope) flush the caches; load
  uncached only what another card wrote.
* Pin the clock floor (`min_freq`) for microbenchmarks, or the readings vary by 30 %.
* A 256-GRF kernel with 16 threads a group runs 64 groups at once on a B70. A batch of 65 takes as long as two batches of 64.
* Threads of a group that share an operand miss the L1 at the same moment, and every miss goes to the L2 by itself. One
  thread that prefetches for the others doubled the dense projections. Prefetching operands that nobody shares cost speed.
* Local memory is taken from the L1, so keep it small.
* Stores that do not fill 64-byte lines are slow enough to dominate a kernel.
* What is left for short prompts, in a layer of 13 ms at 2,048 rows: about 0.8 ms of waiting for the first slice of the experts' sum
  and the last slice of the attention's. The shared expert needs no routing, so its rows could fill both gaps. It is not done.
