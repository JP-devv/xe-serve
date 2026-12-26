# DeepSeek-V4.1-Flash on five Arc Pro B70 (`--tp 5`)

`--tp 5` keeps all 40 layers, the output head and the DSpark layers of the EXL3 2.25 bpw checkpoint on five B70 cards. Outside
the VRAM are the Engram tables (SSD), the token embedding table (1.23 GiB) and DSpark's small one (63 MiB); the last two are
looked up in the mapped checkpoint file, 10 KB a token. The vision tower is not loaded: this engine is text only.
All cards work on every token together (tensor parallel), so one stream gets the speed of the whole box.

## Run it

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ONLY_STEMS=dsv41_tp5,dsv41_tp5_pre KERNEL_DEVS=bmg_g31 ./kernels/build_all.sh
./build/xe-serve --serve --model <exl3 dir> --engram-dir <dir with the Engram shards> \
    --tp 5 --devices all --max-seq 131072 --port 8000
```

* Loading takes about 50 s. One request runs at a time.
* DSpark drafting is on by default (`--dspark 0` turns it off and frees its memory).
* `--max-seq` up to 196608 fits next to DSpark. That leaves about 80 MiB free on cards 0-3, so nothing else can use them.
* A prompt longer than `--max-seq` gets a 400 error; an answer that reaches it ends with `length`.
* On the test host a GPU process that exits while `nvtop` reads its fdinfo can hang the xe driver, and the host with it. A
  preloaded library that calls `prctl(PR_SET_DUMPABLE, 0)` keeps `nvtop` away from the server.
* Peer access between all five cards is required (resizable BAR, one PCIe switch or root complex).

## Measured (five B70, PCIe 4.0 switch, i7-13700K, stock clocks)

| What | Result |
|---|---|
| Decode, one token a step | 8.8 to 9.1 ms, about 110 tok/s |
| Decode with DSpark, greedy, test tool | 199 to 239 tok/s (3.6 to 4.3 tokens a round of 17.7 ms) |
| Decode with DSpark, over HTTP | 107 to 218 tok/s, by how predictable the text is |
| Prompt, 184k tokens, over HTTP | 5080 tok/s, 36.2 s to the first token |
| Prompt, 112k tokens, Engram rows from the SSD | 5320 tok/s |
| Prompt, 22k tokens | 5120 tok/s with the Engram rows from the SSD, 5330 from the RAM row cache |
| Prompt, 8k / 4k / 2k tokens, rows from the SSD | 4460 / 3710 / 2660 tok/s |
| Prompt, 8k / 4k / 2k tokens, rows in RAM | 4920 / 4340 / 3470 tok/s |

Over HTTP, prompts reach 5000 tok/s from about 17k tokens (13k: 4960, 17.7k: 5020, 19.7k: 5090, 21.9k: 5240).

Short prompts are slower per token because the last 2,400 or so rows of every prompt have to go through all 40 layers. The
rows before them stop at layer 20, which is exact: later layers only keep a window of 128 rows.

Quality was compared with the pipeline engine (`--pp`) of this repository on the same checkpoint: the mean negative
log-likelihood of 255 prompt tokens is 0.842 against 0.839 (the top token agrees on 247 of 256 rows), and 47 of 48 greedy
tokens agree when both follow the same text. This is a small sample, not a benchmark suite.
Three facts hidden in 20k, 112k and 184k token prompts were all found. Beyond 2k tokens there is no comparison with the
pipeline engine, only such retrieval tests.

## Layout

* **Attention**: cards 0 to 3 hold 16 heads each. Card 4 holds none, which leaves it room for more expert tiles.
* **Experts**: the 2304 hidden columns are cut in 18 tiles of 128, 4 / 4 / 4 / 3 / 3 over the cards. Every card works on every
  expert; two sums a layer join the parts.
* **Sums**: uncached stores into the other cards' memory. A word is its own flag, so there is no host in the loop.
* **KV**: the model's own fp4 format, 288 bytes for a key/value latent plus 68 for an index key. This is smaller than an 8-bit
  key / 4-bit value cache would be, because one latent serves as key and value. The 128-row windows are bf16.
* **Engram**: FP8 rows as published, read ahead of the layers that use them.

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
| `src/dsv41_tp5_rt.hpp` | the engine's own small Level Zero layer |
| `src/dsv41_tp5_pipe.hpp` | the interface `src/main.cpp` uses |
| `kernels/dsv41_tp5.cl` | decode and card sums, 128 GRF |
| `kernels/dsv41_tp5_pre.cl`, `_att.clh` | prompt kernels, 256 GRF |
| `tools/tp5_test.cpp`, `tools/tp5_ref.cpp` | comparison with the pipeline engine, rates, per-kernel times |

## Notes for whoever tunes this next

* No kernel may spill. A kernel with scratch memory, run once, made the wide prompt kernels up to three times slower for the
  rest of the process.
* A 256-GRF kernel with 16 threads a group runs 64 groups at once on a B70. A batch of 65 takes as long as two batches of 64.
* Threads of a group that share an operand miss the L1 at the same moment, and every miss goes to the L2 by itself. One
  thread that prefetches for the others doubled the dense projections. Prefetching operands that nobody shares cost speed.
* Local memory is taken from the L1, so keep it small.
* Stores that do not fill 64-byte lines are slow enough to dominate a kernel.
* The card sums are about 17 % of the prompt time (24 GB/s each way). Two chunks in flight, with the copy engine moving one
  chunk's sums while the other computes, would hide most of that. It is not done.
