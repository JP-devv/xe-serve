# DeepSeek-V4.1-Flash on five Arc Pro B70 (`--tp 5`)

`--tp 5` runs the whole text model of the EXL3 2.25 bpw checkpoint on five B70 cards: all 40 layers, the output head, the DSpark
layers and a KV of up to 524,288 tokens. The Engram tables stay on the SSD (their scales, 6 GB, are read into RAM). Long contexts
push out what is used least, see "Memory". The vision tower is not loaded: this engine is text only. All cards work on
every token together (tensor parallel), so one stream gets the speed of the whole box.

## Run it

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ONLY_STEMS=dsv41_tp5,dsv41_tp5_pre KERNEL_DEVS=bmg_g31 ./kernels/build_all.sh
./build/xe-serve --serve --model <exl3 dir> --engram-dir <dir with the Engram shards> \
    --tp 5 --devices all --max-seq 524288 --port 8000
```

* Loading takes about 50 s. One request runs at a time.
* DSpark drafting is on by default (`--dspark 0` turns it off and frees its memory).
* The KV is k8v4 by default: 8-bit keys for the attention scores, 4-bit values. `--kv-quant fp4` uses the 4-bit latents for both, as
  the model was trained, in 2.4 times less memory.
* The engine sets `ForcePreemptionMode=3` for the compute driver (unless the environment has it). The driver otherwise reserves
  184 MiB a card to save threads in the middle of a kernel.
* A prompt longer than `--max-seq` gets a 400 error; an answer that reaches it ends with `length`.
* A prompt whose kernels or transfers do not finish within seconds is started again from its first token, and the log says what
  each card was waiting for. If a card does not come back the process ends with status 70, so run it under something that
  restarts it (`Restart=on-failure`).
* A GPU process that exits while `nvtop` reads its fdinfo can hang the xe driver and the machine (seen once, Linux 7.0). A
  preloaded library that calls `prctl(PR_SET_DUMPABLE, 0)` keeps `nvtop` away from the server.
* The engine leaves 256 MiB of every card free, and about 230 MiB once it has run. Any program that opens the compute driver takes
  186 MiB of every card while it runs, and `xpu-smi` does too. With less than that free, the machine froze once in the middle of an
  answer while a monitor ran `xpu-smi`; the kernel had it waiting for a buffer move. With the reserve, 760 such calls during ten
  minutes of prompts and answers did no harm. There is room for one such program at a time, not for two.
* Peer access between all five cards is required (resizable BAR, one PCIe switch or root complex).

## Memory

| MiB | All cards | |
|---|---|---|
| Experts and shared experts | 145,000 | on the cards, always |
| Attention, head, norms | 3,900 | on the cards, always; the attention on cards 0-3 |
| DSpark's experts, 3 bits | 4,900 | the hardly ever used ones are left out first |
| Token embeddings | 1,262 | go to RAM after that |
| KV, k8v4 | 4,400 at 524,288 tokens | a full copy on each of cards 0-3: 2.2 KB a token and card (fp4: 0.9 KB) |

The loader places everything else first, then looks at the free memory and chooses how the experts' tiles are split between card 4
(which has no KV) and the others, and what has to go. With k8v4:

| `--max-seq` | Not on the cards |
|---|---|
| 65,536 | 48 of the 384 draft experts, left out |
| 262,144 | 160 of the 384 draft experts, left out; the token embeddings, in RAM |
| 524,288 | 256 of the 384 draft experts, left out; the token embeddings, in RAM |
| 600,000 | 304 of the 384 draft experts, left out; the token embeddings, in RAM (loads, not tested further) |

Why these two. The kernels read the embeddings straight from RAM, 10 KB a token. Draft experts only propose tokens, and the main model
decides about every one of them, so leaving some out costs accepted drafts and not quality. In 4,800 tokens of a dozen prompts 117 of them were never
picked, the coldest 160 got one pick in 300 and the coldest 256 one in 14. The router picks among the ones that are there. Reading the
other 256 from RAM was slower than doing without: 150 against 158 tok/s over sixteen other prompts. The main experts have no such cold
set: which are rare depends on the text, and the coldest ones still got 2 % of a chat's picks. The KV is searched and read all over at
every token.

## Measured (five B70, PCIe 4.0 switch, i7-13700K, stock clocks, `--max-seq 524288`, k8v4)

| Decode | Result |
|---|---|
| One token a step, short context | 9.0 to 9.2 ms, about 110 tok/s |
| One token a step, 131k / 262k / 520k tokens in the context | 9.4 / 9.4 / 9.6 ms, 104 tok/s or more |
| With DSpark, greedy, test tool | 190 and 222 tok/s (3.3 and 3.9 tokens a round of 18 ms) |
| With DSpark, over HTTP, sixteen prompts in six languages | 130 to 213 tok/s by how predictable the text is, 158 to 162 over all |

| Prompt, test tool | Engram rows from the SSD | Engram rows in the RAM cache |
|---|---|---|
| 2,048 tokens | 4230 to 4520 tok/s | 4970 tok/s |
| 2,560 tokens | 3990 to 4130 tok/s | 4535 tok/s |
| 3,072 tokens | 4440 to 4570 tok/s | 4990 tok/s |
| 4,096 tokens | 5420 to 5600 tok/s | 6060 tok/s |
| 8,192 tokens | 6450 to 6560 tok/s | 6860 tok/s |
| 22,528 tokens | 7140 tok/s | 7250 tok/s |
| 131k tokens | 6840 tok/s | |
| 262k tokens | 6120 tok/s | |
| 520k tokens | 5420 tok/s, 96 s | |

Over HTTP, first token included, rows from the SSD: 1.7k tokens 3450 tok/s, 2.8k 4240, 4.0k 5290, 5.2k 5490, 6.5k 5980, 12.8k 6900,
23.9k 7420, 48.8k 7480, 240k 6280, 430k 5610.

First token over HTTP (median of 8 new prompts): 57 tokens 0.12 s, 214 0.16 s, 413 0.20 s, 782 0.27 s, 1.5k 0.39 s, 3.3k 0.65 s. The next
turn of a conversation 0.07 to 0.17 s, with 15k or 41k tokens before it. Two answers of 5,800 and 8,000 tokens ran at 147 and 219 tok/s
without slowing down, the longest pause between two pieces was 30 ms.

Prompts of less than about 3,500 tokens stay below 5000 tok/s. The last 2,400 or so rows of every prompt have to go through all 40
layers (the rows before them stop at layer 20, which is exact: later layers only keep a window of 128 rows), and the first Engram
rows take 40 to 50 ms from the SSD, about 36,000 reads at the drive's million a second.

Quality was compared with the pipeline engine (`--pp`) of this repository on the same checkpoint: the mean negative
log-likelihood of 255 prompt tokens is 0.841 to 0.847 against 0.839 (the top token agrees on 249 of 256 rows or more), and 48 of 48
greedy tokens agree when both follow the same text. This is a small sample, not a benchmark suite.
Three facts hidden in 93k, 240k and 430k token prompts were all found. Beyond 2k tokens there is no comparison with the
pipeline engine, only such retrieval tests.

## Layout

* **Attention**: cards 0 to 3 hold 16 heads each. Card 4 holds none, which leaves it room for more expert tiles.
* **Experts**: the 2304 hidden columns are cut in 18 tiles of 128. Three cards hold 4, two hold 3; card 4 has 4 of most experts.
  Every card works on every expert; two sums a layer join the parts. Card 4 also routes: it has the least to do in the attention.
* **Sums, decode**: uncached stores into the other cards' memory. A word is its own flag, so there is no host in the loop.
* **Sums, prompts**: the copy engines carry the rows from card to card (26 GB/s out of every card at once, 2 us from one card's
  event to the next card's queue), and no thread waits for them. A layer runs in slices of rows; the sum of one slice travels while
  the next is computed. Batches of experts whose rows are routed already run before the last slice's sum is there, and the ones
  that the next layer needs last run last.
* **Embeddings**: each card holds some of the columns of every token and sends them to the others at the start of a step.
* **KV**: 4-bit E2M1 codes with one E4M3 scale per 16 values, 288 bytes for a key/value latent plus 68 for an index key. This is
  the model's own format, not a compression added here: DeepSeek's `inference/model.py` applies
  `fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)` before it writes `compress_kv_cache`, and trained with it.
  One latent serves as key and value there. k8v4 adds the latent as 8-bit keys for the scores, 512 bytes; the values are the 4-bit
  codes. On the short comparisons below, the two give the same scores within the noise. The 128-row windows are bf16.
* **Index**: eight layers rank all the keys of the context. The four source layers score every key and keep the best of each
  block of 8: the 512 best keys must be in the 512 best blocks, so the exact search looks at 4,096 keys and not at all of them.
  Layers 24 to 36 only look at layer 20's best 2,048 blocks, as in the model, and score just those.
* **Engram**: FP8 rows as published, read ahead of the layers that use them with io_uring, eight threads with a ring each (about
  36,000 rows of 256 bytes in 45 ms), behind a cache of a million rows.

## What is not bit-exact against the checkpoint

* The experts' sign / scale vectors are stored in 8 bits (sign and 7 bits of magnitude per 128 values). The error is about
  0.1 %, and it saves 250 MB a card.
* The experts of the three DSpark layers are requantised from 4 to 3 bits. They only propose tokens, and every token of an answer
  is the main model's choice. The same holds for the draft experts that are left out.
* Greedy text with drafting is not letter for letter the text without it. Rejected drafts leave nothing behind: the scores after them are
  the same bit for bit, whatever was rejected (`TP5_ROLL=<prompt tokens>` of the test tool). But the rows of one step share their
  experts, which are then summed in another order than for a token alone. After the first layer nine rows of ten are still
  identical and the others are off by 5e-5 at most (`TP5_SLOT=<position>`); 40 layers make that 0.02 in the log-probability of the
  top token on average, 0.5 at worst, and close calls can fall the other way. The mean negative log-likelihood of 384 tokens was
  1.480 a token at a time, 1.475 in steps of six and 1.480 in steps of eight.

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

* Test with every CPU core busy. One host thread drives each card, and a race between two of them (an expert list rewritten before
  another thread had read it) showed once in ten million prompt tokens on an idle machine and within seconds on a loaded one.
  `TP5_SOAK=<seconds>` of the test tool fills a context with prompts over and over and compares the logits of every pass bit by bit.
* No kernel may spill. A kernel with scratch memory, run once, made the wide prompt kernels up to three times slower for the
  rest of the process.
* "0 spills" is not enough. An array of accumulators that is indexed by a variable once lives in scratch memory, is written there
  at every step, and the build log does not mention it. Unrolled loops with constant indices made the expert kernels 40 % faster.
  Look for `per_thread_memory_buffers` in the `.ze_info` of the binary, or for `.ss[` in its disassembly.
* An uncached store of a large local buffer runs at 20 GB/s. Store as usual and let the event (host scope) flush the caches; load
  uncached only what another card wrote.
* Pin the clock floor (`min_freq`) for microbenchmarks, or the readings vary by 30 %.
* Threads of a group that share an operand miss the L1 at the same moment, and every miss goes to the L2 by itself. One
  thread that prefetches for the others doubled the dense projections. Prefetching operands that nobody shares cost speed.
* Local memory is taken from the L1, so keep it small.
* Stores that do not fill 64-byte lines are slow enough to dominate a kernel.
* The attention of a decode step reads 512 picked latents that lie all over the KV. Fetching a latent's values while its keys are scored
  took the kernel from 28 to 13 us.
* The 65th work-group costs as much as the next 64: cut the work so that batches come out full.
