# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`17.2K` @ 36K, **`17.0–17.5K` @ 128K**, `17.2K` @ 198K, `16.6K` @ 256K, `16.3K` @ 512K, `15.3K` @ 813K, `14.6K` @ 961K, `0.275 s` cached `3.49M eff tok/s`, `238.4×`) and decode (`244.2` std 1u OFF / `257.4–281.6` code / **`489–521` `COPY=1` verbatim file rewrite & OpenAI `prediction` (`+62%`)** / `199.6` @ 961K / **`1,860.2` @ 126u OFF [ALL 23 levels `1..126` SLO PASS, `1.28 s` TTFT p95, `17.6 tok/s` mean / `15.3` min, exact batch argmax] / `1,998–2,015` `copies 126` / `1,474.4` @ 104u ON [SLO PASS, `1,549.1` peak @ 126u]**), **`150/150 (100.0%)` OpenAI API/Tools/JSON/Logprobs conformance**, **`28/30` AIME 2025 `c=8` & AIME 2024 `c=8` / `27/30` AIME 2025 `c=1` (`0` wrong answers across 90 solves!)**, **collision-free Vision Prefix Caching (`3.1–7.6×` faster warm follow-ups)**, tunable **`BIG_SLOTS=2`** (`SLOTS=82 BIG_SLOTS=2` dual-1M concurrent profile), **`4.40×` lower warm burst TTFT (Packed CED)**, **`83.0%` MMLU-Pro 200 (`87.0%` paired OFF / `86.0%` ON)**, **`96.5%` GSM8K**, **`95.1%` HumanEval**, `100%` RULER MN & QA (`16K–256K`), **`100%` JSON & Tools (`0` DSML leaks)**, exact **`0.0210 / 0.1061 nats` KL (`1.5636` PPL)**, and **`439.5–446.2 GiB` peak RAM / `0.0 MiB` swap @ `961K`**.
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference, sets `DSGB10_WIDE_BF16RS=0`) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, `DSGB10_PF_RSB=16,8,8`, `DSGB10_DRAFT_FP4=111` 488T MXFP4 batch draft head, `--slots 126 --big-slots 1`, 128-bit `ctl`, `DSGB10_WIDE=640`, chunked wide Markov, single-read tiled BF16X LM-head GEMM `DSGB10_HEAD_GEMM=1`, 1-read 320T `k_rmsnorm_5120`, stream-overlapped `DSGB10_WIDE_PIPE=4` + `DSGB10_WIDE_ATTN_PIPE=2`, fused `sparse_attn` FP8 epilogue, 126-slot exact-solo `DSGB10_COPY=1`, one-pass `Draft::accept_wide`, 100%-lossless packed cold & warm-prefix/Packed-CED `kCmdBatchPrefill`, collision-free Vision Prefix Caching, `150/150` hardened `dsfront`, and `10.96–12.00 GiB` session store).

## Flag Comparison

| Subsystem | Flag | `max-speed` | `lossless` | Notes |
|---|---|---|---|---|
| **Interconnect** | `DSGB10_RING_DIRECT` / `RING_RSBAL` | `3` / `1` | `3` / `1` | 100% lossless ConnectX-7 ASIC hairpin (`USE_HAIRPIN=1`) |
| **Prefill DP** | `DSGB10_PF_DP` / `PF_SH` | `1` / `1` | `1` / `1` | 100% lossless row-sharded DP=4 attention + overlapped shared expert |
| **Prefill QK** | `DSGB10_PF_ATTN32` | `3` | `1` | `3` = Blackwell 488-TFLOPS NVFP4 sparse QK + FP8 window QK; `1` = exact FP16 |
| **Prefill `wo_a`** | `DSGB10_PF_WOA_FP8` | `1` | unset | `1` = fused MXFP8 attn out + 244-TFLOPS FP8 `wo_a` w/ vectorized FP4 epilogue (`36.5 → 17.5 ms/chunk`) |
| **Prefill Dense FP4 (Wave 11D)** | `DSGB10_PF_DENSE_FP4` | `12` | unset | `12` = 488-TFLOPS `128×128×128` 3-stage MXFP4 `wo_b` + DP shared expert (`wob4+sh4`, L2..19; frees `~0.7 GiB`/rank FP8 weights, `17.5K tok/s` @ 128K, bit-identical `0.02097` prefill KL) |
| **Prefill MoE FP4** | `DSGB10_PF_MOE_FP4` | `1` | unset | `1` = 488-TFLOPS MXFP4 MoE prefill w/ `sO`-coalesced 128 B L2 atomics + half-size MXFP4 `agF` |
| **Prefill MoE** | `DSGB10_PF_MOE_AT` / `AT_BF16` / `BF16RS` / `RSB` | `10` / `1` / `1` / `16,8,8` | `0` / unset / unset / `16,8,8` | L2-resident ping-pong BF16 atomic strip combine + BF16 RS wire (`RSB=16,8,8` cuts `dnRS` `-5.3 ms/chunk`) |
| **Prefill mHC (Wave 11D)** | `DSGB10_PF_MHC_PARTS` / `PF_MHC_R` | `1` / `16` | unset / unset | 1-part mHC boundary + 1-wave `R=16, S=2` (3 CTAs/SM, bit-exact, `-1.8 ms/chunk`) + fused `xq4/xs4` epilogue |
| **Decode Dense FP4 + Fused Norm (Wave 10E)** | `DSGB10_DEC_FP4` / `DEC_FP4_SKIP` | `15` / `2` | unset | Startup GPU MSE-optimal MXFP4 L3 dense decode across all `1..16` rows (`sh+wob+woa+wqb`, layers `0,1,39` exact FP8) + Wave 10E 0-bit-diff fused `q_norm + wqb_4` (`gemv_mxf4_norm`, eliminating 37 `rmsnorm(1280)` launches/step) |
| **Decode Gate FP8 + Fused Norm (Wave 10E)** | `DSGB10_DEC_GATE` | `1` | unset | Startup GPU FP8-L1 decode router gate across `1..16` rows (L2..38, keeping L0/L1/L39 exact BF16, `-73 MB`/step) + Wave 10E 0-bit-diff fused `ffn_norm + gate_8` (`gemv_fp8w_f32_norm`, eliminating 37 `rmsnorm(5120)` launches/step and slashing matched decode KL **`-40.0%`: `0.1766 → 0.1061 nats`**!) |
| **L2 Prefetch** | `DSGB10_L2PF` | MXFP4-tight (`w1=60..w4=35`) | FP8-sized (`w1=110..w4=60`) | **100% bit-exact:** right-sized L2 prefetch budgets for MXFP4 weights (`-1.3 ms`/step, `+10–14 tok/s` 1-user) |
| **Drafter FP4 (Wave 11C)** | `DSGB10_DRAFT_FP4` | `111` | `111` | **100% output-lossless:** 488T `mma_mxf4_k64` batch draft head (`bit 64`) + MXFP4 shared experts & batch `wq_b/wo_a/wo_b` (bit `32` keeps solo `c=1` draft dense FP8) |
| **Wide MXFP4 & Gate (Wave 11C)** | `DSGB10_WIDE_FP4` / `WIDE_THRESH` / `WIDE_COST` | `15` / `0.12` / `24,2.2,70,0.24` | unset / unset / `24,2.2,57,1.1` | 488-TFLOPS MXFP4 wide decode (`wqb + wob + FP8 gate_8 + sh4`) + calibrated lossless wide gate unlocking **`1,860.2` tok/s @ 126u OFF (ALL 1..126 SLO PASS) & `2,015.3` `copies 126` & `1,474.4` @ 104u ON (SLO PASS)** |
| **126 Slots, Dual-1M & Vision Prefix Cache (Wave 11E)** | `--slots` / `--big-slots` / `DSGB10_WIDE` / `BATCH_PREFILL` / `WAIT_MS` | `126` / `1` / `640` / `1024,4` / `6,5,35` | `126` / `1` / `640` / `1024,4` / `6,5,35` | **100% lossless:** `1× 1M + 125× 64K` slots (`141 <= 144` units, `0.0 MiB` swap @ `961K`, `10.6–12.9 GiB` OS `MemAvailable`; or `--slots 82 --big-slots 2` for `2× 1M + 80× 64K`), 128-bit zero-overhead `ctl`, `640`-row wide buckets (`kNumWideBuckets=30`), `kMarkovChunk=64`, collision-free vision prefix caching (`3.1–7.6×` faster warm image follow-ups, `0` hash collisions) |
| **Packed Cold & Warm/CED Burst Prefill (Wave 9B + 10C)** | `DSGB10_BATCH_PREFILL_PACKED` / `WARM` / `MAXLEN` / `MINTOK` | `1` / `1` / `1024` / `384` *(defaults)* | `1` / `1` / `1024` / `384` *(defaults)* | **100% lossless:** `kCmdBatchPrefill` handles both cold bursts up to `1024` tokens (`6.64×` lower mixed-length p99 TTFT) AND warm shared-prefix bursts via exact 40-layer warm packed prefill + **Packed CED (`kFlagPrefillCed=128`)** (`4.40×` lower 16-agent 7.1K shared-system-prompt p95 TTFT: `3,261 → 742 ms`, `16/16` exact factual recall, `8.1–11.3K tok/s`) |
| **Wide Kernel Suite (Wave 7B–11C)** | `DSGB10_HEAD_GEMM` / `WIDE_PIPE` / `WIDE_ATTN_PIPE` / `WIDE_PIPE_BLOCKS` / `WIDE_ATTN_SPLITS` / `WIDE_BF16RS` | `1` / `4` / `2` / `12` / `1` / `1` | `1` / `4` / `2` / `12` / `1` / `0` | Single-read tiled BF16X LM-head GEMM (`M=32..640`), 1-read 320T `k_rmsnorm_5120`, stream-overlapped wide MoE & attention `wo_b` bulk AR+HC (`WIDE_PIPE=4`, `WIDE_ATTN_PIPE=2`), fused `sparse_attn` MXFP8 epilogue, single-read wide compressor GEMM, dynamic GPU short-ctx `index_dense`, adaptive `sparse_attn` splits, multi-CTA OEA, wide `l2pf` skip, vectorized `hc_post_pre`, chunked wide Markov, parallel 128-thread batch gate |
| **Exact Math, DSML & JSON Guards (Wave 7C + 11A/B)** | `DSGB10_THINK_EXACT` / `DSML_EXACT` / `FLAG_EXACT` | `1` / `1` / automatic | `1` / `1` / automatic | **100% lossless:** `THINK_EXACT=1` forces exact argmax inside `<think>...</think>` (**`28/30` AIME 2025/2024 `c=8`, `27/30` `c=1`, `0` wrong answers**); `DSML_EXACT=1` guards tool-call blocks (`0` DSML leaks); `FLAG_EXACT` forces exact sampling on `response_format` JSON (**`150/150` OpenAI API conformance**) |
| **Opt-in Batch Relax** | `DSGB10_RELAX_BATCH` / `_GAP` / `_P` / `_THRESH` | unset (`0`, exact argmax) | unset | Opt-in near-tie batch spec accept w/ per-slot `NOREP=2048` (kept OFF by default to preserve exact batch argmax) |
| **96-Slot Copy-Draft Graph (Wave 8–10)** | `DSGB10_COPY` / `EXACT_SOLO` / `WIDE_EXACT` / `NORM_EXACT` | `1` / `136` / `95` / `1` | `1` / `136` / `95` / `1` | **100% lossless:** 1-entry exact-solo copy-step graph (`nbents = cg ? 1 : sp.bents`, `0.22 GiB` VRAM at 96 slots, `0.0 MiB` swap at `961K`), boosting verbatim file edits & OpenAI `prediction` to **`520.6 tok/s` decode / `488.6–515.3` E2E (`+62%`)** |
| **Confidence Gate** | `DSGB10_CF_MLP` | `cfmlp_wave3.bin` | `cfmlp_cml.bin` | Wave-3 recalibrated MLP (`Val BCE 0.371`) vs upstream gate |
| **Draft Depth** | `DSGB10_DRAFT_MAX` / `DRAFT_DYN` | `7` / `3` | `7` / `5` | Speculative tree depth & dynamic cutoff |
| **Relaxed Spec** | `DSGB10_RELAX_P` / `THRESH` / `MAXT` / `TGAP` | `0.005` / `0.05` / `0.25` / `1.8` | unset | High-probability relaxed draft acceptance under `CERT=1` |
| **Anti-Repetition** | `DSGB10_RELAX_NOREP` | `2048` | unset | Device-side 2048-tok trigram + 32-tok bigram guard (`0.00%` 8K loop) |
| **Solo MoE Prune** | `DSGB10_MOE_PRUNE` / `DSML_EXACT` | `0.14,4,1.0,1,0` / `1` *(default)* | unset / `1` | Row 0 protected (`0.14,4`); draft rows keep shared experts + top-1 singleton; `DSML_EXACT=1` automatically upgrades DSML tool-call blocks (`tok 128825`) to exact `kTopK=6` MoE + exact sampling (`0/764` BFCL v3 leaks, `100%` JSON & Tools) |
| **Wide Batch OEA** | `DSGB10_OEA` / `MOE_PRUNE_WIDE` | `1,24,9` / `0.0,2,1` | unset | Compact `k0=1` core with `top-24` pool and guaranteed `min-2` experts/tok |
| **Drafter Weights** | `--draft-weights` | optional | optional | 100% lossless external self-distilled `.mtp.dsw` (`DRAFT_WEIGHTS_TEMPLATE`) |

## Long-Context Agents (10 Slots of 800K)

For a few agents with long prompts, in `.env`:

```bash
MAX_CTX=819200
SLOTS=10
BIG_SLOTS=0              # 0: every slot covers MAX_CTX
WIDE_ROWS=64             # 10 sessions x (1 token + 5 drafts) = 60 rows at most
# --slice 0: an 11th request queues; without it, requests take turns. --session-gib: the session store's cap (default 12)
PICO_EXTRA="--slice 0 --session-gib 8"
```

**Symptom it addresses.** Streams stop and start while decoding. In `rank.0.log`, requests end with many `slices`, a long
`paused` time and few `tokens in batches`.

**Cause.** With `BIG_SLOTS=1`, one slot holds 1M positions and the others `MAX_CTX / 16` = 64K.

- The engine reserves `prompt + max_new_tokens` (`need_of` in `engine/server/serve.cpp`), and `dsfront` defaults
  `max_tokens` to 32,768. At that default, every prompt over 32,768 tokens needs the big slot.
- While requests wait for a slot, those running get turns of `--slice` tokens (64), then pause.

**Baseline** (2026-12-08, 496 requests, `MAX_CTX=1048576 SLOTS=96 BIG_SLOTS=1`, about 5 requests running when sampled):

| Prompt tokens | Requests | Mean time paused |
|---|---:|---:|
| up to 32,768 | 33 | 0.4 s |
| 32,769 to 65,536 | 54 | 19.7 s |
| over 65,536 | 409 | 11.0 s |

Requests of 50 tokens or more that paused for over 1 s had a median of 38 tok/s including the pauses; the others, 110 tok/s.

**First step: 16 slots of 512K** (`MAX_CTX=524288 SLOTS=16 BIG_SLOTS=0 WIDE_ROWS=128`, `--slice 0`).

*Synthetic* (2026-12-08, just after the restart: 5 requests at once, cold prompts of about 42K tokens, 910 to 1,172
tokens out, default `max_tokens`). All 5 decoded in one batch at 37 to 40 tok/s each, about 180 tok/s together. Once the last
prefill was done, the longest gap in any stream was 96 ms. Before that, the 5 prefills ran one after another (2.7 to 2.8 s each),
and the first stream waited 11.2 s for the other four. The session store grew from 4.58 to 12.00 GiB per rank; available
host memory on rank 0 at ready went from 14.57 to 8.08 GiB.

*Real traffic* (3,636 requests, 2026-12-08 12:11 to 2026-12-09 01:04):

| Prompt tokens | Requests | Mean time paused | Longest |
|---|---:|---:|---:|
| up to 32,768 | 895 | 0.8 s | 13.6 s |
| 32,769 to 65,536 | 202 | 0.7 s | 11.8 s |
| over 65,536 | 2,539 | 0.7 s | 42.4 s |

The median was 62 tok/s including the pauses (requests of 50 tokens or more). Three things led to 10 slots of 800K:

- **512K was too short.** 67 prompts were within 32,768 tokens of the limit, and two conversations stopped at 523,144 and 524,062.
- **16 slots were more than needed.** Of about 13,400 s of batched decoding, 17 s had more than 8 streams (9 at most).
- **Memory was tight.** Rank 0 had 5.2 GiB available and its swap grew from 0.6 to 2.1 GiB, hence `--session-gib 8`.

**Now: 10 slots of 800K** (2026-12-09, synthetic, just after the restart; cold prompts, default `max_tokens`):

| Test | Result |
|---|---|
| 5 prompts of 42K at once | one batch, 38 to 41 tok/s each; longest gap after the last prefill 93 ms |
| 11 prompts of 42K at once | 10 in one batch, 26 to 30 tok/s each, about 270 tok/s together; the 11th queued (first token at 57 s) |
| 1 prompt of 601,904 | prefill 39.2 s (15,372 tok/s), then 84 tok/s |

With 10 at once, the first stream waited 24 s for the other nine prefills. At ready, rank 0 had 12.25 GiB of host memory available
(8.08 with 16 slots and a 12 GiB store), and its swap did not grow in the tests. Not measured yet: real agent traffic.

| | `96 / 1` at 1M | `16 / 0` at 512K | `10 / 0` at 800K |
|---|---:|---:|---:|
| Prompts over 32K decoding together (default `max_tokens`) | 1 | 16 | 10 |
| Slot state per rank (calculated) | 6.6 GiB | 7.0 GiB | 6.8 GiB |
| Session store per rank | 4.58 GiB | 12.00 GiB | 8 GiB at most |
| Largest context | 1,048,576 | 524,288 | 819,200 |

A slot takes about 890 bytes per position per rank: 0.68 GiB at 800K, 0.87 GiB at 1M. Other sizes: `SLOTS=12 WIDE_ROWS=80` at
800K (8.2 GiB), or `MAX_CTX=1048576 SLOTS=8 WIDE_ROWS=64` (7.0 GiB). Neither has been run.

**Costs and limits**

- Prompts of 819,200 tokens or more are refused.
- A changed `MAX_CTX` invalidates the kept sessions, so each conversation's first turn after the restart is a cold prefill.
- A prefill still runs whole while the other streams wait. The longest took 20 s in the baseline
  and 32 s with 16 slots; an uncached prompt near 800K would take nearly a minute.

**Check after a restart**

```bash
grep -E 'session store:|ready after' ~/dsgb10/service/logs/rank.0.log
grep -E 'slices, paused' ~/dsgb10/service/logs/rank.0.log | tail
```

`slices` does not drop to 1, because each new request still pauses the others for its prefill. `paused` should fall to about
the length of those prefills, and most tokens should be `in batches` when several requests run.

## One-Off Experiments

Use `PICO_EXTRA` without editing scripts. `start.sh` sources `.env` after the shell's variables, so a variable that `.env`
sets (`PICO_EXTRA=""` included) wins over the command line: change it in `.env`, or remove it there first.

```bash
PICO_EXTRA="--setenv DSGB10_PF_PROF=1" ./start.sh
```
