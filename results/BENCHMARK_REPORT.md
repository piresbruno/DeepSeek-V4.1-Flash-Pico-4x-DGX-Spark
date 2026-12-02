# 4× NVIDIA DGX Spark — Wave 11 Full Local Benchmark, API Conformance & AIME Report

**Date:** 2026-12-01  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 11 commits `a71a53a` (11A API/Tools/JSON), `bdff4b7` (11B `THINK_EXACT=1`), `a388d92` (11C 488T draft head + wide sh4), `8576d94` (11D `128×128×128` MXFP4 prefill GEMMs + `PF_DENSE_FP4=12` + `PF_MHC_R=16`), `0d71887` (11E 126 slots + `WIDE=640` + `BIG_SLOTS=2` + Vision Prefix Caching), `079651a` (11A+ `FLAG_EXACT` JSON exact sampling)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 11 Highlights

Wave 11 (`a71a53a`..`079651a`) closes every single API conformance and AIME math gap while simultaneously raising concurrency to **126 slots**, breaking **2,015 tok/s** wide decode, pushing cold prefill to **17.5K tok/s**, adding **dual-1M (`BIG_SLOTS=2`)** support, and shipping **collision-free Vision Prefix Caching** — all at **bit-identical cold KL (`0.02097` prefill / `0.10606` matched, `1.5636` PPL)** and **`0.0 MiB` swap @ `961K`**:

1. **150/150 (100.0%) OpenAI API, Tools, JSON & Logprobs Conformance (`a71a53a` + `079651a`):**
   - Wired `logprobs` + `top_logprobs` (`0..=20`), `GET /v1/models/{id}` + strict `model` 400/404 validation, strict schema validation (`messages`/`tools`/`tool_choice`/`response_format`/`stop`/params), `parallel_tool_calls: false` enforcement, zero-buffering streaming + non-streaming markdown fence stripping (`JsonFenceFilter`), and wire `FLAG_EXACT` (`1<<5`) / device `kSampExact` (`1<<29`) forcing exact sampling on every `response_format: json_object` / `json_schema` request.
   - Verified **`150/150 (100.0%)`** live in `38.5 s` (`http_auth 10/10`, `validation 63/63`, `core_chat 18/18`, `tools 38/38`, `json_schema 21/21`, `cargo test --lib` 49/49 PASS).
2. **28/30 AIME 2025 & AIME 2024 Math @ `c=8` (`27/30` @ `c=1`) — Zero Wrong Answers Across 90 Solves (`bdff4b7`):**
   - Expanded per-slot GPU `dsml_state` to `4*kMaxUnits` tracking `<think>` (`128821`) / `</think>` (`128822`) / EOS (`1`); `DSGB10_THINK_EXACT=1` (default ON) forces exact argmax inside `<think>` while keeping full `MOE_PRUNE` + `OEA` speed.
   - **AIME 2025 `c=8` (`max_tokens=24576`):** **`28/30 (93.3%)`** (`407.3 agg tok/s`, up from `23/30`, matching the lossless 1120 recipe ceiling at 4× concurrency, `28/28 = 100%` on completed solves!).
   - **AIME 2025 `c=1` (`max_tokens=24576`):** **`27/30 (90.0%)`** (`159.5 avg / 198.5 peak tok/s`, up from `25/30`, `27/27 = 100%` on completed solves!).
   - **AIME 2024 `c=8` (`max_tokens=24576`):** **`28/30 (93.3%)`** (`370.8 agg tok/s`, `28/28 = 100%` on completed solves!).
   - **Total across all 90 AIME solves:** **`83/83 (100.0%)`** accuracy on every completed solve (`0` mathematical errors; all 7 misses were length cutoffs).
3. **126 Slots (`WIDE=640`) Breaking `2,015.3 tok/s` & `1,860.2 tok/s` Goodput SLO PASS Across ALL `1..126` Streams (`a388d92` + `0d71887`):**
   - 488-TFLOPS `mma_mxf4_k64` FP32-output batch draft head (`DSGB10_DRAFT_FP4=111`, 100% output-lossless), MXFP4 wide shared expert (`DSGB10_WIDE_FP4=15`), `DSGB10_WIDE_PIPE=4`, `kMaxSlots = kMaxSess = kMaxEnts = kWideEnts = 126`, `kMaxRows = 640`, `kMaxUnits = 144`, `kNumWideBuckets = 30`, `kMarkovChunk = 64` (`spec_batch_test`: `39,931,808` checks, `0` failed).
   - **Goodput OFF @ `n=126`:** **`1,860.2 tok/s`** (`17.6 tok/s` mean / `15.3` min, `1.28 s` TTFT p95, **ALL 23 levels `1..126` SLO PASS**); `bench_t copies 126`: **`1,998.1 – 2,015.3 tok/s`**.
   - **Goodput ON @ `n=104`:** **`1,474.4 tok/s`** (`15.2 tok/s` mean, `1.43 s` p95, **SLO PASS**; peak **`1,549.1 tok/s`** @ `n=126`, `1.74 s` p95).
   - **Dual-1M Long-Context Profile (`SLOTS=82 BIG_SLOTS=2`, `2× 1M + 80× 64K = 112` units):** Verified 2 simultaneous `76,847`-token requests completing in **`9.00 s` wall** with `100%` exact needle recall and `0 MiB` swap.
4. **Cold Prefill Past 17.5K tok/s (`8576d94`, Bit-Identical `0.02097` KL):**
   - Upgraded `gemm_mxf4_k64_p`, `gemm_mxf4_woa_p`, and `gemm_mxf4_swiglu_p` to **`128×128×128` 3-stage 8-warp** Blackwell MXFP4 GEMMs + 488T MXFP4 DP shared expert (`DSGB10_PF_DENSE_FP4=12`, L2..19, freeing `+0.30 GiB`/rank VRAM) + fused mHC `xq4` & 1-wave `R=16, S=2` (`DSGB10_PF_MHC_R=16`).
   - Cold prefill: **`17,190 tok/s`** @ 36K, **`17,549 tok/s`** raw / **`17,020 tok/s`** std @ 128K, **`17,162 tok/s`** @ 198K, **`16,643 tok/s`** @ 256K, **`16,269 tok/s`** @ 512K, **`15,273 tok/s`** @ 813K, and **`14,640 tok/s`** @ 961K (`0.275 s` cached = **`3.49M eff tok/s`**, `238.4×`, **`0.0 MiB` swap**, `10.6–12.9 GiB` OS `MemAvailable`).
5. **Collision-Free Vision Prefix Caching & Inline ViT LRU Cache (`0d71887`):**
   - End-to-end `(start, rows, hash)` verification in both `dsfront` (`SessionTable::plan_images`/`finish_images` + 16-entry/160 MiB inline `data:` ViT LRU cache) and `dsgb10_rank` (`serve.cpp` `img_spans` prefix guard + skipped RDMA `images()` broadcast on cached turns).
   - Multi-turn image follow-up TTFT cut **`3.11×–7.63×`** (`0.440–1.029 s → 0.135–0.141 s`, `219/237` tokens cached), with **`0`** hash collisions on distinct same-size images (`cached=0`).

---

## 1. Concurrency & Goodput (`standard_bench`, Exact Batch Argmax)

### 1A. Thinking OFF (`max_tokens=512`, `t=0.0`) — ALL 23 Levels (`1..126`) SLO PASS

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO |
|---:|---:|---:|---|---|---:|:---:|
| 1 | 244.2 (244.2) | 226.5 | 150.5 / 150.5 | 3.47 / 7.18 | 444.7 | **PASS** |
| 2 | 124.0 (120.4) | 231.9 | 224.8 / 288.6 | 6.17 / 20.67 | 444.7 | **PASS** |
| 4 | 89.5 (85.3) | 325.3 | 291.5 / 292.2 | 9.22 / 30.09 | 444.8 | **PASS** |
| 8 | 65.9 (63.2) | 492.1 *(523.1 `bt`)* | 223.3 / 224.1 | 10.55 / 31.45 | 444.8 | **PASS** |
| 16 | 50.9 (48.2) | 751.0 | 291.4 / 294.8 | 13.89 / 40.73 | 444.8 | **PASS** |
| 32 | 38.1 (36.1) | 1,118.1 | 504.6 / 511.4 | 18.55 / 54.57 | 444.9 | **PASS** |
| 48 | 30.7 (27.9) | 1,300.2 | 580.4 / 590.5 | 22.93 / 66.26 | 444.9 | **PASS** |
| 64 | 26.0 (23.0) | 1,428.9 *(1,630.4 copies)* | 699.4 / 712.9 | 28.23 / 77.46 | 444.9 | **PASS** |
| 72 | 24.3 (22.4) | 1,560.6 | 753.5 / 768.4 | 29.95 / 84.77 | 444.9 | **PASS** |
| 96 | 20.2 (18.5) | 1,716.6 *(1,868.7–1,884.8 copies)* | 916.0 / 935.3 | 35.75 / 110.25 | 445.0 | **PASS** |
| 112 | 18.2 (16.4) | 1,775.8 | 1,092.8 / 1,113.6 | 39.80 / 111.86 | 445.0 | **PASS** |
| 120 | 17.1 (15.9) | 1,839.5 *(1,947.4 copies)* | 1,166.6 / 1,190.7 | 42.91 / 150.84 | 445.0 | **PASS** |
| **126** | **17.6 (15.3)** | **1,860.2** *(**1,998.1–2,015.3** copies)* | **1,254.5 / 1,276.0** | **40.08 / 121.53** | **445.1** | **PASS (MAX GOODPUT)** |

### 1B. Thinking ON (`max_tokens=768`, `t=0.0`, `DSGB10_THINK_EXACT=1`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO |
|---:|---:|---:|---|---|---:|:---:|
| 32 | 29.2 (27.6) | 866.2 | 572.6 / 578.9 | 27.97 / 93.60 | 445.4 | **PASS** |
| 64 | 20.3 (19.6) | 1,223.2 | 915.2 / 928.1 | 40.94 / 125.90 | 445.5 | **PASS** |
| 96 | 16.0 (15.3) | 1,434.7 | 1,265.9 / 1,284.4 | 51.80 / 155.53 | 445.7 | **PASS** |
| **104** | **15.2 (14.5)** | **1,474.4** | **1,238.3 / 1,432.9** | **54.06 / 161.16** | **445.8** | **PASS (MAX GOODPUT ON)** |
| 112 | 14.3 (13.7) | 1,490.7 | 1,338.6 / 1,629.6 | 57.00 / 169.67 | 445.8 | FAIL (`<15/u`) |
| 126 | 13.2 (12.6) | **1,549.1** | 1,282.0 / 1,742.0 | 61.76 / 182.51 | 445.9 | FAIL (`<15/u`) |

---

## 2. Context Depth Sweep (`0K → 961K`, Thinking OFF)

| Target Depth | Actual Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Decode @ Depth (tok/s) | Cached TTFT (s) | Cache Hit |
|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | — | 0.127 | 207.5 | — | — |
| 16K | 13,794 | 15,130.6 | 0.912 | 198.3 | 0.211 | 97% |
| 32K | 27,655 | 15,962.0 *(36K: **17,190**)* | 1.733 | 219.8 | 0.254 | 96% |
| 64K | 55,477 | 16,612.1 *(ON: **16,844**)* | 3.340 | 226.0 | 0.193 | 100% |
| **128K** | **110,800** | **17,020.1** *(raw 128K: **17,549**)* | **6.510** | **220.2** | **0.197** | **100%** |
| 256K | 221,580 | 16,642.5 *(198K: **17,162**)* | 13.314 | 204.1 | 0.222 | 100% |
| 512K | 443,622 | 16,269.2 | 27.268 | 202.9 | 0.223 | 100% |
| 813K | 812,771 | 15,272.6 | 53.218 | 211.3 | 0.295 | 100% |
| **961K (`probe_1m`)** | **960,944** | **14,640.2** | **65.638** | **199.6** | **0.275** (`3.49M eff`, `238.4×`) | **100.0%** |

Peak cluster RAM during `961K` probe: **`439.50 GiB`**, **`0.0 MiB` swap**, **`10.6–12.9 GiB` OS `MemAvailable`** across all 4 Sparks.

---

## 3. Quality, API Conformance, AIME & KL Gates

| Benchmark / Gate | Wave 11 Result | Notes |
|---|---|---|
| **Cold KL vs Lossless (`max_cached=0`)** | **`0.02097` prefill / `0.10606` matched KL / `1.5636` PPL** | Bit-identical to Wave 10; `exact_prefix_match = 11.9 tok` |
| **OpenAI API / Tools / JSON / Logprobs Suite** | **`150/150 (100.0%)`** in `38.5 s` | `http_auth 10/10`, `validation 63/63`, `core_chat 18/18`, `tools 38/38`, `json_schema 21/21` |
| **AIME 2025 (`math-ai/aime25`, 30 probs, 24K)** | **`28/30 (93.3%)`** @ `c=8` (`407.3 tok/s`) · **`27/30 (90.0%)`** @ `c=1` (`159.5 tok/s`) | `0` wrong answers across all 60 solves (`55/55 = 100%` completed) |
| **AIME 2024 (`aime_2024`, 30 probs, 24K)** | **`28/30 (93.3%)`** @ `c=8` (`370.8 tok/s`) | `0` wrong answers (`28/28 = 100%` completed) |
| **MMLU-Pro** | **`166/200 (83.0%)`** OFF · paired 100: **`87.0%` OFF / `86.0%` ON** | `t=0.0` |
| **GSM8K (200)** | **`193/200 (96.5%)`** in `63.9 s` (`595.1 tok/s`) | `t=0.0`, Thinking OFF |
| **HumanEval (164)** | **`156/164 (95.1%)`** in `47.7 s` (`541.6 tok/s`) | `t=0.0`, Thinking OFF |
| **RULER (`16K..256K`)** | **`100%` MN (`20/20`) & `100%` QA (`5/5`)** | Verified at `16K, 32K, 64K, 128K, 256K` |
| **Structured JSON & Tools (Suite)** | **`12/12` JSON + `8/8` Tools (`100%`)** | `0` DSML leaks across short/long OFF & ON |
| **4K Long-Out Stability** | **OFF: `246.4 tok/s` (`rep16=0.0006`, PASS)** · **ON: `179.2 tok/s` (`rep16=0.0222`, PASS)** | Zero degeneration |
| **Batch Quality (`9` concurrent)** | **`9/9 PASS`** (`305.5 agg tok/s`) | Exact batch argmax |
| **Vision Prefix Caching** | **PASS (`3.11×–7.63×` warm follow-up speedup, `0` hash collisions)** | `0.440–1.029 s → 0.135–0.141 s` |
| **Dual-1M Profile (`BIG_SLOTS=2`)** | **PASS (`2× 76,847` tok concurrent in `9.00 s`, `100%` recall)** | `0 MiB` swap, `7.3–9.6 GiB` OS `MemAvailable` |
