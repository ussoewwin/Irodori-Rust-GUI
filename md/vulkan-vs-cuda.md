# Vulkan vs CUDA Benchmark Report — Irodori-Rust / speech.cpp v0.19.0

Measured on: 2026-12-25 (JST)  
Application: Irodori-Rust-GUI v1.0.2 (speech.cpp v0.19.0, C API 4.7, ggml commit `2e03212`)  
Platform: Windows 11 Pro x64 (build 10.0.26300)

This document records every Vulkan-vs-CUDA test performed on this machine, including the final configuration, exploratory runs, per-stage timings, per-process VRAM measurements, theoretical background, and what was not measured.

---

## 1. Summary

- Both backends run on the **same physical GPU** (NVIDIA GeForce RTX 5060 Ti, 16 GB, compute capability 12.0) and reach the same SM / Tensor Core hardware by different software paths.
- **End-to-end synthesis time (includes process start, model load, synthesis and WAV save):**

| Case | Vulkan1 | CUDA0 (BF16 auto) | Result |
|---|---:|---:|---|
| Short text (17 chars) — median of 3 runs | 3.20 s | 3.35 s | CUDA ~5% slower |
| Medium text (105 chars) — median of 3 runs | 5.95 s | 5.92 s | Effectively equal |
| Long text (231 chars) — median of 2 runs | 11.31 s | 10.63 s | CUDA ~6% faster |
| 60 s fixed length — single run | 13.45 s | 12.76 s | CUDA ~5% faster |

- **Per-stage (synthesizer) measurement:** the CUDA path is faster in `sampling` on long inputs (231 chars: 6.869 s vs Vulkan 7.194 s), while the `codec` stage is slower on CUDA (1.810 s vs 1.527 s). On short/medium inputs the fixed CUDA overhead and slightly slower `sampling` offset the gain.
- **Per-process peak VRAM (`GPU Process Memory\Dedicated Usage`, F16 model, weights alone ≈ 2,620 MiB):**

| Case | Vulkan1 | CUDA0 | Result |
|---|---:|---:|---|
| Short text (17 chars) | 2,956–3,008 MiB | 3,160 MiB | CUDA uses ~150–200 MiB more (fixed overhead) |
| Medium text (105 chars) | 3,426–3,999 MiB | 3,280 MiB | CUDA uses ~150–700 MiB less |
| 60 s fixed length | 4,803 MiB | 3,842 MiB | CUDA uses ~960 MiB less (~20% lower) |

- **Conclusion:** for this TTS workload the two backends are in the same performance class. CUDA is not dramatically faster; it is roughly equal in the middle, slightly faster on long / 60 s inputs, and slightly slower on very short inputs. CUDA uses more VRAM for short inputs but noticeably less VRAM for long inputs on this GPU.

---

## 2. Test Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti, 16,311 MiB (GPU-reported total 17.1 GB via CUDA; 16.8 GB via Vulkan) |
| Compute capability | 12.0 (Blackwell) |
| NVIDIA driver | NVIDIA-SMI 621.47, CUDA UMD 13.5 |
| CUDA Toolkit used for the CUDA build | 13.4 (nvcc 13.4.92) |
| Host compiler | MSVC 19.52.37032.0 (Visual Studio 18 Community) |
| CPU | AMD Ryzen 9 7900 12-Core (24 logical processors) |
| System RAM | 61.6 GB |
| Model used | Irodori-TTS-1.3B-v5-F16.gguf (`irodori-tts-v5:f16`), 2,747,820,800 bytes (2,620.3 MiB of weights); default 40 steps |
| Other models | Q5_K / Q8_0 / v5-MF / PDD-4 / PDD-2 were not downloaded and were **not measured** |
| Audio input | One reference WAV (registered voice sample, 1–120 s class), `--seed 42`, no Style Caption / Voice Caption |
| GPU background | Other desktop applications (browser / image tools / Python) were present and varied between 2.7 and 7.8 GB total GPU usage during the session; speed runs were made while GPU utilization was low; VRAM figures were measured per process (see §6) |
| Application binary | `target/release/irodori-rust.exe` (same source as repository-root `irodori-rust.exe`); `devices` output reported `speech.cpp 0.19.0` |

---

## 3. Runtimes Compared

### 3.1 Vulkan runtime (pre-existing, unchanged)

- Directory: `runtime/speech/`
- Official speech.cpp v0.19.0 Vulkan/CPU build (`speech.exe`, `speech.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-vulkan.dll`, `ggml-cpu-*.dll`).
- `speech.exe devices` reported:

```
Vulkan0    igpu  AMD Radeon(TM) Graphics, 51.1 GB, 48.6 GB free
Vulkan1    gpu   NVIDIA GeForce RTX 5060 Ti, 16.8 GB, 16.0 GB free
CPU        cpu   AMD Ryzen 9 7900 12-Core Processor, 66.2 GB, ...
```

- Irodori-Rust `devices` (auto selection) chose `Vulkan1` (the discrete GPU; the iGPU is listed separately).

### 3.2 CUDA runtime (new)

- Directory: `runtime/speech-cuda/` (14 files): `speech.exe`, `speech.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll` (36,808,704 bytes), and the 10 `ggml-cpu-*.dll` variants.
- Built from speech.cpp **v0.19.0** with the same ggml submodule commit `2e03212` used by the existing runtime:
  - `GGML_CUDA=ON`, `GGML_VULKAN=OFF`, `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON`, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, `CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`, `CMAKE_CUDA_ARCHITECTURES=120a-real`.
  - `GGML_CUDA_FA` (FlashAttention CUDA kernels) is ON by default and was left enabled.
  - No changes were made to ggml/speech.cpp math code; the build used the CUDA 13.4 toolkit and MSVC 19.52 via CMake + Ninja.
- CUDA runtime files `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` are **not bundled** in the repository; they are located from `CUDA_PATH` or the standard `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` layout and added to the DLL search path at runtime.
- `speech.exe devices` (CUDA build, with CUDA toolkit DLLs on the search path):

```
CUDA0      gpu   NVIDIA GeForce RTX 5060 Ti, 17.1 GB, 15.9 GB free
CPU        cpu   AMD Ryzen 9 7900 12-Core Processor, 66.2 GB, ...
```

- Irodori-Rust `devices` (auto selection) chose `CUDA0`.

### 3.3 Selection and fallback behavior (measured)

| Condition | Result |
|---|---|
| No overrides, PATH containing CUDA entries | `CUDA0`, `CPU` listed; auto selected CUDA0 |
| No overrides, PATH stripped of all CUDA entries and `CUDA_PATH` unset | Still `CUDA0`, `CPU` (runtime searched the standard CUDA toolkit folder from `ProgramFiles`) |
| `CUDA_VISIBLE_DEVICES=-1` (simulates no CUDA device / AMD-Intel path), PATH stripped | `Vulkan0` (iGPU), `Vulkan1` (RTX 5060 Ti), `CPU` — fell back to `runtime/speech` |
| `IRODORI_SPEECH_DIR` override | Always honored (used for some forced A/B tests) |

Automatic `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` is set by the application when the CUDA runtime is selected and the variable is not already set.

### 3.4 CUDA baseline note (default compute type vs BF16)

Before adding the automatic BF16 setting, CUDA ran with the default cuBLAS compute type. The same workload (105-char text, steady-state HTTP requests after model load) gave:

| CUDA cuBLAS compute type | First request (incl. load) | Steady requests (median) |
|---|---:|---:|
| default | 6.64 s | 4.95 s |
| `f32` | 6.34 s | 4.62 s |
| `f16` | 5.59 s | 4.21 s |
| `bf16` | 5.37 s | 4.07 s |
| Vulkan (same test series) | 6.20 s | 4.08 s |

`bf16` was the fastest CUDA setting in this series and was made the automatic default for the CUDA runtime when the environment variable is unset.

---

## 4. Test Inputs and Commands

Text inputs (all Japanese, spoken through the standard v5 F16 model with default 40 steps and the same reference WAV; seed 42):

| Name | Text | Chars | Audio produced (approx.) |
|---|---|---:|---:|
| Short | `こんにちは。今日はいい天気ですね。` | 17 | ~3.7 s |
| Medium | `おはようございます。今日はいい天気ですね。` × 5 | 105 | ~23.1 s |
| Long | `おはようございます。今日はいい天気ですね。` × 11 | 231 | ~47.2–47.3 s |
| 60 s fixed | Short text with `--seconds 60` | 17 | 60 s |

CLI command template (measurements are end-to-end wall time of this process):

```
irodori-rust.exe synth --model irodori-tts-v5:f16 ^
  --text "<text>" --ref-wav "<reference voice WAV>" ^
  --seed 42 --out out.wav [--seconds 60]
```

- Vulkan runs: `IRODORI_SPEECH_DIR=<repo>\runtime\speech` (or simply the default runtime when CUDA is unavailable).
- CUDA runs: auto selection with PATH stripped of CUDA entries (final runs), or explicit `IRODORI_SPEECH_DIR=<repo>\runtime\speech-cuda` plus the CUDA `bin\x64` directory on PATH (exploratory runs). CLI output confirmed `実行機器: CUDA0` or `Vulkan1`.
- HTTP steady-state tests used `irodori-rust.exe serve --host 127.0.0.1 --port 9899`; the first request loaded the model and subsequent requests reused it. The HTTP API required its per-start bearer token.
- The reference WAV path is intentionally not reproduced here (it is local user data).

---

## 5. Speed Results

### 5.1 Final configuration — end-to-end CLI wall time

Each measurement is one process invocation: process startup + model load + tokenization + sampling + codec + WAV write. GPU was otherwise mostly idle (observed 0–22% utilization around runs).

| Case | Runtime | Individual runs (s) | Median (s) |
|---|---|---:|---:|
| Short (17 chars) | Vulkan1 | 3.20, 3.14, 3.23 | **3.20** |
| Short (17 chars) | CUDA0 (BF16) | 3.25, 3.69, 3.35 | **3.35** |
| Medium (105 chars) | Vulkan1 | 5.95, 5.85, 5.97 | **5.95** |
| Medium (105 chars) | CUDA0 (BF16) | 5.90, 5.92, 6.00 | **5.92** |
| Long (231 chars) | Vulkan1 | 11.09, 11.53 | **11.31** |
| Long (231 chars) | CUDA0 (BF16) | 10.69, 10.57 | **10.63** |
| 60 s fixed | Vulkan1 | 13.45 | 13.45 |
| 60 s fixed | CUDA0 (BF16) | 12.76 | 12.76 |

Derived ratios (CUDA / Vulkan): short **1.05×** (CUDA slower by ~5%), medium **1.00×**, long **0.94×** (CUDA faster by ~6%), 60 s fixed **0.95×** (CUDA faster by ~5%).

### 5.2 Exploratory CLI runs — CUDA default compute type

These were measured before the automatic BF16 setting (CUDA used its default cuBLAS compute type). Same command and model; included here for completeness.

| Case | Runtime | Individual runs (s) | Median (s) |
|---|---|---:|---:|
| Short (17 chars) | Vulkan1 | 3.77, 3.49 | 3.63 |
| Short (17 chars) | CUDA0 (default) | 4.35, 3.62 | 3.99 |
| 42-char text | Vulkan1 | 3.89, 3.96 | 3.92 |
| 42-char text | CUDA0 (default) | 4.21, 4.16 | 4.18 |
| Medium (105 chars) | Vulkan1 | 6.23, 6.22 | 6.23 |
| Medium (105 chars) | CUDA0 (default) | 6.47, 6.39 | 6.43 |

### 5.3 Steady-state HTTP synthesis (model already loaded)

105-char text, three requests per runtime after the first request loaded the model (one server process per runtime, measured with raw HTTP over loopback). These runs used CUDA default compute type (before BF16 auto setting).

| Runtime | Request 1 (incl. model load) | Request 2 | Request 3 |
|---|---:|---:|---:|
| Vulkan1 | 5.40 s | 4.05 s | 4.10 s |
| CUDA0 (default) | 5.77 s | 4.58 s | 4.63 s |

In this series, CUDA steady-state was about 12% slower than Vulkan without the BF16 setting; the BF16 series in §3.4 brought CUDA steady-state to ~4.07 s, equal to Vulkan's ~4.08 s.

### 5.4 Per-stage timing (temporary instrumented speech.cpp)

A temporary instrumented build of the same speech.cpp v0.19.0 printed the synthesizer's internal timers (the instrumentation was removed afterward; the shipped `runtime/speech-cuda/speech.dll` contains no debug strings). Values exclude process startup and model load; `total` is the synthesizer compute time.

| Input | Runtime | text (s) | sampling (s) | codec (s) | first_audio (s) | total (s) | frames | tokens | samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 chars | Vulkan1 | 0.030 | 3.043 | 0.766 | 0.440 | 3.839 | 578 | 36 | 1,109,760 |
| 105 chars | CUDA0 (default) | 0.055 | 3.648 | 0.833 | 0.654 | 4.538 | 577 | 36 | 1,107,840 |
| 105 chars | CUDA0 (BF16) | 0.087 | 3.126 | 0.899 | 0.624 | 4.111 | 579 | 36 | 1,111,680 |
| 231 chars | Vulkan1 | 0.047 | 7.194 | 1.527 | 0.463 | 8.769 | 1180 | 78 | 2,265,600 |
| 231 chars | CUDA0 (BF16) | 0.088 | 6.869 | 1.810 | 0.695 | 8.768 | 1182 | 78 | 2,269,440 |

Wall-clock times of those same instrumented runs: 105 chars — Vulkan 5.73 s, CUDA default 6.00 s, CUDA BF16 5.62 s; 231 chars — Vulkan 11.23 s, CUDA BF16 10.53 s (includes model load).

Interpretation of the stages:

- `text` (text encoder / condition preparation) is negligible (0.03–0.09 s).
- `sampling` (DiT flow-matching steps) dominates both backends (3.0–7.2 s). On 231 chars, CUDA BF16 sampling is **4.5% faster** than Vulkan; on 105 chars it is about 2.7% slower than Vulkan.
- `codec` (waveform decoding) is 0.77–0.90 s on 105 chars and 1.53–1.81 s on 231 chars. Vulkan's codec is faster in these measurements.
- `first_audio` on CUDA is later than Vulkan in these single runs (0.62–0.70 s vs 0.44–0.46 s); the first audio arrives after the first sampling block and codec window.

### 5.5 Output size / determinism notes

| Case | Vulkan1 output | CUDA0 output |
|---|---|---|
| Short (17 chars) | 610,604 bytes | 610,604 bytes |
| Medium (105 chars, exploratory run) | 3,329,324 bytes (~23.1 s) | 3,323,564 bytes (~23.1 s) |
| 60 s fixed | 8,640,044 bytes | 8,640,044 bytes |

- Same seed 42 was used. The two backends produce slightly different frame counts / sample counts (e.g. 105 chars: 578 vs 577/579 frames; 231 chars: 1180 vs 1182 frames), so byte sizes can differ slightly even for the same input. Backend outputs are **not** assumed to be bit-identical.
- No audio quality, intelligibility, or listening test was performed. This report measures speed, VRAM, and device selection only. Quality parity between backends is **not measured**.

### 5.6 Additional device tests

- `irodori-rust.exe devices` with CUDA runtime selected (no env override, PATH stripped of CUDA dirs): lists `CUDA0`, `CPU` (and the app auto-selects CUDA0).
- `irodori-rust.exe models` with CUDA runtime selected: worked; reported the F16 model as fetched and used the CUDA directory's `speech.exe`.
- Final automatic synthesis (no env override, PATH stripped, BF16 auto): exit 0, `device=CUDA0`, 3.17 s, WAV 610,604 bytes; stderr empty (no debug output).
- Fallback test (`CUDA_VISIBLE_DEVICES=-1`): devices listed `Vulkan0`, `Vulkan1`, `CPU` and the Vulkan runtime was selected.

---

## 6. VRAM Measurements

### 6.1 Method

- Tool: Windows performance counter `\GPU Process Memory(*)\Dedicated Usage`, summed for all instances whose name begins with `pid_<child-pid>_` (i.e. dedicated VRAM of the `irodori-rust.exe` process only; other processes' GPU memory is excluded).
- Sampling: a PowerShell `Get-Counter` loop roughly every 50 ms (each counter read itself takes a fraction of a second) launched alongside the CLI process; the maximum value during the run is reported as the peak.
- Each CLI run loads the model, synthesizes, writes WAV, and exits. The reported peak includes model weights (≈ 2,620.3 MiB for F16), runtime allocations, compute buffers, and output audio buffers. Other desktop applications were running on the GPU; the per-process counter isolates our process from them.
- Runs: two repetitions per case (one repetition for some earlier checks); values below are peak MiB per run.

### 6.2 Peak per-process VRAM (MiB)

| Case | Runtime | Run 1 | Run 2 |
|---|---|---:|---:|
| Short (17 chars) | Vulkan1 | 3,008 | 2,956 |
| Short (17 chars) | CUDA0 | 3,160 | 3,160 |
| Medium (105 chars) | Vulkan1 | 3,999 | 3,426 |
| Medium (105 chars) | CUDA0 | 3,280 | 3,280 |
| 60 s fixed | Vulkan1 | 4,803 | 4,803 |
| 60 s fixed | CUDA0 | 3,842 | 3,842 |

Notes:

- Model weights alone: 2,747,820,800 bytes ≈ 2,620.3 MiB.
- Short text: CUDA peak is about **150–200 MiB higher** than Vulkan (fixed CUDA context / runtime overhead).
- Medium text: CUDA was 150–700 MiB lower than Vulkan in the two runs; the Vulkan measurement varied between 3,426 and 3,999 MiB.
- 60 s fixed: CUDA peak was consistently **961 MiB lower** than Vulkan (3,842 vs 4,803 MiB; about 20% less total process VRAM).
- The measurement covers dedicated GPU memory only (not shared system memory). The internal allocator reasons for the difference were not profiled; the table is the direct measurement.

---

## 7. Theoretical Explanation

### 7.1 What Vulkan is

- Vulkan is a **low-level, cross-vendor graphics and compute API** maintained by Khronos Group. It gives applications command buffers, pipelines, shaders (GLSL/SPIR-V), explicit memory management and synchronization.
- **Vulkan compute shaders** can run general-purpose GPU computation without any window or rendering. `ggml-vulkan.dll` uses compute shaders for matrix multiplication, FlashAttention, convolutions, normalization, etc.
- Vulkan's `VK_KHR_cooperative_matrix` extension (used by ggml on supported GPUs) exposes matrix-multiply-accumulate hardware equivalent to Tensor Cores on NVIDIA, AMD and Intel GPUs. It is not a graphics-only or slower "compatibility" path.
- In this application "Vulkan" means **GPU execution on Vulkan1 (RTX 5060 Ti)**. The runtime directory also contains CPU fallback DLLs, which are used only when no Vulkan GPU is usable.

### 7.2 What CUDA is

- CUDA is **NVIDIA's proprietary GPU computing platform**: the nvcc compiler (CUDA C++/PTX), runtime/driver APIs, and optimized libraries such as cuBLAS/cuBLASLt (dense linear algebra) and cuDNN (deep-learning primitives).
- `ggml-cuda.dll` uses cuBLAS/cuBLASLt for large GEMMs, custom CUDA kernels for quantized matrix multiplication (MMQ/MMF/MMVF), and CUDA FlashAttention kernels (`GGML_CUDA_FA`).
- Its strength is the breadth and maturity of NVIDIA-specific kernels and tooling, not that the hardware is otherwise unreachable.

### 7.3 Why the two are close in speed

1. **Same hardware target.** Both backends ultimately drive the same RTX 5060 Ti SMs, Tensor Cores and VRAM. The GPU does not run "faster" because the command came through CUDA; the difference is the software stack, kernel selection, launch overhead, and memory management.
2. **Both use tensor-core matrix paths.** Vulkan's cooperative-matrix shaders and CUDA's cuBLAS/MMQ kernels are both optimized for the same matrix multiplications. `ggml-vulkan` is not a naive reference implementation; it is a tuned backend with FlashAttention and cooperative-matrix GEMM.
3. **The workload is memory-bandwidth bound rather than FLOP-bound.** Irodori-TTS v5 is a 1.3B-parameter model; F16 weights occupy ~2.75 GB. Each of the 40 default sampling steps must stream large weight matrices; even the DiT computation is dominated by memory traffic and relatively small-batch GEMMs. At such low arithmetic intensity, both backends reach nearly the same bandwidth limit on the same GPU memory bus. Switching the kernel API cannot raise the bus bandwidth.
4. **Attention is only a fraction of the work.** A theoretical FLOPs estimate (n/(6d) for sequence length n vs model dimension d) puts attention at roughly 1% for ~3 s of speech and up to ~20% at 60 s; the rest is linear/matrix layers and convolution/codec work. (These ratios are theoretical estimates from the existing analysis, not newly measured in this report. The per-stage measurements in §5.4 show sampling dominates and text is tiny.)
5. **Kernel-launch overhead matters more for short inputs.** For short utterances the GPU work is only a few seconds; CUDA context initialization, cuBLAS handle/workspace setup and module loading add fixed cost, and CUDA's sampling was slightly slower than Vulkan's at 105 chars. At 231 chars and 60 s, sampling takes longer and CUDA's kernel path is faster, while the codec stage remains slower on CUDA.
6. **BF16 cuBLAS compute type.** On this Blackwell GPU, cuBLAS with `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` was the fastest of the tested compute types (default/f32/f16/bf16), apparently using tensor-core-friendly BF16 arithmetic for the F16-weight GEMMs (the exact internal reason is not verified). Setting it improved CUDA steady-state from ~4.95 s to ~4.07 s on 105 chars (Vulkan ~4.08 s in the same series).

### 7.4 Why VRAM differs

- The F16 weights (~2.62 GiB) are the same for both backends, so the difference is in runtime allocations and compute workspaces.
- Measured: CUDA has ~+0.2 GiB fixed overhead on short inputs (CUDA context and workspace), whereas Vulkan's allocation grows more with the sequence length; at 60 s CUDA ended ~0.96 GiB lower than Vulkan. A plausible explanation is that Vulkan compute buffers/workspaces for the larger graphs and codec are allocated more generously (and/or the allocator retains them), while CUDA's allocator (including VMM pool) uses less for this graph; the exact allocation breakdown was not profiled, so this explanation is a hypothesis, not a measured fact.
- In all tested cases both fit comfortably on the 16 GB GPU (CUDA ≤ 3.84 GiB, Vulkan ≤ 4.80 GiB at 60 s). VRAM use grows with audio length; quantized models (not measured) would have smaller weight footprints.

### 7.5 Theoretical scope

- These conclusions apply to **this model family and this ggml-based runtime on this GPU** with this test set. They are not a universal statement that "Vulkan equals CUDA" for all AI workloads. Workloads that heavily use cuDNN, FP8/FP4 instructions, custom CUDA kernels, multi-GPU NCCL communication, or CUDA-specific graph features can strongly favor CUDA. Conversely, Vulkan's cross-vendor portability is its main advantage for AMD/Intel GPUs, where CUDA is unavailable.

---

## 8. Limitations and Unmeasured Items

- **One machine, one GPU.** All numbers are from the RTX 5060 Ti 16 GB / Ryzen 9 7900 / Windows 11 environment above. Other GPUs, drivers, CPU/RAM combinations, or Windows versions can change the results.
- **One model.** Only `irodori-tts-v5:f16` (2.75 GB, 40 steps) was downloaded and measured. Q5_K, Q8_0, v5-MF, PDD-4 and PDD-2 were **not measured**.
- **Small sample counts.** Speed medians are from 2–3 runs; the 60 s fixed test is a single run per runtime. No statistical significance analysis or confidence intervals were computed. Other GPU applications caused some run-to-run noise (e.g. short CUDA runs 3.25–3.69 s).
- **End-to-end timing includes model load.** The CLI measurements include process start and model loading (~2.4–2.7 s); the HTTP steady-state series reuses a loaded model. Both are reported above. GPU utilization from other apps was generally low (0–22%) during runs, but not strictly zero.
- **VRAM counter granularity.** `Get-Counter` sampling is not a high-frequency profiler; very short peaks could be missed. The 60 s values were flat for CUDA and repeatedly reached the same peak for Vulkan. Shared GPU memory was not included.
- **Audio quality was not measured.** The two backends produce numerically different results (frame/sample counts differ slightly for the same seed and input). Listening tests, MOS/intelligibility evaluations, and bit-exact comparison were not performed. Speed equality does not imply identical output.
- **No AMD/Intel hardware test.** The fallback path (`runtime/speech`) was verified on the NVIDIA machine by hiding CUDA (`CUDA_VISIBLE_DEVICES=-1`), which showed Vulkan devices; actual AMD/Intel GPU hardware was not available for testing.
- **Temp instrumentation.** The per-stage timers were compiled into a temporary speech.cpp build and removed afterward; the committed `runtime/speech-cuda/speech.dll` was verified to contain no instrumentation string (`IRODORI_STATS` count = 0). The stage timing numbers are from a single run per configuration.
- **CUDA runtime dependency.** The CUDA runtime requires CUDA 13 runtime DLLs (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`) from an installed CUDA Toolkit (or placed on the DLL search path). Without them, the application falls back to the Vulkan/CPU runtime. The exact CUDA Toolkit versions compatible with the prebuilt `ggml-cuda.dll` are constrained by its imported DLL names (CUDA 13).
- **Measurement date:** 2026-12-25. All values are direct observations from that session; no theoretical numbers were substituted for missing measurements.

---

## 9. Reproduction Notes

### 9.1 CUDA runtime build (summary)

```
git clone --recurse-submodules https://github.com/nyosegawa/speech.cpp.git
cd speech.cpp
git checkout v0.19.0

# Build ggml (submodule) with CUDA, dynamic backend DLLs:
cmake -S ggml -B ggml-build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  -DGGML_CUDA=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF ^
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  -DCMAKE_INSTALL_PREFIX=<ggml-install-cuda>
cmake --build ggml-build-cuda --config Release -j 12
cmake --install ggml-build-cuda --config Release

# Build speech.cpp v0.19.0 against the installed ggml:
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  -DSPEECH_INSTALLED_GGML=ON -DCMAKE_PREFIX_PATH=<ggml-install-cuda>
cmake --build build-cuda -j 12
```

Notes from this environment: CUDA 13.4's Visual Studio integration did not cover VS 18, so Ninja + `vcvars64.bat` was used with `CUDACXX` pointing at CUDA 13.4 `nvcc.exe`; a temporary x64 detection fallback was used in the temp ggml build tree for the Ninja generator, and no math source was modified. The resulting `runtime/speech-cuda/` contains `speech.exe`, `speech.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll`, and the 10 `ggml-cpu-*.dll` files.

### 9.2 Benchmark procedure

```
# Vulkan forced:
set IRODORI_SPEECH_DIR=<repo>\runtime\speech
irodori-rust.exe synth --model irodori-tts-v5:f16 --text "<text>" --ref-wav "<ref.wav>" --seed 42 --out out_vk.wav

# CUDA forced (or simply omit IRODORI_SPEECH_DIR to auto-select):
set IRODORI_SPEECH_DIR=<repo>\runtime\speech-cuda
set PATH=<CUDA 13 bin\x64>;%PATH%
irodori-rust.exe synth --model irodori-tts-v5:f16 --text "<text>" --ref-wav "<ref.wav>" --seed 42 --out out_cu.wav
```

- Wall time: measure the full process invocation time (e.g. Python `time.perf_counter()` around `subprocess.run`).
- Steady-state HTTP: start `irodori-rust.exe serve --host 127.0.0.1 --port 9899`, read the printed auth token, send `POST /v1/irodori/synthesize` with `Authorization: Bearer <token>` and JSON `{"text": "...", "model": "irodori-tts-v5:f16", "reference_audio": "<ref.wav>", "seed": 42, "response_format": "wav"}`; discard the first request (loads the model), measure the next requests.
- VRAM: sample `\GPU Process Memory(*)\Dedicated Usage` for the child PID (PowerShell `Get-Counter`) during the run and record the maximum, divided by 1 MiB per instance sum.
- Per-stage timers: add temporary `std::chrono` measurements around `Synthesizer::plan`/`pass`/`synthesize` internals, print `text`, `sampling`, `codec`, `first_audio`, `total`, then remove instrumentation before committing binaries.

---

## 10. Bottom Line

- **Speed:** Vulkan and CUDA are essentially tied; CUDA is ~5–6% faster on long (231 chars) and 60 s inputs, equal at 105 chars, and ~5% slower on very short input in these measurements. The CUDA runtime is tuned to `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` automatically; with the default compute type CUDA was slower on all sizes.
- **VRAM:** CUDA uses ~150–200 MiB more on short input, but ~0.96 GiB (≈20%) less on 60 s input in the per-process peak measurements.
- **Why:** both backends feed the same GPU Tensor Cores and memory system; the model is memory-bandwidth bound; Vulkan's cooperative-matrix path and CUDA's cuBLAS/MMQ/FA kernels are both competent. The remaining differences are stage-specific (CUDA sampling faster on long inputs, Vulkan codec faster) plus fixed CUDA overhead.

---

## 11. Addendum (2026-12-25): CUDA FlashAttention enabled in the bundled runtime

Sections 5–7 of this report were measured while the Irodori-TTS DiT on CUDA still used `Attention::Products` (two matrix products and a softmax). After this report, a CUDA condition was added to `attention_on()` in `speech.cpp` v0.19.0 (`src/families/irodori-tts/layers.cpp`) so that CUDA also uses `ggml_flash_attn_ext` (ggml-cuda's built-in FlashAttention; not Python FA2). The patched build is now shipped in `runtime/speech-cuda/`. `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` is unchanged.

Patch applied to the temporary speech.cpp v0.19.0 source (upstream source itself is not included in this repository):

```cpp
Attention attention_on(ggml_backend_t backend, int64_t head_dim) {
    const char * backend_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
    const bool metal = std::strcmp(backend_name, "MTL") == 0;
    const bool cuda = std::strcmp(backend_name, "CUDA") == 0;
    return (metal || cuda) && computes_flash_attention(backend, head_dim) ? Attention::Flash : Attention::Products;
}
```

### Additional measurements — speed (same GPU, F16 model, bf16 compute type, same reference WAV / seed 42, CLI wall time)

| Input | CUDA Products (before) | CUDA FlashAttention (now) | Reduction |
|---|---:|---:|---:|
| Short (17 chars) | 3.52 s (runs 3.50, 3.54) | 3.305 s (runs 3.29, 3.32) | ~6% faster |
| Medium (105 chars) | 6.18 s (runs 6.23, 6.13) | 5.385 s (runs 5.34, 5.43) | ~13% faster |
| Long (231 chars) | 10.545 s (runs 10.86, 10.23) | 7.535 s (runs 7.54, 7.53) | ~29% faster |
| 60 s fixed | 12.53 s | 9.19 s | ~27% faster |

### VRAM savings

Per-process peak VRAM (`GPU Process Memory(*)\Dedicated Usage` sampled every 50 ms, peak of the process's own usage):

**Products vs FlashAttention measured in the same series**

| Input | CUDA Products (before) | CUDA FlashAttention (now) | VRAM reduction | Percentage |
|---|---:|---:|---:|---:|
| Medium (105 chars) | 3,317.5 MiB | 3,255.5–3,257.5 MiB | ~60–62 MiB | ~1.8% lower |
| 60 s fixed | 4,119.5 MiB | 3,421.5 MiB | ~698 MiB | ~16.9% lower |

**Reference comparison against Vulkan**

| Input | Vulkan1 (F16, §6.2) | CUDA FlashAttention (current) | Difference (reference) |
|---|---:|---:|---:|
| Medium (105 chars) | 3,426–3,999 MiB | 3,255.5–3,257.5 MiB | ~169–744 MiB less (cross-series reference) |
| 60 s fixed | 4,803 MiB | 3,421.5 MiB | ~1,381.5 MiB (~1.35 GiB, 28.8%) less (cross-series reference) |

Note: per-process peak VRAM includes CUDA runtime context and workspace allocations, which fluctuate between runs. The exact saving attributable to FlashAttention is the **same-series Products comparison** (~698 MiB at 60 s, ~60 MiB at 105 chars). §6.2 recorded 3,842 MiB for CUDA Products at 60 s, ~277 MiB below the 4,119.5 MiB Products value in the FlashAttention series, so cross-series numbers above are reference-only.

**Why VRAM is reduced (mechanism)**

- The previous `Attention::Products` path materializes intermediate attention score and probability tensors of shape `[n_kv, n_q]` (all heads) via `mul_mat` and `soft_max_ext`. The size of these matrices grows **quadratically (O(N²))** with sequence length, so they dominate scratch memory on longer inputs.
- FlashAttention (`ggml_flash_attn_ext`) computes attention in tiles with online softmax updates and never materializes the full score matrix on the GPU. This cuts intermediate/scratch activation memory (and reduces memory bandwidth traffic), which is why the reduction grows with length (~17% at 60 s vs ~1.8% at 105 chars).
- The F16 model weights (~2,620.3 MiB) themselves are unchanged. Peak VRAM of the 17-char short input was not measured separately in this paired run (short inputs are dominated by fixed CUDA runtime overhead, so the saving is concentrated on medium/long inputs).

**Practical ways to save VRAM in Irodori-Rust-GUI**

- **Enabled automatically**: when `runtime/speech-cuda/` is auto-selected on an NVIDIA GPU, FlashAttention is active with no extra setting (`GGML_CUDA_CUBLAS_COMPUTE_TYPE` is auto-set to `bf16` if unset; an explicit value you set yourself is respected).
- **Use a smaller quantized model**: model weights occupy less VRAM with quantization. Catalog file sizes are ~2.75 GB for F16, ~1.66 GB for Q8_0, and ~1.25 GB for Q5_K (peak VRAM for Q5_K / Q8_0 is not measured in this report; only F16 is downloaded on the test machine). Choose based on quality vs VRAM/file-size trade-off.
- **Unload the model from memory when idle**: use **Unload model from memory** in Settings (or MCP `unload_model`) to immediately free the loaded model's VRAM (it reloads on the next generation). This frees VRAM only for the process you invoke it on (GUI or MCP).
- **Do not keep models loaded in both GUI and MCP on the same GPU**: MCP runs its own `speech.dll` in a separate process, so having models loaded in both places duplicates weight memory. Unload the model on one side, or choose a different `device` (or CPU) if VRAM is tight.

Notes:

- Both series used `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`. Output WAV byte sizes were identical between Products and FlashAttention in these runs (short 622,124 B; 105 chars 3,335,084 B; 231 chars 6,808,364 B; 60 s 8,640,044 B). The short-case byte size differs from §5.5 (610,604 B), which came from a different compute-type/run series; compare numbers only within the same series.
- PCM waveforms are **not bit-identical**: relative RMS difference vs signal RMS was about 8.6% (short), 42% (105 chars), 11% (60 s) and 87% (231 chars). Audio quality / listening evaluation was not performed.
- Conclusion of the addendum: enabling FlashAttention on CUDA gives substantial speedups (6–29%) and lower VRAM on long inputs (~698 MiB (~16.9%) less at 60 s in the same-series Products comparison; ~1.38 GiB less than Vulkan's 4,803 MiB in cross-series reference), while the generated waveform changes numerically, so listening/quality validation is required before relying on this configuration.
