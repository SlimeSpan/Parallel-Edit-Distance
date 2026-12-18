# Parallel Levenshtein Edit Distance Engine

A high-throughput, memory-efficient Levenshtein edit distance solver implemented in C. It uses two-level wavefront parallelism (POSIX Threads and AVX2 SIMD intrinsics) to compute edit distances for massive string scales ($10^6 \times 10^6$).

## Key Engineering Optimizations

* **Two-Level Wavefront Parallelism:** Combines coarse-grained multi-threading via `Pthreads` (scheduling $2048 \times 2048$ macro-blocks along anti-diagonals) with fine-grained intra-tile vectorization using AVX2 intrinsics (8-way parallel DP cell updates).
* **Dynamic Core Scaling:** Queries available hardware concurrency at runtime via `sysconf(_SC_NPROCESSORS_ONLN)` (reserving 1 core for OS scheduling, with an 8-thread fallback) to prevent thread oversubscription.
* **Zero-Overhead Contiguous Loads:** Eliminated in-loop SIMD byte-shuffling overhead by pre-reversing the target string in memory, enabling direct contiguous 64-bit loads.
* **Cache-Friendly Memory Layout:** Reduced space complexity from $O(N^2)$ to $O(N)$ using 32-byte aligned thread-local rolling buffers (`posix_memalign`) to prevent false sharing across CPU cores.

## Performance Benchmarks ($10^6 \times 10^6$ String Scale)

Computing the Levenshtein distance for two $1,000,000$-character strings requires evaluating $10^{12}$ DP matrix cells—a scale where standard $O(N^2)$ algorithms fail due to multi-terabyte memory requirements.

### 1. Tile Size Tuning (Cache Locality Experiment)
Tested locally with $N = 1,000,000$ to balance L2/L3 cache hit rates against barrier synchronization overhead:

| Macro-Block Size | Execution Time (ms) | Execution Time (s) | Observation |
| :--- | :---: | :---: | :--- |
| $1024 \times 1024$ | 170,622.20 | 170.62 | Higher POSIX barrier synchronization overhead |
| **$2048 \times 2048$ (Optimal)** | **149,267.50** | **149.27** | **Best balance between L2 cache locality and thread sync** |
| $4096 \times 4096$ | 152,021.91 | 152.02 | Working set begins exceeding per-core cache capacity |

### 2. Cross-Platform Throughput ($2048 \times 2048$ Tile)
* **Local Laptop:** 149.27 seconds (~6.70 billion DP cell updates/sec)
* **OSU COE Linux Server (`coelinux`):** 77.66 seconds (~12.88 billion DP cell updates/sec)

## Correctness Verification
* Verified in `test_edit_distance.c` against a standard sequential dynamic programming baseline across 5,000 randomized test cases (string lengths ranging from 1 to 5,000).

## Build & Run

### Prerequisites
* GCC or Clang with AVX2 support (`-mavx2`)
* POSIX Threads library (`-lpthread`)
* `make`

### Compilation & Execution
```bash
# Compile with -O3 and AVX2 optimizations
make

# Run randomized correctness test suite (5,000 test cases)
./test_edit_distance

# Run 1M x 1M performance benchmark
./main
```

## Project Structure
* `edit_distance.c / .h` — Core two-level wavefront parallel solver and AVX2 vectorized kernels.
* `main.c` — $10^6 \times 10^6$ large-scale benchmark harness.
* `test_edit_distance.c` — Automated correctness test suite comparing against naive DP.
* `Makefile` — Build configuration.
