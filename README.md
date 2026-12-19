# Parallel Graph Analytics Engine (ARTI 503 - Group 9MA1G4)

C++17 and OpenMP benchmark suite comparing sequential and shared-memory parallel implementations of **PageRank**, **Breadth-First Search (BFS)**, and **Single-Source Shortest Path (SSSP)** on a shared 32-bit binary CSR/CSC graph representation.

Built for ARTI 503 (Parallel Architecture and Programming), College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University.

## Contents

- `src/graph_bench.cpp` - Unified benchmark suite:
  - **PageRank**: sequential pull power iteration vs. OpenMP `schedule(dynamic, 256)` pull SpMV with reduction.
  - **BFS**: sequential queue BFS vs. OpenMP top-down CAS vs. OpenMP direction-optimizing hybrid BFS (Beamer et al., SC12).
  - **SSSP**: exact Dijkstra verifier, sequential delta-stepping, OpenMP atomic+local delta-stepping, and optimized OpenMP delta-stepping (cache-line padded buffers, small-frontier sequential fallback, parallel merge).
  - Supports binary CSR loading/conversion (`--convert`, `--csr`) as well as synthetic power-law and 2D grid graphs.
- `src/sssp_bench.cpp` - Assignment 2 SSSP synchronization comparison (unsynchronized race version, `omp critical`, and lock-free CAS + thread-local buffers).
- `results/` - Recorded CSV outputs from our experiments (`assignment2_sssp_results.csv` and `intel_core_ultra_5_125h/`).

## Build & Run

### macOS (Apple Silicon or Intel)

Apple Clang needs `libomp` for OpenMP support:

```bash
brew install libomp
make
./graph_bench --suite stage3 --outdir results/mac_cpu --cpu-label "$(sysctl -n machdep.cpu.brand_string) ($(sysctl -n hw.physicalcpu)C/$(sysctl -n hw.logicalcpu)T)" --runs 5
```

### Linux

```bash
make
./graph_bench --suite stage3 --outdir results/linux_cpu --runs 5
```

### Windows (MinGW-w64 GCC)

```powershell
g++ -O3 -fopenmp -std=c++17 -static src/graph_bench.cpp -o graph_bench.exe
.\graph_bench.exe --suite stage3 --outdir results\win_cpu --runs 5
```

### SNAP Edge-List Conversion (Optional)

```bash
./graph_bench --convert web-Google.txt web-Google.csr
./graph_bench --csr web-Google.csr --outdir results/web_google --runs 5
```
