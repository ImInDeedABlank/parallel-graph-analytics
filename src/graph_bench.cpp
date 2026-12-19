// ARTI 503 - Group 9MA1G4 - Stage 3 Benchmark Engine
// Parallel Graph Analytics Engine: Benchmarking PageRank, BFS, and SSSP using OpenMP
//
// Compile (MinGW/GCC static):
//   g++ -O3 -fopenmp -std=c++17 -static graph_bench.cpp -o graph_bench.exe
// Compile (Linux/GCC):
//   g++ -O3 -fopenmp -std=c++17 graph_bench.cpp -o graph_bench

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <omp.h>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace fs = std::filesystem;

constexpr uint32_t INF_U32 = std::numeric_limits<uint32_t>::max() / 4;
constexpr int PR_ITERS = 20;
constexpr double PR_DAMPING = 0.85;

// ============================================================================
// Graph Representation: 32-bit CSR + Paired Offline CSC Transpose
// ============================================================================
struct Graph {
    uint32_t n = 0;
    uint32_t m = 0;
    // CSR (outgoing edges of u)
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<uint32_t> weights;
    // CSC (incoming edges of v)
    std::vector<uint32_t> csc_col_ptr;
    std::vector<uint32_t> csc_row_idx;

    double mem_mb() const {
        uint64_t total_u32 = static_cast<uint64_t>(row_ptr.size()) +
                             static_cast<uint64_t>(col_idx.size()) +
                             static_cast<uint64_t>(weights.size()) +
                             static_cast<uint64_t>(csc_col_ptr.size()) +
                             static_cast<uint64_t>(csc_row_idx.size());
        return static_cast<double>(total_u32 * sizeof(uint32_t)) / (1024.0 * 1024.0);
    }
};

// Deterministic positive integer weight in [1, 10] (matches sssp_bench.cpp)
inline uint32_t deterministic_weight(uint32_t u, uint32_t v) {
    return ((u * 31u + v * 17u) % 10u) + 1u;
}

// Fast deterministic RNG (SplitMix64) matching sssp_bench.cpp
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

void build_csc(Graph& g) {
    g.csc_col_ptr.assign(g.n + 1, 0);
    for (uint32_t e = 0; e < g.m; ++e) {
        g.csc_col_ptr[g.col_idx[e] + 1]++;
    }
    for (uint32_t v = 0; v < g.n; ++v) {
        g.csc_col_ptr[v + 1] += g.csc_col_ptr[v];
    }
    g.csc_row_idx.resize(g.m);
    std::vector<uint32_t> offset = g.csc_col_ptr;
    for (uint32_t u = 0; u < g.n; ++u) {
        for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            uint32_t v = g.col_idx[e];
            g.csc_row_idx[offset[v]++] = u;
        }
    }
}

Graph build_graph_from_edges(uint32_t n, const std::vector<std::pair<uint32_t, uint32_t>>& edges) {
    Graph g;
    g.n = n;
    g.m = static_cast<uint32_t>(edges.size());
    g.row_ptr.assign(n + 1, 0);
    for (const auto& e : edges) {
        g.row_ptr[e.first + 1]++;
    }
    for (uint32_t i = 0; i < n; ++i) {
        g.row_ptr[i + 1] += g.row_ptr[i];
    }
    g.col_idx.resize(g.m);
    g.weights.resize(g.m);
    std::vector<uint32_t> offset = g.row_ptr;
    for (const auto& e : edges) {
        uint32_t pos = offset[e.first]++;
        g.col_idx[pos] = e.second;
        g.weights[pos] = deterministic_weight(e.first, e.second);
    }
    build_csc(g);
    return g;
}

// Generator 1: Synthetic power-law scale-free graph (matches sssp_bench.cpp)
Graph generate_powerlaw(uint32_t n, uint32_t m) {
    SplitMix64 rng(42);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(m);

    for (uint32_t u = 0; u + 1 < n && edges.size() < m; ++u) {
        edges.emplace_back(u, u + 1);
    }
    while (edges.size() < m) {
        double r1 = rng.uniform01();
        double r2 = rng.uniform01();
        uint32_t u = static_cast<uint32_t>(std::pow(r1, 2.2) * n);
        uint32_t v = (rng.next() & 1ULL)
                         ? static_cast<uint32_t>(std::pow(r2, 2.2) * n)
                         : static_cast<uint32_t>(r2 * n);
        if (u >= n) u = n - 1;
        if (v >= n) v = n - 1;
        if (u != v) edges.emplace_back(u, v);
    }
    return build_graph_from_edges(n, edges);
}

// Generator 2: High-diameter road-like 2D grid (R x C bidirectional 4-neighbor mesh)
Graph generate_grid(uint32_t R, uint32_t C) {
    uint32_t n = R * C;
    uint32_t est_m = 2u * (R * (C - 1u) + C * (R - 1u));
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(est_m);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            uint32_t u = r * C + c;
            if (r > 0) edges.emplace_back(u, (r - 1) * C + c);
            if (r + 1 < R) edges.emplace_back(u, (r + 1) * C + c);
            if (c > 0) edges.emplace_back(u, r * C + (c - 1));
            if (c + 1 < C) edges.emplace_back(u, r * C + (c + 1));
        }
    }
    return build_graph_from_edges(n, edges);
}

// SNAP edge-list text -> binary CSR converter (compatible with sssp_bench.cpp)
bool convert_snap_to_csr(const std::string& txt_path, const std::string& csr_path) {
    std::ifstream in(txt_path);
    if (!in) {
        std::cerr << "Error: cannot open SNAP file " << txt_path << "\n";
        return false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    std::string line;
    uint32_t max_id = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint32_t u, v;
        if (iss >> u >> v) {
            edges.emplace_back(u, v);
            max_id = std::max(max_id, std::max(u, v));
        }
    }
    Graph g = build_graph_from_edges(max_id + 1, edges);
    std::ofstream out(csr_path, std::ios::binary);
    if (!out) {
        std::cerr << "Error: cannot write CSR file " << csr_path << "\n";
        return false;
    }
    out.write(reinterpret_cast<const char*>(&g.n), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&g.m), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(g.row_ptr.data()), (g.n + 1) * sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(g.col_idx.data()), g.m * sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(g.weights.data()), g.m * sizeof(uint32_t));
    std::cout << "Converted " << txt_path << " -> " << csr_path
              << " (V=" << g.n << ", E=" << g.m
              << ", CSR+CSC=" << std::fixed << std::setprecision(2) << g.mem_mb() << " MB)\n";
    return true;
}

bool load_binary_csr(const std::string& csr_path, Graph& g) {
    std::ifstream in(csr_path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(&g.n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&g.m), sizeof(uint32_t));
    g.row_ptr.resize(g.n + 1);
    g.col_idx.resize(g.m);
    g.weights.resize(g.m);
    in.read(reinterpret_cast<char*>(g.row_ptr.data()), (g.n + 1) * sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(g.col_idx.data()), g.m * sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(g.weights.data()), g.m * sizeof(uint32_t));
    if (!in) return false;
    build_csc(g);
    return true;
}

uint32_t pick_source_vertex(const Graph& g) {
    uint32_t best_u = 0;
    uint32_t best_deg = 0;
    for (uint32_t u = 0; u < g.n; ++u) {
        uint32_t deg = g.row_ptr[u + 1] - g.row_ptr[u];
        if (deg > best_deg) {
            best_deg = deg;
            best_u = u;
        }
    }
    return best_u;
}

// ============================================================================
// Helper Structures & CPU Auto-Detection
// ============================================================================
struct alignas(64) PaddedU32Vec {
    std::vector<uint32_t> data;
};

struct alignas(64) PaddedSsspBuf {
    static constexpr uint32_t NEAR_SLOTS = 16;
    std::vector<uint32_t> next;
    std::vector<uint32_t> near_buckets[NEAR_SLOTS]; // offset 1..16 -> index 0..15
    std::vector<std::pair<uint32_t, uint32_t>> far_future;
    std::vector<uint32_t> r_add;

    void clear_step() {
        next.clear();
        for (uint32_t k = 0; k < NEAR_SLOTS; ++k) near_buckets[k].clear();
        far_future.clear();
    }
};

inline bool atomic_min(std::atomic<uint32_t>& target, uint32_t val) {
    uint32_t cur = target.load(std::memory_order_relaxed);
    while (val < cur) {
        if (target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

std::string detect_cpu_name() {
    std::string brand;
#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__GNUC__) || defined(__clang__))
    unsigned int max_ext = __get_cpuid_max(0x80000000u, nullptr);
    if (max_ext >= 0x80000004u) {
        char buf[49];
        std::memset(buf, 0, sizeof(buf));
        unsigned int regs[4];
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &regs[0], &regs[1], &regs[2], &regs[3]);
            std::memcpy(buf + i * 16, regs, 16);
        }
        brand = buf;
    }
#endif
    if (brand.empty()) {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.find("model name") != std::string::npos ||
                line.find("Model") != std::string::npos) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    brand = line.substr(pos + 1);
                    break;
                }
            }
        }
    }
    // Trim whitespace
    auto first = brand.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        brand = "Unknown CPU";
    } else {
        auto last = brand.find_last_not_of(" \t\r\n");
        brand = brand.substr(first, last - first + 1);
    }
    // Collapse multiple internal spaces
    std::string clean;
    bool prev_space = false;
    for (char c : brand) {
        if (c == ' ' || c == '\t') {
            if (!prev_space) clean.push_back(' ');
            prev_space = true;
        } else {
            clean.push_back(c);
            prev_space = false;
        }
    }
    clean += " (" + std::to_string(omp_get_max_threads()) + "T)";
    return clean;
}

// ============================================================================
// ALGORITHM 1: PAGERANK (Pull-based Power Iteration, d=0.85, 20 iterations)
// ============================================================================
struct PRResult {
    double time_ms = 0.0;
    double serial_ms = 0.0;
    double l1_diff = 0.0;
    std::vector<double> pr;
};

PRResult pagerank_seq(const Graph& g, int iters = PR_ITERS, double damping = PR_DAMPING) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    std::unique_ptr<double[]> pr(new double[n]);
    std::unique_ptr<double[]> pr_next(new double[n]);
    std::unique_ptr<double[]> contrib(new double[n]);

    const double init_val = 1.0 / static_cast<double>(n);
    for (uint32_t i = 0; i < n; ++i) pr[i] = init_val;

    double last_l1 = 0.0;
    for (int it = 0; it < iters; ++it) {
        double dangling_sum = 0.0;
        for (uint32_t u = 0; u < n; ++u) {
            uint32_t deg = g.row_ptr[u + 1] - g.row_ptr[u];
            if (deg == 0) {
                dangling_sum += pr[u];
                contrib[u] = 0.0;
            } else {
                contrib[u] = pr[u] / static_cast<double>(deg);
            }
        }
        const double base = (1.0 - damping) / static_cast<double>(n) +
                            damping * dangling_sum / static_cast<double>(n);
        double l1_diff = 0.0;
        for (uint32_t v = 0; v < n; ++v) {
            double sum = 0.0;
            uint32_t begin = g.csc_col_ptr[v];
            uint32_t end = g.csc_col_ptr[v + 1];
            for (uint32_t e = begin; e < end; ++e) {
                sum += contrib[g.csc_row_idx[e]];
            }
            double nv = base + damping * sum;
            l1_diff += std::abs(nv - pr[v]);
            pr_next[v] = nv;
        }
        pr.swap(pr_next);
        last_l1 = l1_diff;
    }

    auto t1 = std::chrono::steady_clock::now();
    PRResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.serial_ms = res.time_ms;
    res.l1_diff = last_l1;
    res.pr.assign(pr.get(), pr.get() + n);
    return res;
}

PRResult pagerank_omp(const Graph& g, int num_threads, int iters = PR_ITERS, double damping = PR_DAMPING) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    std::unique_ptr<double[]> pr(new double[n]);
    std::unique_ptr<double[]> pr_next(new double[n]);
    std::unique_ptr<double[]> contrib(new double[n]);

    const double init_val = 1.0 / static_cast<double>(n);
    double dangling_sum = 0.0;
    double l1_diff = 0.0;
    double last_l1 = 0.0;
    double single_ms = 0.0;

    auto tp0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(num_threads)
    {
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            pr[static_cast<size_t>(i)] = init_val;
        }

        for (int it = 0; it < iters; ++it) {
            #pragma omp single
            {
                auto ts0 = std::chrono::steady_clock::now();
                dangling_sum = 0.0;
                l1_diff = 0.0;
                auto ts1 = std::chrono::steady_clock::now();
                single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            }

            #pragma omp for schedule(dynamic, 256) reduction(+:dangling_sum)
            for (int64_t u = 0; u < static_cast<int64_t>(n); ++u) {
                uint32_t deg = g.row_ptr[u + 1] - g.row_ptr[u];
                if (deg == 0) {
                    dangling_sum += pr[static_cast<size_t>(u)];
                    contrib[static_cast<size_t>(u)] = 0.0;
                } else {
                    contrib[static_cast<size_t>(u)] = pr[static_cast<size_t>(u)] / static_cast<double>(deg);
                }
            }

            const double base = (1.0 - damping) / static_cast<double>(n) +
                                damping * dangling_sum / static_cast<double>(n);

            #pragma omp for schedule(dynamic, 256) reduction(+:l1_diff)
            for (int64_t v = 0; v < static_cast<int64_t>(n); ++v) {
                double sum = 0.0;
                uint32_t begin = g.csc_col_ptr[v];
                uint32_t end = g.csc_col_ptr[v + 1];
                for (uint32_t e = begin; e < end; ++e) {
                    sum += contrib[g.csc_row_idx[e]];
                }
                double nv = base + damping * sum;
                l1_diff += std::abs(nv - pr[static_cast<size_t>(v)]);
                pr_next[static_cast<size_t>(v)] = nv;
            }

            #pragma omp single
            {
                auto ts0 = std::chrono::steady_clock::now();
                pr.swap(pr_next);
                last_l1 = l1_diff;
                auto ts1 = std::chrono::steady_clock::now();
                single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            }
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    auto t1 = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double parallel_region_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    PRResult res;
    res.time_ms = total_ms;
    res.serial_ms = std::max(0.0, (total_ms - parallel_region_ms) + single_ms);
    res.l1_diff = last_l1;
    res.pr.assign(pr.get(), pr.get() + n);
    return res;
}

// ============================================================================
// ALGORITHM 2: BREADTH-FIRST SEARCH (Seq, OMP Top-Down, OMP Hybrid Beamer)
// ============================================================================
struct BFSResult {
    double time_ms = 0.0;
    double serial_ms = 0.0;
    int levels = 0;
    int td_levels = 0;
    int bu_levels = 0;
    std::vector<int32_t> dist;
};

BFSResult bfs_seq(const Graph& g, uint32_t src) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    std::unique_ptr<int32_t[]> dist(new int32_t[n]);
    for (uint32_t i = 0; i < n; ++i) dist[i] = -1;
    std::unique_ptr<uint32_t[]> q(new uint32_t[n]);

    size_t head = 0, tail = 0;
    dist[src] = 0;
    q[tail++] = src;
    int max_level = 0;

    while (head < tail) {
        uint32_t u = q[head++];
        int32_t next_d = dist[u] + 1;
        uint32_t begin = g.row_ptr[u];
        uint32_t end = g.row_ptr[u + 1];
        for (uint32_t e = begin; e < end; ++e) {
            uint32_t v = g.col_idx[e];
            if (dist[v] == -1) {
                dist[v] = next_d;
                if (next_d > max_level) max_level = next_d;
                q[tail++] = v;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    BFSResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.serial_ms = res.time_ms;
    res.levels = max_level + 1;
    res.td_levels = max_level + 1;
    res.dist.assign(dist.get(), dist.get() + n);
    return res;
}

BFSResult bfs_omp_topdown(const Graph& g, uint32_t src, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;

    std::unique_ptr<std::atomic<int32_t>[]> dist(new std::atomic<int32_t>[n]);
    std::vector<PaddedU32Vec> local_next(static_cast<size_t>(num_threads));
    std::vector<size_t> offsets(static_cast<size_t>(num_threads) + 1, 0);
    std::vector<uint32_t> frontier, next_frontier;
    int32_t level = 0;
    double single_ms = 0.0;

    auto tp0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        auto& my_next = local_next[static_cast<size_t>(tid)].data;

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dist[static_cast<size_t>(i)].store(-1, std::memory_order_relaxed);
        }

        #pragma omp single
        {
            auto ts0 = std::chrono::steady_clock::now();
            dist[src].store(0, std::memory_order_relaxed);
            frontier.push_back(src);
            auto ts1 = std::chrono::steady_clock::now();
            single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        while (!frontier.empty()) {
            my_next.clear();
            const int64_t f_len = static_cast<int64_t>(frontier.size());
            const int32_t next_d = level + 1;

            #pragma omp for schedule(dynamic, 256)
            for (int64_t i = 0; i < f_len; ++i) {
                uint32_t u = frontier[static_cast<size_t>(i)];
                uint32_t begin = g.row_ptr[u];
                uint32_t end = g.row_ptr[u + 1];
                for (uint32_t e = begin; e < end; ++e) {
                    uint32_t v = g.col_idx[e];
                    if (dist[v].load(std::memory_order_relaxed) == -1) {
                        int32_t expected = -1;
                        if (dist[v].compare_exchange_strong(expected, next_d, std::memory_order_relaxed)) {
                            my_next.push_back(v);
                        }
                    }
                }
            }

            #pragma omp single
            {
                auto ts0 = std::chrono::steady_clock::now();
                offsets[0] = 0;
                for (int t = 0; t < num_threads; ++t) {
                    offsets[static_cast<size_t>(t + 1)] =
                        offsets[static_cast<size_t>(t)] + local_next[static_cast<size_t>(t)].data.size();
                }
                next_frontier.resize(offsets[static_cast<size_t>(num_threads)]);
                auto ts1 = std::chrono::steady_clock::now();
                single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            }

            if (!my_next.empty()) {
                std::memcpy(next_frontier.data() + offsets[static_cast<size_t>(tid)],
                            my_next.data(),
                            my_next.size() * sizeof(uint32_t));
            }
            #pragma omp barrier

            #pragma omp single
            {
                auto ts0 = std::chrono::steady_clock::now();
                frontier.swap(next_frontier);
                level++;
                auto ts1 = std::chrono::steady_clock::now();
                single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            }
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    auto t1 = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double parallel_region_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    BFSResult res;
    res.time_ms = total_ms;
    res.serial_ms = std::max(0.0, (total_ms - parallel_region_ms) + single_ms);
    res.levels = level;
    res.td_levels = level;
    res.dist.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        res.dist[i] = dist[i].load(std::memory_order_relaxed);
    }
    return res;
}

BFSResult bfs_omp_hybrid(const Graph& g, uint32_t src, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    const uint32_t num_words = (n + 63u) >> 6;
    constexpr uint64_t ALPHA = 14;
    constexpr uint64_t BETA = 24;

    std::unique_ptr<std::atomic<int32_t>[]> dist(new std::atomic<int32_t>[n]);
    std::unique_ptr<uint64_t[]> front_bits(new uint64_t[num_words]);
    std::unique_ptr<uint64_t[]> next_bits(new uint64_t[num_words]);
    std::vector<PaddedU32Vec> local_next(static_cast<size_t>(num_threads));
    std::vector<size_t> offsets(static_cast<size_t>(num_threads) + 1, 0);
    std::vector<uint32_t> frontier, next_frontier;

    int32_t level = 0;
    bool bottom_up = false;
    bool need_td_to_bu = false;
    bool need_bu_to_td = false;
    uint64_t src_deg = g.row_ptr[src + 1] - g.row_ptr[src];
    uint64_t mu = (g.m > src_deg) ? (g.m - src_deg) : 0;
    uint64_t mf = src_deg;
    uint64_t nf = 1;
    uint64_t old_nf = 0;
    uint64_t step_deg_sum = 0;
    uint64_t step_awake = 0;
    int td_levels = 0;
    int bu_levels = 0;
    double single_ms = 0.0;

    auto tp0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        auto& my_next = local_next[static_cast<size_t>(tid)].data;

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dist[static_cast<size_t>(i)].store(-1, std::memory_order_relaxed);
        }

        #pragma omp single
        {
            auto ts0 = std::chrono::steady_clock::now();
            dist[src].store(0, std::memory_order_relaxed);
            frontier.push_back(src);
            auto ts1 = std::chrono::steady_clock::now();
            single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        while (nf > 0) {
            if (!bottom_up) {
                my_next.clear();
                #pragma omp single
                {
                    step_deg_sum = 0;
                    need_td_to_bu = false;
                    td_levels++;
                }

                const int64_t f_len = static_cast<int64_t>(frontier.size());
                const int32_t next_d = level + 1;

                #pragma omp for schedule(dynamic, 256) reduction(+:step_deg_sum)
                for (int64_t i = 0; i < f_len; ++i) {
                    uint32_t u = frontier[static_cast<size_t>(i)];
                    uint32_t begin = g.row_ptr[u];
                    uint32_t end = g.row_ptr[u + 1];
                    for (uint32_t e = begin; e < end; ++e) {
                        uint32_t v = g.col_idx[e];
                        if (dist[v].load(std::memory_order_relaxed) == -1) {
                            int32_t expected = -1;
                            if (dist[v].compare_exchange_strong(expected, next_d, std::memory_order_relaxed)) {
                                my_next.push_back(v);
                                step_deg_sum += (g.row_ptr[v + 1] - g.row_ptr[v]);
                            }
                        }
                    }
                }

                #pragma omp single
                {
                    auto ts0 = std::chrono::steady_clock::now();
                    offsets[0] = 0;
                    for (int t = 0; t < num_threads; ++t) {
                        offsets[static_cast<size_t>(t + 1)] =
                            offsets[static_cast<size_t>(t)] + local_next[static_cast<size_t>(t)].data.size();
                    }
                    next_frontier.resize(offsets[static_cast<size_t>(num_threads)]);
                    auto ts1 = std::chrono::steady_clock::now();
                    single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                }

                if (!my_next.empty()) {
                    std::memcpy(next_frontier.data() + offsets[static_cast<size_t>(tid)],
                                my_next.data(),
                                my_next.size() * sizeof(uint32_t));
                }
                #pragma omp barrier

                #pragma omp single
                {
                    auto ts0 = std::chrono::steady_clock::now();
                    frontier.swap(next_frontier);
                    old_nf = nf;
                    nf = frontier.size();
                    mf = step_deg_sum;
                    mu = (mu > mf) ? (mu - mf) : 0;
                    level++;
                    if (nf > 0 && nf >= old_nf && mf > mu / ALPHA) {
                        bottom_up = true;
                        need_td_to_bu = true;
                    }
                    auto ts1 = std::chrono::steady_clock::now();
                    single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                }

                if (need_td_to_bu) {
                    #pragma omp for schedule(static)
                    for (int64_t w = 0; w < static_cast<int64_t>(num_words); ++w) {
                        front_bits[static_cast<size_t>(w)] = 0ULL;
                    }
                    const int64_t cur_len = static_cast<int64_t>(frontier.size());
                    #pragma omp for schedule(static)
                    for (int64_t i = 0; i < cur_len; ++i) {
                        uint32_t u = frontier[static_cast<size_t>(i)];
                        __atomic_fetch_or(&front_bits[u >> 6], 1ULL << (u & 63), __ATOMIC_RELAXED);
                    }
                }
            } else {
                #pragma omp single
                {
                    step_awake = 0;
                    step_deg_sum = 0;
                    need_bu_to_td = false;
                    bu_levels++;
                }

                const int32_t next_d = level + 1;
                #pragma omp for schedule(dynamic, 64) reduction(+:step_awake, step_deg_sum)
                for (int64_t w = 0; w < static_cast<int64_t>(num_words); ++w) {
                    uint64_t word_mask = 0ULL;
                    uint32_t v_start = static_cast<uint32_t>(w) << 6;
                    uint32_t v_end = std::min(n, v_start + 64u);
                    for (uint32_t v = v_start; v < v_end; ++v) {
                        if (dist[v].load(std::memory_order_relaxed) == -1) {
                            uint32_t begin = g.csc_col_ptr[v];
                            uint32_t end = g.csc_col_ptr[v + 1];
                            for (uint32_t e = begin; e < end; ++e) {
                                uint32_t u = g.csc_row_idx[e];
                                if ((front_bits[u >> 6] >> (u & 63)) & 1ULL) {
                                    dist[v].store(next_d, std::memory_order_relaxed);
                                    word_mask |= (1ULL << (v & 63));
                                    step_awake++;
                                    step_deg_sum += (g.row_ptr[v + 1] - g.row_ptr[v]);
                                    break;
                                }
                            }
                        }
                    }
                    next_bits[static_cast<size_t>(w)] = word_mask;
                }

                #pragma omp single
                {
                    auto ts0 = std::chrono::steady_clock::now();
                    front_bits.swap(next_bits);
                    old_nf = nf;
                    nf = step_awake;
                    mf = step_deg_sum;
                    mu = (mu > mf) ? (mu - mf) : 0;
                    level++;
                    if (nf > 0 && nf <= old_nf && nf < static_cast<uint64_t>(n) / BETA) {
                        bottom_up = false;
                        need_bu_to_td = true;
                    }
                    auto ts1 = std::chrono::steady_clock::now();
                    single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                }

                if (need_bu_to_td) {
                    my_next.clear();
                    #pragma omp for schedule(static)
                    for (int64_t w = 0; w < static_cast<int64_t>(num_words); ++w) {
                        uint64_t mask = front_bits[static_cast<size_t>(w)];
                        uint32_t base_v = static_cast<uint32_t>(w) << 6;
                        while (mask) {
                            int bit = __builtin_ctzll(mask);
                            my_next.push_back(base_v + static_cast<uint32_t>(bit));
                            mask &= (mask - 1ULL);
                        }
                    }
                    #pragma omp single
                    {
                        auto ts0 = std::chrono::steady_clock::now();
                        offsets[0] = 0;
                        for (int t = 0; t < num_threads; ++t) {
                            offsets[static_cast<size_t>(t + 1)] =
                                offsets[static_cast<size_t>(t)] + local_next[static_cast<size_t>(t)].data.size();
                        }
                        frontier.resize(offsets[static_cast<size_t>(num_threads)]);
                        auto ts1 = std::chrono::steady_clock::now();
                        single_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    }
                    if (!my_next.empty()) {
                        std::memcpy(frontier.data() + offsets[static_cast<size_t>(tid)],
                                    my_next.data(),
                                    my_next.size() * sizeof(uint32_t));
                    }
                    #pragma omp barrier
                }
            }
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    auto t1 = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double parallel_region_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    BFSResult res;
    res.time_ms = total_ms;
    res.serial_ms = std::max(0.0, (total_ms - parallel_region_ms) + single_ms);
    res.levels = level;
    res.td_levels = td_levels;
    res.bu_levels = bu_levels;
    res.dist.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        res.dist[i] = dist[i].load(std::memory_order_relaxed);
    }
    return res;
}

// ============================================================================
// ALGORITHM 3: SSSP (Dijkstra Verify, Seq Delta-Stepping, A2 Atomic, S3 Opt)
// ============================================================================
struct SSSPResult {
    double time_ms = 0.0;
    double serial_ms = 0.0;
    uint64_t relaxations = 0;
    std::vector<uint32_t> dist;
};

std::vector<uint32_t> dijkstra_verify(const Graph& g, uint32_t src) {
    std::vector<uint32_t> dist(g.n, INF_U32);
    using P = std::pair<uint32_t, uint32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    dist[src] = 0;
    pq.push({0, src});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d != dist[u]) continue;
        for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            uint32_t v = g.col_idx[e];
            uint32_t nd = d + g.weights[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                pq.push({nd, v});
            }
        }
    }
    return dist;
}

SSSPResult sssp_seq(const Graph& g, uint32_t src, uint32_t delta) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;

    std::vector<uint32_t> dist(n, INF_U32);
    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, next_frontier, settled_R;
    std::vector<uint32_t> seen_epoch(n, 0);
    std::vector<uint32_t> r_stamp(n, INF_U32);
    uint32_t epoch = 1;
    uint64_t relax_count = 0;

    dist[src] = 0;
    buckets[0].push_back(src);

    for (size_t cur_b = 0; cur_b < buckets.size(); ++cur_b) {
        if (buckets[cur_b].empty()) continue;

        frontier.clear();
        epoch++;
        for (uint32_t u : buckets[cur_b]) {
            if (dist[u] / delta == cur_b && seen_epoch[u] != epoch) {
                seen_epoch[u] = epoch;
                frontier.push_back(u);
            }
        }
        buckets[cur_b].clear();
        settled_R.clear();

        while (!frontier.empty()) {
            for (uint32_t u : frontier) {
                if (r_stamp[u] != cur_b) {
                    r_stamp[u] = static_cast<uint32_t>(cur_b);
                    settled_R.push_back(u);
                }
            }
            next_frontier.clear();
            epoch++;

            for (uint32_t u : frontier) {
                uint32_t du = dist[u];
                for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                    uint32_t w = g.weights[e];
                    if (w > delta) continue;
                    uint32_t v = g.col_idx[e];
                    uint32_t nd = du + w;
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        relax_count++;
                        uint32_t b = nd / delta;
                        if (b == cur_b) {
                            if (seen_epoch[v] != epoch) {
                                seen_epoch[v] = epoch;
                                next_frontier.push_back(v);
                            }
                        } else {
                            if (b >= buckets.size()) buckets.resize(b + 1);
                            buckets[b].push_back(v);
                        }
                    }
                }
            }
            frontier.swap(next_frontier);
        }

        for (uint32_t u : settled_R) {
            uint32_t du = dist[u];
            for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                uint32_t w = g.weights[e];
                if (w <= delta) continue;
                uint32_t v = g.col_idx[e];
                uint32_t nd = du + w;
                if (nd < dist[v]) {
                    dist[v] = nd;
                    relax_count++;
                    uint32_t b = nd / delta;
                    if (b >= buckets.size()) buckets.resize(b + 1);
                    buckets[b].push_back(v);
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    SSSPResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.serial_ms = res.time_ms;
    res.relaxations = relax_count;
    res.dist = std::move(dist);
    return res;
}

// Assignment 2 Baseline Port: Atomic CAS + Unpadded Thread-Local Buffers + Serial Merge
// Instrumented with measured parallel_ms vs serial_ms
SSSPResult sssp_omp_atomic(const Graph& g, uint32_t src, uint32_t delta, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    double parallel_ms = 0.0;

    auto dist = std::make_unique<std::atomic<uint32_t>[]>(n);
    {
        auto tp0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dist[static_cast<size_t>(i)].store(INF_U32, std::memory_order_relaxed);
        }
        auto tp1 = std::chrono::steady_clock::now();
        parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    }

    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, settled_R;
    std::vector<uint32_t> seen_epoch(n, 0);
    std::vector<uint32_t> r_stamp(n, INF_U32);

    // Intentionally unpadded thread-local vectors (Assignment 2 baseline)
    std::vector<std::vector<uint32_t>> local_next(static_cast<size_t>(num_threads));
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> local_future(static_cast<size_t>(num_threads));

    uint32_t epoch = 1;
    uint64_t relax_count = 0;

    dist[src].store(0, std::memory_order_relaxed);
    buckets[0].push_back(src);

    for (size_t cur_b = 0; cur_b < buckets.size(); ++cur_b) {
        if (buckets[cur_b].empty()) continue;

        frontier.clear();
        epoch++;
        for (uint32_t u : buckets[cur_b]) {
            if (dist[u].load(std::memory_order_relaxed) / delta == cur_b && seen_epoch[u] != epoch) {
                seen_epoch[u] = epoch;
                frontier.push_back(u);
            }
        }
        buckets[cur_b].clear();
        settled_R.clear();

        while (!frontier.empty()) {
            for (uint32_t u : frontier) {
                if (r_stamp[u] != cur_b) {
                    r_stamp[u] = static_cast<uint32_t>(cur_b);
                    settled_R.push_back(u);
                }
            }
            for (int t = 0; t < num_threads; ++t) {
                local_next[static_cast<size_t>(t)].clear();
                local_future[static_cast<size_t>(t)].clear();
            }

            int64_t f_len = static_cast<int64_t>(frontier.size());
            {
                auto tp0 = std::chrono::steady_clock::now();
                #pragma omp parallel num_threads(num_threads) reduction(+:relax_count)
                {
                    int tid = omp_get_thread_num();
                    auto& my_next = local_next[static_cast<size_t>(tid)];
                    auto& my_future = local_future[static_cast<size_t>(tid)];

                    #pragma omp for schedule(dynamic, 256)
                    for (int64_t i = 0; i < f_len; ++i) {
                        uint32_t u = frontier[static_cast<size_t>(i)];
                        uint32_t du = dist[u].load(std::memory_order_relaxed);
                        for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                            uint32_t w = g.weights[e];
                            if (w > delta) continue;
                            uint32_t v = g.col_idx[e];
                            uint32_t nd = du + w;
                            if (atomic_min(dist[v], nd)) {
                                relax_count++;
                                uint32_t b = nd / delta;
                                if (b == cur_b) {
                                    my_next.push_back(v);
                                } else {
                                    my_future.emplace_back(b, v);
                                }
                            }
                        }
                    }
                }
                auto tp1 = std::chrono::steady_clock::now();
                parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            }

            // Serial merge (Assignment 2 bottleneck)
            frontier.clear();
            epoch++;
            for (int t = 0; t < num_threads; ++t) {
                for (uint32_t v : local_next[static_cast<size_t>(t)]) {
                    if (seen_epoch[v] != epoch) {
                        seen_epoch[v] = epoch;
                        frontier.push_back(v);
                    }
                }
                for (const auto& kv : local_future[static_cast<size_t>(t)]) {
                    uint32_t b = kv.first;
                    uint32_t v = kv.second;
                    if (b >= buckets.size()) buckets.resize(b + 1);
                    buckets[b].push_back(v);
                }
            }
        }

        // Heavy-edge relaxation
        for (int t = 0; t < num_threads; ++t) local_future[static_cast<size_t>(t)].clear();
        int64_t r_len = static_cast<int64_t>(settled_R.size());
        {
            auto tp0 = std::chrono::steady_clock::now();
            #pragma omp parallel num_threads(num_threads) reduction(+:relax_count)
            {
                int tid = omp_get_thread_num();
                auto& my_future = local_future[static_cast<size_t>(tid)];

                #pragma omp for schedule(dynamic, 256)
                for (int64_t i = 0; i < r_len; ++i) {
                    uint32_t u = settled_R[static_cast<size_t>(i)];
                    uint32_t du = dist[u].load(std::memory_order_relaxed);
                    for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                        uint32_t w = g.weights[e];
                        if (w <= delta) continue;
                        uint32_t v = g.col_idx[e];
                        uint32_t nd = du + w;
                        if (atomic_min(dist[v], nd)) {
                            relax_count++;
                            uint32_t b = nd / delta;
                            my_future.emplace_back(b, v);
                        }
                    }
                }
            }
            auto tp1 = std::chrono::steady_clock::now();
            parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        }

        for (int t = 0; t < num_threads; ++t) {
            for (const auto& kv : local_future[static_cast<size_t>(t)]) {
                uint32_t b = kv.first;
                uint32_t v = kv.second;
                if (b >= buckets.size()) buckets.resize(b + 1);
                buckets[b].push_back(v);
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    SSSPResult res;
    res.time_ms = total_ms;
    res.serial_ms = std::max(0.0, total_ms - parallel_ms);
    res.relaxations = relax_count;
    res.dist.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        res.dist[i] = dist[i].load(std::memory_order_relaxed);
    }
    return res;
}

// Stage 3 Optimized SSSP Delta-Stepping:
//   1. Parallel first-touch initialization of dist / seen_epoch / r_stamp
//   2. Cache-line-padded (alignas(64)) thread-local buffers (zero false sharing)
//   3. Small-frontier sequential fallback (< 256 vertices -> zero OpenMP fork/join overhead)
//   4. Lock-free in-flight atomic seen_epoch deduplication + parallel prefix-sum merge
//      for frontier, settled_R, bucket opening, and near future buckets
SSSPResult sssp_omp_opt(const Graph& g, uint32_t src, uint32_t delta, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n = g.n;
    constexpr size_t SMALL_THRESH = 256;
    constexpr size_t PAR_MERGE_THRESH = 4096;
    double parallel_ms = 0.0;

    std::unique_ptr<std::atomic<uint32_t>[]> dist(new std::atomic<uint32_t>[n]);
    std::unique_ptr<std::atomic<uint32_t>[]> seen_epoch(new std::atomic<uint32_t>[n]);
    std::unique_ptr<uint32_t[]> r_stamp(new uint32_t[n]);

    {
        auto tp0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            size_t idx = static_cast<size_t>(i);
            dist[idx].store(INF_U32, std::memory_order_relaxed);
            seen_epoch[idx].store(0, std::memory_order_relaxed);
            r_stamp[idx] = INF_U32;
        }
        auto tp1 = std::chrono::steady_clock::now();
        parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    }

    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, next_frontier, settled_R;
    std::vector<PaddedSsspBuf> local(static_cast<size_t>(num_threads));
    std::vector<size_t> offsets(static_cast<size_t>(num_threads) + 1, 0);
    std::vector<size_t> near_offsets(static_cast<size_t>(PaddedSsspBuf::NEAR_SLOTS) * (static_cast<size_t>(num_threads) + 1), 0);
    std::vector<size_t> near_base(static_cast<size_t>(PaddedSsspBuf::NEAR_SLOTS), 0);

    uint32_t epoch = 1;
    uint64_t relax_count = 0;

    dist[src].store(0, std::memory_order_relaxed);
    buckets[0].push_back(src);

    auto merge_near_and_far = [&](size_t cur_b, bool also_merge_next) {
        size_t total_next = 0;
        if (also_merge_next) {
            offsets[0] = 0;
            for (int t = 0; t < num_threads; ++t) {
                offsets[static_cast<size_t>(t + 1)] =
                    offsets[static_cast<size_t>(t)] + local[static_cast<size_t>(t)].next.size();
            }
            total_next = offsets[static_cast<size_t>(num_threads)];
            frontier.resize(total_next);
        }

        size_t total_near = 0;
        uint32_t max_near_slot = 0;
        const size_t stride = static_cast<size_t>(num_threads) + 1;
        for (uint32_t s = 0; s < PaddedSsspBuf::NEAR_SLOTS; ++s) {
            near_offsets[s * stride + 0] = 0;
            for (int t = 0; t < num_threads; ++t) {
                near_offsets[s * stride + static_cast<size_t>(t + 1)] =
                    near_offsets[s * stride + static_cast<size_t>(t)] +
                    local[static_cast<size_t>(t)].near_buckets[s].size();
            }
            size_t slot_total = near_offsets[s * stride + static_cast<size_t>(num_threads)];
            if (slot_total > 0) {
                total_near += slot_total;
                max_near_slot = s + 1;
            }
        }
        if (max_near_slot > 0 && cur_b + max_near_slot >= buckets.size()) {
            buckets.resize(cur_b + max_near_slot + 1);
        }
        for (uint32_t s = 0; s < max_near_slot; ++s) {
            size_t slot_total = near_offsets[s * stride + static_cast<size_t>(num_threads)];
            if (slot_total > 0) {
                size_t b = cur_b + 1 + s;
                near_base[s] = buckets[b].size();
                buckets[b].resize(near_base[s] + slot_total);
            }
        }

        size_t total_copy = total_next + total_near;
        if (total_copy >= PAR_MERGE_THRESH && num_threads > 1) {
            auto tp0 = std::chrono::steady_clock::now();
            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                auto& buf = local[static_cast<size_t>(tid)];
                if (also_merge_next && !buf.next.empty()) {
                    std::memcpy(frontier.data() + offsets[static_cast<size_t>(tid)],
                                buf.next.data(),
                                buf.next.size() * sizeof(uint32_t));
                }
                for (uint32_t s = 0; s < max_near_slot; ++s) {
                    const auto& nb = buf.near_buckets[s];
                    if (!nb.empty()) {
                        size_t b = cur_b + 1 + s;
                        size_t dst_off = near_base[s] + near_offsets[s * stride + static_cast<size_t>(tid)];
                        std::memcpy(buckets[b].data() + dst_off, nb.data(), nb.size() * sizeof(uint32_t));
                    }
                }
            }
            auto tp1 = std::chrono::steady_clock::now();
            parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        } else {
            for (int t = 0; t < num_threads; ++t) {
                auto& buf = local[static_cast<size_t>(t)];
                if (also_merge_next && !buf.next.empty()) {
                    std::memcpy(frontier.data() + offsets[static_cast<size_t>(t)],
                                buf.next.data(),
                                buf.next.size() * sizeof(uint32_t));
                }
                for (uint32_t s = 0; s < max_near_slot; ++s) {
                    const auto& nb = buf.near_buckets[s];
                    if (!nb.empty()) {
                        size_t b = cur_b + 1 + s;
                        size_t dst_off = near_base[s] + near_offsets[s * stride + static_cast<size_t>(t)];
                        std::memcpy(buckets[b].data() + dst_off, nb.data(), nb.size() * sizeof(uint32_t));
                    }
                }
            }
        }

        // Handle rare far-future overflow edges (if weight > 16*delta)
        for (int t = 0; t < num_threads; ++t) {
            for (const auto& kv : local[static_cast<size_t>(t)].far_future) {
                uint32_t b = kv.first;
                if (b >= buckets.size()) buckets.resize(b + 1);
                buckets[b].push_back(kv.second);
            }
        }
    };

    for (size_t cur_b = 0; cur_b < buckets.size(); ++cur_b) {
        if (buckets[cur_b].empty()) continue;

        epoch++;
        auto& cur_bucket = buckets[cur_b];
        if (cur_bucket.size() >= PAR_MERGE_THRESH && num_threads > 1) {
            for (int t = 0; t < num_threads; ++t) local[static_cast<size_t>(t)].next.clear();
            const int64_t b_len = static_cast<int64_t>(cur_bucket.size());
            auto tp0 = std::chrono::steady_clock::now();
            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                auto& my_next = local[static_cast<size_t>(tid)].next;
                #pragma omp for schedule(static)
                for (int64_t i = 0; i < b_len; ++i) {
                    uint32_t u = cur_bucket[static_cast<size_t>(i)];
                    if (dist[u].load(std::memory_order_relaxed) / delta == cur_b) {
                        if (seen_epoch[u].load(std::memory_order_relaxed) != epoch &&
                            seen_epoch[u].exchange(epoch, std::memory_order_relaxed) != epoch) {
                            my_next.push_back(u);
                        }
                    }
                }
            }
            offsets[0] = 0;
            for (int t = 0; t < num_threads; ++t) {
                offsets[static_cast<size_t>(t + 1)] =
                    offsets[static_cast<size_t>(t)] + local[static_cast<size_t>(t)].next.size();
            }
            frontier.resize(offsets[static_cast<size_t>(num_threads)]);
            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                const auto& my_next = local[static_cast<size_t>(tid)].next;
                if (!my_next.empty()) {
                    std::memcpy(frontier.data() + offsets[static_cast<size_t>(tid)],
                                my_next.data(),
                                my_next.size() * sizeof(uint32_t));
                }
            }
            auto tp1 = std::chrono::steady_clock::now();
            parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        } else {
            frontier.clear();
            for (uint32_t u : cur_bucket) {
                if (dist[u].load(std::memory_order_relaxed) / delta == cur_b &&
                    seen_epoch[u].load(std::memory_order_relaxed) != epoch) {
                    seen_epoch[u].store(epoch, std::memory_order_relaxed);
                    frontier.push_back(u);
                }
            }
        }
        cur_bucket.clear();
        settled_R.clear();

        // Light-edge relaxation phase
        while (!frontier.empty()) {
            const size_t f_sz = frontier.size();

            // Record frontier vertices into settled_R (frontier is guaranteed duplicate-free)
            if (settled_R.empty() && f_sz >= PAR_MERGE_THRESH && num_threads > 1) {
                auto tp0 = std::chrono::steady_clock::now();
                settled_R.resize(f_sz);
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int64_t i = 0; i < static_cast<int64_t>(f_sz); ++i) {
                    uint32_t u = frontier[static_cast<size_t>(i)];
                    r_stamp[u] = static_cast<uint32_t>(cur_b);
                    settled_R[static_cast<size_t>(i)] = u;
                }
                auto tp1 = std::chrono::steady_clock::now();
                parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            } else if (f_sz >= PAR_MERGE_THRESH && num_threads > 1) {
                for (int t = 0; t < num_threads; ++t) local[static_cast<size_t>(t)].r_add.clear();
                auto tp0 = std::chrono::steady_clock::now();
                #pragma omp parallel num_threads(num_threads)
                {
                    int tid = omp_get_thread_num();
                    auto& my_r = local[static_cast<size_t>(tid)].r_add;
                    #pragma omp for schedule(static)
                    for (int64_t i = 0; i < static_cast<int64_t>(f_sz); ++i) {
                        uint32_t u = frontier[static_cast<size_t>(i)];
                        if (r_stamp[u] != cur_b) {
                            r_stamp[u] = static_cast<uint32_t>(cur_b);
                            my_r.push_back(u);
                        }
                    }
                }
                offsets[0] = 0;
                for (int t = 0; t < num_threads; ++t) {
                    offsets[static_cast<size_t>(t + 1)] =
                        offsets[static_cast<size_t>(t)] + local[static_cast<size_t>(t)].r_add.size();
                }
                size_t add_total = offsets[static_cast<size_t>(num_threads)];
                if (add_total > 0) {
                    size_t old_r = settled_R.size();
                    settled_R.resize(old_r + add_total);
                    #pragma omp parallel num_threads(num_threads)
                    {
                        int tid = omp_get_thread_num();
                        const auto& my_r = local[static_cast<size_t>(tid)].r_add;
                        if (!my_r.empty()) {
                            std::memcpy(settled_R.data() + old_r + offsets[static_cast<size_t>(tid)],
                                        my_r.data(),
                                        my_r.size() * sizeof(uint32_t));
                        }
                    }
                }
                auto tp1 = std::chrono::steady_clock::now();
                parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            } else {
                for (uint32_t u : frontier) {
                    if (r_stamp[u] != cur_b) {
                        r_stamp[u] = static_cast<uint32_t>(cur_b);
                        settled_R.push_back(u);
                    }
                }
            }

            epoch++;

            // Small-frontier sequential fallback (avoids OpenMP fork/join overhead on tiny frontiers)
            if (f_sz < SMALL_THRESH || num_threads == 1) {
                next_frontier.clear();
                for (uint32_t u : frontier) {
                    uint32_t du = dist[u].load(std::memory_order_relaxed);
                    for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                        uint32_t w = g.weights[e];
                        if (w > delta) continue;
                        uint32_t v = g.col_idx[e];
                        uint32_t nd = du + w;
                        if (nd < dist[v].load(std::memory_order_relaxed)) {
                            dist[v].store(nd, std::memory_order_relaxed);
                            relax_count++;
                            uint32_t b = nd / delta;
                            if (b == cur_b) {
                                if (seen_epoch[v].load(std::memory_order_relaxed) != epoch) {
                                    seen_epoch[v].store(epoch, std::memory_order_relaxed);
                                    next_frontier.push_back(v);
                                }
                            } else {
                                if (b >= buckets.size()) buckets.resize(b + 1);
                                buckets[b].push_back(v);
                            }
                        }
                    }
                }
                frontier.swap(next_frontier);
            } else {
                for (int t = 0; t < num_threads; ++t) local[static_cast<size_t>(t)].clear_step();
                const int64_t f_len = static_cast<int64_t>(f_sz);
                {
                    auto tp0 = std::chrono::steady_clock::now();
                    #pragma omp parallel num_threads(num_threads) reduction(+:relax_count)
                    {
                        int tid = omp_get_thread_num();
                        auto& buf = local[static_cast<size_t>(tid)];

                        #pragma omp for schedule(dynamic, 256)
                        for (int64_t i = 0; i < f_len; ++i) {
                            uint32_t u = frontier[static_cast<size_t>(i)];
                            uint32_t du = dist[u].load(std::memory_order_relaxed);
                            uint32_t begin = g.row_ptr[u];
                            uint32_t end = g.row_ptr[u + 1];
                            for (uint32_t e = begin; e < end; ++e) {
                                uint32_t w = g.weights[e];
                                if (w > delta) continue;
                                uint32_t v = g.col_idx[e];
                                uint32_t nd = du + w;
                                if (atomic_min(dist[v], nd)) {
                                    relax_count++;
                                    uint32_t b = nd / delta;
                                    if (b == cur_b) {
                                        if (seen_epoch[v].load(std::memory_order_relaxed) != epoch &&
                                            seen_epoch[v].exchange(epoch, std::memory_order_relaxed) != epoch) {
                                            buf.next.push_back(v);
                                        }
                                    } else {
                                        uint32_t off = b - static_cast<uint32_t>(cur_b);
                                        if (off <= PaddedSsspBuf::NEAR_SLOTS) {
                                            buf.near_buckets[off - 1].push_back(v);
                                        } else {
                                            buf.far_future.emplace_back(b, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    auto tp1 = std::chrono::steady_clock::now();
                    parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                }
                merge_near_and_far(cur_b, true);
            }
        }

        // Heavy-edge relaxation phase
        const size_t r_sz = settled_R.size();
        if (r_sz == 0) continue;

        if (r_sz < SMALL_THRESH || num_threads == 1) {
            for (uint32_t u : settled_R) {
                uint32_t du = dist[u].load(std::memory_order_relaxed);
                for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                    uint32_t w = g.weights[e];
                    if (w <= delta) continue;
                    uint32_t v = g.col_idx[e];
                    uint32_t nd = du + w;
                    if (nd < dist[v].load(std::memory_order_relaxed)) {
                        dist[v].store(nd, std::memory_order_relaxed);
                        relax_count++;
                        uint32_t b = nd / delta;
                        if (b >= buckets.size()) buckets.resize(b + 1);
                        buckets[b].push_back(v);
                    }
                }
            }
        } else {
            for (int t = 0; t < num_threads; ++t) local[static_cast<size_t>(t)].clear_step();
            const int64_t r_len = static_cast<int64_t>(r_sz);
            {
                auto tp0 = std::chrono::steady_clock::now();
                #pragma omp parallel num_threads(num_threads) reduction(+:relax_count)
                {
                    int tid = omp_get_thread_num();
                    auto& buf = local[static_cast<size_t>(tid)];

                    #pragma omp for schedule(dynamic, 256)
                    for (int64_t i = 0; i < r_len; ++i) {
                        uint32_t u = settled_R[static_cast<size_t>(i)];
                        uint32_t du = dist[u].load(std::memory_order_relaxed);
                        uint32_t begin = g.row_ptr[u];
                        uint32_t end = g.row_ptr[u + 1];
                        for (uint32_t e = begin; e < end; ++e) {
                            uint32_t w = g.weights[e];
                            if (w <= delta) continue;
                            uint32_t v = g.col_idx[e];
                            uint32_t nd = du + w;
                            if (atomic_min(dist[v], nd)) {
                                relax_count++;
                                uint32_t b = nd / delta;
                                uint32_t off = b - static_cast<uint32_t>(cur_b);
                                if (off >= 1 && off <= PaddedSsspBuf::NEAR_SLOTS) {
                                    buf.near_buckets[off - 1].push_back(v);
                                } else {
                                    buf.far_future.emplace_back(b, v);
                                }
                            }
                        }
                    }
                }
                auto tp1 = std::chrono::steady_clock::now();
                parallel_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            }
            merge_near_and_far(cur_b, false);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    SSSPResult res;
    res.time_ms = total_ms;
    res.serial_ms = std::max(0.0, total_ms - parallel_ms);
    res.relaxations = relax_count;
    res.dist.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        res.dist[i] = dist[i].load(std::memory_order_relaxed);
    }
    return res;
}

// ============================================================================
// Verification & Statistics Helpers
// ============================================================================
double max_abs_diff_vec(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return 1e9;
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::abs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

template <typename T>
uint64_t count_mismatches(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    uint64_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) bad++;
    }
    return bad;
}

struct Stats {
    double avg = 0.0;
    double median = 0.0;
    double stddev = 0.0;
};

Stats compute_stats(std::vector<double> vals) {
    Stats s;
    if (vals.empty()) return s;
    double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    s.avg = sum / static_cast<double>(vals.size());
    if (vals.size() > 1) {
        double sq = 0.0;
        for (double v : vals) {
            double diff = v - s.avg;
            sq += diff * diff;
        }
        s.stddev = std::sqrt(sq / static_cast<double>(vals.size() - 1));
    }
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    s.median = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    return s;
}

struct CSVRow {
    std::string cpu_name;
    std::string topology;
    uint32_t V = 0;
    uint32_t E = 0;
    double mem_mb = 0.0;
    std::string algorithm;
    uint32_t delta = 0;
    int threads = 1;
    double avg_ms = 0.0;
    double median_ms = 0.0;
    double std_ms = 0.0;
    double speedup = 1.0;       // median-based speedup (Hoefler & Belli)
    double speedup_mean = 1.0;  // mean-based speedup
    double efficiency = 1.0;
    double mteps = 0.0;
    double serial_frac = 1.0;
    bool correct = true;
    std::string notes;
};

void write_csv_header(std::ofstream& out) {
    out << "cpu_name,topology,V,E,mem_mb,algorithm,delta,threads,"
        << "avg_ms,median_ms,std_ms,speedup,speedup_mean,efficiency,mteps,serial_frac,correct,notes\n";
}

void write_csv_row(std::ofstream& out, const CSVRow& r) {
    out << "\"" << r.cpu_name << "\","
        << r.topology << ","
        << r.V << ","
        << r.E << ","
        << std::fixed << std::setprecision(2) << r.mem_mb << ","
        << r.algorithm << ","
        << r.delta << ","
        << r.threads << ","
        << std::setprecision(3) << r.avg_ms << ","
        << r.median_ms << ","
        << r.std_ms << ","
        << r.speedup << ","
        << r.speedup_mean << ","
        << r.efficiency << ","
        << std::setprecision(2) << r.mteps << ","
        << std::setprecision(4) << r.serial_frac << ","
        << (r.correct ? "PASS" : "FAIL") << ","
        << "\"" << r.notes << "\"\n";
}

void print_row_console(const CSVRow& r) {
    std::cout << "  " << std::left << std::setw(18) << r.algorithm
              << " T=" << std::setw(3) << r.threads
              << " med=" << std::right << std::fixed << std::setprecision(3) << std::setw(9) << r.median_ms << " ms"
              << " avg=" << std::setw(9) << r.avg_ms << " ms"
              << " std=" << std::setw(7) << r.std_ms
              << " spd=" << std::setw(6) << r.speedup << "x"
              << " eff=" << std::setw(5) << std::setprecision(2) << (r.efficiency * 100.0) << "%"
              << " MTEPS=" << std::setw(8) << r.mteps
              << " ser=" << std::setw(5) << (r.serial_frac * 100.0) << "%"
              << " [" << (r.correct ? "PASS" : "FAIL") << "]"
              << (r.notes.empty() ? "" : (" " + r.notes)) << "\n";
}

// ============================================================================
// Benchmark Runners (1 Warmup + N Timed Trials + Per-Vertex Verification)
// ============================================================================
struct BenchContext {
    std::string cpu_name;
    std::string topology;
    int runs = 5;
    uint64_t total_checks = 0;
    uint64_t total_fails = 0;
};

void run_all_algorithms_on_graph(const Graph& g,
                                 const std::string& topology,
                                 const std::vector<int>& thread_counts,
                                 uint32_t delta,
                                 BenchContext& ctx,
                                 std::vector<CSVRow>& rows) {
    const uint32_t src = pick_source_vertex(g);
    const double mem = g.mem_mb();
    std::cout << "\n[Graph] topology=" << topology << " V=" << g.n << " E=" << g.m
              << " mem=" << std::fixed << std::setprecision(2) << mem << " MB"
              << " src=" << src << " (out_deg=" << (g.row_ptr[src + 1] - g.row_ptr[src]) << ")\n";

    auto make_base_row = [&](const std::string& alg, uint32_t d, int t) {
        CSVRow r;
        r.cpu_name = ctx.cpu_name;
        r.topology = topology;
        r.V = g.n;
        r.E = g.m;
        r.mem_mb = mem;
        r.algorithm = alg;
        r.delta = d;
        r.threads = t;
        return r;
    };

    // -------------------- 1. PAGERANK --------------------
    PRResult pr_ref = pagerank_seq(g); // warmup + reference ground truth
    std::vector<double> pr_seq_times;
    for (int r = 0; r < ctx.runs; ++r) {
        auto res = pagerank_seq(g);
        pr_seq_times.push_back(res.time_ms);
    }
    Stats pr_seq_st = compute_stats(pr_seq_times);
    {
        CSVRow row = make_base_row("pagerank_seq", 0, 1);
        row.avg_ms = pr_seq_st.avg;
        row.median_ms = pr_seq_st.median;
        row.std_ms = pr_seq_st.stddev;
        row.speedup = 1.0;
        row.speedup_mean = 1.0;
        row.efficiency = 1.0;
        row.mteps = (static_cast<double>(PR_ITERS) * g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = 1.0;
        row.correct = true;
        std::ostringstream oss;
        oss << "iters=" << PR_ITERS << ";l1=" << std::scientific << std::setprecision(2) << pr_ref.l1_diff;
        row.notes = oss.str();
        ctx.total_checks++;
        rows.push_back(row);
        print_row_console(row);
    }

    for (int t : thread_counts) {
        auto w = pagerank_omp(g, t);
        double worst_diff = max_abs_diff_vec(w.pr, pr_ref.pr);
        bool ok = (worst_diff < 1e-9);
        std::vector<double> times, ser_fracs;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = pagerank_omp(g, t);
            double d = max_abs_diff_vec(res.pr, pr_ref.pr);
            worst_diff = std::max(worst_diff, d);
            if (d >= 1e-9) ok = false;
            times.push_back(res.time_ms);
            ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
        }
        Stats st = compute_stats(times);
        Stats sf = compute_stats(ser_fracs);
        CSVRow row = make_base_row("pagerank_omp", 0, t);
        row.avg_ms = st.avg;
        row.median_ms = st.median;
        row.std_ms = st.stddev;
        row.speedup = pr_seq_st.median / st.median;
        row.speedup_mean = pr_seq_st.avg / st.avg;
        row.efficiency = row.speedup / static_cast<double>(t);
        row.mteps = (static_cast<double>(PR_ITERS) * g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = sf.median;
        row.correct = ok;
        std::ostringstream oss;
        oss << "max_diff=" << std::scientific << std::setprecision(2) << worst_diff;
        row.notes = oss.str();
        ctx.total_checks++;
        if (!ok) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }

    // -------------------- 2. BFS --------------------
    BFSResult bfs_ref = bfs_seq(g, src); // warmup + exact ground truth
    std::vector<double> bfs_seq_times;
    for (int r = 0; r < ctx.runs; ++r) {
        auto res = bfs_seq(g, src);
        bfs_seq_times.push_back(res.time_ms);
    }
    Stats bfs_seq_st = compute_stats(bfs_seq_times);
    {
        CSVRow row = make_base_row("bfs_seq", 0, 1);
        row.avg_ms = bfs_seq_st.avg;
        row.median_ms = bfs_seq_st.median;
        row.std_ms = bfs_seq_st.stddev;
        row.speedup = 1.0;
        row.speedup_mean = 1.0;
        row.efficiency = 1.0;
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = 1.0;
        row.correct = true;
        row.notes = "levels=" + std::to_string(bfs_ref.levels);
        ctx.total_checks++;
        rows.push_back(row);
        print_row_console(row);
    }

    for (int t : thread_counts) {
        auto w = bfs_omp_topdown(g, src, t);
        uint64_t bad = count_mismatches(w.dist, bfs_ref.dist);
        std::vector<double> times, ser_fracs;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = bfs_omp_topdown(g, src, t);
            bad += count_mismatches(res.dist, bfs_ref.dist);
            times.push_back(res.time_ms);
            ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
        }
        Stats st = compute_stats(times);
        Stats sf = compute_stats(ser_fracs);
        CSVRow row = make_base_row("bfs_omp_topdown", 0, t);
        row.avg_ms = st.avg;
        row.median_ms = st.median;
        row.std_ms = st.stddev;
        row.speedup = bfs_seq_st.median / st.median;
        row.speedup_mean = bfs_seq_st.avg / st.avg;
        row.efficiency = row.speedup / static_cast<double>(t);
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = sf.median;
        row.correct = (bad == 0);
        row.notes = "levels=" + std::to_string(w.levels) + ";mismatches=" + std::to_string(bad);
        ctx.total_checks++;
        if (bad != 0) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }

    for (int t : thread_counts) {
        auto w = bfs_omp_hybrid(g, src, t);
        uint64_t bad = count_mismatches(w.dist, bfs_ref.dist);
        std::vector<double> times, ser_fracs;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = bfs_omp_hybrid(g, src, t);
            bad += count_mismatches(res.dist, bfs_ref.dist);
            times.push_back(res.time_ms);
            ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
        }
        Stats st = compute_stats(times);
        Stats sf = compute_stats(ser_fracs);
        CSVRow row = make_base_row("bfs_omp_hybrid", 0, t);
        row.avg_ms = st.avg;
        row.median_ms = st.median;
        row.std_ms = st.stddev;
        row.speedup = bfs_seq_st.median / st.median;
        row.speedup_mean = bfs_seq_st.avg / st.avg;
        row.efficiency = row.speedup / static_cast<double>(t);
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = sf.median;
        row.correct = (bad == 0);
        row.notes = "td=" + std::to_string(w.td_levels) + ";bu=" + std::to_string(w.bu_levels) +
                    ";mismatches=" + std::to_string(bad);
        ctx.total_checks++;
        if (bad != 0) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }

    // -------------------- 3. SSSP --------------------
    std::vector<uint32_t> truth_dist = dijkstra_verify(g, src);
    auto sssp_w = sssp_seq(g, src, delta);
    uint64_t seq_bad = count_mismatches(sssp_w.dist, truth_dist);
    std::vector<double> sssp_seq_times;
    for (int r = 0; r < ctx.runs; ++r) {
        auto res = sssp_seq(g, src, delta);
        seq_bad += count_mismatches(res.dist, truth_dist);
        sssp_seq_times.push_back(res.time_ms);
    }
    Stats sssp_seq_st = compute_stats(sssp_seq_times);
    {
        CSVRow row = make_base_row("sssp_seq", delta, 1);
        row.avg_ms = sssp_seq_st.avg;
        row.median_ms = sssp_seq_st.median;
        row.std_ms = sssp_seq_st.stddev;
        row.speedup = 1.0;
        row.speedup_mean = 1.0;
        row.efficiency = 1.0;
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = 1.0;
        row.correct = (seq_bad == 0);
        row.notes = "mismatches=" + std::to_string(seq_bad);
        ctx.total_checks++;
        if (seq_bad != 0) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }

    for (int t : thread_counts) {
        auto w = sssp_omp_atomic(g, src, delta, t);
        uint64_t bad = count_mismatches(w.dist, truth_dist);
        std::vector<double> times, ser_fracs;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = sssp_omp_atomic(g, src, delta, t);
            bad += count_mismatches(res.dist, truth_dist);
            times.push_back(res.time_ms);
            ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
        }
        Stats st = compute_stats(times);
        Stats sf = compute_stats(ser_fracs);
        CSVRow row = make_base_row("sssp_omp_atomic", delta, t);
        row.avg_ms = st.avg;
        row.median_ms = st.median;
        row.std_ms = st.stddev;
        row.speedup = sssp_seq_st.median / st.median;
        row.speedup_mean = sssp_seq_st.avg / st.avg;
        row.efficiency = row.speedup / static_cast<double>(t);
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = sf.median;
        row.correct = (bad == 0);
        row.notes = "A2_baseline;mismatches=" + std::to_string(bad);
        ctx.total_checks++;
        if (bad != 0) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }

    for (int t : thread_counts) {
        auto w = sssp_omp_opt(g, src, delta, t);
        uint64_t bad = count_mismatches(w.dist, truth_dist);
        std::vector<double> times, ser_fracs;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = sssp_omp_opt(g, src, delta, t);
            bad += count_mismatches(res.dist, truth_dist);
            times.push_back(res.time_ms);
            ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
        }
        Stats st = compute_stats(times);
        Stats sf = compute_stats(ser_fracs);
        CSVRow row = make_base_row("sssp_omp_opt", delta, t);
        row.avg_ms = st.avg;
        row.median_ms = st.median;
        row.std_ms = st.stddev;
        row.speedup = sssp_seq_st.median / st.median;
        row.speedup_mean = sssp_seq_st.avg / st.avg;
        row.efficiency = row.speedup / static_cast<double>(t);
        row.mteps = static_cast<double>(g.m) / (row.median_ms / 1000.0) / 1e6;
        row.serial_frac = sf.median;
        row.correct = (bad == 0);
        row.notes = "S3_optimized;mismatches=" + std::to_string(bad);
        ctx.total_checks++;
        if (bad != 0) ctx.total_fails++;
        rows.push_back(row);
        print_row_console(row);
    }
}

std::vector<int> build_strong_threads(int max_t) {
    if (max_t == 18) {
        return {1, 2, 4, 8, 12, 14, 18};
    }
    std::vector<int> ts;
    for (int p = 1; p <= max_t; p *= 2) ts.push_back(p);
    if (12 < max_t) ts.push_back(12);
    if (14 < max_t && max_t <= 20) ts.push_back(14);
    ts.push_back(max_t);
    std::sort(ts.begin(), ts.end());
    ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
    return ts;
}

std::vector<int> clamp_threads(const std::vector<int>& wanted, int max_t) {
    std::vector<int> out;
    for (int t : wanted) {
        if (t <= max_t) out.push_back(t);
    }
    if (out.empty() || out.back() < max_t) {
        if (std::find(wanted.begin(), wanted.end(), max_t) != wanted.end() || out.empty()) {
            out.push_back(max_t);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

bool save_csv(const fs::path& filepath, const std::vector<CSVRow>& rows) {
    std::ofstream out(filepath);
    if (!out) {
        std::cerr << "Error: cannot open output CSV " << filepath << "\n";
        return false;
    }
    write_csv_header(out);
    for (const auto& r : rows) write_csv_row(out, r);
    std::cout << "Saved " << rows.size() << " rows -> " << filepath.string() << "\n";
    return true;
}

// ============================================================================
// Stage 3 Complete Experiment Suite
// ============================================================================
int run_stage3_suite(const fs::path& outdir, BenchContext& ctx) {
    fs::create_directories(outdir);
    const int max_t = omp_get_max_threads();
    std::cout << "====================================================================\n";
    std::cout << "ARTI 503 Group 9MA1G4 - Stage 3 OpenMP Graph Analytics Benchmark\n";
    std::cout << "CPU: " << ctx.cpu_name << " | OpenMP max_threads=" << max_t
              << " | runs=" << ctx.runs << " (+1 warmup)\n";
    std::cout << "Output directory: " << outdir.string() << "\n";
    std::cout << "====================================================================\n";

    // ------------------------------------------------------------------------
    // Experiment 1: Strong Scaling (Power-law V=500k, E=6M)
    // ------------------------------------------------------------------------
    std::cout << "\n=== [1/4] STRONG SCALING (Power-law V=500k, E=6M) ===\n";
    Graph g500 = generate_powerlaw(500000, 6000000);
    std::vector<int> strong_ts = build_strong_threads(max_t);
    std::vector<CSVRow> strong_rows;
    run_all_algorithms_on_graph(g500, "powerlaw", strong_ts, 5, ctx, strong_rows);
    save_csv(outdir / "strong_scaling.csv", strong_rows);

    // ------------------------------------------------------------------------
    // Experiment 2: Size Scaling (100k/1M, 250k/3M, 500k/6M, 1M/12M)
    // ------------------------------------------------------------------------
    std::cout << "\n=== [2/4] SIZE SCALING (Power-law 100k..1M vertices) ===\n";
    std::vector<int> size_ts;
    for (int t : {4, 8, max_t}) {
        if (t <= max_t && t >= 1) size_ts.push_back(t);
    }
    std::sort(size_ts.begin(), size_ts.end());
    size_ts.erase(std::unique(size_ts.begin(), size_ts.end()), size_ts.end());

    std::vector<CSVRow> size_rows;
    {
        Graph g100 = generate_powerlaw(100000, 1000000);
        run_all_algorithms_on_graph(g100, "powerlaw", size_ts, 5, ctx, size_rows);
    }
    Graph g250 = generate_powerlaw(250000, 3000000);
    run_all_algorithms_on_graph(g250, "powerlaw", size_ts, 5, ctx, size_rows);
    run_all_algorithms_on_graph(g500, "powerlaw", size_ts, 5, ctx, size_rows);
    {
        Graph g1000 = generate_powerlaw(1000000, 12000000);
        run_all_algorithms_on_graph(g1000, "powerlaw", size_ts, 5, ctx, size_rows);
    }
    save_csv(outdir / "size_scaling.csv", size_rows);

    // ------------------------------------------------------------------------
    // Experiment 3: Topology Comparison (Power-law 250k/3M vs Grid 500x500)
    // ------------------------------------------------------------------------
    std::cout << "\n=== [3/4] TOPOLOGY COMPARISON (Power-law 250k vs 2D Grid 500x500) ===\n";
    std::vector<int> topo_ts = clamp_threads({1, 4, 8}, max_t);
    std::vector<CSVRow> topo_rows;
    run_all_algorithms_on_graph(g250, "powerlaw", topo_ts, 5, ctx, topo_rows);
    {
        Graph ggrid = generate_grid(500, 500);
        run_all_algorithms_on_graph(ggrid, "grid", topo_ts, 5, ctx, topo_rows);
    }
    save_csv(outdir / "topology_comparison.csv", topo_rows);

    // ------------------------------------------------------------------------
    // Experiment 4: SSSP Delta Sweep (Power-law 250k/3M, delta in {1,2,5,10,20})
    // ------------------------------------------------------------------------
    std::cout << "\n=== [4/4] SSSP DELTA SWEEP (Power-law 250k/3M, delta={1,2,5,10,20}) ===\n";
    const uint32_t src250 = pick_source_vertex(g250);
    const std::vector<uint32_t> truth250 = dijkstra_verify(g250, src250);
    const int sweep_t = std::min(8, max_t);
    std::vector<CSVRow> delta_rows;
    const double mem250 = g250.mem_mb();

    for (uint32_t d : {1u, 2u, 5u, 10u, 20u}) {
        std::cout << "  --- delta=" << d << " ---\n";
        // Sequential baseline
        auto w_seq = sssp_seq(g250, src250, d);
        uint64_t bad_seq = count_mismatches(w_seq.dist, truth250);
        std::vector<double> seq_times;
        for (int r = 0; r < ctx.runs; ++r) {
            auto res = sssp_seq(g250, src250, d);
            bad_seq += count_mismatches(res.dist, truth250);
            seq_times.push_back(res.time_ms);
        }
        Stats seq_st = compute_stats(seq_times);
        {
            CSVRow row;
            row.cpu_name = ctx.cpu_name;
            row.topology = "powerlaw";
            row.V = g250.n;
            row.E = g250.m;
            row.mem_mb = mem250;
            row.algorithm = "sssp_seq";
            row.delta = d;
            row.threads = 1;
            row.avg_ms = seq_st.avg;
            row.median_ms = seq_st.median;
            row.std_ms = seq_st.stddev;
            row.speedup = 1.0;
            row.speedup_mean = 1.0;
            row.efficiency = 1.0;
            row.mteps = static_cast<double>(g250.m) / (row.median_ms / 1000.0) / 1e6;
            row.serial_frac = 1.0;
            row.correct = (bad_seq == 0);
            row.notes = "relax=" + std::to_string(w_seq.relaxations) + ";mismatches=" + std::to_string(bad_seq);
            ctx.total_checks++;
            if (bad_seq != 0) ctx.total_fails++;
            delta_rows.push_back(row);
            print_row_console(row);
        }

        // sssp_omp_opt at 1T and min(8, max_t)T
        std::vector<int> d_ts = (sweep_t > 1) ? std::vector<int>{1, sweep_t} : std::vector<int>{1};
        for (int t : d_ts) {
            auto w = sssp_omp_opt(g250, src250, d, t);
            uint64_t bad = count_mismatches(w.dist, truth250);
            std::vector<double> times, ser_fracs;
            for (int r = 0; r < ctx.runs; ++r) {
                auto res = sssp_omp_opt(g250, src250, d, t);
                bad += count_mismatches(res.dist, truth250);
                times.push_back(res.time_ms);
                ser_fracs.push_back(res.time_ms > 0.0 ? std::min(1.0, res.serial_ms / res.time_ms) : 0.0);
            }
            Stats st = compute_stats(times);
            Stats sf = compute_stats(ser_fracs);
            CSVRow row;
            row.cpu_name = ctx.cpu_name;
            row.topology = "powerlaw";
            row.V = g250.n;
            row.E = g250.m;
            row.mem_mb = mem250;
            row.algorithm = "sssp_omp_opt";
            row.delta = d;
            row.threads = t;
            row.avg_ms = st.avg;
            row.median_ms = st.median;
            row.std_ms = st.stddev;
            row.speedup = seq_st.median / st.median;
            row.speedup_mean = seq_st.avg / st.avg;
            row.efficiency = row.speedup / static_cast<double>(t);
            row.mteps = static_cast<double>(g250.m) / (row.median_ms / 1000.0) / 1e6;
            row.serial_frac = sf.median;
            row.correct = (bad == 0);
            row.notes = "relax=" + std::to_string(w.relaxations) + ";mismatches=" + std::to_string(bad);
            ctx.total_checks++;
            if (bad != 0) ctx.total_fails++;
            delta_rows.push_back(row);
            print_row_console(row);
        }
    }
    save_csv(outdir / "sssp_delta_sweep.csv", delta_rows);

    std::cout << "\n====================================================================\n";
    std::cout << "STAGE 3 SUITE COMPLETE | Verification: "
              << (ctx.total_checks - ctx.total_fails) << "/" << ctx.total_checks << " PASS";
    if (ctx.total_fails > 0) {
        std::cout << " (" << ctx.total_fails << " FAILED!)";
    }
    std::cout << "\n====================================================================\n";
    return (ctx.total_fails == 0) ? 0 : 2;
}

void print_usage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --suite stage3 [--outdir <dir>] [--runs <N>] [--cpu-label \"<name>\"]\n"
              << "  " << prog << " --convert <snap_txt> <csr_path>\n"
              << "  " << prog << " --csr <csr_path> [--delta <D>] [--runs <N>] [--outdir <dir>] [--cpu-label \"<name>\"]\n";
}

int main(int argc, char* argv[]) {
    std::string mode = "suite";
    std::string suite_name = "stage3";
    std::string csr_path;
    std::string outdir = "stage3_results";
    std::string cpu_label;
    uint32_t delta = 5;
    int runs = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--convert" && i + 2 < argc) {
            return convert_snap_to_csr(argv[i + 1], argv[i + 2]) ? 0 : 1;
        } else if (arg == "--csr" && i + 1 < argc) {
            mode = "csr";
            csr_path = argv[++i];
        } else if (arg == "--suite" && i + 1 < argc) {
            mode = "suite";
            suite_name = argv[++i];
        } else if (arg == "--outdir" && i + 1 < argc) {
            outdir = argv[++i];
        } else if (arg == "--cpu-label" && i + 1 < argc) {
            cpu_label = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--delta" && i + 1 < argc) {
            delta = std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(argv[++i])));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        }
    }

    BenchContext ctx;
    ctx.cpu_name = cpu_label.empty() ? detect_cpu_name() : cpu_label;
    ctx.runs = runs;

    if (mode == "csr") {
        Graph g;
        std::cout << "Loading binary CSR: " << csr_path << " (offline CSC transpose excluded from kernel timings)...\n";
        if (!load_binary_csr(csr_path, g)) {
            std::cerr << "Failed to load binary CSR: " << csr_path << "\n";
            return 1;
        }
        fs::create_directories(outdir);
        std::vector<int> ts = build_strong_threads(omp_get_max_threads());
        std::vector<CSVRow> rows;
        run_all_algorithms_on_graph(g, "csr_" + fs::path(csr_path).stem().string(), ts, delta, ctx, rows);
        save_csv(fs::path(outdir) / "csr_benchmark.csv", rows);
        return (ctx.total_fails == 0) ? 0 : 2;
    }

    if (suite_name == "stage3") {
        return run_stage3_suite(fs::path(outdir), ctx);
    }

    std::cerr << "Unknown suite: " << suite_name << "\n";
    print_usage(argv[0]);
    return 1;
}
