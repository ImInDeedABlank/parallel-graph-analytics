// ARTI 503 - Assignment 2 (Option A): Parallel Graph Analytics Engine
// Module: SSSP Delta-Stepping (Sequential, Unsynchronised Race, Critical, Atomic+Thread-Local)
// Compile (MinGW/GCC): g++ -O3 -fopenmp -std=c++17 sssp_bench.cpp -o sssp_bench.exe
// Compile (MSVC):      cl /O2 /openmp /std:c++17 sssp_bench.cpp

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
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

constexpr uint32_t INF = std::numeric_limits<uint32_t>::max() / 4;

struct CSRGraph {
    uint32_t n = 0;
    uint32_t m = 0;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<uint32_t> weights;
};

struct RunResult {
    double time_ms = 0.0;
    uint64_t reachable = 0;
    uint64_t dist_sum = 0;
    uint64_t relaxations = 0;
    bool hit_cap = false;
};

// Deterministic positive integer weight in [1, 10]
inline uint32_t deterministic_weight(uint32_t u, uint32_t v) {
    return ((u * 31u + v * 17u) % 10u) + 1u;
}

// Fast deterministic RNG (SplitMix64) for built-in scale-free graph generator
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

CSRGraph build_csr_from_edges(uint32_t n, const std::vector<std::pair<uint32_t, uint32_t>>& edges) {
    CSRGraph g;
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
    return g;
}

// Generate a synthetic scale-free graph with high-degree hubs (mimics web-Google structure)
CSRGraph generate_synthetic_graph(uint32_t n, uint32_t m) {
    SplitMix64 rng(42);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(m);

    // Ensure basic connectivity backbone
    for (uint32_t u = 0; u + 1 < n && edges.size() < m; ++u) {
        edges.emplace_back(u, u + 1);
    }
    // Add power-law hub edges (creates realistic load imbalance & contention on hub vertices)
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
    return build_csr_from_edges(n, edges);
}

// One-time SNAP edge-list text (e.g., web-Google.txt) -> binary CSR converter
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
    CSRGraph g = build_csr_from_edges(max_id + 1, edges);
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
              << " (V=" << g.n << ", E=" << g.m << ")\n";
    return true;
}

bool load_binary_csr(const std::string& csr_path, CSRGraph& g) {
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
    return static_cast<bool>(in);
}

// Pick highest out-degree vertex so traversal enters the giant connected component
uint32_t pick_source_vertex(const CSRGraph& g) {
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

// Ground-truth sequential Dijkstra for correctness verification
RunResult run_dijkstra_verify(const CSRGraph& g, uint32_t src) {
    std::vector<uint32_t> dist(g.n, INF);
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
    RunResult res;
    for (uint32_t d : dist) {
        if (d < INF) {
            res.reachable++;
            res.dist_sum += d;
        }
    }
    return res;
}

// ============================================================================
// VERSION 1: SEQUENTIAL DELTA-STEPPING BASELINE (1 core)
// ============================================================================
RunResult sssp_sequential(const CSRGraph& g, uint32_t src, uint32_t delta) {
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint32_t> dist(g.n, INF);
    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, next_frontier, settled_R;
    std::vector<uint32_t> seen_epoch(g.n, 0);
    std::vector<uint32_t> r_stamp(g.n, INF);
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

        // Light-edge relaxation phase (w <= delta)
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

        // Heavy-edge relaxation phase (w > delta)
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
    RunResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.relaxations = relax_count;
    for (uint32_t d : dist) {
        if (d < INF) {
            res.reachable++;
            res.dist_sum += d;
        }
    }
    return res;
}

// ============================================================================
// VERSION 2: UNSYNCHRONISED RACE-CONDITION VERSION (Tasks 1 & 2)
// Deliberately leaves 3 shared resources unsynchronised:
//   [RACE 1] dist[v]            - check-then-act race on shortest distance
//   [RACE 2] next_buf/next_size - unprotected writes & index increment on frontier
//   [RACE 3] relax_count        - read-modify-write lost update on shared scalar
// ============================================================================
RunResult sssp_race(const CSRGraph& g, uint32_t src, uint32_t delta, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint32_t> dist(g.n, INF);
    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, settled_R;
    std::vector<uint32_t> seen_epoch(g.n, 0);
    std::vector<uint32_t> r_stamp(g.n, INF);

    // Pre-allocated shared buffers so races corrupt results cleanly without segfaulting
    const size_t buf_cap = std::max<size_t>(g.m, 1000000);
    std::vector<uint32_t> next_buf(buf_cap, INF);
    std::vector<std::pair<uint32_t, uint32_t>> future_buf(buf_cap, {INF, INF});

    uint32_t epoch = 1;
    uint64_t relax_count = 0;
    bool hit_cap = false;

    dist[src] = 0;
    buckets[0].push_back(src);

    for (size_t cur_b = 0; cur_b < buckets.size(); ++cur_b) {
        if (buckets[cur_b].empty()) continue;

        frontier.clear();
        epoch++;
        for (uint32_t u : buckets[cur_b]) {
            if (u < g.n && dist[u] / delta == cur_b && seen_epoch[u] != epoch) {
                seen_epoch[u] = epoch;
                frontier.push_back(u);
            }
        }
        buckets[cur_b].clear();
        settled_R.clear();

        int substeps = 0;
        while (!frontier.empty()) {
            if (++substeps > 500) {
                hit_cap = true;
                break;
            }
            for (uint32_t u : frontier) {
                if (r_stamp[u] != cur_b) {
                    r_stamp[u] = static_cast<uint32_t>(cur_b);
                    settled_R.push_back(u);
                }
            }

            size_t next_size = 0;
            size_t future_size = 0;
            int64_t f_len = static_cast<int64_t>(frontier.size());

            #pragma omp parallel for schedule(dynamic, 256)
            for (int64_t i = 0; i < f_len; ++i) {
                uint32_t u = frontier[static_cast<size_t>(i)];
                uint32_t du = dist[u];
                for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                    uint32_t w = g.weights[e];
                    if (w > delta) continue;
                    uint32_t v = g.col_idx[e];
                    uint32_t nd = du + w;

                    // [RACE 1] Unsynchronised check-then-act on shared dist[v]
                    if (nd < dist[v]) {
                        dist[v] = nd;

                        // [RACE 3] Unsynchronised read-modify-write on shared counter
                        relax_count = relax_count + 1;

                        uint32_t b = nd / delta;
                        if (b == cur_b) {
                            // [RACE 2] Unsynchronised shared index + shared array write
                            size_t pos = next_size;
                            next_size = pos + 1;
                            if (pos < buf_cap) next_buf[pos] = v;
                        } else {
                            // [RACE 2] Unsynchronised shared index + future bucket write
                            size_t pos = future_size;
                            future_size = pos + 1;
                            if (pos < buf_cap) future_buf[pos] = {b, v};
                        }
                    }
                }
            }

            // Collect whatever survived the unsynchronised writes
            frontier.clear();
            epoch++;
            size_t n_lim = std::min(next_size, buf_cap);
            for (size_t i = 0; i < n_lim; ++i) {
                uint32_t v = next_buf[i];
                if (v < g.n && seen_epoch[v] != epoch) {
                    seen_epoch[v] = epoch;
                    frontier.push_back(v);
                }
            }
            size_t fut_lim = std::min(future_size, buf_cap);
            for (size_t i = 0; i < fut_lim; ++i) {
                auto [b, v] = future_buf[i];
                if (v < g.n && b < 1000000u) {
                    if (b >= buckets.size()) buckets.resize(b + 1);
                    buckets[b].push_back(v);
                }
            }
        }

        // Heavy-edge relaxation phase (also unsynchronised)
        size_t future_size = 0;
        int64_t r_len = static_cast<int64_t>(settled_R.size());
        #pragma omp parallel for schedule(dynamic, 256)
        for (int64_t i = 0; i < r_len; ++i) {
            uint32_t u = settled_R[static_cast<size_t>(i)];
            uint32_t du = dist[u];
            for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                uint32_t w = g.weights[e];
                if (w <= delta) continue;
                uint32_t v = g.col_idx[e];
                uint32_t nd = du + w;
                if (nd < dist[v]) {                   // [RACE 1]
                    dist[v] = nd;
                    relax_count = relax_count + 1;    // [RACE 3]
                    uint32_t b = nd / delta;
                    size_t pos = future_size;         // [RACE 2]
                    future_size = pos + 1;
                    if (pos < buf_cap) future_buf[pos] = {b, v};
                }
            }
        }
        size_t fut_lim = std::min(future_size, buf_cap);
        for (size_t i = 0; i < fut_lim; ++i) {
            auto [b, v] = future_buf[i];
            if (v < g.n && b < 1000000u) {
                if (b >= buckets.size()) buckets.resize(b + 1);
                buckets[b].push_back(v);
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    RunResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.relaxations = relax_count;
    res.hit_cap = hit_cap;
    for (uint32_t d : dist) {
        if (d < INF) {
            res.reachable++;
            res.dist_sum += d;
        }
    }
    return res;
}

// ============================================================================
// VERSION 3: CRITICAL / LOCK SYNCHRONISED VERSION (Task 3a)
// Fixes all 3 races with #pragma omp critical (100% correct, high contention)
// ============================================================================
RunResult sssp_critical(const CSRGraph& g, uint32_t src, uint32_t delta, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint32_t> dist(g.n, INF);
    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, next_frontier, settled_R;
    std::vector<uint32_t> seen_epoch(g.n, 0);
    std::vector<uint32_t> r_stamp(g.n, INF);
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
            int64_t f_len = static_cast<int64_t>(frontier.size());

            #pragma omp parallel for schedule(dynamic, 256)
            for (int64_t i = 0; i < f_len; ++i) {
                uint32_t u = frontier[static_cast<size_t>(i)];
                uint32_t du = dist[u];
                for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                    uint32_t w = g.weights[e];
                    if (w > delta) continue;
                    uint32_t v = g.col_idx[e];
                    uint32_t nd = du + w;

                    #pragma omp critical(sssp_update)
                    {
                        if (nd < dist[v]) {
                            dist[v] = nd;
                            relax_count++;
                            uint32_t b = nd / delta;
                            if (b == cur_b) {
                                next_frontier.push_back(v);
                            } else {
                                if (b >= buckets.size()) buckets.resize(b + 1);
                                buckets[b].push_back(v);
                            }
                        }
                    }
                }
            }

            // Deduplicate next_frontier
            frontier.clear();
            epoch++;
            for (uint32_t v : next_frontier) {
                if (seen_epoch[v] != epoch) {
                    seen_epoch[v] = epoch;
                    frontier.push_back(v);
                }
            }
        }

        // Heavy-edge relaxation phase
        int64_t r_len = static_cast<int64_t>(settled_R.size());
        #pragma omp parallel for schedule(dynamic, 256)
        for (int64_t i = 0; i < r_len; ++i) {
            uint32_t u = settled_R[static_cast<size_t>(i)];
            uint32_t du = dist[u];
            for (uint32_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                uint32_t w = g.weights[e];
                if (w <= delta) continue;
                uint32_t v = g.col_idx[e];
                uint32_t nd = du + w;

                #pragma omp critical(sssp_update)
                {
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
    }

    auto t1 = std::chrono::steady_clock::now();
    RunResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.relaxations = relax_count;
    for (uint32_t d : dist) {
        if (d < INF) {
            res.reachable++;
            res.dist_sum += d;
        }
    }
    return res;
}

// Lock-free atomic minimum via Compare-And-Swap (CAS)
inline bool atomic_min(std::atomic<uint32_t>& target, uint32_t val) {
    uint32_t cur = target.load(std::memory_order_relaxed);
    while (val < cur) {
        if (target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// VERSION 4: ATOMIC CAS + THREAD-LOCAL BUFFERS + REDUCTION (Task 3b)
// Fixes all 3 races with minimal contention:
//   [FIX 1] atomic_min() CAS loop on dist[v]
//   [FIX 2] per-thread local_next / local_future vectors merged after barrier
//   [FIX 3] OpenMP reduction(+:relax_count)
// ============================================================================
RunResult sssp_atomic_local(const CSRGraph& g, uint32_t src, uint32_t delta, int num_threads) {
    omp_set_num_threads(num_threads);
    auto t0 = std::chrono::steady_clock::now();

    auto dist = std::make_unique<std::atomic<uint32_t>[]>(g.n);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(g.n); ++i) {
        dist[static_cast<size_t>(i)].store(INF, std::memory_order_relaxed);
    }

    std::vector<std::vector<uint32_t>> buckets(1);
    std::vector<uint32_t> frontier, settled_R;
    std::vector<uint32_t> seen_epoch(g.n, 0);
    std::vector<uint32_t> r_stamp(g.n, INF);

    // Per-thread private buffers (reused across iterations to avoid malloc overhead)
    std::vector<std::vector<uint32_t>> local_next(num_threads);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> local_future(num_threads);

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
                local_next[t].clear();
                local_future[t].clear();
            }

            int64_t f_len = static_cast<int64_t>(frontier.size());
            #pragma omp parallel reduction(+:relax_count)
            {
                int tid = omp_get_thread_num();
                auto& my_next = local_next[tid];
                auto& my_future = local_future[tid];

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

            // Merge thread-local buffers after implicit barrier
            frontier.clear();
            epoch++;
            for (int t = 0; t < num_threads; ++t) {
                for (uint32_t v : local_next[t]) {
                    if (seen_epoch[v] != epoch) {
                        seen_epoch[v] = epoch;
                        frontier.push_back(v);
                    }
                }
                for (const auto& [b, v] : local_future[t]) {
                    if (b >= buckets.size()) buckets.resize(b + 1);
                    buckets[b].push_back(v);
                }
            }
        }

        // Heavy-edge relaxation phase
        for (int t = 0; t < num_threads; ++t) local_future[t].clear();
        int64_t r_len = static_cast<int64_t>(settled_R.size());

        #pragma omp parallel reduction(+:relax_count)
        {
            int tid = omp_get_thread_num();
            auto& my_future = local_future[tid];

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

        for (int t = 0; t < num_threads; ++t) {
            for (const auto& [b, v] : local_future[t]) {
                if (b >= buckets.size()) buckets.resize(b + 1);
                buckets[b].push_back(v);
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    RunResult res;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.relaxations = relax_count;
    for (uint32_t i = 0; i < g.n; ++i) {
        uint32_t d = dist[i].load(std::memory_order_relaxed);
        if (d < INF) {
            res.reachable++;
            res.dist_sum += d;
        }
    }
    return res;
}

struct BenchRow {
    std::string version;
    int threads;
    bool all_correct;
    int correct_runs;
    int total_runs;
    double avg_ms;
    double med_ms;
    double speedup;
    std::string notes;
};

double compute_median(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

int main(int argc, char* argv[]) {
    std::string mode = "synth";
    std::string input_path, csr_path;
    uint32_t synth_n = 500000;
    uint32_t synth_m = 6000000;
    uint32_t delta = 5;
    int runs = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--convert" && i + 2 < argc) {
            return convert_snap_to_csr(argv[i + 1], argv[i + 2]) ? 0 : 1;
        } else if (arg == "--csr" && i + 1 < argc) {
            mode = "csr";
            csr_path = argv[++i];
        } else if (arg == "--synth" && i + 2 < argc) {
            mode = "synth";
            synth_n = static_cast<uint32_t>(std::stoul(argv[++i]));
            synth_m = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--delta" && i + 1 < argc) {
            delta = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::stoi(argv[++i]);
        }
    }

    CSRGraph g;
    if (mode == "csr") {
        std::cout << "Loading binary CSR: " << csr_path << " (excluded from timings)...\n";
        if (!load_binary_csr(csr_path, g)) {
            std::cerr << "Failed to load " << csr_path << "\n";
            return 1;
        }
    } else {
        std::cout << "Generating synthetic scale-free CSR graph (V=" << synth_n
                  << ", E=" << synth_m << ")...\n";
        g = generate_synthetic_graph(synth_n, synth_m);
    }

    uint32_t src = pick_source_vertex(g);
    int max_threads = omp_get_max_threads();
    std::cout << "Graph ready: V=" << g.n << ", E=" << g.m
              << ", source=" << src << " (out-degree=" << (g.row_ptr[src + 1] - g.row_ptr[src])
              << "), delta=" << delta << ", runs=" << runs
              << ", available hardware threads=" << max_threads << "\n\n";

    // Ground truth check
    RunResult truth = run_dijkstra_verify(g, src);
    std::cout << "[Ground Truth - Dijkstra] Reachable=" << truth.reachable
              << " | DistSum=" << truth.dist_sum << "\n\n";

    std::vector<BenchRow> table;
    std::vector<int> thread_counts = {2, 4, 8};

    auto eval_config = [&](const std::string& name, int t, auto fn, bool verbose_runs) {
        std::vector<double> times;
        int ok = 0;
        uint64_t min_reach = UINT64_MAX, max_reach = 0;
        uint64_t min_sum = UINT64_MAX, max_sum = 0;

        for (int r = 1; r <= runs; ++r) {
            RunResult res = fn();
            bool match = (res.reachable == truth.reachable && res.dist_sum == truth.dist_sum);
            if (match) ok++;
            times.push_back(res.time_ms);
            min_reach = std::min(min_reach, res.reachable);
            max_reach = std::max(max_reach, res.reachable);
            min_sum = std::min(min_sum, res.dist_sum);
            max_sum = std::max(max_sum, res.dist_sum);

            if (verbose_runs) {
                std::cout << "  " << name << " (" << t << "T) Run " << r
                          << ": time=" << std::fixed << std::setprecision(2) << res.time_ms
                          << " ms | reachable=" << res.reachable
                          << " | dist_sum=" << res.dist_sum
                          << " | relax=" << res.relaxations
                          << " | match=" << (match ? "YES" : "NO (CORRUPTED)")
                          << (res.hit_cap ? " [CAP]" : "") << "\n";
            }
        }

        double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double med = compute_median(times);
        std::ostringstream note;
        if (ok == runs) {
            note << "Exact match (" << ok << "/" << runs << ")";
        } else {
            note << "FAILED " << (runs - ok) << "/" << runs
                 << " (reach " << min_reach << "-" << max_reach
                 << ", sum diff " << (max_sum - min_sum) << ")";
        }
        table.push_back({name, t, ok == runs, ok, runs, avg, med, 0.0, note.str()});
    };

    std::cout << "Running Sequential baseline (1 core)...\n";
    eval_config("Sequential baseline", 1, [&]() { return sssp_sequential(g, src, delta); }, false);
    double seq_avg = table[0].avg_ms;

    std::cout << "\nRunning Task 2: Race-condition version (per-run evidence)...\n";
    for (int t : thread_counts) {
        eval_config("Race-condition version", t, [&]() { return sssp_race(g, src, delta, t); }, true);
    }

    std::cout << "\nRunning Task 3a: Critical/lock version...\n";
    for (int t : thread_counts) {
        eval_config("Critical/lock version", t, [&]() { return sssp_critical(g, src, delta, t); }, false);
    }

    std::cout << "\nRunning Task 3b: Atomic/reduction/safe version...\n";
    for (int t : thread_counts) {
        eval_config("Atomic/reduction/safe", t, [&]() { return sssp_atomic_local(g, src, delta, t); }, false);
    }

    // Compute speed-up relative to sequential baseline
    for (auto& row : table) {
        row.speedup = seq_avg / row.avg_ms;
    }

    // Print Assignment 2 summary table
    std::cout << "\n========================================================================================================\n";
    std::cout << std::left << std::setw(25) << "Version"
              << std::setw(8) << "Cores"
              << std::setw(10) << "Correct?"
              << std::setw(14) << "Avg (ms)"
              << std::setw(14) << "Median (ms)"
              << std::setw(11) << "Speed-up"
              << "Notes\n";
    std::cout << "--------------------------------------------------------------------------------------------------------\n";
    for (const auto& row : table) {
        std::cout << std::left << std::setw(25) << row.version
                  << std::setw(8) << row.threads
                  << std::setw(10) << (row.all_correct ? "Yes" : "No")
                  << std::fixed << std::setprecision(2)
                  << std::setw(14) << row.avg_ms
                  << std::setw(14) << row.med_ms
                  << std::setw(11) << (std::to_string(row.speedup).substr(0, 4) + "x")
                  << row.notes << "\n";
    }
    std::cout << "========================================================================================================\n";

    // Write CSV for plotting
    std::ofstream csv("results.csv");
    csv << "version,cores,correct,avg_ms,median_ms,speedup,notes\n";
    for (const auto& row : table) {
        csv << "\"" << row.version << "\"," << row.threads << ","
            << (row.all_correct ? "Yes" : "No") << ","
            << std::fixed << std::setprecision(3) << row.avg_ms << ","
            << row.med_ms << "," << row.speedup << ",\"" << row.notes << "\"\n";
    }
    std::cout << "Saved benchmark results to results.csv\n";
    return 0;
}