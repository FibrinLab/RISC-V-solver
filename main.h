#ifndef MAIN_H
#define MAIN_H

#include <iostream>
#include <vector>
#include <chrono>
#include <string>
#include <numeric>
#include <iomanip>
#include <cstring>
#include <fstream>
#include <ctime>
#include <algorithm>
#include <thread>

enum class Precision { FP32, FP16, INT8 };


struct WorkloadConfig {
    size_t M, K, N;
    Precision precision;
};

struct Metrics {
    double latency_ms;
    double throughput_gflops;
    size_t hash;
};

// Simple hash function for correctness proof
template <typename T>
size_t compute_hash(const std::vector<T>& data) {
    size_t seed = data.size();
    for (auto x : data) {
        // Use bit-stable hashing for floats
        uint64_t val = 0;
        std::memcpy(&val, &x, std::min(sizeof(T), sizeof(uint64_t)));
        seed ^= std::hash<uint64_t>{}(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
}

inline void save_metrics_json(const std::string& filename, const WorkloadConfig& cfg, double latency, double throughput, size_t hash) {
    std::string prec_str = "fp32";
    if (cfg.precision == Precision::FP16) prec_str = "fp16";
    else if (cfg.precision == Precision::INT8) prec_str = "int8";

    std::ofstream f(filename);
    f << "{\n";
    f << "  \"workload\": \"matmul\",\n";
    f << "  \"config\": {\n";
    f << "    \"m\": " << cfg.M << ",\n";
    f << "    \"k\": " << cfg.K << ",\n";
    f << "    \"n\": " << cfg.N << ",\n";
    f << "    \"precision\": \"" << prec_str << "\"\n";
    f << "  },\n";
    f << "  \"metrics\": {\n";
    f << "    \"latency_ms\": " << latency << ",\n";
    f << "    \"throughput_gops\": " << throughput << ",\n";
    f << "    \"result_hash\": \"" << std::hex << hash << std::dec << "\"\n";
    f << "  },\n";
    f << "  \"timestamp\": " << std::time(nullptr) << "\n";
    f << "}\n";
}

#endif // MAIN_H