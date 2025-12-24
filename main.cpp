//
// Created by Akanimoh Osutuk on 24/12/2025.
//

#include "main.h"

// Basic FP32 matmul
void matmul_fp32(const WorkloadConfig& cfg, const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    for (size_t i = 0; i < cfg.M; ++i) {
        for (size_t k = 0; k < cfg.K; ++k) {
            float a_val = A[i * cfg.K + k];
            for (size_t j = 0; j < cfg.N; ++j) {
                C[i * cfg.N + j] += a_val * B[k * cfg.N + j];
            }
        }
    }
}

// Simulated FP16 matmul using 16-bit storage bits
void matmul_fp16(const WorkloadConfig& cfg, const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, std::vector<uint16_t>& C) {
    for (size_t i = 0; i < cfg.M; ++i) {
        for (size_t k = 0; k < cfg.K; ++k) {
            float a_val = static_cast<float>(A[i * cfg.K + k]); 
            for (size_t j = 0; j < cfg.N; ++j) {
                float b_val = static_cast<float>(B[k * cfg.N + j]);
                float c_val = static_cast<float>(C[i * cfg.N + j]);
                C[i * cfg.N + j] = static_cast<uint16_t>(c_val + a_val * b_val);
            }
        }
    }
}

// Add a simple INT8 matmul baseline
void matmul_int8(const WorkloadConfig& cfg, const std::vector<int8_t>& A, const std::vector<int8_t>& B, std::vector<int32_t>& C) {
    for (size_t i = 0; i < cfg.M; ++i) {
        for (size_t k = 0; k < cfg.K; ++k) {
            int32_t a_val = A[i * cfg.K + k];
            for (size_t j = 0; j < cfg.N; ++j) {
                C[i * cfg.N + j] += a_val * B[k * cfg.N + j];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // Default values
    WorkloadConfig cfg = {1024, 1024, 1024, Precision::FP32};

    // Simple argument parsing: ./ama_kernel [M] [K] [N] [precision: 0=FP32, 1=INT8, 2=FP16]
    if (argc >= 5) {
        cfg.M = std::stoul(argv[1]);
        cfg.K = std::stoul(argv[2]);
        cfg.N = std::stoul(argv[3]);
        int p = std::stoi(argv[4]);
        if (p == 1) cfg.precision = Precision::INT8;
        else if (p == 2) cfg.precision = Precision::FP16;
        else cfg.precision = Precision::FP32;
    }

    std::cout << "--- Benchmark Metadata ---" << std::endl;
    std::string p_name = "FP32";
    if (cfg.precision == Precision::INT8) p_name = "INT8";
    else if (cfg.precision == Precision::FP16) p_name = "FP16";
    
    std::cout << "Config: " << cfg.M << "x" << cfg.K << "x" << cfg.N << " (" << p_name << ")" << std::endl;

    if (cfg.precision == Precision::FP32) {
        std::vector<float> A(cfg.M * cfg.K, 1.1f);
        std::vector<float> B(cfg.K * cfg.N, 0.8f);
        std::vector<float> C(cfg.M * cfg.N, 0.0f);

        auto start = std::chrono::high_resolution_clock::now();
        matmul_fp32(cfg, A, B, C);
        auto end = std::chrono::high_resolution_clock::now();
    
        std::chrono::duration<double, std::milli> duration = end - start;
        double gflops = (2.0 * cfg.M * cfg.N * cfg.K) / (duration.count() / 1000.0) / 1e9;
        size_t h = compute_hash(C);

        std::cout << "\n--- Performance Results ---" << std::endl;
        std::cout << "Status:      SUCCESS" << std::endl;
        std::cout << "Latency:     " << std::fixed << std::setprecision(2) << duration.count() << " ms" << std::endl;
        std::cout << "Throughput:  " << gflops << " GFLOPS" << std::endl;
        std::cout << "Output Hash: " << std::hex << h << std::dec << std::endl;

        save_metrics_json("metrics.json", cfg, duration.count(), gflops, h);
    } else if (cfg.precision == Precision::INT8) {
        std::vector<int8_t> A(cfg.M * cfg.K, 1);
        std::vector<int8_t> B(cfg.K * cfg.N, 2);
        std::vector<int32_t> C(cfg.M * cfg.N, 0);

        auto start = std::chrono::high_resolution_clock::now();
        matmul_int8(cfg, A, B, C);
        auto end = std::chrono::high_resolution_clock::now();
    
        std::chrono::duration<double, std::milli> duration = end - start;
        double gops = (2.0 * cfg.M * cfg.N * cfg.K) / (duration.count() / 1000.0) / 1e9;
        size_t h = compute_hash(C);

        std::cout << "\n--- Performance Results ---" << std::endl;
        std::cout << "Status:      SUCCESS" << std::endl;
        std::cout << "Latency:     " << std::fixed << std::setprecision(2) << duration.count() << " ms" << std::endl;
        std::cout << "Throughput:  " << gops << " GOPS (INT8)" << std::endl;
        std::cout << "Output Hash: " << std::hex << h << std::dec << std::endl;

        save_metrics_json("metrics.json", cfg, duration.count(), gops, h);
    } else if (cfg.precision == Precision::FP16) {
        std::vector<uint16_t> A(cfg.M * cfg.K, 1);
        std::vector<uint16_t> B(cfg.K * cfg.N, 2);
        std::vector<uint16_t> C(cfg.M * cfg.N, 0);

        auto start = std::chrono::high_resolution_clock::now();
        matmul_fp16(cfg, A, B, C);
        auto end = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double, std::milli> duration = end - start;
        double gflops = (2.0 * cfg.M * cfg.N * cfg.K) / (duration.count() / 1000.0) / 1e9;
        size_t h = compute_hash(C);

        std::cout << "\n--- Performance Results ---" << std::endl;
        std::cout << "Status:      SUCCESS" << std::endl;
        std::cout << "Latency:     " << std::fixed << std::setprecision(2) << duration.count() << " ms" << std::endl;
        std::cout << "Throughput:  " << gflops << " GFLOPS (FP16)" << std::endl;
        std::cout << "Output Hash: " << std::hex << h << std::dec << std::endl;

        save_metrics_json("metrics.json", cfg, duration.count(), gflops, h);
    }

    std::cout << "\nBenchmark Complete. Keeping container alive for log retrieval..." << std::endl;
    std::this_thread::sleep_for(std::chrono::hours(1));

    return 0;
}