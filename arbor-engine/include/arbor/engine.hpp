#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace arbor {
// Device row: byte position, committed patches, open length, last token,
// RNG counter, pending patch, document id, error. No host mirror per byte.
constexpr int state_width = 8;
void packed_linear(const float*, const uint8_t*, const float*, float*, int, int, int, cudaStream_t);
void packed_linear_typed(const void*, const uint8_t*, const float*, void*, int, int, int, int, cudaStream_t);
void ssd_update(const float*, const float*, const float*, const float*, float*, float*, int, int, int, int, cudaStream_t);
void categorical(const float*, const bool*, int64_t*, int64_t*, uint64_t, float, int, int, cudaStream_t);
void byte_tick(const float*, const int64_t*, int64_t*, bool*, int, int, float, int, int, int, cudaStream_t);
void patch_tick(int64_t*, int, cudaStream_t);
void paged_attention(const float*, const int64_t*, const int64_t*, float*, int, int, int, int, int, int, cudaStream_t);

class DualClock {
public:
    explicit DualClock(int requests);
    ~DualClock();
    DualClock(const DualClock&) = delete;
    DualClock& operator=(const DualClock&) = delete;
    int64_t* state() const { return state_; }
    int requests() const { return requests_; }
    int device() const { return device_; }
    cudaStream_t byte_stream() const { return byte_; }
    cudaStream_t patch_stream() const { return patch_; }
    void byte_wait(cudaStream_t producer);
    void byte_done();
    void patch_commit();
    void join(cudaStream_t consumer);
private:
    int requests_;
    int device_{};
    int64_t* state_{};
    cudaStream_t byte_{}, patch_{};
    cudaEvent_t input_{}, byte_ready_{}, patch_ready_{};
};
}
