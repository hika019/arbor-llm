#include "arbor/engine.hpp"
#include <stdexcept>
#include <string>

namespace arbor {
static void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
DualClock::DualClock(int requests) : requests_(requests) {
    if (requests < 1) throw std::invalid_argument("requests must be positive");
    checked(cudaGetDevice(&device_));
    checked(cudaMalloc(reinterpret_cast<void**>(&state_), requests * state_width * sizeof(int64_t)));
    checked(cudaStreamCreateWithFlags(&byte_, cudaStreamNonBlocking));
    checked(cudaStreamCreateWithFlags(&patch_, cudaStreamNonBlocking));
    // Initialization participates in patch_ready even when the first caller
    // uses a non-default producer stream.
    checked(cudaMemsetAsync(state_, 0, requests * state_width * sizeof(int64_t), patch_));
    checked(cudaEventCreateWithFlags(&input_, cudaEventDisableTiming));
    checked(cudaEventCreateWithFlags(&byte_ready_, cudaEventDisableTiming));
    checked(cudaEventCreateWithFlags(&patch_ready_, cudaEventDisableTiming));
    checked(cudaEventRecord(patch_ready_, patch_));
}
DualClock::~DualClock() {
    int previous = device_;
    cudaGetDevice(&previous); cudaSetDevice(device_);
    cudaStreamSynchronize(byte_); cudaStreamSynchronize(patch_);
    cudaFree(state_); cudaStreamDestroy(byte_); cudaStreamDestroy(patch_);
    cudaEventDestroy(input_); cudaEventDestroy(byte_ready_); cudaEventDestroy(patch_ready_);
    cudaSetDevice(previous);
}
void DualClock::byte_wait(cudaStream_t producer) {
    checked(cudaEventRecord(input_, producer));
    checked(cudaStreamWaitEvent(byte_, input_));
    checked(cudaStreamWaitEvent(byte_, patch_ready_));
}
void DualClock::byte_done() { checked(cudaEventRecord(byte_ready_, byte_)); }
void DualClock::patch_commit() {
    checked(cudaStreamWaitEvent(patch_, byte_ready_));
    patch_tick(state_, requests_, patch_);
    checked(cudaEventRecord(patch_ready_, patch_));
}
void DualClock::join(cudaStream_t consumer) {
    checked(cudaStreamWaitEvent(consumer, byte_ready_));
    checked(cudaStreamWaitEvent(consumer, patch_ready_));
}
}
