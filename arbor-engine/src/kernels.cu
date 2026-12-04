#include "arbor/engine.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace arbor {
__device__ float read(const void* p, int i, int kind);
__device__ void write(void* p, int i, float value, int kind) {
    if (kind == 1) static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(value);
    else if (kind == 2) static_cast<__half*>(p)[i] = __float2half_rn(value);
    else static_cast<float*>(p)[i] = value;
}
__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
__global__ void ternary_gemv(const void* x, const uint8_t* w, const float* scale, void* y, int M, int N, int K, int kind) {
    int n = blockIdx.x, m = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float sum = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int code = (w[n * ((K + 3) / 4) + k / 4] >> (2 * (k % 4))) & 3;
        sum = fmaf(read(x, m * K + k, kind), (code - 1) * scale[0], sum);
    }
    sum = warp_sum(sum);
    __shared__ float parts[8];
    if (!lane) parts[warp] = sum;
    __syncthreads();
    if (!warp) {
        float s = lane < blockDim.x / 32 ? parts[lane] : 0;
        s = warp_sum(s);
        if (!lane) write(y, m * N + n, s, kind);
    }
}
void packed_linear(const float* x, const uint8_t* w, const float* s, float* y, int M, int N, int K, cudaStream_t stream) {
    packed_linear_typed(x,w,s,y,M,N,K,0,stream);
}
void packed_linear_typed(const void* x, const uint8_t* w, const float* s, void* y, int M, int N, int K, int kind, cudaStream_t stream) {
    ternary_gemv<<<dim3(N, M), 256, 0, stream>>>(x, w, s, y, M, N, K, kind);
}
__global__ void recurrent(const float* q, const float* k, const float* v, const float* a, float* state, float* y, int H, int HK, int D) {
    int h = blockIdx.x, b = blockIdx.y, e = threadIdx.x;
    if (e >= D) return;
    float out = 0;
    for (int d = 0; d < D; ++d) {
        int pos = ((b * H + h) * D + d) * D + e;
        float kv = k[(b * HK + h / (H / HK)) * D + d] * v[(b * HK + h / (H / HK)) * D + e];
        float s = a[b * H + h] == 0 ? kv : fmaf(state[pos], a[b * H + h], kv);
        state[pos] = s;
        out = fmaf(q[(b * H + h) * D + d], s, out);
    }
    y[(b * H + h) * D + e] = out * rsqrtf(float(D));
}
void ssd_update(const float* q, const float* k, const float* v, const float* a, float* s, float* y, int B, int H, int HK, int D, cudaStream_t stream) {
    recurrent<<<dim3(H, B), 256, 0, stream>>>(q, k, v, a, s, y, H, HK, D);
}
__device__ uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__global__ void sample_kernel(const float* logits, const bool* allowed, int64_t* counters, int64_t* out,
                              uint64_t seed, float temp, int V) {
    int b = blockIdx.x;
    if (threadIdx.x) return;
    float peak = -INFINITY;
    int best = -1;
    for (int i = 0; i < V; ++i) if (allowed[b * V + i] && logits[b * V + i] > peak) { peak = logits[b * V + i]; best = i; }
    if (best < 0) { out[b] = -1; return; }
    if (temp == 0) { out[b] = best; return; }
    double u = (mix(seed + b * 0x9e3779b97f4a7c15ULL + uint64_t(counters[b]++)) >> 11) * 0x1.0p-53;
    float sum = 0;
    for (int i = 0; i < V; ++i) if (allowed[b * V + i]) sum += expf((logits[b * V + i] - peak) / temp);
    float target = float(u) * sum, acc = 0;
    for (int i = 0; i < V; ++i) if (allowed[b * V + i]) {
        acc += expf((logits[b * V + i] - peak) / temp);
        if (acc > target) { out[b] = i; return; }
    }
    out[b] = best;
}
void categorical(const float* x, const bool* allowed, int64_t* count, int64_t* y, uint64_t seed, float temp, int B, int V, cudaStream_t stream) {
    sample_kernel<<<B, 32, 0, stream>>>(x, allowed, count, y, seed, temp, V);
}
__global__ void byte_kernel(const float* entropy, const int64_t* token, int64_t* all, bool* starts,
                            int mode, float threshold, int min_len, int max_len, int eos) {
    int b = blockIdx.x;
    auto* s = all + b * state_width;
    if (s[5]) { s[7] = 1; starts[b] = false; return; } // cannot overwrite an uncommitted patch
    bool fresh = s[0] == 0;
    bool doc = !fresh && s[3] == eos;
    bool boundary = fresh || doc || (max_len > 0 && s[2] >= max_len)
                    || (mode == 1 && s[2] >= min_len && entropy[b] > threshold);
    starts[b] = boundary;
    s[5] = boundary && !fresh;
    if (boundary) s[2] = 0;
    if (doc) ++s[6];
    ++s[0]; ++s[2]; s[3] = token[b];
}
void byte_tick(const float* e, const int64_t* token, int64_t* state, bool* out, int B, int mode, float t, int minlen, int maxlen, int eos, cudaStream_t stream) {
    byte_kernel<<<B, 1, 0, stream>>>(e, token, state, out, mode, t, minlen, maxlen, eos);
}
__global__ void patch_kernel(int64_t* all) {
    auto* s = all + blockIdx.x * state_width;
    s[1] += s[5]; s[5] = 0;
}
void patch_tick(int64_t* state, int B, cudaStream_t stream) { patch_kernel<<<B, 1, 0, stream>>>(state); }
__device__ float read(const void* p, int i, int kind) {
    if (kind == 1) return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
    if (kind == 2) return __half2float(static_cast<const __half*>(p)[i]);
    return static_cast<const float*>(p)[i];
}
__global__ void paged_kernel(const float* q, const int64_t* kp, const int64_t* vp, float* out,
                             int H, int HK, int D, int P, int T, int kind) {
    int h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, kh = h / (H / HK);
    float m = -INFINITY, l = 0, acc[8] = {};
    for (int t = warp; t < T; t += 8) {
        const void* k = reinterpret_cast<const void*>(kp[t / P]);
        const void* v = reinterpret_cast<const void*>(vp[t / P]);
        int base = (kh * P + t % P) * D;
        float score = 0;
        for (int d = lane; d < D; d += 32) score = fmaf(q[h * D + d], read(k, base + d, kind), score);
        score = __shfl_sync(0xffffffff, warp_sum(score), 0) * rsqrtf(float(D));
        float next = fmaxf(m, score), a = expf(m - next), b = expf(score - next);
        for (int d = lane; d < D; d += 32) acc[d / 32] = acc[d / 32] * a + b * read(v, base + d, kind);
        l = l * a + b; m = next;
    }
    __shared__ float peaks[8], norms[8], values[8][256], peak, norm;
    if (!lane) { peaks[warp] = m; norms[warp] = l; }
    for (int d = lane; d < D; d += 32) values[warp][d] = acc[d / 32];
    __syncthreads();
    if (!threadIdx.x) {
        peak = -INFINITY;
        for (int w = 0; w < 8; ++w) peak = fmaxf(peak, peaks[w]);
        norm = 0;
        for (int w = 0; w < 8; ++w) norm += norms[w] * expf(peaks[w] - peak);
    }
    __syncthreads();
    int d = threadIdx.x;
    if (d < D) {
        float y = 0;
        for (int w = 0; w < 8; ++w) y += values[w][d] * expf(peaks[w] - peak);
        out[h * D + d] = y / norm;
    }
}
void paged_attention(const float* q, const int64_t* k, const int64_t* v, float* y, int H, int HK, int D, int P, int T, int kind, cudaStream_t stream) {
    paged_kernel<<<H, 256, 0, stream>>>(q, k, v, y, H, HK, D, P, T, kind);
}
}
