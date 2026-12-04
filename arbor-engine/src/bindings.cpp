// Optional reference/test bridge. The core CMake library has no libtorch dependency.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "arbor/engine.hpp"
#include <memory>

static void device_tensor(const at::Tensor& x, at::ScalarType dtype) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dtype, "invalid CUDA tensor/dtype/layout");
}
static cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream(); }
static at::Tensor packed(at::Tensor x, at::Tensor w, at::Tensor s) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && (x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf), "invalid packed input dtype/layout");
    device_tensor(w, at::kByte); device_tensor(s, at::kFloat);
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && s.numel() == 1 && x.size(1) > 0, "invalid packed shapes");
    TORCH_CHECK(w.size(1) == (x.size(1) + 3) / 4 && w.device() == x.device() && s.device() == x.device(), "packed shape/device mismatch");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty({x.size(0), w.size(0)}, x.options());
    int kind = x.scalar_type() == at::kBFloat16 ? 1 : x.scalar_type() == at::kHalf ? 2 : 0;
    if (y.numel()) arbor::packed_linear_typed(x.data_ptr(), w.data_ptr<uint8_t>(), s.data_ptr<float>(), y.data_ptr(), x.size(0), w.size(0), x.size(1), kind, stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
}
static at::Tensor ssd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor a, at::Tensor state) {
    for (const auto& x : {q, k, v, a, state}) { device_tensor(x, at::kFloat); TORCH_CHECK(x.device() == q.device(), "SSD device mismatch"); }
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.sizes() == k.sizes() && state.dim() == 4, "SSD rank mismatch");
    int B = q.size(0), H = q.size(1), D = q.size(2), HK = k.size(1);
    TORCH_CHECK(D > 0 && D <= 256 && HK > 0 && H % HK == 0 && k.size(0) == B && k.size(2) == D, "SSD shape mismatch");
    TORCH_CHECK(state.sizes() == at::IntArrayRef({B,H,D,D}) && a.sizes() == at::IntArrayRef({B,H}), "SSD state mismatch");
    c10::cuda::CUDAGuard guard(q.device()); auto y = at::empty_like(q);
    arbor::ssd_update(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), state.data_ptr<float>(), y.data_ptr<float>(), B,H,HK,D,stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
}
static at::Tensor sample(at::Tensor x, at::Tensor allowed, at::Tensor counters, uint64_t seed, float temp) {
    device_tensor(x, at::kFloat); device_tensor(allowed, at::kBool); device_tensor(counters, at::kLong);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && allowed.sizes() == x.sizes() && counters.numel() == x.size(0) && temp >= 0, "invalid sampling shape/temperature");
    TORCH_CHECK(x.device() == allowed.device() && x.device() == counters.device(), "sampling device mismatch");
    c10::cuda::CUDAGuard guard(x.device()); auto y = at::empty({x.size(0)}, counters.options());
    arbor::categorical(x.data_ptr<float>(), allowed.data_ptr<bool>(), counters.data_ptr<int64_t>(), y.data_ptr<int64_t>(), seed,temp,x.size(0),x.size(1),stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
}
static at::Tensor paged(at::Tensor q, at::Tensor kp, at::Tensor vp, int HK, int P, int T, int kind) {
    device_tensor(q, at::kFloat); device_tensor(kp, at::kLong); device_tensor(vp, at::kLong);
    TORCH_CHECK(q.dim() == 2 && q.size(1) > 0 && q.size(1) <= 256 && HK > 0 && q.size(0) % HK == 0, "invalid GQA shape");
    TORCH_CHECK(P > 0 && T > 0 && kp.numel() >= (T + P - 1)/P && vp.numel() == kp.numel() && kind >= 0 && kind <= 2, "invalid page table");
    TORCH_CHECK(q.device() == kp.device() && q.device() == vp.device(), "page device mismatch");
    c10::cuda::CUDAGuard guard(q.device()); auto y = at::empty_like(q);
    arbor::paged_attention(q.data_ptr<float>(),kp.data_ptr<int64_t>(),vp.data_ptr<int64_t>(),y.data_ptr<float>(),q.size(0),HK,q.size(1),P,T,kind,stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
}
static at::Tensor tick(std::shared_ptr<arbor::DualClock> clock, at::Tensor entropy, at::Tensor token, int mode, float threshold, int minlen, int maxlen, int eos) {
    device_tensor(entropy, at::kFloat); device_tensor(token, at::kLong);
    TORCH_CHECK(entropy.numel() == clock->requests() && token.numel() == clock->requests() && entropy.device() == token.device(), "clock request mismatch");
    TORCH_CHECK(entropy.get_device() == clock->device(), "clock device mismatch");
    TORCH_CHECK(mode >= 0 && mode <= 1 && minlen > 0 && (maxlen < 0 || maxlen >= minlen), "unsupported boundary contract");
    c10::cuda::CUDAGuard guard(entropy.device()); auto out = at::empty({clock->requests()}, entropy.options().dtype(at::kBool));
    clock->byte_wait(stream());
    arbor::byte_tick(entropy.data_ptr<float>(),token.data_ptr<int64_t>(),clock->state(),out.data_ptr<bool>(),clock->requests(),mode,threshold,minlen,maxlen,eos,clock->byte_stream());
    clock->byte_done(); clock->join(stream()); C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("packed_linear", &packed); m.def("ssd_update", &ssd); m.def("sample", &sample); m.def("paged_attention", &paged);
    pybind11::class_<arbor::DualClock,std::shared_ptr<arbor::DualClock>>(m,"DualClock")
        .def(pybind11::init<int>())
        .def("byte_tick", &tick)
        .def("patch_tick", [](std::shared_ptr<arbor::DualClock> c) {
            c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c->device()));
            c->patch_commit(); c->join(stream());
        })
        .def("state", [](std::shared_ptr<arbor::DualClock> c) {
            c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c->device())); c->join(stream());
            return at::from_blob(c->state(),{c->requests(),arbor::state_width},[c](void*){},at::TensorOptions().device(at::kCUDA,c->device()).dtype(at::kLong));
        });
}
