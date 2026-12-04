// Standalone GPU correctness smoke, without PyTorch or a Python runtime.
#include "arbor/engine.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Device {
    T* p{};
    explicit Device(std::vector<T> values) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), values.size()*sizeof(T)));
        check(cudaMemcpy(p,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
};
int main() {
    Device<float> x({1,2,3}), scale({.5f}), y({0});
    Device<uint8_t> weight({100});
    arbor::packed_linear(x.p,weight.p,scale.p,y.p,1,1,3,nullptr);
    float result;
    check(cudaMemcpy(&result,y.p,sizeof(float),cudaMemcpyDeviceToHost));
    if (std::abs(result-1.f)>1e-6f) throw std::runtime_error("packed quantizer parity");
    Device<float> q({1,2}),k({3,4}),v({5,6}),a({.5f}),state({0,0,0,0}),out({0,0});
    arbor::ssd_update(q.p,k.p,v.p,a.p,state.p,out.p,1,1,1,2,nullptr);
    float values[2];
    check(cudaMemcpy(values,out.p,sizeof(values),cudaMemcpyDeviceToHost));
    if (std::abs(values[0]-55.f/std::sqrt(2.f))>1e-4f || std::abs(values[1]-66.f/std::sqrt(2.f))>1e-4f)
        throw std::runtime_error("SSD recurrence parity");
    arbor::DualClock clock(1);
    Device<float> entropy({3.f});
    Device<int64_t> token({80});
    Device<uint8_t> starts({0});
    for (int i=0; i<3; ++i) {
        clock.byte_wait(nullptr);
        arbor::byte_tick(entropy.p,token.p,clock.state(),reinterpret_cast<bool*>(starts.p),1,1,2.f,1,-1,2,clock.byte_stream());
        clock.byte_done();
        clock.patch_commit();
        clock.join(nullptr);
    }
    int64_t row[arbor::state_width];
    check(cudaMemcpy(row,clock.state(),sizeof(row),cudaMemcpyDeviceToHost));
    if (row[0]!=3 || row[1]!=2 || row[5]!=0 || row[7]!=0) throw std::runtime_error("independent clocks contract");
    std::cout << "native packed / SSD / independent clocks: PASS\n";
}
