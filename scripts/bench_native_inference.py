"""Measured native primitives; full-model training is bench_arbor_full.py."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from src.infer.packed import NativePackedLinear
from src.infer.native import ssd_update
from src.model.arbor import CrossAttention
from src.model.bitlinear import BitLinear, quantize_activation, weight_quant


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(17)
    results = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, dtype='bfloat16',
                   scope='primitives at configured projection dimensions; not end-to-end 1B throughput', measurements={})
    def measure(name, fn, repeats=30):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        wall, event = [], []
        for _ in range(repeats):
            a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            t=time.perf_counter()
            a.record()
            fn()
            b.record()
            b.synchronize()
            wall.append((time.perf_counter()-t)*1e6)
            event.append(a.elapsed_time(b)*1000)
        results['measurements'][name]=dict(wall_us=wall, event_us=event,
            median_wall_us=statistics.median(wall), median_event_us=statistics.median(event))
    for n,k in [(2048,5632),(5632,2048)]:
        layer=BitLinear(k,n).cuda().bfloat16().eval()
        packed=NativePackedLinear.from_linear(layer)
        dense=weight_quant(layer.weight)
        for m in (1,16):
            x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
            # Same activation quantization, persistent prequantized dense vs packed.
            def ref():
                return F.linear(quantize_activation(x,'int8'),dense)
            def candidate():
                return packed(x)
            torch.testing.assert_close(candidate(),ref(),atol=.02,rtol=.03)
            measure(f'dense_M{m}_N{n}_K{k}',ref)
            measure(f'packed_M{m}_N{n}_K{k}',candidate)
        results.setdefault('weight_storage_bytes',{})[f'N{n}_K{k}']=dict(
            packed=packed.packed.numel()+packed.scale.numel()*4, dense=dense.numel()*2,
            native_shadow=0,native_persistent_dequant=0)
    cross=CrossAttention(768,12,1e-5,False,'int8',1.).cuda().bfloat16().eval()
    x=torch.randn(1,1,768,device='cuda',dtype=torch.bfloat16)
    g=torch.randn(1,1,2,768,device='cuda',dtype=torch.bfloat16)
    pid=torch.zeros(1,1,device='cuda',dtype=torch.long)
    projected=cross.project_kv(g)
    torch.testing.assert_close(cross.forward_per_byte(x,g,pid),cross.forward_per_byte_projected(x,projected,pid))
    measure('decoder_cross_reproject_each_byte', lambda:cross.forward_per_byte(x,g,pid))
    measure('decoder_cross_reuse_kv', lambda:cross.forward_per_byte_projected(x,projected,pid))
    q=torch.randn(1,16,128,device='cuda')
    k,v=(torch.randn(1,4,128,device='cuda') for _ in range(2))
    a=torch.rand(1,16,device='cuda')
    state=torch.zeros(1,16,128,128,device='cuda')
    reference=state.clone()
    kk,vv=(value.repeat_interleave(4,1) for value in (k,v))
    def reference_update():
        reference.mul_(a[:,:,None,None]).add_(kk[:,:,:,None]*vv[:,:,None,:])
        return torch.einsum('bhd,bhde->bhe',q/128**.5,reference)
    def native_update():
        return ssd_update(q,k,v,a,state)
    torch.testing.assert_close(native_update(),reference_update(),atol=5e-5,rtol=2e-4)
    measure('ssd_torch_H16_HKV4_D128',reference_update)
    measure('ssd_native_H16_HKV4_D128',native_update)
    args.output.write_text(json.dumps(results,indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a.startswith('median')} for k,v in results['measurements'].items()},indent=2))


if __name__=='__main__':
    main()
