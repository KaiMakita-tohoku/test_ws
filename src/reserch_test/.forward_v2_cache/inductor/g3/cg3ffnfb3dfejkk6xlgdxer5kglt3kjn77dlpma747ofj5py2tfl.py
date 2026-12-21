# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kf/ckfarjopqzeyj64eahe6kslq3gb23mlnwloyyuuk6srtcfipl2ra.py
# Topologically Sorted Source Nodes: [abs_1, amax, mul, mul_1, ratio, sub, ceil, length], Original ATen: [aten.abs, aten.amax, aten.mul, aten.div, aten.sub, aten.ceil, aten.clamp]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   amax => amax
#   ceil => ceil
#   length => clamp_max, clamp_min
#   mul => mul
#   mul_1 => mul_1
#   ratio => div
#   sub => sub
# Graph fragment:
#   %arg0_1 : Tensor "f64[35, 1, 5][1, 1, 0]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[35, 1][1, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %div : Tensor "f64[35, 1][1, 1]cuda:0" = PlaceHolder[target=div]
#   %abs_1 : Tensor "f64[35, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%arg0_1,), kwargs = {})
#   %amax : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%abs_1, [-1]), kwargs = {})
#   %mul : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, 2), kwargs = {})
#   %mul_1 : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, 2.0), kwargs = {})
#   %div : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, %mul_1), kwargs = {})
#   %sub : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div, 1e-08), kwargs = {})
#   %ceil : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%sub,), kwargs = {})
#   %clamp_min : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %clamp_max : Tensor "f64[35, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 64), kwargs = {})
#   return %div,%clamp_max
triton_poi_fused_abs_amax_ceil_clamp_div_mul_sub_0 = async_compile.triton('triton_poi_fused_abs_amax_ceil_clamp_div_mul_sub_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_amax_ceil_clamp_div_mul_sub_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1680}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_amax_ceil_clamp_div_mul_sub_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 35
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp8 = tl.load(in_ptr1 + (x0), xmask)
    tmp1 = tl_math.abs(tmp0)
    tmp2 = tl.maximum(tmp1, tmp1, tl.PropagateNan.ALL)
    tmp3 = tl.maximum(tmp2, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.maximum(tmp3, tmp1, tl.PropagateNan.ALL)
    tmp5 = tl.maximum(tmp4, tmp1, tl.PropagateNan.ALL)
    tmp6 = tl.full([1], 2.0, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp9 = tmp8 * tmp6
    tmp10 = (tmp7 / tmp9)
    tmp11 = tl.full([1], 1e-08, tl.float64)
    tmp12 = tmp10 - tmp11
    tmp13 = libdevice.ceil(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float64)
    tmp15 = tl.maximum(tmp13, tmp14, tl.PropagateNan.ALL)
    tmp16 = tl.full([1], 64.0, tl.float64)
    tmp17 = tl.minimum(tmp15, tmp16, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr1 + (x0), tmp17, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((35, 1, 5), (35, 1)), ((1, 1, 0), (1, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((35, 1), (1, 1), torch.float64)
            buf1 = empty_strided_cuda((35, 1), (1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [abs_1, amax, mul, mul_1, ratio, sub, ceil, length], Original ATen: [aten.abs, aten.amax, aten.mul, aten.div, aten.sub, aten.ceil, aten.clamp]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_amax_ceil_clamp_div_mul_sub_0.run(arg0_1, arg1_1, buf0, buf1, 35, stream=raw_stream0)
            del arg0_1
            del arg1_1
        return (buf0, buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((35, 1, 5), (1, 1, 0), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((35, 1), (1, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
