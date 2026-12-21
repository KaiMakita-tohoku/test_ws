# AOT ID: ['15_inference']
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
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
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


# Original path: /tmp/claude-1000/s/844155831944/scratchpad/v2train/cells_Crunawayval2/cell3.py:812
brake_certificate_kernel_0 = async_compile.triton('brake_certificate_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['n', 'candidates', 'ticks', 'joints', 'speed', 'accel', 'width'], 'kernel_name': 'brake_certificate_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'FULL': '*fp64', 'FIRST': '*fp64', 'TAIL': '*fp64', 'VALID': '*i1', 'TIMESTEP': '*fp64', 'PREVALID': '*u8', 'OUT': '*i1', 'n': 'constexpr', 'candidates': 'constexpr', 'ticks': 'constexpr', 'joints': 'constexpr', 'speed': 'constexpr', 'accel': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'n': 31, 'candidates': 9, 'ticks': 24, 'joints': 5, 'speed': 2.0, 'accel': 80.0, 'width': 128}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, PREVALID, OUT,
                             n: tl.constexpr, candidates: tl.constexpr,
                             ticks: tl.constexpr, joints: tl.constexpr,
                             speed: tl.constexpr, accel: tl.constexpr,
                             width: tl.constexpr):
    candidate=tl.program_id(0)
    prevalid=tl.load(PREVALID+candidate)
    if prevalid==0:
        tl.store(OUT+candidate,False)
    else:
        lane=candidate//candidates
        i=tl.arange(0,width)
        tick=i//joints
        joint=i%joints
        valid_tick=tick<=ticks
        start=tl.load(FULL+lane*joints+joint)
        first=tl.load(FIRST+candidate*joints+joint)
        offset=candidate*ticks*joints+joint
        q=tl.where(tick==0,first,tl.load(TAIL+offset+(tick-1)*joints,(tick>0)&valid_tick,0))
        previous=tl.where(tick==0,start,tl.where(tick==1,first,tl.load(
            TAIL+offset+(tick-2)*joints,(tick>1)&valid_tick,0)))
        older=tl.where(tick<=1,start,tl.where(tick==2,first,tl.load(
            TAIL+offset+(tick-3)*joints,(tick>2)&valid_tick,0)))
        h=tl.load(TIMESTEP+lane)
        # IEEE division keeps both differencing operations at FP64 precision.
        v=div64(q-previous,h)
        prev_v=div64(previous-older,h)
        a=div64(v-prev_v,h)
        valid_q=(tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)!=0)
        good=(~valid_tick)|(valid_q&(tl.abs(v)<=speed+1.e-9)&
                           ((tick==0)|(tl.abs(a)<=accel+1.e-8)))
        tl.store(OUT+candidate,tl.min(good.to(tl.int32),0)!=0)

@triton.jit
def div64(numerator,denominator):
    return tl.inline_asm_elementwise(
        'div.rn.f64 $0, $1, $2;', '=d,d,d', [numerator,denominator],
        dtype=tl.float64,is_pure=True,pack=1)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1 = args
        args.clear()
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((31, 9), (9, 1), torch.bool)
            assert_size_stride_grouped((arg2_1, arg3_1, arg0_1, arg4_1, arg5_1, arg1_1), ((31, 5), (31, 9, 5), (31, 9, 24, 5), (31, 9, 24), (31, 1), (31, 9)), ((5, 1), (45, 5, 1), (1080, 120, 5, 1), (216, 24, 1), (1, 1), (9, 1)), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            # Topologically Sorted Source Nodes: [triton_kernel_wrapper_mutation], Original ATen: []
            raw_stream0 = get_raw_stream(0)
            brake_certificate_kernel_0.run(arg2_1, arg3_1, arg0_1, arg4_1, arg5_1, arg1_1, buf0, 279, 1, 1, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((31, 9, 24, 5), (1080, 120, 5, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((31, 9), (9, 1), device='cuda:0', dtype=torch.uint8)
    arg2_1 = rand_strided((31, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((31, 9, 5), (45, 5, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((31, 9, 24), (216, 24, 1), device='cuda:0', dtype=torch.bool)
    arg5_1 = rand_strided((31, 1), (1, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
