# AOT ID: ['6_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5y/c5y4peeezmfrjgk3zrgxf2wckc3wlxt4okjzaohzyyr4zsbsab2z.py
# Topologically Sorted Source Nodes: [clamp_min], Original ATen: [aten.clamp_min]
# Source node to ATen node mapping:
#   clamp_min => clamp_min
# Graph fragment:
#   %arg0_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   return %clamp_min
triton_poi_fused_clamp_min_0 = async_compile.triton('triton_poi_fused_clamp_min_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clamp_min_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1536}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_min_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 1e-12, tl.float64)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tk/ctk2hxqcb7547qimmql5lommb5224j4csha2dglxre32zg6ejx5c.py
# Topologically Sorted Source Nodes: [add_21, age_next], Original ATen: [aten.add, aten.minimum]
# Source node to ATen node mapping:
#   add_21 => add_21
#   age_next => minimum_4
# Graph fragment:
#   %arg14_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %add_21 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, 1), kwargs = {})
#   %minimum_4 : Tensor "f64[64][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.minimum.default](args = (%add_21, %arg15_1), kwargs = {})
#   return %minimum_4
triton_poi_fused_add_minimum_1 = async_compile.triton('triton_poi_fused_add_minimum_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_minimum_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2048}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_minimum_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp3 = tl.load(in_ptr1 + (x0), xmask)
    tmp1 = tl.full([1], 1.0, tl.float64)
    tmp2 = tmp0 + tmp1
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pj/cpjlnh6wvueqbqgov4cxfevw3alvdvacpp3ziy2gabzq56e7esoh.py
# Topologically Sorted Source Nodes: [clamp_min, h, sub, truediv, getitem_1, getitem_2, v, mul, sub_1, maximum, lower, sub_3, clamp_min_2, mul_3, a_dt, square, clamp_min_3, mul_4, add_1, sqrt, add_2, truediv_2, neg, lower_1, sub_2, truediv_1, mul_1, add, minimum, upper, sub_4, clamp_min_4, mul_6, a_dt_1, square_1, clamp_min_5, mul_7, add_3, sqrt_1, add_4, truediv_3, upper_1, sub_5, requested, bounded, sub_15, clamp_min_6, mul_13, a_dt_2, square_2, clamp_min_7, mul_14, add_11, sqrt_2, add_12, value, sub_16, clamp_min_8, mul_16, a_dt_3, square_3, clamp_min_9, mul_17, add_13, sqrt_3, add_14, value_1], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.slice, aten.cat, aten.mul, aten.maximum, aten.pow, aten.add, aten.sqrt, aten.neg, aten.minimum, aten.clamp_max, aten.clamp]
# Source node to ATen node mapping:
#   a_dt => mul_2
#   a_dt_1 => mul_5
#   a_dt_2 => mul_15
#   a_dt_3 => mul_18
#   add => add
#   add_1 => add_1
#   add_11 => add_11
#   add_12 => add_12
#   add_13 => add_13
#   add_14 => add_14
#   add_2 => add_2
#   add_3 => add_3
#   add_4 => add_4
#   bounded => clamp_max_1, clamp_min_6
#   clamp_min => clamp_min
#   clamp_min_2 => clamp_min_2
#   clamp_min_3 => clamp_min_3
#   clamp_min_4 => clamp_min_4
#   clamp_min_5 => clamp_min_5
#   clamp_min_6 => clamp_min_10
#   clamp_min_7 => clamp_min_11
#   clamp_min_8 => clamp_min_12
#   clamp_min_9 => clamp_min_13
#   getitem_1 => slice_1
#   getitem_2 => slice_2
#   h => unsqueeze
#   lower => clamp_min_1
#   lower_1 => maximum_1
#   maximum => maximum
#   minimum => minimum
#   mul => mul
#   mul_1 => mul_1
#   mul_13 => mul_16
#   mul_14 => mul_17
#   mul_16 => mul_19
#   mul_17 => mul_20
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_6 => mul_6
#   mul_7 => mul_7
#   neg => neg
#   requested => div_4
#   sqrt => sqrt
#   sqrt_1 => sqrt_1
#   sqrt_2 => sqrt_2
#   sqrt_3 => sqrt_3
#   square => pow_1
#   square_1 => pow_2
#   square_2 => pow_3
#   square_3 => pow_4
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_15
#   sub_16 => sub_16
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sub_4 => sub_4
#   sub_5 => sub_5
#   truediv => div
#   truediv_1 => div_1
#   truediv_2 => div_2
#   truediv_3 => div_3
#   upper => clamp_max
#   upper_1 => minimum_1
#   v => cat
#   value => div_9
#   value_1 => div_10
# Graph fragment:
#   %arg1_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=cat]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %div_4 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=div_4]
#   %maximum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %sub : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %div : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %unsqueeze), kwargs = {})
#   %slice_1 : Tensor "f64[64, 2][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg1_1, 1, 0, 2), kwargs = {})
#   %slice_2 : Tensor "f64[64, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg1_1, 1, 3, 4), kwargs = {})
#   %cat : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], 1), kwargs = {})
#   %mul : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %sub_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %mul), kwargs = {})
#   %maximum : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%div, %sub_1), kwargs = {})
#   %clamp_min_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, -2.0), kwargs = {})
#   %sub_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg3_1, %arg2_1), kwargs = {})
#   %clamp_min_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_3, 0), kwargs = {})
#   %mul_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_2, 8.0), kwargs = {})
#   %mul_2 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_1 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_2, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_3, 0), kwargs = {})
#   %mul_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_3, 8.0), kwargs = {})
#   %add_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_1, %mul_4), kwargs = {})
#   %sqrt : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_1,), kwargs = {})
#   %add_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt, %mul_2), kwargs = {})
#   %div_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, %add_2), kwargs = {})
#   %neg : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %maximum_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.maximum.default](args = (%clamp_min_1, %neg), kwargs = {})
#   %sub_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, %arg3_1), kwargs = {})
#   %div_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_2, %unsqueeze), kwargs = {})
#   %mul_1 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %add : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %mul_1), kwargs = {})
#   %minimum : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%div_1, %add), kwargs = {})
#   %clamp_max : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%minimum, 2.0), kwargs = {})
#   %sub_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, %arg3_1), kwargs = {})
#   %clamp_min_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_4, 0), kwargs = {})
#   %mul_6 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_4, 8.0), kwargs = {})
#   %mul_5 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_2 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %clamp_min_5 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_4, 0), kwargs = {})
#   %mul_7 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_5, 8.0), kwargs = {})
#   %add_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_2, %mul_7), kwargs = {})
#   %sqrt_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_3,), kwargs = {})
#   %add_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt_1, %mul_5), kwargs = {})
#   %div_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_6, %add_4), kwargs = {})
#   %minimum_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.minimum.default](args = (%clamp_max, %div_3), kwargs = {})
#   %sub_5 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg5_1, %arg3_1), kwargs = {})
#   %div_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_5, %unsqueeze), kwargs = {})
#   %clamp_min_6 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%div_4, %maximum_1), kwargs = {})
#   %clamp_max_1 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_6, %minimum_1), kwargs = {})
#   %sub_15 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg3_1, %arg2_1), kwargs = {})
#   %clamp_min_10 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_15, 0), kwargs = {})
#   %mul_16 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_10, 8.0), kwargs = {})
#   %mul_15 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_3 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_15, 2), kwargs = {})
#   %clamp_min_11 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_15, 0), kwargs = {})
#   %mul_17 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_11, 8.0), kwargs = {})
#   %add_11 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_3, %mul_17), kwargs = {})
#   %sqrt_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_11,), kwargs = {})
#   %add_12 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt_2, %mul_15), kwargs = {})
#   %div_9 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_16, %add_12), kwargs = {})
#   %sub_16 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, %arg3_1), kwargs = {})
#   %clamp_min_12 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_16, 0), kwargs = {})
#   %mul_19 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_12, 8.0), kwargs = {})
#   %mul_18 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_4 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_18, 2), kwargs = {})
#   %clamp_min_13 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_16, 0), kwargs = {})
#   %mul_20 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_13, 8.0), kwargs = {})
#   %add_13 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_4, %mul_20), kwargs = {})
#   %sqrt_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_13,), kwargs = {})
#   %add_14 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt_3, %mul_18), kwargs = {})
#   %div_10 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_19, %add_14), kwargs = {})
#   return %cat,%maximum_1,%minimum_1,%div_9,%div_10,%div_4,%clamp_max_1
triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2 = async_compile.triton('triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 7, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 26672}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp13 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr2 + (x2), xmask)
    tmp16 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr5 + (x2), xmask)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (5*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 3, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (3 + 5*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.where(tmp6, tmp7, tmp11)
    tmp15 = tmp13 - tmp14
    tmp17 = (tmp15 / tmp16)
    tmp18 = tl.full([1], 4.0, tl.float64)
    tmp19 = tmp16 * tmp18
    tmp20 = tmp12 - tmp19
    tmp21 = tl.maximum(tmp17, tmp20, tl.PropagateNan.ALL)
    tmp22 = tl.full([1], -2.0, tl.float64)
    tmp23 = tl.maximum(tmp21, tmp22, tl.PropagateNan.ALL)
    tmp24 = tmp14 - tmp13
    tmp25 = tl.full([1], 0.0, tl.float64)
    tmp26 = tl.maximum(tmp24, tmp25, tl.PropagateNan.ALL)
    tmp27 = tl.full([1], 8.0, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp19 * tmp19
    tmp30 = tmp29 + tmp28
    tmp31 = libdevice.sqrt(tmp30)
    tmp32 = tmp31 + tmp19
    tmp33 = (tmp28 / tmp32)
    tmp34 = -tmp33
    tmp35 = tl.maximum(tmp23, tmp34, tl.PropagateNan.ALL)
    tmp37 = tmp36 - tmp14
    tmp38 = (tmp37 / tmp16)
    tmp39 = tmp12 + tmp19
    tmp40 = tl.minimum(tmp38, tmp39, tl.PropagateNan.ALL)
    tmp41 = tl.full([1], 2.0, tl.float64)
    tmp42 = tl.minimum(tmp40, tmp41, tl.PropagateNan.ALL)
    tmp43 = tl.maximum(tmp37, tmp25, tl.PropagateNan.ALL)
    tmp44 = tmp43 * tmp27
    tmp45 = tmp29 + tmp44
    tmp46 = libdevice.sqrt(tmp45)
    tmp47 = tmp46 + tmp19
    tmp48 = (tmp44 / tmp47)
    tmp49 = tl.minimum(tmp42, tmp48, tl.PropagateNan.ALL)
    tmp51 = tmp50 - tmp14
    tmp52 = (tmp51 / tmp16)
    tmp53 = tl.maximum(tmp52, tmp35, tl.PropagateNan.ALL)
    tmp54 = tl.minimum(tmp53, tmp49, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp12, xmask)
    tl.store(out_ptr1 + (x2), tmp35, xmask)
    tl.store(out_ptr2 + (x2), tmp49, xmask)
    tl.store(out_ptr3 + (x2), tmp33, xmask)
    tl.store(out_ptr4 + (x2), tmp48, xmask)
    tl.store(out_ptr5 + (x2), tmp52, xmask)
    tl.store(out_ptr6 + (x2), tmp54, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/oh/cohz4ndmbmugjqivgqqkzjmvehquiyomcxgpywwrvrhpi5qefetg.py
# Topologically Sorted Source Nodes: [getitem_6, clamp_min, h, getitem_7, zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, mul_9, positions], Original ATen: [aten.unsqueeze, aten.clamp_min, aten.zeros_like, aten.clamp, aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   brake => clamp_max_2, clamp_min_7
#   candidates => add_5
#   clamp_min => clamp_min
#   getitem_3 => unsqueeze_1
#   getitem_4 => unsqueeze_2, unsqueeze_3
#   getitem_5 => unsqueeze_4
#   getitem_6 => unsqueeze_5
#   getitem_7 => unsqueeze_6
#   h => unsqueeze
#   mul_8 => mul_8
#   mul_9 => mul_9
#   positions => add_6
#   sub_6 => sub_6
#   zeros_like => full_default
# Graph fragment:
#   %maximum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %arg6_1 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_max_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %arg3_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %add_5 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %unsqueeze_5 : Tensor "f64[64, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %full_default : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clamp_min_7 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%full_default, %maximum_1), kwargs = {})
#   %clamp_max_2 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_7, %minimum_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[64, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg6_1, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %sub_6 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %clamp_max_2), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[64, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_6, 1), kwargs = {})
#   %mul_8 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %add_5 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_1, %mul_8), kwargs = {})
#   %mul_9 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_6, %add_5), kwargs = {})
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=13] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_5, %mul_9), kwargs = {})
#   return %add_5,%add_6
triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_3 = async_compile.triton('triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 62024}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex // 27
    x1 = ((xindex // 3) % 9)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 0.0, tl.float64)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp7 = tmp6 - tmp4
    tmp8 = tmp5 * tmp7
    tmp9 = tmp4 + tmp8
    tmp12 = tmp11 * tmp9
    tmp13 = tmp10 + tmp12
    tl.store(out_ptr0 + (x3), tmp9, xmask)
    tl.store(out_ptr1 + (x3), tmp13, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/zc/czcdhreghmlx46w3v3lh4r63cfzvvx4qk5lggabpufxzrc7n5sho.py
# Topologically Sorted Source Nodes: [s, getitem_8, cos, sin], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos => cos
#   getitem_8 => select
#   s => cat_1, full_default_1, unsqueeze_8, unsqueeze_9
#   sin => sin
# Graph fragment:
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %full_default_1 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select : Tensor "f64[64, 9][27, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 1), kwargs = {})
#   %cos : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 2), kwargs = {})
#   %cat_1 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %unsqueeze_8, %unsqueeze_9], -1), kwargs = {})
#   return %cat_1
triton_poi_fused_cos_select_sin_stack_4 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 27648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (1 + 3*x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (1 + 3*x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/zv/czv2pjuvk4webzgmeofcmtitfllsoeogsjjjlbnzuyk36ntmw3ai.py
# Topologically Sorted Source Nodes: [t, getitem_9, cos_1, sin_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_1 => cos_1
#   getitem_9 => select_1
#   sin_1 => sin_1
#   t => cat_2, full_default_2, unsqueeze_11, unsqueeze_12
# Graph fragment:
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %full_default_2 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_1 : Tensor "f64[64, 9][27, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_1, 2), kwargs = {})
#   %sin_1 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat_2 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_11, %unsqueeze_12], -1), kwargs = {})
#   return %cat_2
triton_poi_fused_cos_select_sin_stack_5 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 27648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (2 + 3*x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (2 + 3*x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5n/c5nu36pm5vajftj7zcvcsdm6b4yg4i7xmssetfghxstnr633esl7.py
# Topologically Sorted Source Nodes: [einsum, unbind, phi, sub_7, radius, ratio, clamp_2, angle, sub_8, roots, add_7, add_8, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_7 => add_7
#   add_8 => add_8
#   angle => acos
#   clamp_2 => clamp_max_3, clamp_min_8
#   einsum => permute_8, view_5, view_6
#   phi => atan2
#   radius => hypot
#   ratio => div_5
#   remainder => remainder
#   roots => cat_3, unsqueeze_19, unsqueeze_20
#   roots_1 => sub_9
#   sub_7 => sub_7
#   sub_8 => sub_8
#   unbind => unbind
# Graph fragment:
#   %bmm_1 : Tensor "f64[576, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_5 : Tensor "f64[64, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [64, 9, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[64, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [64, 9, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %atan2 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_2, %getitem_1), kwargs = {})
#   %sub_7 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div_5 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %hypot), kwargs = {})
#   %clamp_min_8 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_5, -1), kwargs = {})
#   %clamp_max_3 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_8, 1), kwargs = {})
#   %acos : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_3,), kwargs = {})
#   %sub_8 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_8, 2), kwargs = {})
#   %add_7 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_7, 2), kwargs = {})
#   %cat_3 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20], -1), kwargs = {})
#   %add_8 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_3, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_8, 6.283185307179586), kwargs = {})
#   %sub_9 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   return %sub_9
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_6 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 18432}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr0 + (1 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 0.795, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp13 = libdevice.hypot(tmp8, tmp7)
    tmp14 = (tmp12 / tmp13)
    tmp15 = tl.full([1], -1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.minimum(tmp16, tmp17, tl.PropagateNan.ALL)
    tmp19 = libdevice.acos(tmp18)
    tmp20 = tmp9 - tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr0 + (2 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = libdevice.atan2(tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 0.795, tl.float64)
    tmp31 = tmp30 - tmp29
    tmp32 = libdevice.hypot(tmp27, tmp26)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tl.full([1], -1.0, tl.float64)
    tmp35 = tl.maximum(tmp33, tmp34, tl.PropagateNan.ALL)
    tmp36 = tl.full([1], 1.0, tl.float64)
    tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
    tmp38 = libdevice.acos(tmp37)
    tmp39 = tmp28 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tmp43 = tl.full([1], 3.141592653589793, tl.float64)
    tmp44 = tmp42 + tmp43
    tmp45 = tl.full([1], 6.283185307179586, tl.float64)
    tmp46 = (tmp44 % tmp45)
    tmp47 = tl.full([1], 0, tl.int32)
    tmp48 = tmp46 != tmp47
    tmp49 = (libdevice.signbit(tmp46) != 0) if (tmp46).dtype is tl.float32 or (tmp46).dtype is tl.float64 else tmp46 < 0
    tmp50 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp51 = tmp49 != tmp50
    tmp52 = tmp48 & tmp51
    tmp53 = tmp46 + tmp45
    tmp54 = tl.where(tmp52, tmp53, tmp46)
    tmp55 = tmp54 - tmp43
    tl.store(out_ptr0 + (x2), tmp55, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/my/cmylemb6bldjic4e3gr4yaoyzropbthdk5okyuswpupzo4ccbexq.py
# Topologically Sorted Source Nodes: [clamp_min, h, getitem_16, q, getitem_17, abs_1, admissible, getitem_13, getitem_14, getitem_15, e, getitem_18, sub_17, sub_18, value_2, getitem_19, sub_12, getitem_20, rates, abs_6, value_3, getitem_21, sub_13, getitem_22, acceleration, abs_7, value_4, getitem_58, expand_1, getitem_59, trace_sequence, getitem_42, expand, getitem_43, sequence], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.select, aten.stack, aten.abs, aten.le, aten.where, aten.sub, aten.minimum, aten.div, aten.rsub, aten.expand, aten.cat]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_6 => abs_8
#   abs_7 => abs_9
#   acceleration => div_7
#   admissible => le
#   clamp_min => clamp_min
#   e => where
#   expand => expand
#   expand_1 => expand_1
#   getitem_13 => select_2
#   getitem_14 => select_3
#   getitem_15 => select_4
#   getitem_16 => select_5
#   getitem_17 => select_6
#   getitem_18 => select_7
#   getitem_19 => unsqueeze_26
#   getitem_20 => unsqueeze_27
#   getitem_21 => unsqueeze_28
#   getitem_22 => unsqueeze_29
#   getitem_42 => unsqueeze_59, unsqueeze_60
#   getitem_43 => unsqueeze_61
#   getitem_58 => unsqueeze_85, unsqueeze_86
#   getitem_59 => unsqueeze_87
#   h => unsqueeze
#   q => cat_4, full_default_3, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   rates => div_6
#   sequence => cat_9
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_17 => sub_17
#   sub_18 => sub_18
#   trace_sequence => cat_14
#   value_2 => minimum_2
#   value_3 => sub_19
#   value_4 => sub_20
# Graph fragment:
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %sub_9 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0" = PlaceHolder[target=sub_9]
#   %cat_4 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=cat_4]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg11_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %div_6 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_6]
#   %arg1_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %div_7 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_7]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %select_5 : Tensor "f64[64, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 0), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[64, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_5, 2), kwargs = {})
#   %select_6 : Tensor "f64[64, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[64, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %abs_1 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_9,), kwargs = {})
#   %le : Tensor "b8[64, 9, 2][18, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %select_2 : Tensor "b8[64, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le, 2, 0), kwargs = {})
#   %select_3 : Tensor "f64[64, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_9, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[64, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_9, 2, 1), kwargs = {})
#   %where : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_2, %select_3, %select_4), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 2), kwargs = {})
#   %select_7 : Tensor "f64[64, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[64, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 2), kwargs = {})
#   %full_default_3 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_4 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %full_default_3], -1), kwargs = {})
#   %sub_17 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %arg9_1), kwargs = {})
#   %sub_18 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg10_1, %cat_4), kwargs = {})
#   %minimum_2 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%sub_17, %sub_18), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %sub_12 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %unsqueeze_26), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_6 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_12, %unsqueeze_27), kwargs = {})
#   %abs_8 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_6,), kwargs = {})
#   %sub_19 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (2.0, %abs_8), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %sub_13 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_6, %unsqueeze_28), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_7 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_13, %unsqueeze_29), kwargs = {})
#   %abs_9 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_7,), kwargs = {})
#   %sub_20 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (4.0, %abs_9), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[64, 1, 1, 5][5, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 2), kwargs = {})
#   %expand_1 : Tensor "f64[64, 9, 1, 5][5, 0, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_86, [-1, 9, -1, -1]), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[64, 9, 1, 5][45, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %cat_14 : Tensor "f64[64, 9, 53, 5][2385, 265, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_1, %unsqueeze_87, %cat_8], 2), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[64, 1, 1, 5][5, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_59, 2), kwargs = {})
#   %expand : Tensor "f64[64, 9, 1, 5][5, 0, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_60, [-1, 9, -1, -1]), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[64, 9, 1, 5][45, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %cat_9 : Tensor "f64[64, 9, 53, 5][2385, 265, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %unsqueeze_61, %cat_8], 2), kwargs = {})
#   return %cat_4,%minimum_2,%div_6,%div_7,%sub_19,%sub_20,%buf39,%buf60,%buf38,%buf59
triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7 = async_compile.triton('triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 10, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 466512}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x4 = xindex
    x3 = xindex // 45
    x2 = ((xindex // 5) % 9)
    tmp40 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr4 + (x0 + 5*x3), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr5 + (x3), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr6 + (x0 + 5*x3), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 2, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (1 + 3*x1), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr1 + (2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl_math.abs(tmp17)
    tmp19 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp20 = tmp18 <= tmp19
    tmp21 = tl.load(in_ptr1 + (1 + 2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp20, tmp17, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp16, tmp22, tmp23)
    tmp25 = tmp4 >= tmp14
    tmp26 = tl.full([1], 4, tl.int64)
    tmp27 = tmp4 < tmp26
    tmp28 = tmp25 & tmp27
    tmp29 = tl.load(in_ptr0 + (2 + 3*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp0 >= tmp26
    tmp31 = tl.full([1], 5, tl.int64)
    tmp32 = tmp0 < tmp31
    tmp33 = tl.full([1], 0.0, tl.float64)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp30, tmp33, tmp34)
    tmp36 = tl.where(tmp28, tmp29, tmp35)
    tmp37 = tl.where(tmp16, tmp24, tmp36)
    tmp38 = tl.where(tmp11, tmp12, tmp37)
    tmp39 = tl.where(tmp6, tmp7, tmp38)
    tmp41 = tmp39 - tmp40
    tmp43 = tmp42 - tmp39
    tmp44 = tl.minimum(tmp41, tmp43, tl.PropagateNan.ALL)
    tmp46 = tmp39 - tmp45
    tmp48 = (tmp46 / tmp47)
    tmp50 = tmp48 - tmp49
    tmp51 = (tmp50 / tmp47)
    tmp52 = tl_math.abs(tmp48)
    tmp53 = tl.full([1], 2.0, tl.float64)
    tmp54 = tmp53 - tmp52
    tmp55 = tl_math.abs(tmp51)
    tmp56 = tl.full([1], 4.0, tl.float64)
    tmp57 = tmp56 - tmp55
    tl.store(out_ptr0 + (x4), tmp39, xmask)
    tl.store(out_ptr1 + (x4), tmp44, xmask)
    tl.store(out_ptr2 + (x4), tmp48, xmask)
    tl.store(out_ptr3 + (x4), tmp51, xmask)
    tl.store(out_ptr4 + (x4), tmp54, xmask)
    tl.store(out_ptr5 + (x4), tmp57, xmask)
    tl.store(out_ptr6 + (x0 + 265*x2 + 2400*x3), tmp39, xmask)
    tl.store(out_ptr7 + (x0 + 265*x2 + 2400*x3), tmp39, xmask)
    tl.store(out_ptr8 + (x0 + 265*x2 + 2400*x3), tmp45, xmask)
    tl.store(out_ptr9 + (x0 + 265*x2 + 2400*x3), tmp45, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6u/c6umoxbbdokqrupqovim74rdgahjapedycvvilge6obnwupnxdme.py
# Topologically Sorted Source Nodes: [clamp_min, h, einsum, unbind, sub_7, radius, ratio, abs_1, admissible, abs_5, amax, mul_10, mul_11, ratio_1, sub_14, ceil, length, isfinite, all_1, sub_10, ge, all_2, and_, add_9, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_11, ge_2, all_4, and__6, add_10, le_3, all_5, valid, abs_3, le_4, all_6, valid_1, abs_4, le_5, all_7, valid_2, le_6, all_8, getitem_23, valid_3], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.amax, aten.mul, aten.sub, aten.ceil, aten.clamp, aten.eq, aten.ne, aten.all, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_4
#   abs_3 => abs_5
#   abs_4 => abs_6
#   abs_5 => abs_7
#   add_10 => add_10
#   add_9 => add_9
#   admissible => le
#   all_1 => any_1, logical_not, logical_not_1
#   all_2 => any_2, logical_not_2, logical_not_3
#   all_3 => any_3, logical_not_4, logical_not_5
#   all_4 => any_4, logical_not_6, logical_not_7
#   all_5 => any_5, logical_not_8, logical_not_9
#   all_6 => any_6, logical_not_10, logical_not_11
#   all_7 => any_7, logical_not_12, logical_not_13
#   all_8 => any_8, logical_not_14, logical_not_15
#   amax => amax
#   and_ => bitwise_and
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   and__3 => bitwise_and_3
#   and__4 => bitwise_and_4
#   and__5 => bitwise_and_5
#   and__6 => bitwise_and_6
#   ceil => ceil
#   clamp_min => clamp_min
#   einsum => permute_8, view_5, view_6
#   elbow => mul_10, sum_1, view_7, view_8
#   eq => eq_2
#   ge => ge
#   ge_1 => ge_1
#   ge_2 => ge_2
#   getitem_23 => unsqueeze_30
#   h => unsqueeze
#   isfinite => abs_2, eq, mul_11, ne
#   isfinite_1 => abs_3, eq_1, mul_12, ne_1
#   le_1 => le_1
#   le_2 => le_2
#   le_3 => le_3
#   le_4 => le_4
#   le_5 => le_5
#   le_6 => le_6
#   length => clamp_max_4, clamp_min_9
#   mul_10 => mul_13
#   mul_11 => mul_14
#   radius => hypot
#   ratio => div_5
#   ratio_1 => div_8
#   sub_10 => sub_10
#   sub_11 => sub_11
#   sub_14 => sub_14
#   sub_7 => sub_7
#   sum_1 => sum_2
#   unbind => unbind
#   valid => bitwise_and_7
#   valid_1 => bitwise_and_8
#   valid_2 => bitwise_and_9
#   valid_3 => bitwise_and_10
# Graph fragment:
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %bitwise_and : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bmm_1 : Tensor "f64[576, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %bitwise_and_2 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_2]
#   %sub_9 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0" = PlaceHolder[target=sub_9]
#   %cat_1 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_4 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=cat_4]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %div_6 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_6]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %div_8 : Tensor "f64[64, 9][9, 1]cuda:0" = PlaceHolder[target=div_8]
#   %div_7 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_7]
#   %bitwise_and_5 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_5]
#   %any_4 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_4]
#   %any_5 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_5]
#   %any_6 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_6]
#   %any_7 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_7]
#   %maximum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %view_5 : Tensor "f64[64, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [64, 9, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[64, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [64, 9, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %sub_7 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div_5 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %hypot), kwargs = {})
#   %abs_1 : Tensor "f64[64, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_9,), kwargs = {})
#   %le : Tensor "b8[64, 9, 2][18, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %abs_7 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_6,), kwargs = {})
#   %amax : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%abs_7, [-1]), kwargs = {})
#   %mul_13 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, 2), kwargs = {})
#   %mul_14 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %div_8 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %sub_14 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_8, 1e-08), kwargs = {})
#   %ceil : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%sub_14,), kwargs = {})
#   %clamp_min_9 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %clamp_max_4 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_9, 51), kwargs = {})
#   %eq : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_6, %add_6), kwargs = {})
#   %abs_2 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_6,), kwargs = {})
#   %ne : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_2, inf), kwargs = {})
#   %mul_11 : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %logical_not : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_11,), kwargs = {})
#   %any_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %sub_10 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_6, %sub_10), kwargs = {})
#   %logical_not_2 : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge,), kwargs = {})
#   %any_2 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, -1), kwargs = {})
#   %logical_not_3 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %bitwise_and : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_1, %logical_not_3), kwargs = {})
#   %add_9 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_1 : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_6, %add_9), kwargs = {})
#   %logical_not_4 : Tensor "b8[64, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_1,), kwargs = {})
#   %any_3 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, -1), kwargs = {})
#   %logical_not_5 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %logical_not_5), kwargs = {})
#   %eq_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_5, %div_5), kwargs = {})
#   %abs_3 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_5,), kwargs = {})
#   %ne_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_3, inf), kwargs = {})
#   %mul_12 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %mul_12), kwargs = {})
#   %abs_4 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_5,), kwargs = {})
#   %le_2 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_4, 1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %le_2), kwargs = {})
#   %sum_2 : Tensor "i64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le, [-1]), kwargs = {})
#   %eq_2 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_2, 1), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %eq_2), kwargs = {})
#   %view_7 : Tensor "f64[576, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [576, 3]), kwargs = {})
#   %mul_10 : Tensor "f64[576, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %arg8_1), kwargs = {})
#   %sum_1 : Tensor "f64[576][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_10, [1]), kwargs = {})
#   %view_8 : Tensor "f64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [64, 9]), kwargs = {})
#   %ge_1 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_8, 0.7949999999), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ge_1), kwargs = {})
#   %sub_11 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_4, %sub_11), kwargs = {})
#   %logical_not_6 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_2,), kwargs = {})
#   %any_4 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, -1), kwargs = {})
#   %logical_not_7 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_7), kwargs = {})
#   %add_10 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_3 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_4, %add_10), kwargs = {})
#   %logical_not_8 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_3,), kwargs = {})
#   %any_5 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, -1), kwargs = {})
#   %logical_not_9 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %logical_not_9), kwargs = {})
#   %abs_5 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_6,), kwargs = {})
#   %le_4 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_5, 2.000000001), kwargs = {})
#   %logical_not_10 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_4,), kwargs = {})
#   %any_6 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_10, -1), kwargs = {})
#   %logical_not_11 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_6,), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %logical_not_11), kwargs = {})
#   %abs_6 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_7,), kwargs = {})
#   %le_5 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_6, 4.00000001), kwargs = {})
#   %logical_not_12 : Tensor "b8[64, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_5,), kwargs = {})
#   %any_7 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_12, -1), kwargs = {})
#   %logical_not_13 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_7,), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %logical_not_13), kwargs = {})
#   %le_6 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%maximum_1, %minimum_1), kwargs = {})
#   %logical_not_14 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_6,), kwargs = {})
#   %any_8 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_14, -1), kwargs = {})
#   %logical_not_15 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_8,), kwargs = {})
#   %unsqueeze_30 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%logical_not_15, 1), kwargs = {})
#   %bitwise_and_10 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %unsqueeze_30), kwargs = {})
#   return %bitwise_and,%bitwise_and_2,%bitwise_and_5,%any_4,%any_5,%div_8,%any_6,%clamp_max_4,%any_7,%bitwise_and_10
triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_ceil_clamp_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_8 = async_compile.triton('triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_ceil_clamp_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'out_ptr2': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_ceil_clamp_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 52, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 20096}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_ceil_clamp_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr2, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x2 = xindex // 9
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (0))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp36 = tl.load(in_ptr1 + (1))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp44 = tl.load(in_ptr1 + (2))
    tmp45 = tl.broadcast_to(tmp44, [XBLOCK])
    tmp54 = tl.load(in_ptr2 + (0))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp61 = tl.load(in_ptr2 + (1))
    tmp62 = tl.broadcast_to(tmp61, [XBLOCK])
    tmp69 = tl.load(in_ptr2 + (2))
    tmp70 = tl.broadcast_to(tmp69, [XBLOCK])
    tmp79 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr4 + (2*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr4 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp107 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp108 = tl.load(in_ptr6 + (0))
    tmp109 = tl.broadcast_to(tmp108, [XBLOCK])
    tmp111 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp112 = tl.load(in_ptr6 + (1))
    tmp113 = tl.broadcast_to(tmp112, [XBLOCK])
    tmp116 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr6 + (2))
    tmp118 = tl.broadcast_to(tmp117, [XBLOCK])
    tmp124 = tl.load(in_ptr7 + (5*x0), xmask, eviction_policy='evict_last')
    tmp125 = tl.load(in_ptr8 + (0))
    tmp126 = tl.broadcast_to(tmp125, [XBLOCK])
    tmp133 = tl.load(in_ptr7 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp134 = tl.load(in_ptr8 + (1))
    tmp135 = tl.broadcast_to(tmp134, [XBLOCK])
    tmp142 = tl.load(in_ptr7 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp143 = tl.load(in_ptr8 + (2))
    tmp144 = tl.broadcast_to(tmp143, [XBLOCK])
    tmp151 = tl.load(in_ptr7 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp152 = tl.load(in_ptr8 + (3))
    tmp153 = tl.broadcast_to(tmp152, [XBLOCK])
    tmp160 = tl.load(in_ptr7 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp161 = tl.load(in_ptr8 + (4))
    tmp162 = tl.broadcast_to(tmp161, [XBLOCK])
    tmp169 = tl.load(in_ptr9 + (0))
    tmp170 = tl.broadcast_to(tmp169, [XBLOCK])
    tmp176 = tl.load(in_ptr9 + (1))
    tmp177 = tl.broadcast_to(tmp176, [XBLOCK])
    tmp184 = tl.load(in_ptr9 + (2))
    tmp185 = tl.broadcast_to(tmp184, [XBLOCK])
    tmp192 = tl.load(in_ptr9 + (3))
    tmp193 = tl.broadcast_to(tmp192, [XBLOCK])
    tmp200 = tl.load(in_ptr9 + (4))
    tmp201 = tl.broadcast_to(tmp200, [XBLOCK])
    tmp208 = tl.load(in_ptr10 + (5*x0), xmask, eviction_policy='evict_last')
    tmp210 = tl.load(in_ptr10 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp213 = tl.load(in_ptr10 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp216 = tl.load(in_ptr10 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp219 = tl.load(in_ptr10 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp224 = tl.load(in_ptr11 + (x2), xmask, eviction_policy='evict_last')
    tmp259 = tl.load(in_ptr12 + (5*x0), xmask, eviction_policy='evict_last')
    tmp266 = tl.load(in_ptr12 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp273 = tl.load(in_ptr12 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp280 = tl.load(in_ptr12 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp287 = tl.load(in_ptr12 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp302 = tl.load(in_ptr13 + (3*x2), xmask, eviction_policy='evict_last')
    tmp303 = tl.load(in_ptr14 + (3*x2), xmask, eviction_policy='evict_last')
    tmp308 = tl.load(in_ptr13 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp309 = tl.load(in_ptr14 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp315 = tl.load(in_ptr13 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp316 = tl.load(in_ptr14 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 == tmp0
    tmp2 = tl_math.abs(tmp0)
    tmp3 = tl.full([1], float("inf"), tl.float64)
    tmp4 = tmp2 != tmp3
    tmp5 = tmp1 & tmp4
    tmp6 = tmp5 == 0
    tmp7 = tmp6.to(tl.int64)
    tmp8 = (tmp7 != 0)
    tmp10 = tmp9 == tmp9
    tmp11 = tl_math.abs(tmp9)
    tmp12 = tmp11 != tmp3
    tmp13 = tmp10 & tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp8 | tmp16
    tmp19 = tmp18 == tmp18
    tmp20 = tl_math.abs(tmp18)
    tmp21 = tmp20 != tmp3
    tmp22 = tmp19 & tmp21
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp26 = tmp17 | tmp25
    tmp27 = tmp26 == 0
    tmp30 = tl.full([1], 1e-10, tl.float64)
    tmp31 = tmp29 - tmp30
    tmp32 = tmp0 >= tmp31
    tmp33 = tmp32 == 0
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp38 = tmp37 - tmp30
    tmp39 = tmp9 >= tmp38
    tmp40 = tmp39 == 0
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp35 | tmp42
    tmp46 = tmp45 - tmp30
    tmp47 = tmp18 >= tmp46
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp43 | tmp50
    tmp52 = tmp51 == 0
    tmp53 = tmp27 & tmp52
    tmp56 = tmp55 + tmp30
    tmp57 = tmp0 <= tmp56
    tmp58 = tmp57 == 0
    tmp59 = tmp58.to(tl.int64)
    tmp60 = (tmp59 != 0)
    tmp63 = tmp62 + tmp30
    tmp64 = tmp9 <= tmp63
    tmp65 = tmp64 == 0
    tmp66 = tmp65.to(tl.int64)
    tmp67 = (tmp66 != 0)
    tmp68 = tmp60 | tmp67
    tmp71 = tmp70 + tmp30
    tmp72 = tmp18 <= tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp73.to(tl.int64)
    tmp75 = (tmp74 != 0)
    tmp76 = tmp68 | tmp75
    tmp77 = tmp76 == 0
    tmp78 = tmp53 & tmp77
    tmp80 = tl.full([1], 0.795, tl.float64)
    tmp81 = tmp80 - tmp79
    tmp84 = libdevice.hypot(tmp82, tmp83)
    tmp85 = (tmp81 / tmp84)
    tmp86 = tmp85 == tmp85
    tmp87 = tl_math.abs(tmp85)
    tmp88 = tmp87 != tmp3
    tmp89 = tmp86 & tmp88
    tmp90 = tmp78 & tmp89
    tmp91 = tl.full([1], 1.0, tl.float64)
    tmp92 = tmp87 <= tmp91
    tmp93 = tmp90 & tmp92
    tmp95 = tl_math.abs(tmp94)
    tmp96 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp97 = tmp95 <= tmp96
    tmp98 = tmp97.to(tl.int64)
    tmp100 = tl_math.abs(tmp99)
    tmp101 = tmp100 <= tmp96
    tmp102 = tmp101.to(tl.int64)
    tmp103 = tmp98 + tmp102
    tmp104 = tl.full([1], 1, tl.int64)
    tmp105 = tmp103 == tmp104
    tmp106 = tmp93 & tmp105
    tmp110 = tmp107 * tmp109
    tmp114 = tmp111 * tmp113
    tmp115 = tmp110 + tmp114
    tmp119 = tmp116 * tmp118
    tmp120 = tmp115 + tmp119
    tmp121 = tl.full([1], 0.7949999999, tl.float64)
    tmp122 = tmp120 >= tmp121
    tmp123 = tmp106 & tmp122
    tmp127 = tl.full([1], 1e-09, tl.float64)
    tmp128 = tmp126 - tmp127
    tmp129 = tmp124 >= tmp128
    tmp130 = tmp129 == 0
    tmp131 = tmp130.to(tl.int64)
    tmp132 = (tmp131 != 0)
    tmp136 = tmp135 - tmp127
    tmp137 = tmp133 >= tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp138.to(tl.int64)
    tmp140 = (tmp139 != 0)
    tmp141 = tmp132 | tmp140
    tmp145 = tmp144 - tmp127
    tmp146 = tmp142 >= tmp145
    tmp147 = tmp146 == 0
    tmp148 = tmp147.to(tl.int64)
    tmp149 = (tmp148 != 0)
    tmp150 = tmp141 | tmp149
    tmp154 = tmp153 - tmp127
    tmp155 = tmp151 >= tmp154
    tmp156 = tmp155 == 0
    tmp157 = tmp156.to(tl.int64)
    tmp158 = (tmp157 != 0)
    tmp159 = tmp150 | tmp158
    tmp163 = tmp162 - tmp127
    tmp164 = tmp160 >= tmp163
    tmp165 = tmp164 == 0
    tmp166 = tmp165.to(tl.int64)
    tmp167 = (tmp166 != 0)
    tmp168 = tmp159 | tmp167
    tmp171 = tmp170 + tmp127
    tmp172 = tmp124 <= tmp171
    tmp173 = tmp172 == 0
    tmp174 = tmp173.to(tl.int64)
    tmp175 = (tmp174 != 0)
    tmp178 = tmp177 + tmp127
    tmp179 = tmp133 <= tmp178
    tmp180 = tmp179 == 0
    tmp181 = tmp180.to(tl.int64)
    tmp182 = (tmp181 != 0)
    tmp183 = tmp175 | tmp182
    tmp186 = tmp185 + tmp127
    tmp187 = tmp142 <= tmp186
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp183 | tmp190
    tmp194 = tmp193 + tmp127
    tmp195 = tmp151 <= tmp194
    tmp196 = tmp195 == 0
    tmp197 = tmp196.to(tl.int64)
    tmp198 = (tmp197 != 0)
    tmp199 = tmp191 | tmp198
    tmp202 = tmp201 + tmp127
    tmp203 = tmp160 <= tmp202
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp199 | tmp206
    tmp209 = tl_math.abs(tmp208)
    tmp211 = tl_math.abs(tmp210)
    tmp212 = tl.maximum(tmp209, tmp211, tl.PropagateNan.ALL)
    tmp214 = tl_math.abs(tmp213)
    tmp215 = tl.maximum(tmp212, tmp214, tl.PropagateNan.ALL)
    tmp217 = tl_math.abs(tmp216)
    tmp218 = tl.maximum(tmp215, tmp217, tl.PropagateNan.ALL)
    tmp220 = tl_math.abs(tmp219)
    tmp221 = tl.maximum(tmp218, tmp220, tl.PropagateNan.ALL)
    tmp222 = tl.full([1], 2.0, tl.float64)
    tmp223 = tmp221 * tmp222
    tmp225 = tl.full([1], 4.0, tl.float64)
    tmp226 = tmp224 * tmp225
    tmp227 = (tmp223 / tmp226)
    tmp228 = tl.full([1], 2.000000001, tl.float64)
    tmp229 = tmp209 <= tmp228
    tmp230 = tmp229 == 0
    tmp231 = tmp230.to(tl.int64)
    tmp232 = (tmp231 != 0)
    tmp233 = tmp211 <= tmp228
    tmp234 = tmp233 == 0
    tmp235 = tmp234.to(tl.int64)
    tmp236 = (tmp235 != 0)
    tmp237 = tmp232 | tmp236
    tmp238 = tmp214 <= tmp228
    tmp239 = tmp238 == 0
    tmp240 = tmp239.to(tl.int64)
    tmp241 = (tmp240 != 0)
    tmp242 = tmp237 | tmp241
    tmp243 = tmp217 <= tmp228
    tmp244 = tmp243 == 0
    tmp245 = tmp244.to(tl.int64)
    tmp246 = (tmp245 != 0)
    tmp247 = tmp242 | tmp246
    tmp248 = tmp220 <= tmp228
    tmp249 = tmp248 == 0
    tmp250 = tmp249.to(tl.int64)
    tmp251 = (tmp250 != 0)
    tmp252 = tmp247 | tmp251
    tmp253 = tl.full([1], 1e-08, tl.float64)
    tmp254 = tmp227 - tmp253
    tmp255 = libdevice.ceil(tmp254)
    tmp256 = tl.maximum(tmp255, tmp91, tl.PropagateNan.ALL)
    tmp257 = tl.full([1], 51.0, tl.float64)
    tmp258 = tl.minimum(tmp256, tmp257, tl.PropagateNan.ALL)
    tmp260 = tl_math.abs(tmp259)
    tmp261 = tl.full([1], 4.00000001, tl.float64)
    tmp262 = tmp260 <= tmp261
    tmp263 = tmp262 == 0
    tmp264 = tmp263.to(tl.int64)
    tmp265 = (tmp264 != 0)
    tmp267 = tl_math.abs(tmp266)
    tmp268 = tmp267 <= tmp261
    tmp269 = tmp268 == 0
    tmp270 = tmp269.to(tl.int64)
    tmp271 = (tmp270 != 0)
    tmp272 = tmp265 | tmp271
    tmp274 = tl_math.abs(tmp273)
    tmp275 = tmp274 <= tmp261
    tmp276 = tmp275 == 0
    tmp277 = tmp276.to(tl.int64)
    tmp278 = (tmp277 != 0)
    tmp279 = tmp272 | tmp278
    tmp281 = tl_math.abs(tmp280)
    tmp282 = tmp281 <= tmp261
    tmp283 = tmp282 == 0
    tmp284 = tmp283.to(tl.int64)
    tmp285 = (tmp284 != 0)
    tmp286 = tmp279 | tmp285
    tmp288 = tl_math.abs(tmp287)
    tmp289 = tmp288 <= tmp261
    tmp290 = tmp289 == 0
    tmp291 = tmp290.to(tl.int64)
    tmp292 = (tmp291 != 0)
    tmp293 = tmp286 | tmp292
    tmp294 = tmp168 == 0
    tmp295 = tmp123 & tmp294
    tmp296 = tmp207 == 0
    tmp297 = tmp295 & tmp296
    tmp298 = tmp252 == 0
    tmp299 = tmp297 & tmp298
    tmp300 = tmp293 == 0
    tmp301 = tmp299 & tmp300
    tmp304 = tmp302 <= tmp303
    tmp305 = tmp304 == 0
    tmp306 = tmp305.to(tl.int64)
    tmp307 = (tmp306 != 0)
    tmp310 = tmp308 <= tmp309
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp314 = tmp307 | tmp313
    tmp317 = tmp315 <= tmp316
    tmp318 = tmp317 == 0
    tmp319 = tmp318.to(tl.int64)
    tmp320 = (tmp319 != 0)
    tmp321 = tmp314 | tmp320
    tmp322 = tmp321 == 0
    tmp323 = tmp301 & tmp322
    tl.store(out_ptr2 + (x0), tmp227, xmask)
    tl.store(out_ptr4 + (x0), tmp258, xmask)
    tl.store(in_out_ptr0 + (x0), tmp323, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ho/chomzsxyeov7ry3yoerxgaikcfkahscpg62snaf7aw5tycf7dtk2.py
# Topologically Sorted Source Nodes: [clamp_min, h, getitem_27, getitem_28, t_1, getitem_25, age, add_15, mul_18, getitem_26, mul_19, truediv_11, progress, mul_20, getitem_29, getitem_30, mul_21, tail_q], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.minimum, aten.add, aten.mul, aten.div, aten.sub]
# Source node to ATen node mapping:
#   add_15 => add_15
#   age => minimum_3
#   clamp_min => clamp_min
#   getitem_25 => unsqueeze_33
#   getitem_26 => unsqueeze_34
#   getitem_27 => unsqueeze_35
#   getitem_28 => unsqueeze_36
#   getitem_29 => unsqueeze_37
#   getitem_30 => unsqueeze_38
#   h => unsqueeze
#   mul_18 => mul_21
#   mul_19 => mul_22
#   mul_20 => mul_23
#   mul_21 => mul_24
#   progress => sub_21
#   t_1 => unsqueeze_31, unsqueeze_32
#   tail_q => add_16
#   truediv_11 => div_11
# Graph fragment:
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %arg12_1 : Tensor "f64[51][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %clamp_max_4 : Tensor "f64[64, 9][9, 1]cuda:0" = PlaceHolder[target=clamp_max_4]
#   %add_5 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[64, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1, 51][51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, 0), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1, 1, 51][51, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 1), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_4, 2), kwargs = {})
#   %minimum_3 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.minimum.default](args = (%unsqueeze_32, %unsqueeze_33), kwargs = {})
#   %add_15 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%minimum_3, 1), kwargs = {})
#   %mul_21 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%minimum_3, %add_15), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_4, 2), kwargs = {})
#   %mul_22 : Tensor "f64[64, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_34, 2), kwargs = {})
#   %div_11 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %sub_21 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_3, %div_11), kwargs = {})
#   %mul_23 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_36, %sub_21), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_23, 3), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[64, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 2), kwargs = {})
#   %mul_24 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_37, %unsqueeze_38), kwargs = {})
#   %add_16 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_24), kwargs = {})
#   return %add_16
triton_poi_fused_add_clamp_min_div_minimum_mul_sub_unsqueeze_9 = async_compile.triton('triton_poi_fused_add_clamp_min_div_minimum_mul_sub_unsqueeze_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_div_minimum_mul_sub_unsqueeze_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1443224}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_minimum_mul_sub_unsqueeze_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 88128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x4 = xindex // 153
    x3 = xindex // 1377
    x1 = ((xindex // 3) % 51)
    x6 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x4), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr3 + (x4), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr4 + (x0 + 3*x4), xmask, eviction_policy='evict_last')
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 1.0, tl.float64)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp4 * tmp6
    tmp8 = tl.full([1], 2.0, tl.float64)
    tmp9 = tmp3 * tmp8
    tmp10 = (tmp7 / tmp9)
    tmp11 = tmp4 - tmp10
    tmp12 = tmp1 * tmp11
    tmp14 = tmp12 * tmp13
    tmp15 = tmp0 + tmp14
    tl.store(out_ptr0 + (x6), tmp15, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/4o/c4oeqtfk27yhoecmccmaun3i57micd3jus2tpy67lh3yas5lowto.py
# Topologically Sorted Source Nodes: [s_1, getitem_31, cos_2, sin_2], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_2 => cos_2
#   getitem_31 => select_8
#   s_1 => cat_5, full_default_4, unsqueeze_40, unsqueeze_41
#   sin_2 => sin_2
# Graph fragment:
#   %add_16 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0" = PlaceHolder[target=add_16]
#   %full_default_4 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_8 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 1), kwargs = {})
#   %cos_2 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_2, 3), kwargs = {})
#   %sin_2 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_2, 3), kwargs = {})
#   %cat_5 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_40, %unsqueeze_41], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_cos_select_sin_stack_10 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1410048}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 88128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x3 = xindex // 3
    x2 = xindex // 1377
    x4 = (xindex % 1377)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (1 + 3*x3), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (1 + 3*x3), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x4 + 1392*x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/w3/cw3ivovzja46l52tj7mypebawbpqtosi5rr53sehly26rfbm5m24.py
# Topologically Sorted Source Nodes: [s_1, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
# Source node to ATen node mapping:
#   cos_2 => cos_2
#   einsum_1 => mm_default_1, squeeze_dim_2, squeeze_dim_3, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, view_10, view_9
#   getitem_31 => select_8
#   s_1 => cat_5, full_default_4, unsqueeze_40, unsqueeze_41
#   sin_2 => sin_2
# Graph fragment:
#   %cat_5 : Tensor "f64[64, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %full_default_4 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_8 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 1), kwargs = {})
#   %cos_2 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_2, 3), kwargs = {})
#   %sin_2 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_2, 3), kwargs = {})
#   %cat_5 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_40, %unsqueeze_41], -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[64, 9, 51, 3, 1][1377, 153, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_5, 4), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[64, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_45, 5), kwargs = {})
#   %view_9 : Tensor "f64[1, 29376, 3][88128, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_46, [1, 29376, 3]), kwargs = {})
#   %squeeze_dim_2 : Tensor "f64[29376, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_9, 0), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[3, 3, 3, 1][9, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, 3), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[3, 3, 3, 1, 1][9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_47, 4), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[3, 3, 3, 1, 1, 1][9, 3, 1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, 5), kwargs = {})
#   %view_10 : Tensor "f64[1, 3, 9][27, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_49, [1, 3, 9]), kwargs = {})
#   %squeeze_dim_3 : Tensor "f64[3, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_10, 0), kwargs = {})
#   %mm_default_1 : Tensor "f64[29376, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%squeeze_dim_2, %squeeze_dim_3), kwargs = {})
#   return %buf25
triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11 = async_compile.triton('triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2115072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 88128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*((x1 % 459)) + 1392*(x1 // 459)), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/4g/c4gkoahuhgjklea2d3ng4x7zndkhqjuycngcuymh47vjxj3sav6v.py
# Topologically Sorted Source Nodes: [t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_3 => cos_3
#   getitem_32 => select_9
#   sin_3 => sin_3
#   t_2 => cat_6, full_default_5, unsqueeze_43, unsqueeze_44
# Graph fragment:
#   %add_16 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0" = PlaceHolder[target=add_16]
#   %full_default_5 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_9 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 2), kwargs = {})
#   %cos_3 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_9,), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_3, 3), kwargs = {})
#   %sin_3 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_9,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_3, 3), kwargs = {})
#   %cat_6 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_43, %unsqueeze_44], -1), kwargs = {})
#   return %cat_6
triton_poi_fused_cos_select_sin_stack_12 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1410048}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_12(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 88128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x3 = xindex // 3
    x2 = xindex // 1377
    x4 = (xindex % 1377)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (2 + 3*x3), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (2 + 3*x3), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x4 + 1392*x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ee/ceegd2rqf7ywz33s57yhbuf5txlmkynfgiohgmqjvs777qchjts4.py
# Topologically Sorted Source Nodes: [einsum_1, unbind_1, phi_1, sub_22, radius_1, ratio_2, clamp_4, angle_1, sub_23, roots_2, add_17, add_18, remainder_1, roots_3], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_17 => add_17
#   add_18 => add_18
#   angle_1 => acos_1
#   clamp_4 => clamp_max_5, clamp_min_14
#   einsum_1 => permute_17, view_14, view_15
#   phi_1 => atan2_1
#   radius_1 => hypot_1
#   ratio_2 => div_12
#   remainder_1 => remainder_1
#   roots_2 => cat_7, unsqueeze_52, unsqueeze_53
#   roots_3 => sub_24
#   sub_22 => sub_22
#   sub_23 => sub_23
#   unbind_1 => unbind_1
# Graph fragment:
#   %bmm_3 : Tensor "f64[29376, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %view_14 : Tensor "f64[64, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [64, 9, 51, 3, 1, 1]), kwargs = {})
#   %permute_17 : Tensor "f64[64, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_15 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [64, 9, 51, 3]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_15, -1), kwargs = {})
#   %atan2_1 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_5, %getitem_4), kwargs = {})
#   %sub_22 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_3), kwargs = {})
#   %hypot_1 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_4, %getitem_5), kwargs = {})
#   %div_12 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_22, %hypot_1), kwargs = {})
#   %clamp_min_14 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_12, -1), kwargs = {})
#   %clamp_max_5 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_14, 1), kwargs = {})
#   %acos_1 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_5,), kwargs = {})
#   %sub_23 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2_1, %acos_1), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_23, 3), kwargs = {})
#   %add_17 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2_1, %acos_1), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_17, 3), kwargs = {})
#   %cat_7 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_52, %unsqueeze_53], -1), kwargs = {})
#   %add_18 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_7, 3.141592653589793), kwargs = {})
#   %remainder_1 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_18, 6.283185307179586), kwargs = {})
#   %sub_24 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder_1, 3.141592653589793), kwargs = {})
#   return %sub_24
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_13 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 940032}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_13(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 58752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr0 + (1 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 0.795, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp13 = libdevice.hypot(tmp8, tmp7)
    tmp14 = (tmp12 / tmp13)
    tmp15 = tl.full([1], -1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.minimum(tmp16, tmp17, tl.PropagateNan.ALL)
    tmp19 = libdevice.acos(tmp18)
    tmp20 = tmp9 - tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr0 + (2 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = libdevice.atan2(tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 0.795, tl.float64)
    tmp31 = tmp30 - tmp29
    tmp32 = libdevice.hypot(tmp27, tmp26)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tl.full([1], -1.0, tl.float64)
    tmp35 = tl.maximum(tmp33, tmp34, tl.PropagateNan.ALL)
    tmp36 = tl.full([1], 1.0, tl.float64)
    tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
    tmp38 = libdevice.acos(tmp37)
    tmp39 = tmp28 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tmp43 = tl.full([1], 3.141592653589793, tl.float64)
    tmp44 = tmp42 + tmp43
    tmp45 = tl.full([1], 6.283185307179586, tl.float64)
    tmp46 = (tmp44 % tmp45)
    tmp47 = tl.full([1], 0, tl.int32)
    tmp48 = tmp46 != tmp47
    tmp49 = (libdevice.signbit(tmp46) != 0) if (tmp46).dtype is tl.float32 or (tmp46).dtype is tl.float64 else tmp46 < 0
    tmp50 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp51 = tmp49 != tmp50
    tmp52 = tmp48 & tmp51
    tmp53 = tmp46 + tmp45
    tmp54 = tl.where(tmp52, tmp53, tmp46)
    tmp55 = tmp54 - tmp43
    tl.store(out_ptr0 + (x2), tmp55, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ya/cyautr2fmaxclixrdjil2bx3gakk7lymhzvbe7bef67qs77m6esc.py
# Topologically Sorted Source Nodes: [getitem_58, expand_1, getitem_59, getitem_39, q_1, getitem_40, abs_8, admissible_1, getitem_36, getitem_37, getitem_38, e_1, getitem_41, trace_sequence, getitem_42, expand, getitem_43, sequence], Original ATen: [aten.unsqueeze, aten.expand, aten.select, aten.stack, aten.abs, aten.le, aten.where, aten.cat]
# Source node to ATen node mapping:
#   abs_8 => abs_10
#   admissible_1 => le_7
#   e_1 => where_1
#   expand => expand
#   expand_1 => expand_1
#   getitem_36 => select_10
#   getitem_37 => select_11
#   getitem_38 => select_12
#   getitem_39 => select_13
#   getitem_40 => select_14
#   getitem_41 => select_15
#   getitem_42 => unsqueeze_59, unsqueeze_60
#   getitem_43 => unsqueeze_61
#   getitem_58 => unsqueeze_85, unsqueeze_86
#   getitem_59 => unsqueeze_87
#   q_1 => cat_8, full_default_6, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57
#   sequence => cat_9
#   trace_sequence => cat_14
# Graph fragment:
#   %add_16 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0" = PlaceHolder[target=add_16]
#   %sub_24 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0" = PlaceHolder[target=sub_24]
#   %cat_8 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0" = PlaceHolder[target=cat_8]
#   %unsqueeze_85 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[64, 1, 1, 5][5, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 2), kwargs = {})
#   %expand_1 : Tensor "f64[64, 9, 1, 5][5, 0, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_86, [-1, 9, -1, -1]), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[64, 9, 1, 5][45, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %select_13 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 0), kwargs = {})
#   %unsqueeze_54 : Tensor "f64[64, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_13, 3), kwargs = {})
#   %select_14 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 1), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[64, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_14, 3), kwargs = {})
#   %abs_10 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_24,), kwargs = {})
#   %le_7 : Tensor "b8[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_10, 1.5707963257948965), kwargs = {})
#   %select_10 : Tensor "b8[64, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le_7, 3, 0), kwargs = {})
#   %select_11 : Tensor "f64[64, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_24, 3, 0), kwargs = {})
#   %select_12 : Tensor "f64[64, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_24, 3, 1), kwargs = {})
#   %where_1 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_10, %select_11, %select_12), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_1, 3), kwargs = {})
#   %select_15 : Tensor "f64[64, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_16, 3, 2), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[64, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_15, 3), kwargs = {})
#   %full_default_6 : Tensor "f64[64, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 9, 51, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_8 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55, %unsqueeze_56, %unsqueeze_57, %full_default_6], -1), kwargs = {})
#   %cat_14 : Tensor "f64[64, 9, 53, 5][2385, 265, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_1, %unsqueeze_87, %cat_8], 2), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[64, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[64, 1, 1, 5][5, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_59, 2), kwargs = {})
#   %expand : Tensor "f64[64, 9, 1, 5][5, 0, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_60, [-1, 9, -1, -1]), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[64, 9, 1, 5][45, 5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %cat_9 : Tensor "f64[64, 9, 53, 5][2385, 265, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %unsqueeze_61, %cat_8], 2), kwargs = {})
#   return %cat_8,%buf40,%buf61
triton_poi_fused_abs_cat_expand_le_select_stack_unsqueeze_where_14 = async_compile.triton('triton_poi_fused_abs_cat_expand_le_select_stack_unsqueeze_where_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_cat_expand_le_select_stack_unsqueeze_where_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7050240}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_cat_expand_le_select_stack_unsqueeze_where_14(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 146880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x5 = xindex
    x2 = (xindex % 255)
    x3 = ((xindex // 255) % 9)
    x4 = xindex // 2295
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 2, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (1 + 3*x1), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr1 + (2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl_math.abs(tmp17)
    tmp19 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp20 = tmp18 <= tmp19
    tmp21 = tl.load(in_ptr1 + (1 + 2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp20, tmp17, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp16, tmp22, tmp23)
    tmp25 = tmp4 >= tmp14
    tmp26 = tl.full([1], 4, tl.int64)
    tmp27 = tmp4 < tmp26
    tmp28 = tmp25 & tmp27
    tmp29 = tl.load(in_ptr0 + (2 + 3*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp0 >= tmp26
    tmp31 = tl.full([1], 5, tl.int64)
    tmp32 = tmp0 < tmp31
    tmp33 = tl.full([1], 0.0, tl.float64)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp30, tmp33, tmp34)
    tmp36 = tl.where(tmp28, tmp29, tmp35)
    tmp37 = tl.where(tmp16, tmp24, tmp36)
    tmp38 = tl.where(tmp11, tmp12, tmp37)
    tmp39 = tl.where(tmp6, tmp7, tmp38)
    tl.store(out_ptr0 + (x5), tmp39, xmask)
    tl.store(out_ptr1 + (x2 + 265*x3 + 2400*x4), tmp39, xmask)
    tl.store(out_ptr2 + (x2 + 265*x3 + 2400*x4), tmp39, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/vk/cvk2edxzxy7hzg6xcddrbujgfoiajxfm3ah7l63wjjrir3jawxuw.py
# Topologically Sorted Source Nodes: [einsum_1, unbind_1, sub_22, radius_1, ratio_2, abs_8, admissible_1, isfinite_2, all_9, sub_25, ge_3, all_10, and__8, add_19, le_8, all_11, and__9, isfinite_3, and__10, abs_9, le_9, and__11, sum_2, eq_1, and__12, elbow_1, ge_4, and__13, sub_26, ge_5, all_12, and__14, add_20, le_10, all_13, valid_4, all_14], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.eq, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
# Source node to ATen node mapping:
#   abs_8 => abs_10
#   abs_9 => abs_13
#   add_19 => add_19
#   add_20 => add_20
#   admissible_1 => le_7
#   all_10 => any_10, logical_not_18, logical_not_19
#   all_11 => any_11, logical_not_20, logical_not_21
#   all_12 => any_12, logical_not_22, logical_not_23
#   all_13 => any_13, logical_not_24, logical_not_25
#   all_14 => any_14, logical_not_26
#   all_9 => any_9, logical_not_16, logical_not_17
#   and__10 => bitwise_and_13
#   and__11 => bitwise_and_14
#   and__12 => bitwise_and_15
#   and__13 => bitwise_and_16
#   and__14 => bitwise_and_17
#   and__8 => bitwise_and_11
#   and__9 => bitwise_and_12
#   einsum_1 => permute_17, view_14, view_15
#   elbow_1 => mul_25, sum_3, view_16, view_17
#   eq_1 => eq_5
#   ge_3 => ge_3
#   ge_4 => ge_4
#   ge_5 => ge_5
#   isfinite_2 => abs_11, eq_3, mul_26, ne_2
#   isfinite_3 => abs_12, eq_4, mul_27, ne_3
#   le_10 => le_10
#   le_8 => le_8
#   le_9 => le_9
#   radius_1 => hypot_1
#   ratio_2 => div_12
#   sub_22 => sub_22
#   sub_25 => sub_25
#   sub_26 => sub_26
#   sum_2 => sum_4
#   unbind_1 => unbind_1
#   valid_4 => bitwise_and_18
# Graph fragment:
#   %add_16 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0" = PlaceHolder[target=add_16]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %bitwise_and_11 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=bitwise_and_11]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bmm_3 : Tensor "f64[29376, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %bitwise_and_13 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=bitwise_and_13]
#   %sub_24 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0" = PlaceHolder[target=sub_24]
#   %cat_5 : Tensor "f64[64, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_8 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0" = PlaceHolder[target=cat_8]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bitwise_and_16 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=bitwise_and_16]
#   %any_12 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_12]
#   %any_13 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_13]
#   %bitwise_and_18 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=bitwise_and_18]
#   %view_14 : Tensor "f64[64, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [64, 9, 51, 3, 1, 1]), kwargs = {})
#   %permute_17 : Tensor "f64[64, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_15 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [64, 9, 51, 3]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_15, -1), kwargs = {})
#   %sub_22 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_3), kwargs = {})
#   %hypot_1 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_4, %getitem_5), kwargs = {})
#   %div_12 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_22, %hypot_1), kwargs = {})
#   %abs_10 : Tensor "f64[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_24,), kwargs = {})
#   %le_7 : Tensor "b8[64, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_10, 1.5707963257948965), kwargs = {})
#   %eq_3 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_16, %add_16), kwargs = {})
#   %abs_11 : Tensor "f64[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_16,), kwargs = {})
#   %ne_2 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_11, inf), kwargs = {})
#   %mul_26 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_3, %ne_2), kwargs = {})
#   %logical_not_16 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_26,), kwargs = {})
#   %any_9 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_16, -1), kwargs = {})
#   %logical_not_17 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_9,), kwargs = {})
#   %sub_25 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge_3 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_16, %sub_25), kwargs = {})
#   %logical_not_18 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_3,), kwargs = {})
#   %any_10 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_18, -1), kwargs = {})
#   %logical_not_19 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_10,), kwargs = {})
#   %bitwise_and_11 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_17, %logical_not_19), kwargs = {})
#   %add_19 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_8 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_16, %add_19), kwargs = {})
#   %logical_not_20 : Tensor "b8[64, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_8,), kwargs = {})
#   %any_11 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_20, -1), kwargs = {})
#   %logical_not_21 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_11,), kwargs = {})
#   %bitwise_and_12 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_11, %logical_not_21), kwargs = {})
#   %eq_4 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_12, %div_12), kwargs = {})
#   %abs_12 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_12,), kwargs = {})
#   %ne_3 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_12, inf), kwargs = {})
#   %mul_27 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_4, %ne_3), kwargs = {})
#   %bitwise_and_13 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_12, %mul_27), kwargs = {})
#   %abs_13 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_12,), kwargs = {})
#   %le_9 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_13, 1), kwargs = {})
#   %bitwise_and_14 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %le_9), kwargs = {})
#   %sum_4 : Tensor "i64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le_7, [-1]), kwargs = {})
#   %eq_5 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_4, 1), kwargs = {})
#   %bitwise_and_15 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_14, %eq_5), kwargs = {})
#   %view_16 : Tensor "f64[29376, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [29376, 3]), kwargs = {})
#   %mul_25 : Tensor "f64[29376, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_16, %arg8_1), kwargs = {})
#   %sum_3 : Tensor "f64[29376][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_25, [1]), kwargs = {})
#   %view_17 : Tensor "f64[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_3, [64, 9, 51]), kwargs = {})
#   %ge_4 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_17, 0.7949999999), kwargs = {})
#   %bitwise_and_16 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_15, %ge_4), kwargs = {})
#   %sub_26 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_5 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_8, %sub_26), kwargs = {})
#   %logical_not_22 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_5,), kwargs = {})
#   %any_12 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_22, -1), kwargs = {})
#   %logical_not_23 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_12,), kwargs = {})
#   %bitwise_and_17 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_16, %logical_not_23), kwargs = {})
#   %add_20 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_10 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_8, %add_20), kwargs = {})
#   %logical_not_24 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_10,), kwargs = {})
#   %any_13 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_24, -1), kwargs = {})
#   %logical_not_25 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_13,), kwargs = {})
#   %bitwise_and_18 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_17, %logical_not_25), kwargs = {})
#   %logical_not_26 : Tensor "b8[64, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%bitwise_and_18,), kwargs = {})
#   %any_14 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_26, -1), kwargs = {})
#   return %bitwise_and_11,%bitwise_and_13,%bitwise_and_16,%any_12,%any_13,%bitwise_and_18,%any_14
triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15 = async_compile.triton('triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 35, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1152, 'r0_': 58752}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
    r0_numel = 51
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    x2 = (xindex % 9)
    x3 = xindex // 9
    tmp0 = tl.load(in_ptr0 + (3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr0 + (1 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr0 + (2 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr1 + (0))
    tmp29 = tl.broadcast_to(tmp28, [1, 1])
    tmp36 = tl.load(in_ptr1 + (1))
    tmp37 = tl.broadcast_to(tmp36, [1, 1])
    tmp44 = tl.load(in_ptr1 + (2))
    tmp45 = tl.broadcast_to(tmp44, [1, 1])
    tmp54 = tl.load(in_ptr2 + (0))
    tmp55 = tl.broadcast_to(tmp54, [1, 1])
    tmp61 = tl.load(in_ptr2 + (1))
    tmp62 = tl.broadcast_to(tmp61, [1, 1])
    tmp69 = tl.load(in_ptr2 + (2))
    tmp70 = tl.broadcast_to(tmp69, [1, 1])
    tmp79 = tl.load(in_ptr3 + (3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp82 = tl.load(in_ptr3 + (1 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp83 = tl.load(in_ptr3 + (2 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp94 = tl.load(in_ptr4 + (2*r0_1 + 102*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tl.load(in_ptr4 + (1 + 2*r0_1 + 102*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp107 = tl.load(in_ptr5 + (3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp108 = tl.load(in_ptr6 + (0))
    tmp109 = tl.broadcast_to(tmp108, [1, 1])
    tmp111 = tl.load(in_ptr5 + (1 + 3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp112 = tl.load(in_ptr6 + (1))
    tmp113 = tl.broadcast_to(tmp112, [1, 1])
    tmp116 = tl.load(in_ptr5 + (2 + 3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp117 = tl.load(in_ptr6 + (2))
    tmp118 = tl.broadcast_to(tmp117, [1, 1])
    tmp124 = tl.load(in_ptr7 + (5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp125 = tl.load(in_ptr8 + (0))
    tmp126 = tl.broadcast_to(tmp125, [1, 1])
    tmp133 = tl.load(in_ptr7 + (1 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp134 = tl.load(in_ptr8 + (1))
    tmp135 = tl.broadcast_to(tmp134, [1, 1])
    tmp142 = tl.load(in_ptr7 + (2 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp143 = tl.load(in_ptr8 + (2))
    tmp144 = tl.broadcast_to(tmp143, [1, 1])
    tmp151 = tl.load(in_ptr7 + (3 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp152 = tl.load(in_ptr8 + (3))
    tmp153 = tl.broadcast_to(tmp152, [1, 1])
    tmp160 = tl.load(in_ptr7 + (4 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp161 = tl.load(in_ptr8 + (4))
    tmp162 = tl.broadcast_to(tmp161, [1, 1])
    tmp169 = tl.load(in_ptr9 + (0))
    tmp170 = tl.broadcast_to(tmp169, [1, 1])
    tmp176 = tl.load(in_ptr9 + (1))
    tmp177 = tl.broadcast_to(tmp176, [1, 1])
    tmp184 = tl.load(in_ptr9 + (2))
    tmp185 = tl.broadcast_to(tmp184, [1, 1])
    tmp192 = tl.load(in_ptr9 + (3))
    tmp193 = tl.broadcast_to(tmp192, [1, 1])
    tmp200 = tl.load(in_ptr9 + (4))
    tmp201 = tl.broadcast_to(tmp200, [1, 1])
    tmp1 = tmp0 == tmp0
    tmp2 = tl_math.abs(tmp0)
    tmp3 = tl.full([1, 1], float("inf"), tl.float64)
    tmp4 = tmp2 != tmp3
    tmp5 = tmp1 & tmp4
    tmp6 = tmp5 == 0
    tmp7 = tmp6.to(tl.int64)
    tmp8 = (tmp7 != 0)
    tmp10 = tmp9 == tmp9
    tmp11 = tl_math.abs(tmp9)
    tmp12 = tmp11 != tmp3
    tmp13 = tmp10 & tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp8 | tmp16
    tmp19 = tmp18 == tmp18
    tmp20 = tl_math.abs(tmp18)
    tmp21 = tmp20 != tmp3
    tmp22 = tmp19 & tmp21
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp26 = tmp17 | tmp25
    tmp27 = tmp26 == 0
    tmp30 = tl.full([1, 1], 1e-10, tl.float64)
    tmp31 = tmp29 - tmp30
    tmp32 = tmp0 >= tmp31
    tmp33 = tmp32 == 0
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp38 = tmp37 - tmp30
    tmp39 = tmp9 >= tmp38
    tmp40 = tmp39 == 0
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp35 | tmp42
    tmp46 = tmp45 - tmp30
    tmp47 = tmp18 >= tmp46
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp43 | tmp50
    tmp52 = tmp51 == 0
    tmp53 = tmp27 & tmp52
    tmp56 = tmp55 + tmp30
    tmp57 = tmp0 <= tmp56
    tmp58 = tmp57 == 0
    tmp59 = tmp58.to(tl.int64)
    tmp60 = (tmp59 != 0)
    tmp63 = tmp62 + tmp30
    tmp64 = tmp9 <= tmp63
    tmp65 = tmp64 == 0
    tmp66 = tmp65.to(tl.int64)
    tmp67 = (tmp66 != 0)
    tmp68 = tmp60 | tmp67
    tmp71 = tmp70 + tmp30
    tmp72 = tmp18 <= tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp73.to(tl.int64)
    tmp75 = (tmp74 != 0)
    tmp76 = tmp68 | tmp75
    tmp77 = tmp76 == 0
    tmp78 = tmp53 & tmp77
    tmp80 = tl.full([1, 1], 0.795, tl.float64)
    tmp81 = tmp80 - tmp79
    tmp84 = libdevice.hypot(tmp82, tmp83)
    tmp85 = (tmp81 / tmp84)
    tmp86 = tmp85 == tmp85
    tmp87 = tl_math.abs(tmp85)
    tmp88 = tmp87 != tmp3
    tmp89 = tmp86 & tmp88
    tmp90 = tmp78 & tmp89
    tmp91 = tl.full([1, 1], 1.0, tl.float64)
    tmp92 = tmp87 <= tmp91
    tmp93 = tmp90 & tmp92
    tmp95 = tl_math.abs(tmp94)
    tmp96 = tl.full([1, 1], 1.5707963257948965, tl.float64)
    tmp97 = tmp95 <= tmp96
    tmp98 = tmp97.to(tl.int64)
    tmp100 = tl_math.abs(tmp99)
    tmp101 = tmp100 <= tmp96
    tmp102 = tmp101.to(tl.int64)
    tmp103 = tmp98 + tmp102
    tmp104 = tl.full([1, 1], 1, tl.int64)
    tmp105 = tmp103 == tmp104
    tmp106 = tmp93 & tmp105
    tmp110 = tmp107 * tmp109
    tmp114 = tmp111 * tmp113
    tmp115 = tmp110 + tmp114
    tmp119 = tmp116 * tmp118
    tmp120 = tmp115 + tmp119
    tmp121 = tl.full([1, 1], 0.7949999999, tl.float64)
    tmp122 = tmp120 >= tmp121
    tmp123 = tmp106 & tmp122
    tmp127 = tl.full([1, 1], 1e-09, tl.float64)
    tmp128 = tmp126 - tmp127
    tmp129 = tmp124 >= tmp128
    tmp130 = tmp129 == 0
    tmp131 = tmp130.to(tl.int64)
    tmp132 = (tmp131 != 0)
    tmp136 = tmp135 - tmp127
    tmp137 = tmp133 >= tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp138.to(tl.int64)
    tmp140 = (tmp139 != 0)
    tmp141 = tmp132 | tmp140
    tmp145 = tmp144 - tmp127
    tmp146 = tmp142 >= tmp145
    tmp147 = tmp146 == 0
    tmp148 = tmp147.to(tl.int64)
    tmp149 = (tmp148 != 0)
    tmp150 = tmp141 | tmp149
    tmp154 = tmp153 - tmp127
    tmp155 = tmp151 >= tmp154
    tmp156 = tmp155 == 0
    tmp157 = tmp156.to(tl.int64)
    tmp158 = (tmp157 != 0)
    tmp159 = tmp150 | tmp158
    tmp163 = tmp162 - tmp127
    tmp164 = tmp160 >= tmp163
    tmp165 = tmp164 == 0
    tmp166 = tmp165.to(tl.int64)
    tmp167 = (tmp166 != 0)
    tmp168 = tmp159 | tmp167
    tmp171 = tmp170 + tmp127
    tmp172 = tmp124 <= tmp171
    tmp173 = tmp172 == 0
    tmp174 = tmp173.to(tl.int64)
    tmp175 = (tmp174 != 0)
    tmp178 = tmp177 + tmp127
    tmp179 = tmp133 <= tmp178
    tmp180 = tmp179 == 0
    tmp181 = tmp180.to(tl.int64)
    tmp182 = (tmp181 != 0)
    tmp183 = tmp175 | tmp182
    tmp186 = tmp185 + tmp127
    tmp187 = tmp142 <= tmp186
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp183 | tmp190
    tmp194 = tmp193 + tmp127
    tmp195 = tmp151 <= tmp194
    tmp196 = tmp195 == 0
    tmp197 = tmp196.to(tl.int64)
    tmp198 = (tmp197 != 0)
    tmp199 = tmp191 | tmp198
    tmp202 = tmp201 + tmp127
    tmp203 = tmp160 <= tmp202
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp199 | tmp206
    tmp208 = tmp168 == 0
    tmp209 = tmp123 & tmp208
    tmp210 = tmp207 == 0
    tmp211 = tmp209 & tmp210
    tmp212 = tmp211 == 0
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tl.broadcast_to(tmp214, [XBLOCK, R0_BLOCK])
    tmp217 = tl.where(r0_mask & xmask, tmp215, False)
    tmp218 = triton_helpers.any(tmp217, 1)[:, None].to(tl.int1)
    tl.store(in_out_ptr0 + (r0_1 + 51*x0), tmp211, r0_mask & xmask)
    tl.store(out_ptr2 + (x0), tmp218, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sw/cswkxyjdsijyl3df7vap3aegq2nadecfzl2k6ffn5zo5haiskqhm.py
# Topologically Sorted Source Nodes: [clamp_min, h, diff_2, getitem_60, trace_rates, abs_16, sub_35, diff, getitem_44, sequence_v, abs_10, le_11, all_15], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.slice, aten.sub, aten.div, aten.abs, aten.rsub, aten.le, aten.all]
# Source node to ATen node mapping:
#   abs_10 => abs_14
#   abs_16 => abs_22
#   all_15 => any_15, logical_not_28
#   clamp_min => clamp_min
#   diff => slice_3, slice_4, sub_27
#   diff_2 => slice_7, slice_8, sub_37
#   getitem_44 => unsqueeze_62, unsqueeze_63
#   getitem_60 => unsqueeze_88, unsqueeze_89
#   h => unsqueeze
#   le_11 => le_11
#   sequence_v => div_13
#   sub_35 => sub_38
#   trace_rates => div_19
# Graph fragment:
#   %cat_14 : Tensor "f64[64, 9, 53, 5][2400, 265, 5, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat_9 : Tensor "f64[64, 9, 53, 5][2400, 265, 5, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %slice_8 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 2, 1, 53), kwargs = {})
#   %slice_7 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 2, 0, 52), kwargs = {})
#   %sub_37 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_8, %slice_7), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_89 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, 3), kwargs = {})
#   %div_19 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_37, %unsqueeze_89), kwargs = {})
#   %abs_22 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_19,), kwargs = {})
#   %sub_38 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (2.0, %abs_22), kwargs = {})
#   %slice_4 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 2, 1, 53), kwargs = {})
#   %slice_3 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 2, 0, 52), kwargs = {})
#   %sub_27 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_4, %slice_3), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, 3), kwargs = {})
#   %div_13 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_27, %unsqueeze_63), kwargs = {})
#   %abs_14 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_13,), kwargs = {})
#   %le_11 : Tensor "b8[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_14, 2.000000001), kwargs = {})
#   %logical_not_28 : Tensor "b8[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_11,), kwargs = {})
#   %any_15 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_28, [-1, -2]), kwargs = {})
#   return %sub_38,%any_15
triton_per_fused_abs_all_clamp_min_div_le_rsub_slice_sub_unsqueeze_16 = async_compile.triton('triton_per_fused_abs_all_clamp_min_div_le_rsub_slice_sub_unsqueeze_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_abs_all_clamp_min_div_le_rsub_slice_sub_unsqueeze_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1152, 'r0_': 7188480}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_abs_all_clamp_min_div_le_rsub_slice_sub_unsqueeze_16(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
    r0_numel = 260
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 9)
    x1 = xindex // 9
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 - tmp1
    tmp4 = (tmp2 / tmp3)
    tmp5 = tl_math.abs(tmp4)
    tmp6 = tl.full([1, 1], 2.0, tl.float64)
    tmp7 = tmp6 - tmp5
    tmp10 = tmp8 - tmp9
    tmp11 = (tmp10 / tmp3)
    tmp12 = tl_math.abs(tmp11)
    tmp13 = tl.full([1, 1], 2.000000001, tl.float64)
    tmp14 = tmp12 <= tmp13
    tmp15 = tmp14 == 0
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, False)
    tmp19 = triton_helpers.any(tmp18, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (r0_2 + 260*x3), tmp7, r0_mask & xmask)
    tl.store(out_ptr1 + (x3), tmp19, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yp/cyppqfvduga2tsgcuzt2ao2tqhg5clt35m5cqnwxmmgbhmknqd4o.py
# Topologically Sorted Source Nodes: [clamp_min, h, diff_2, getitem_60, trace_rates, diff_3, getitem_61, truediv_20, abs_17, sub_36, all_14, valid_5, diff, getitem_44, sequence_v, all_15, valid_6, diff_1, getitem_45, sequence_a, abs_11, le_12, all_16, valid_7], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.slice, aten.sub, aten.div, aten.abs, aten.rsub, aten.all, aten.bitwise_and, aten.le]
# Source node to ATen node mapping:
#   abs_11 => abs_15
#   abs_17 => abs_23
#   all_14 => logical_not_27
#   all_15 => logical_not_29
#   all_16 => any_16, logical_not_30, logical_not_31
#   clamp_min => clamp_min
#   diff => slice_3, slice_4, sub_27
#   diff_1 => slice_5, slice_6, sub_28
#   diff_2 => slice_7, slice_8, sub_37
#   diff_3 => slice_10, slice_9, sub_39
#   getitem_44 => unsqueeze_62, unsqueeze_63
#   getitem_45 => unsqueeze_64, unsqueeze_65
#   getitem_60 => unsqueeze_88, unsqueeze_89
#   getitem_61 => unsqueeze_90, unsqueeze_91
#   h => unsqueeze
#   le_12 => le_12
#   sequence_a => div_14
#   sequence_v => div_13
#   sub_36 => sub_40
#   trace_rates => div_19
#   truediv_20 => div_20
#   valid_5 => bitwise_and_19
#   valid_6 => bitwise_and_20
#   valid_7 => bitwise_and_21
# Graph fragment:
#   %cat_14 : Tensor "f64[64, 9, 53, 5][2400, 265, 5, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat_9 : Tensor "f64[64, 9, 53, 5][2400, 265, 5, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %bitwise_and_10 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_10]
#   %any_14 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_14]
#   %any_15 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_15]
#   %any_16 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=any_16]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %slice_8 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 2, 1, 53), kwargs = {})
#   %slice_7 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 2, 0, 52), kwargs = {})
#   %sub_37 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_8, %slice_7), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_89 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, 3), kwargs = {})
#   %div_19 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_37, %unsqueeze_89), kwargs = {})
#   %slice_10 : Tensor "f64[64, 9, 51, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_19, 2, 1, 52), kwargs = {})
#   %slice_9 : Tensor "f64[64, 9, 51, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_19, 2, 0, 51), kwargs = {})
#   %sub_39 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_10, %slice_9), kwargs = {})
#   %unsqueeze_90 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_91 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, 3), kwargs = {})
#   %div_20 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_39, %unsqueeze_91), kwargs = {})
#   %abs_23 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_20,), kwargs = {})
#   %sub_40 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (4.0, %abs_23), kwargs = {})
#   %logical_not_27 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_14,), kwargs = {})
#   %bitwise_and_19 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_10, %logical_not_27), kwargs = {})
#   %slice_4 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 2, 1, 53), kwargs = {})
#   %slice_3 : Tensor "f64[64, 9, 52, 5][2385, 265, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 2, 0, 52), kwargs = {})
#   %sub_27 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_4, %slice_3), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, 3), kwargs = {})
#   %div_13 : Tensor "f64[64, 9, 52, 5][2340, 260, 5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_27, %unsqueeze_63), kwargs = {})
#   %logical_not_29 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_15,), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_19, %logical_not_29), kwargs = {})
#   %slice_6 : Tensor "f64[64, 9, 51, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_13, 2, 1, 52), kwargs = {})
#   %slice_5 : Tensor "f64[64, 9, 51, 5][2340, 260, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_13, 2, 0, 51), kwargs = {})
#   %sub_28 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_6, %slice_5), kwargs = {})
#   %unsqueeze_64 : Tensor "f64[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_65 : Tensor "f64[64, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, 3), kwargs = {})
#   %div_14 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_28, %unsqueeze_65), kwargs = {})
#   %abs_15 : Tensor "f64[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_14,), kwargs = {})
#   %le_12 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_15, 4.00000001), kwargs = {})
#   %logical_not_30 : Tensor "b8[64, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_12,), kwargs = {})
#   %any_16 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_30, [-1, -2]), kwargs = {})
#   %logical_not_31 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_16,), kwargs = {})
#   %bitwise_and_21 : Tensor "b8[64, 9][9, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_20, %logical_not_31), kwargs = {})
#   return %sub_40,%any_16,%bitwise_and_21
triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17 = async_compile.triton('triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2880, 'r0_': 9400320}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
    r0_numel = 255
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 9)
    x1 = xindex // 9
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (10 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr2 + (10 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.load(in_ptr2 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.load(in_ptr2 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp30 = tl.load(in_ptr3 + (x3), xmask).to(tl.int1)
    tmp31 = tl.load(in_out_ptr0 + (x3), xmask).to(tl.int1)
    tmp34 = tl.load(in_ptr4 + (x3), xmask).to(tl.int1)
    tmp2 = tmp0 - tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tmp1 - tmp5
    tmp7 = (tmp6 / tmp3)
    tmp8 = tmp4 - tmp7
    tmp9 = (tmp8 / tmp3)
    tmp10 = tl_math.abs(tmp9)
    tmp11 = tl.full([1, 1], 4.0, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp15 = tmp13 - tmp14
    tmp16 = (tmp15 / tmp3)
    tmp18 = tmp14 - tmp17
    tmp19 = (tmp18 / tmp3)
    tmp20 = tmp16 - tmp19
    tmp21 = (tmp20 / tmp3)
    tmp22 = tl_math.abs(tmp21)
    tmp23 = tl.full([1, 1], 4.00000001, tl.float64)
    tmp24 = tmp22 <= tmp23
    tmp25 = tmp24 == 0
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp28 = tl.where(r0_mask & xmask, tmp26, False)
    tmp29 = triton_helpers.any(tmp28, 1)[:, None].to(tl.int1)
    tmp32 = tmp31 == 0
    tmp33 = tmp30 & tmp32
    tmp35 = tmp34 == 0
    tmp36 = tmp33 & tmp35
    tmp37 = tmp29 == 0
    tmp38 = tmp36 & tmp37
    tl.store(out_ptr0 + (r0_2 + 255*x3), tmp12, r0_mask & xmask)
    tl.store(in_out_ptr0 + (x3), tmp38, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ng/cngjvz6easyha4jfanmtogcsdbwudy7s23gtvss5gjy5lwlm6s57.py
# Topologically Sorted Source Nodes: [any_1, accepted, long, chosen], Original ATen: [aten.any, aten.bitwise_and, aten._to_copy, aten.argmax]
# Source node to ATen node mapping:
#   accepted => bitwise_and_22
#   any_1 => any_17
#   chosen => argmax
#   long => convert_element_type
# Graph fragment:
#   %bitwise_and_21 : Tensor "b8[64, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_21]
#   %arg13_1 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %any_17 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=any_17]
#   %any_17 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_21, -1), kwargs = {})
#   %bitwise_and_22 : Tensor "b8[64][1]cuda:0"[num_users=15] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %any_17), kwargs = {})
#   %convert_element_type : Tensor "i64[64, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and_21, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[64][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type, -1), kwargs = {})
#   return %any_17,%argmax,%bitwise_and_22
triton_per_fused__to_copy_any_argmax_bitwise_and_18 = async_compile.triton('triton_per_fused__to_copy_any_argmax_bitwise_and_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__to_copy_any_argmax_bitwise_and_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1216, 'r0_': 576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__to_copy_any_argmax_bitwise_and_18(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp11 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp1 = tmp0.to(tl.int64)
    tmp2 = (tmp1 != 0)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, False)
    tmp6 = triton_helpers.any(tmp5, 1)[:, None].to(tl.int1)
    tmp7 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, -9223372036854775808)
    tmp10 = tl.broadcast_to(rindex, tmp9.shape)
    tmp8_val, tmp8_idx = triton_helpers.max_with_first_index(tmp9, tmp10, 1)
    tmp8 = tmp8_idx[:, None]
    tmp12 = tmp11 & tmp6
    tl.store(in_out_ptr0 + (x0), tmp12, xmask)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/il/cil3jyxhvcejy7jblqi2s6wxryorkoqy5e23erg6jd73b6enzqln.py
# Topologically Sorted Source Nodes: [add_22, mul_22, mul_23, truediv_15, progress_next, mul_24, getitem_46, mul_25, prior_q, getitem_76, getitem_77, where_12], Original ATen: [aten.add, aten.mul, aten.div, aten.sub, aten.unsqueeze, aten.index, aten.where]
# Source node to ATen node mapping:
#   add_22 => add_22
#   getitem_46 => unsqueeze_66
#   getitem_76 => unsqueeze_105
#   getitem_77 => index_5
#   mul_22 => mul_28
#   mul_23 => mul_29
#   mul_24 => mul_30
#   mul_25 => mul_31
#   prior_q => add_23
#   progress_next => sub_29
#   truediv_15 => div_15
#   where_12 => where_12
# Graph fragment:
#   %arg18_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg16_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %minimum_4 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=minimum_4]
#   %arg15_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg17_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg17_1]
#   %bitwise_and_22 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_22]
#   %arg20_1 : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=argmax]
#   %add_5 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %add_22 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%minimum_4, 1), kwargs = {})
#   %mul_28 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%minimum_4, %add_22), kwargs = {})
#   %mul_29 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, 2), kwargs = {})
#   %div_15 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_28, %mul_29), kwargs = {})
#   %sub_29 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_4, %div_15), kwargs = {})
#   %mul_30 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg16_1, %sub_29), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_30, 1), kwargs = {})
#   %mul_31 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_66, %arg17_1), kwargs = {})
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mul_31), kwargs = {})
#   %unsqueeze_105 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index_5 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_5, [%arg20_1, %argmax]), kwargs = {})
#   %where_12 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_105, %index_5, %arg17_1), kwargs = {})
#   return %add_23,%where_12
triton_poi_fused_add_div_index_mul_sub_unsqueeze_where_19 = async_compile.triton('triton_poi_fused_add_div_index_mul_sub_unsqueeze_where_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'in_ptr7': '*i64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_index_mul_sub_unsqueeze_where_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 11840}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_index_mul_sub_unsqueeze_where_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp15 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp16 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr7 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.full([1], 1.0, tl.float64)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 * tmp4
    tmp7 = tl.full([1], 2.0, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = (tmp5 / tmp8)
    tmp10 = tmp2 - tmp9
    tmp11 = tmp1 * tmp10
    tmp13 = tmp11 * tmp12
    tmp14 = tmp0 + tmp13
    tmp17 = (tl.full([XBLOCK], 64, tl.int32)).to(tl.int32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp16 < 0
    tmp20 = tl.where(tmp19, tmp18, tmp16)
    tl.device_assert(((0 <= tmp20) & (tmp20 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp20 < 64")
    tmp23 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp24 = tmp22 + tmp23
    tmp25 = tmp22 < 0
    tmp26 = tl.where(tmp25, tmp24, tmp22)
    tl.device_assert(((0 <= tmp26) & (tmp26 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp26 < 9")
    tmp28 = tl.load(in_ptr8 + (x0 + 3*tmp26 + 27*tmp20), xmask)
    tmp29 = tl.where(tmp15, tmp28, tmp12)
    tl.store(out_ptr0 + (x2), tmp14, xmask)
    tl.store(out_ptr1 + (x2), tmp29, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jq/cjqfsrkkgcamltc7rouhcvmxfjhzs4nud4cmuthqmmky3kig3n5y.py
# Topologically Sorted Source Nodes: [s_2, getitem_47, cos_4, sin_4], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_4 => cos_4
#   getitem_47 => select_16
#   s_2 => cat_10, full_default_7, unsqueeze_68, unsqueeze_69
#   sin_4 => sin_4
# Graph fragment:
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=add_23]
#   %full_default_7 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_16 : Tensor "f64[64][3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_23, 1, 1), kwargs = {})
#   %cos_4 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_16,), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_4, 1), kwargs = {})
#   %sin_4 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_16,), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_4, 1), kwargs = {})
#   %cat_10 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_7, %unsqueeze_68, %unsqueeze_69], -1), kwargs = {})
#   return %cat_10
triton_poi_fused_cos_select_sin_stack_20 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_20(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (1 + 3*x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (1 + 3*x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lz/clzkjra52hbtchma66igdwdctnf5nklux423ggh2pq5w7a54tjto.py
# Topologically Sorted Source Nodes: [t_3, getitem_48, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_5 => cos_5
#   getitem_48 => select_17
#   sin_5 => sin_5
#   t_3 => cat_11, full_default_8, unsqueeze_71, unsqueeze_72
# Graph fragment:
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=add_23]
#   %full_default_8 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_17 : Tensor "f64[64][3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_23, 1, 2), kwargs = {})
#   %cos_5 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_17,), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_5, 1), kwargs = {})
#   %sin_5 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_17,), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_5, 1), kwargs = {})
#   %cat_11 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_8, %unsqueeze_71, %unsqueeze_72], -1), kwargs = {})
#   return %cat_11
triton_poi_fused_cos_select_sin_stack_21 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_21(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp10 = tmp4 >= tmp5
    tmp11 = tl.full([1], 2, tl.int64)
    tmp12 = tmp4 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.load(in_ptr0 + (2 + 3*x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (2 + 3*x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/as/casecxheqahxfglz7iwdb7iua2jugyhrb7so44hd7sov4v6s2aks.py
# Topologically Sorted Source Nodes: [einsum_2, unbind_2, sub_28, radius_2, ratio_3, phi_2, clamp_5, angle_2, sub_29, roots_4, add_24, add_25, remainder_2, roots_5], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_24 => add_24
#   add_25 => add_25
#   angle_2 => acos_2
#   clamp_5 => clamp_max_6, clamp_min_15
#   einsum_2 => permute_26, view_23, view_24
#   phi_2 => atan2_2
#   radius_2 => hypot_2
#   ratio_3 => div_16
#   remainder_2 => remainder_2
#   roots_4 => cat_12, unsqueeze_78, unsqueeze_79
#   roots_5 => sub_32
#   sub_28 => sub_30
#   sub_29 => sub_31
#   unbind_2 => unbind_2
# Graph fragment:
#   %bmm_5 : Tensor "f64[64, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %view_23 : Tensor "f64[64, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [64, 3, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "f64[64, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 1, 3, 2]), kwargs = {})
#   %view_24 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [64, 3]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_24, -1), kwargs = {})
#   %sub_30 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_6), kwargs = {})
#   %hypot_2 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_7, %getitem_8), kwargs = {})
#   %div_16 : Tensor "f64[64][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_30, %hypot_2), kwargs = {})
#   %atan2_2 : Tensor "f64[64][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_8, %getitem_7), kwargs = {})
#   %clamp_min_15 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_16, -1), kwargs = {})
#   %clamp_max_6 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_15, 1), kwargs = {})
#   %acos_2 : Tensor "f64[64][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_6,), kwargs = {})
#   %sub_31 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2_2, %acos_2), kwargs = {})
#   %unsqueeze_78 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_31, 1), kwargs = {})
#   %add_24 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2_2, %acos_2), kwargs = {})
#   %unsqueeze_79 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, 1), kwargs = {})
#   %cat_12 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_78, %unsqueeze_79], -1), kwargs = {})
#   %add_25 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_12, 3.141592653589793), kwargs = {})
#   %remainder_2 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_25, 6.283185307179586), kwargs = {})
#   %sub_32 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder_2, 3.141592653589793), kwargs = {})
#   return %sub_32
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_22 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2048}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_22(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr0 + (1 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 0.795, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp13 = libdevice.hypot(tmp8, tmp7)
    tmp14 = (tmp12 / tmp13)
    tmp15 = tl.full([1], -1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.minimum(tmp16, tmp17, tl.PropagateNan.ALL)
    tmp19 = libdevice.acos(tmp18)
    tmp20 = tmp9 - tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr0 + (2 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = libdevice.atan2(tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 0.795, tl.float64)
    tmp31 = tmp30 - tmp29
    tmp32 = libdevice.hypot(tmp27, tmp26)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tl.full([1], -1.0, tl.float64)
    tmp35 = tl.maximum(tmp33, tmp34, tl.PropagateNan.ALL)
    tmp36 = tl.full([1], 1.0, tl.float64)
    tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
    tmp38 = libdevice.acos(tmp37)
    tmp39 = tmp28 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tmp43 = tl.full([1], 3.141592653589793, tl.float64)
    tmp44 = tmp42 + tmp43
    tmp45 = tl.full([1], 6.283185307179586, tl.float64)
    tmp46 = (tmp44 % tmp45)
    tmp47 = tl.full([1], 0, tl.int32)
    tmp48 = tmp46 != tmp47
    tmp49 = (libdevice.signbit(tmp46) != 0) if (tmp46).dtype is tl.float32 or (tmp46).dtype is tl.float64 else tmp46 < 0
    tmp50 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp51 = tmp49 != tmp50
    tmp52 = tmp48 & tmp51
    tmp53 = tmp46 + tmp45
    tmp54 = tl.where(tmp52, tmp53, tmp46)
    tmp55 = tmp54 - tmp43
    tl.store(out_ptr0 + (x2), tmp55, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/2e/c2ejq76bazwq3am5jvrf7kn5xyzjonk2b4z3ofkz7bkoh6gg3yhk.py
# Topologically Sorted Source Nodes: [clamp_min, h, abs_12, admissible_2, getitem_55, q_2, getitem_56, getitem_52, getitem_53, getitem_54, e_2, getitem_57, sub_33, prior_rates, sub_34, prior_accel], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.abs, aten.le, aten.select, aten.stack, aten.where, aten.sub, aten.div]
# Source node to ATen node mapping:
#   abs_12 => abs_16
#   admissible_2 => le_13
#   clamp_min => clamp_min
#   e_2 => where_2
#   getitem_52 => select_18
#   getitem_53 => select_19
#   getitem_54 => select_20
#   getitem_55 => select_21
#   getitem_56 => select_22
#   getitem_57 => select_23
#   h => unsqueeze
#   prior_accel => div_18
#   prior_rates => div_17
#   q_2 => cat_13, full_default_9, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83
#   sub_33 => sub_35
#   sub_34 => sub_36
# Graph fragment:
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=add_23]
#   %sub_32 : Tensor "f64[64, 2][2, 1]cuda:0" = PlaceHolder[target=sub_32]
#   %cat_13 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg11_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %div_17 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=div_17]
#   %arg1_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %clamp_min : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=21] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %abs_16 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_32,), kwargs = {})
#   %le_13 : Tensor "b8[64, 2][2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_16, 1.5707963257948965), kwargs = {})
#   %select_21 : Tensor "f64[64][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_23, 1, 0), kwargs = {})
#   %unsqueeze_80 : Tensor "f64[64, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_21, 1), kwargs = {})
#   %select_22 : Tensor "f64[64][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_23, 1, 1), kwargs = {})
#   %unsqueeze_81 : Tensor "f64[64, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_22, 1), kwargs = {})
#   %select_18 : Tensor "b8[64][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le_13, 1, 0), kwargs = {})
#   %select_19 : Tensor "f64[64][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_32, 1, 0), kwargs = {})
#   %select_20 : Tensor "f64[64][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_32, 1, 1), kwargs = {})
#   %where_2 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_18, %select_19, %select_20), kwargs = {})
#   %unsqueeze_82 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_2, 1), kwargs = {})
#   %select_23 : Tensor "f64[64][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_23, 1, 2), kwargs = {})
#   %unsqueeze_83 : Tensor "f64[64, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_23, 1), kwargs = {})
#   %full_default_9 : Tensor "f64[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([64, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_13 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_80, %unsqueeze_81, %unsqueeze_82, %unsqueeze_83, %full_default_9], -1), kwargs = {})
#   %sub_35 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_13, %arg11_1), kwargs = {})
#   %div_17 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_35, %unsqueeze), kwargs = {})
#   %sub_36 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_17, %arg1_1), kwargs = {})
#   %div_18 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_36, %unsqueeze), kwargs = {})
#   return %cat_13,%div_17,%div_18
triton_poi_fused_abs_clamp_min_div_le_select_stack_sub_unsqueeze_where_23 = async_compile.triton('triton_poi_fused_abs_clamp_min_div_le_select_stack_sub_unsqueeze_where_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_clamp_min_div_le_select_stack_sub_unsqueeze_where_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 20992}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_clamp_min_div_le_select_stack_sub_unsqueeze_where_23(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 320
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x2 = xindex
    tmp40 = tl.load(in_ptr2 + (x2), xmask)
    tmp42 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr4 + (x2), xmask)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 2, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (1 + 3*x1), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr1 + (2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl_math.abs(tmp17)
    tmp19 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp20 = tmp18 <= tmp19
    tmp21 = tl.load(in_ptr1 + (1 + 2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp20, tmp17, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp16, tmp22, tmp23)
    tmp25 = tmp4 >= tmp14
    tmp26 = tl.full([1], 4, tl.int64)
    tmp27 = tmp4 < tmp26
    tmp28 = tmp25 & tmp27
    tmp29 = tl.load(in_ptr0 + (2 + 3*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp0 >= tmp26
    tmp31 = tl.full([1], 5, tl.int64)
    tmp32 = tmp0 < tmp31
    tmp33 = tl.full([1], 0.0, tl.float64)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp30, tmp33, tmp34)
    tmp36 = tl.where(tmp28, tmp29, tmp35)
    tmp37 = tl.where(tmp16, tmp24, tmp36)
    tmp38 = tl.where(tmp11, tmp12, tmp37)
    tmp39 = tl.where(tmp6, tmp7, tmp38)
    tmp41 = tmp39 - tmp40
    tmp43 = (tmp41 / tmp42)
    tmp45 = tmp43 - tmp44
    tmp46 = (tmp45 / tmp42)
    tl.store(out_ptr0 + (x2), tmp39, xmask)
    tl.store(out_ptr1 + (x2), tmp43, xmask)
    tl.store(out_ptr2 + (x2), tmp46, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/so/csobjzmppegeqc4m7xihncjfcugk5nlgb2rrkraoxdxphfebnyq3.py
# Topologically Sorted Source Nodes: [einsum_2, unbind_2, invert, and__25, and__26, isfinite_4, all_17, sub_31, ge_6, all_18, and__17, add_26, le_14, all_19, and__18, sub_28, radius_2, ratio_3, isfinite_5, and__19, abs_13, le_15, and__20, abs_12, admissible_2, sum_3, eq_2, and__21, elbow_2, ge_7, and__22, sub_32, ge_8, all_20, and__23, add_27, le_16, all_21, valid_8, use_brake, abs_14, le_17, all_22, use_brake_1, abs_15, le_18, all_23, use_brake_2, or_, invert_1, and__28, getitem_78, where_13, where_14, where_16, where_15, ior, sub_37, abs_18, gt, any_2, ne, or__1, and__29, projected, or__3, invert_2, and__30], Original ATen: [aten.view, aten.permute, aten.unbind, aten.bitwise_not, aten.bitwise_and, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.add, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten.bitwise_or, aten.index, aten.where, aten.scalar_tensor, aten.gt, aten.any, aten.copy_]
# Source node to ATen node mapping:
#   abs_12 => abs_16
#   abs_13 => abs_19
#   abs_14 => abs_20
#   abs_15 => abs_21
#   abs_18 => abs_24
#   add_26 => add_26
#   add_27 => add_27
#   admissible_2 => le_13
#   all_17 => any_18, logical_not_32, logical_not_33
#   all_18 => any_19, logical_not_34, logical_not_35
#   all_19 => any_20, logical_not_36, logical_not_37
#   all_20 => any_21, logical_not_38, logical_not_39
#   all_21 => any_22, logical_not_40, logical_not_41
#   all_22 => any_23, logical_not_42, logical_not_43
#   all_23 => any_24, logical_not_44, logical_not_45
#   and__17 => bitwise_and_23
#   and__18 => bitwise_and_24
#   and__19 => bitwise_and_25
#   and__20 => bitwise_and_26
#   and__21 => bitwise_and_27
#   and__22 => bitwise_and_28
#   and__23 => bitwise_and_29
#   and__25 => bitwise_and_31
#   and__26 => bitwise_and_32
#   and__28 => bitwise_and_36
#   and__29 => bitwise_and_37
#   and__30 => bitwise_and_38
#   any_2 => any_25
#   einsum_2 => permute_26, view_23, view_24
#   elbow_2 => mul_32, sum_5
#   eq_2 => eq_8
#   ge_6 => ge_6
#   ge_7 => ge_7
#   ge_8 => ge_8
#   getitem_78 => index_6
#   gt => gt
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   invert_2 => bitwise_not_2
#   ior => bitwise_or_1
#   isfinite_4 => abs_17, eq_6, mul_33, ne_4
#   isfinite_5 => abs_18, eq_7, mul_34, ne_5
#   le_14 => le_14
#   le_15 => le_15
#   le_16 => le_16
#   le_17 => le_17
#   le_18 => le_18
#   ne => ne_6
#   or_ => bitwise_or
#   or__1 => bitwise_or_2
#   or__3 => bitwise_or_4
#   projected => bitwise_or_3
#   radius_2 => hypot_2
#   ratio_3 => div_16
#   sub_28 => sub_30
#   sub_31 => sub_33
#   sub_32 => sub_34
#   sub_37 => sub_41
#   sum_3 => sum_6
#   unbind_2 => unbind_2
#   use_brake => bitwise_and_33
#   use_brake_1 => bitwise_and_34
#   use_brake_2 => bitwise_and_35
#   valid_8 => bitwise_and_30
#   where_13 => where_13
#   where_14 => where_14
#   where_15 => where_15
#   where_16 => full_default_10, where_16
# Graph fragment:
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=add_23]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %bitwise_and_23 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_23]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bmm_5 : Tensor "f64[64, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %bitwise_and_25 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_25]
#   %sub_32 : Tensor "f64[64, 2][2, 1]cuda:0" = PlaceHolder[target=sub_32]
#   %cat_10 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_13 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %div_17 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=div_17]
#   %div_18 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=div_18]
#   %arg13_1 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %bitwise_and_22 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_22]
#   %copy_ : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=copy_]
#   %bitwise_and_28 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_28]
#   %any_21 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=any_21]
#   %any_22 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=any_22]
#   %any_23 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=any_23]
#   %any_24 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=any_24]
#   %bitwise_and_35 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_35]
#   %minimum_4 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=minimum_4]
#   %arg14_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg20_1 : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=argmax]
#   %clamp_max_4 : Tensor "f64[64, 9][9, 1]cuda:0" = PlaceHolder[target=clamp_max_4]
#   %arg15_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %clamp_max_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %div_4 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=div_4]
#   %arg0_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg16_1 : Tensor "f64[64][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %bitwise_or_1 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_or_1]
#   %view_23 : Tensor "f64[64, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [64, 3, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "f64[64, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 1, 3, 2]), kwargs = {})
#   %view_24 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [64, 3]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_24, -1), kwargs = {})
#   %bitwise_not : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_22,), kwargs = {})
#   %bitwise_and_31 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %bitwise_not), kwargs = {})
#   %bitwise_and_32 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %arg19_1), kwargs = {})
#   %eq_6 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_23, %add_23), kwargs = {})
#   %abs_17 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_23,), kwargs = {})
#   %ne_4 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_17, inf), kwargs = {})
#   %mul_33 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_6, %ne_4), kwargs = {})
#   %logical_not_32 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_33,), kwargs = {})
#   %any_18 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_32, -1), kwargs = {})
#   %logical_not_33 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_18,), kwargs = {})
#   %sub_33 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge_6 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_23, %sub_33), kwargs = {})
#   %logical_not_34 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_6,), kwargs = {})
#   %any_19 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_34, -1), kwargs = {})
#   %logical_not_35 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_19,), kwargs = {})
#   %bitwise_and_23 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_33, %logical_not_35), kwargs = {})
#   %add_26 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_14 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_23, %add_26), kwargs = {})
#   %logical_not_36 : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_14,), kwargs = {})
#   %any_20 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_36, -1), kwargs = {})
#   %logical_not_37 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_20,), kwargs = {})
#   %bitwise_and_24 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_23, %logical_not_37), kwargs = {})
#   %sub_30 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_6), kwargs = {})
#   %hypot_2 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_7, %getitem_8), kwargs = {})
#   %div_16 : Tensor "f64[64][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_30, %hypot_2), kwargs = {})
#   %eq_7 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_16, %div_16), kwargs = {})
#   %abs_18 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_16,), kwargs = {})
#   %ne_5 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_18, inf), kwargs = {})
#   %mul_34 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_7, %ne_5), kwargs = {})
#   %bitwise_and_25 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_24, %mul_34), kwargs = {})
#   %abs_19 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_16,), kwargs = {})
#   %le_15 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_19, 1), kwargs = {})
#   %bitwise_and_26 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_25, %le_15), kwargs = {})
#   %abs_16 : Tensor "f64[64, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_32,), kwargs = {})
#   %le_13 : Tensor "b8[64, 2][2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_16, 1.5707963257948965), kwargs = {})
#   %sum_6 : Tensor "i64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le_13, [-1]), kwargs = {})
#   %eq_8 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_6, 1), kwargs = {})
#   %bitwise_and_27 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_26, %eq_8), kwargs = {})
#   %mul_32 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_10, %arg8_1), kwargs = {})
#   %sum_5 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_32, [1]), kwargs = {})
#   %ge_7 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_5, 0.7949999999), kwargs = {})
#   %bitwise_and_28 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_27, %ge_7), kwargs = {})
#   %sub_34 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_8 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_13, %sub_34), kwargs = {})
#   %logical_not_38 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_8,), kwargs = {})
#   %any_21 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_38, -1), kwargs = {})
#   %logical_not_39 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_21,), kwargs = {})
#   %bitwise_and_29 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_28, %logical_not_39), kwargs = {})
#   %add_27 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_16 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_13, %add_27), kwargs = {})
#   %logical_not_40 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_16,), kwargs = {})
#   %any_22 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_40, -1), kwargs = {})
#   %logical_not_41 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_22,), kwargs = {})
#   %bitwise_and_30 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_29, %logical_not_41), kwargs = {})
#   %bitwise_and_33 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_32, %bitwise_and_30), kwargs = {})
#   %abs_20 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_17,), kwargs = {})
#   %le_17 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_20, 2.000000001), kwargs = {})
#   %logical_not_42 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_17,), kwargs = {})
#   %any_23 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_42, -1), kwargs = {})
#   %logical_not_43 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_23,), kwargs = {})
#   %bitwise_and_34 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_33, %logical_not_43), kwargs = {})
#   %abs_21 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_18,), kwargs = {})
#   %le_18 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_21, 4.00000001), kwargs = {})
#   %logical_not_44 : Tensor "b8[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_18,), kwargs = {})
#   %any_24 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_44, -1), kwargs = {})
#   %logical_not_45 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_24,), kwargs = {})
#   %bitwise_and_35 : Tensor "b8[64][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_34, %logical_not_45), kwargs = {})
#   %bitwise_or : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_22, %bitwise_and_35), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or,), kwargs = {})
#   %bitwise_and_36 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %bitwise_not_1), kwargs = {})
#   %index_6 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%clamp_max_4, [%arg20_1, %argmax]), kwargs = {})
#   %where_13 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_22, %index_6, %arg15_1), kwargs = {})
#   %where_14 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_22, %arg0_1, %arg16_1), kwargs = {})
#   %full_default_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_15 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_35, %minimum_4, %arg14_1), kwargs = {})
#   %where_16 : Tensor "f64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_22, %full_default_10, %where_15), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%arg19_1, %bitwise_and_22), kwargs = {})
#   %sub_41 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %div_4), kwargs = {})
#   %abs_24 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_41,), kwargs = {})
#   %gt : Tensor "b8[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_24, 1e-09), kwargs = {})
#   %any_25 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%gt, -1), kwargs = {})
#   %ne_6 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%argmax, 0), kwargs = {})
#   %bitwise_or_2 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%any_25, %ne_6), kwargs = {})
#   %bitwise_and_37 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_22, %bitwise_or_2), kwargs = {})
#   %bitwise_or_3 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_37, %bitwise_and_35), kwargs = {})
#   %bitwise_or_4 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_22, %bitwise_and_35), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_4,), kwargs = {})
#   %bitwise_and_38 : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %bitwise_not_2), kwargs = {})
#   %copy_ : Tensor "b8[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy_.default](args = (%arg19_1, %bitwise_or_1), kwargs = {})
#   return %bitwise_and_23,%bitwise_and_25,%bitwise_and_28,%any_21,%any_22,%any_23,%any_24,%bitwise_and_35,%bitwise_and_36,%bitwise_and_38,%where_16,%where_13,%bitwise_or_3,%bitwise_or_1,%where_14,%buf97
triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_copy__div_eq_ge_gt_hypot_index_le_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_view_where_24 = async_compile.triton('triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_copy__div_eq_ge_gt_hypot_index_le_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_view_where_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*i1', 'in_ptr13': '*i1', 'in_ptr14': '*i1', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*i64', 'in_ptr18': '*i64', 'in_ptr19': '*fp64', 'in_ptr20': '*fp64', 'in_ptr21': '*fp64', 'in_ptr22': '*fp64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'out_ptr4': '*i1', 'out_ptr5': '*i1', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*i1', 'out_ptr10': '*fp64', 'out_ptr11': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_copy__div_eq_ge_gt_hypot_index_le_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_view_where_24', 'mutated_arg_names': ['in_out_ptr0', 'in_ptr14', 'out_ptr11'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 61, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7552}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_copy__div_eq_ge_gt_hypot_index_le_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_view_where_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr10, out_ptr11, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (0))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp36 = tl.load(in_ptr1 + (1))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp44 = tl.load(in_ptr1 + (2))
    tmp45 = tl.broadcast_to(tmp44, [XBLOCK])
    tmp54 = tl.load(in_ptr2 + (0))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp61 = tl.load(in_ptr2 + (1))
    tmp62 = tl.broadcast_to(tmp61, [XBLOCK])
    tmp69 = tl.load(in_ptr2 + (2))
    tmp70 = tl.broadcast_to(tmp69, [XBLOCK])
    tmp79 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr4 + (2*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr4 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp107 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp108 = tl.load(in_ptr6 + (0))
    tmp109 = tl.broadcast_to(tmp108, [XBLOCK])
    tmp111 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp112 = tl.load(in_ptr6 + (1))
    tmp113 = tl.broadcast_to(tmp112, [XBLOCK])
    tmp116 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr6 + (2))
    tmp118 = tl.broadcast_to(tmp117, [XBLOCK])
    tmp124 = tl.load(in_ptr7 + (5*x0), xmask, eviction_policy='evict_last')
    tmp125 = tl.load(in_ptr8 + (0))
    tmp126 = tl.broadcast_to(tmp125, [XBLOCK])
    tmp133 = tl.load(in_ptr7 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp134 = tl.load(in_ptr8 + (1))
    tmp135 = tl.broadcast_to(tmp134, [XBLOCK])
    tmp142 = tl.load(in_ptr7 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp143 = tl.load(in_ptr8 + (2))
    tmp144 = tl.broadcast_to(tmp143, [XBLOCK])
    tmp151 = tl.load(in_ptr7 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp152 = tl.load(in_ptr8 + (3))
    tmp153 = tl.broadcast_to(tmp152, [XBLOCK])
    tmp160 = tl.load(in_ptr7 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp161 = tl.load(in_ptr8 + (4))
    tmp162 = tl.broadcast_to(tmp161, [XBLOCK])
    tmp169 = tl.load(in_ptr9 + (0))
    tmp170 = tl.broadcast_to(tmp169, [XBLOCK])
    tmp176 = tl.load(in_ptr9 + (1))
    tmp177 = tl.broadcast_to(tmp176, [XBLOCK])
    tmp184 = tl.load(in_ptr9 + (2))
    tmp185 = tl.broadcast_to(tmp184, [XBLOCK])
    tmp192 = tl.load(in_ptr9 + (3))
    tmp193 = tl.broadcast_to(tmp192, [XBLOCK])
    tmp200 = tl.load(in_ptr9 + (4))
    tmp201 = tl.broadcast_to(tmp200, [XBLOCK])
    tmp208 = tl.load(in_ptr10 + (5*x0), xmask, eviction_policy='evict_last')
    tmp215 = tl.load(in_ptr10 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp222 = tl.load(in_ptr10 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp229 = tl.load(in_ptr10 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp236 = tl.load(in_ptr10 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp243 = tl.load(in_ptr11 + (5*x0), xmask, eviction_policy='evict_last')
    tmp250 = tl.load(in_ptr11 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp257 = tl.load(in_ptr11 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp264 = tl.load(in_ptr11 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp271 = tl.load(in_ptr11 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp278 = tl.load(in_ptr12 + (x0), xmask).to(tl.int1)
    tmp279 = tl.load(in_ptr13 + (x0), xmask).to(tl.int1)
    tmp282 = tl.load(in_ptr14 + (x0), xmask).to(tl.int1)
    tmp296 = tl.load(in_ptr15 + (x0), xmask)
    tmp297 = tl.load(in_ptr16 + (x0), xmask)
    tmp301 = tl.load(in_ptr17 + (x0), xmask)
    tmp307 = tl.load(in_ptr18 + (x0), xmask)
    tmp314 = tl.load(in_ptr20 + (x0), xmask)
    tmp316 = tl.load(in_ptr21 + (3*x0), xmask, eviction_policy='evict_last')
    tmp317 = tl.load(in_ptr22 + (3*x0), xmask, eviction_policy='evict_last')
    tmp323 = tl.load(in_ptr21 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp324 = tl.load(in_ptr22 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp331 = tl.load(in_ptr21 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp332 = tl.load(in_ptr22 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp345 = tl.load(in_ptr23 + (x0), xmask)
    tmp346 = tl.load(in_ptr24 + (x0), xmask)
    tmp1 = tmp0 == tmp0
    tmp2 = tl_math.abs(tmp0)
    tmp3 = tl.full([1], float("inf"), tl.float64)
    tmp4 = tmp2 != tmp3
    tmp5 = tmp1 & tmp4
    tmp6 = tmp5 == 0
    tmp7 = tmp6.to(tl.int64)
    tmp8 = (tmp7 != 0)
    tmp10 = tmp9 == tmp9
    tmp11 = tl_math.abs(tmp9)
    tmp12 = tmp11 != tmp3
    tmp13 = tmp10 & tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp8 | tmp16
    tmp19 = tmp18 == tmp18
    tmp20 = tl_math.abs(tmp18)
    tmp21 = tmp20 != tmp3
    tmp22 = tmp19 & tmp21
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp26 = tmp17 | tmp25
    tmp27 = tmp26 == 0
    tmp30 = tl.full([1], 1e-10, tl.float64)
    tmp31 = tmp29 - tmp30
    tmp32 = tmp0 >= tmp31
    tmp33 = tmp32 == 0
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp38 = tmp37 - tmp30
    tmp39 = tmp9 >= tmp38
    tmp40 = tmp39 == 0
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp35 | tmp42
    tmp46 = tmp45 - tmp30
    tmp47 = tmp18 >= tmp46
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp43 | tmp50
    tmp52 = tmp51 == 0
    tmp53 = tmp27 & tmp52
    tmp56 = tmp55 + tmp30
    tmp57 = tmp0 <= tmp56
    tmp58 = tmp57 == 0
    tmp59 = tmp58.to(tl.int64)
    tmp60 = (tmp59 != 0)
    tmp63 = tmp62 + tmp30
    tmp64 = tmp9 <= tmp63
    tmp65 = tmp64 == 0
    tmp66 = tmp65.to(tl.int64)
    tmp67 = (tmp66 != 0)
    tmp68 = tmp60 | tmp67
    tmp71 = tmp70 + tmp30
    tmp72 = tmp18 <= tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp73.to(tl.int64)
    tmp75 = (tmp74 != 0)
    tmp76 = tmp68 | tmp75
    tmp77 = tmp76 == 0
    tmp78 = tmp53 & tmp77
    tmp80 = tl.full([1], 0.795, tl.float64)
    tmp81 = tmp80 - tmp79
    tmp84 = libdevice.hypot(tmp82, tmp83)
    tmp85 = (tmp81 / tmp84)
    tmp86 = tmp85 == tmp85
    tmp87 = tl_math.abs(tmp85)
    tmp88 = tmp87 != tmp3
    tmp89 = tmp86 & tmp88
    tmp90 = tmp78 & tmp89
    tmp91 = tl.full([1], 1.0, tl.float64)
    tmp92 = tmp87 <= tmp91
    tmp93 = tmp90 & tmp92
    tmp95 = tl_math.abs(tmp94)
    tmp96 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp97 = tmp95 <= tmp96
    tmp98 = tmp97.to(tl.int64)
    tmp100 = tl_math.abs(tmp99)
    tmp101 = tmp100 <= tmp96
    tmp102 = tmp101.to(tl.int64)
    tmp103 = tmp98 + tmp102
    tmp104 = tl.full([1], 1, tl.int64)
    tmp105 = tmp103 == tmp104
    tmp106 = tmp93 & tmp105
    tmp110 = tmp107 * tmp109
    tmp114 = tmp111 * tmp113
    tmp115 = tmp110 + tmp114
    tmp119 = tmp116 * tmp118
    tmp120 = tmp115 + tmp119
    tmp121 = tl.full([1], 0.7949999999, tl.float64)
    tmp122 = tmp120 >= tmp121
    tmp123 = tmp106 & tmp122
    tmp127 = tl.full([1], 1e-09, tl.float64)
    tmp128 = tmp126 - tmp127
    tmp129 = tmp124 >= tmp128
    tmp130 = tmp129 == 0
    tmp131 = tmp130.to(tl.int64)
    tmp132 = (tmp131 != 0)
    tmp136 = tmp135 - tmp127
    tmp137 = tmp133 >= tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp138.to(tl.int64)
    tmp140 = (tmp139 != 0)
    tmp141 = tmp132 | tmp140
    tmp145 = tmp144 - tmp127
    tmp146 = tmp142 >= tmp145
    tmp147 = tmp146 == 0
    tmp148 = tmp147.to(tl.int64)
    tmp149 = (tmp148 != 0)
    tmp150 = tmp141 | tmp149
    tmp154 = tmp153 - tmp127
    tmp155 = tmp151 >= tmp154
    tmp156 = tmp155 == 0
    tmp157 = tmp156.to(tl.int64)
    tmp158 = (tmp157 != 0)
    tmp159 = tmp150 | tmp158
    tmp163 = tmp162 - tmp127
    tmp164 = tmp160 >= tmp163
    tmp165 = tmp164 == 0
    tmp166 = tmp165.to(tl.int64)
    tmp167 = (tmp166 != 0)
    tmp168 = tmp159 | tmp167
    tmp171 = tmp170 + tmp127
    tmp172 = tmp124 <= tmp171
    tmp173 = tmp172 == 0
    tmp174 = tmp173.to(tl.int64)
    tmp175 = (tmp174 != 0)
    tmp178 = tmp177 + tmp127
    tmp179 = tmp133 <= tmp178
    tmp180 = tmp179 == 0
    tmp181 = tmp180.to(tl.int64)
    tmp182 = (tmp181 != 0)
    tmp183 = tmp175 | tmp182
    tmp186 = tmp185 + tmp127
    tmp187 = tmp142 <= tmp186
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp183 | tmp190
    tmp194 = tmp193 + tmp127
    tmp195 = tmp151 <= tmp194
    tmp196 = tmp195 == 0
    tmp197 = tmp196.to(tl.int64)
    tmp198 = (tmp197 != 0)
    tmp199 = tmp191 | tmp198
    tmp202 = tmp201 + tmp127
    tmp203 = tmp160 <= tmp202
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp199 | tmp206
    tmp209 = tl_math.abs(tmp208)
    tmp210 = tl.full([1], 2.000000001, tl.float64)
    tmp211 = tmp209 <= tmp210
    tmp212 = tmp211 == 0
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp216 = tl_math.abs(tmp215)
    tmp217 = tmp216 <= tmp210
    tmp218 = tmp217 == 0
    tmp219 = tmp218.to(tl.int64)
    tmp220 = (tmp219 != 0)
    tmp221 = tmp214 | tmp220
    tmp223 = tl_math.abs(tmp222)
    tmp224 = tmp223 <= tmp210
    tmp225 = tmp224 == 0
    tmp226 = tmp225.to(tl.int64)
    tmp227 = (tmp226 != 0)
    tmp228 = tmp221 | tmp227
    tmp230 = tl_math.abs(tmp229)
    tmp231 = tmp230 <= tmp210
    tmp232 = tmp231 == 0
    tmp233 = tmp232.to(tl.int64)
    tmp234 = (tmp233 != 0)
    tmp235 = tmp228 | tmp234
    tmp237 = tl_math.abs(tmp236)
    tmp238 = tmp237 <= tmp210
    tmp239 = tmp238 == 0
    tmp240 = tmp239.to(tl.int64)
    tmp241 = (tmp240 != 0)
    tmp242 = tmp235 | tmp241
    tmp244 = tl_math.abs(tmp243)
    tmp245 = tl.full([1], 4.00000001, tl.float64)
    tmp246 = tmp244 <= tmp245
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp251 = tl_math.abs(tmp250)
    tmp252 = tmp251 <= tmp245
    tmp253 = tmp252 == 0
    tmp254 = tmp253.to(tl.int64)
    tmp255 = (tmp254 != 0)
    tmp256 = tmp249 | tmp255
    tmp258 = tl_math.abs(tmp257)
    tmp259 = tmp258 <= tmp245
    tmp260 = tmp259 == 0
    tmp261 = tmp260.to(tl.int64)
    tmp262 = (tmp261 != 0)
    tmp263 = tmp256 | tmp262
    tmp265 = tl_math.abs(tmp264)
    tmp266 = tmp265 <= tmp245
    tmp267 = tmp266 == 0
    tmp268 = tmp267.to(tl.int64)
    tmp269 = (tmp268 != 0)
    tmp270 = tmp263 | tmp269
    tmp272 = tl_math.abs(tmp271)
    tmp273 = tmp272 <= tmp245
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp277 = tmp270 | tmp276
    tmp280 = tmp279 == 0
    tmp281 = tmp278 & tmp280
    tmp283 = tmp281 & tmp282
    tmp284 = tmp168 == 0
    tmp285 = tmp123 & tmp284
    tmp286 = tmp207 == 0
    tmp287 = tmp285 & tmp286
    tmp288 = tmp283 & tmp287
    tmp289 = tmp242 == 0
    tmp290 = tmp288 & tmp289
    tmp291 = tmp277 == 0
    tmp292 = tmp290 & tmp291
    tmp293 = tmp279 | tmp292
    tmp294 = tmp293 == 0
    tmp295 = tmp278 & tmp294
    tmp298 = tl.where(tmp292, tmp296, tmp297)
    tmp299 = tl.full([1], 0.0, tl.float64)
    tmp300 = tl.where(tmp279, tmp299, tmp298)
    tmp302 = (tl.full([XBLOCK], 64, tl.int32)).to(tl.int32)
    tmp303 = tmp301 + tmp302
    tmp304 = tmp301 < 0
    tmp305 = tl.where(tmp304, tmp303, tmp301)
    tl.device_assert(((0 <= tmp305) & (tmp305 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp305 < 64")
    tmp308 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp309 = tmp307 + tmp308
    tmp310 = tmp307 < 0
    tmp311 = tl.where(tmp310, tmp309, tmp307)
    tl.device_assert(((0 <= tmp311) & (tmp311 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp311 < 9")
    tmp313 = tl.load(in_ptr19 + (tmp311 + 9*tmp305), xmask, eviction_policy='evict_last')
    tmp315 = tl.where(tmp279, tmp313, tmp314)
    tmp318 = tmp316 - tmp317
    tmp319 = tl_math.abs(tmp318)
    tmp320 = tmp319 > tmp127
    tmp321 = tmp320.to(tl.int64)
    tmp322 = (tmp321 != 0)
    tmp325 = tmp323 - tmp324
    tmp326 = tl_math.abs(tmp325)
    tmp327 = tmp326 > tmp127
    tmp328 = tmp327.to(tl.int64)
    tmp329 = (tmp328 != 0)
    tmp330 = tmp322 | tmp329
    tmp333 = tmp331 - tmp332
    tmp334 = tl_math.abs(tmp333)
    tmp335 = tmp334 > tmp127
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp338 = tmp330 | tmp337
    tmp339 = tl.full([1], 0, tl.int64)
    tmp340 = tmp307 != tmp339
    tmp341 = tmp338 | tmp340
    tmp342 = tmp279 & tmp341
    tmp343 = tmp342 | tmp292
    tmp344 = tmp282 | tmp279
    tmp347 = tl.where(tmp279, tmp345, tmp346)
    tl.store(in_out_ptr0 + (x0), tmp292, xmask)
    tl.store(out_ptr4 + (x0), tmp295, xmask)
    tl.store(out_ptr5 + (x0), tmp295, xmask)
    tl.store(out_ptr6 + (x0), tmp300, xmask)
    tl.store(out_ptr7 + (x0), tmp315, xmask)
    tl.store(out_ptr8 + (x0), tmp343, xmask)
    tl.store(out_ptr10 + (x0), tmp347, xmask)
    tl.store(out_ptr11 + (x0), tmp344, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/vx/cvxp5uiuxtczdrorszqxnuqoihkz47jf4lpyrvmjqen3n3lifkbu.py
# Topologically Sorted Source Nodes: [getitem_62, getitem_63, where_3, where_4, getitem_74, getitem_75, where_11], Original ATen: [aten.unsqueeze, aten.index, aten.where]
# Source node to ATen node mapping:
#   getitem_62 => unsqueeze_92
#   getitem_63 => index
#   getitem_74 => unsqueeze_104
#   getitem_75 => index_4
#   where_11 => where_11
#   where_3 => unsqueeze_94, where_3
#   where_4 => where_4
# Graph fragment:
#   %bitwise_and_22 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_22]
#   %arg20_1 : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=argmax]
#   %add_6 : Tensor "f64[64, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %bitwise_and_35 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_35]
#   %add_23 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=add_23]
#   %arg3_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg18_1 : Tensor "f64[64, 3][3, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %unsqueeze_92 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_6, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_94 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_35, 1), kwargs = {})
#   %where_3 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_94, %add_23, %arg3_1), kwargs = {})
#   %where_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_92, %index, %where_3), kwargs = {})
#   %unsqueeze_104 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index_4 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_6, [%arg20_1, %argmax]), kwargs = {})
#   %where_11 : Tensor "f64[64, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_104, %index_4, %arg18_1), kwargs = {})
#   return %where_4,%where_11
triton_poi_fused_index_unsqueeze_where_25 = async_compile.triton('triton_poi_fused_index_unsqueeze_where_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_index_unsqueeze_where_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 11904}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_unsqueeze_where_25(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp15 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_ptr5 + (x2), xmask)
    tmp19 = tl.load(in_ptr6 + (x2), xmask)
    tmp2 = (tl.full([XBLOCK], 64, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp5 < 64")
    tmp8 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp7 < 0
    tmp11 = tl.where(tmp10, tmp9, tmp7)
    tl.device_assert(((0 <= tmp11) & (tmp11 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp11 < 9")
    tmp13 = tl.load(in_ptr3 + (x0 + 3*tmp11 + 27*tmp5), xmask)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tl.where(tmp0, tmp13, tmp17)
    tmp20 = tl.where(tmp0, tmp13, tmp19)
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr0 + (x2), tmp20, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kx/ckxytfrf763fiyupjuwhx3pumkzxghcfy2yukgzygw5zeejgu6gk.py
# Topologically Sorted Source Nodes: [getitem_65, getitem_66, where_5, where_6, getitem_68, getitem_69, where_7, where_8, getitem_71, getitem_72, where_9, where_10], Original ATen: [aten.unsqueeze, aten.index, aten.where]
# Source node to ATen node mapping:
#   getitem_65 => unsqueeze_95
#   getitem_66 => index_1
#   getitem_68 => unsqueeze_98
#   getitem_69 => index_2
#   getitem_71 => unsqueeze_101
#   getitem_72 => index_3
#   where_10 => where_10
#   where_5 => unsqueeze_97, where_5
#   where_6 => where_6
#   where_7 => unsqueeze_100, where_7
#   where_8 => where_8
#   where_9 => unsqueeze_103, where_9
# Graph fragment:
#   %bitwise_and_22 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_22]
#   %arg20_1 : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[64][1]cuda:0" = PlaceHolder[target=argmax]
#   %cat_4 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=cat_4]
#   %bitwise_and_35 : Tensor "b8[64][1]cuda:0" = PlaceHolder[target=bitwise_and_35]
#   %cat_13 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg11_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %div_6 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_6]
#   %div_17 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=div_17]
#   %arg1_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %div_7 : Tensor "f64[64, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_7]
#   %div_18 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=div_18]
#   %arg21_1 : Tensor "f64[64, 5][5, 1]cuda:0" = PlaceHolder[target=arg21_1]
#   %unsqueeze_95 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index_1 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_4, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_97 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_35, 1), kwargs = {})
#   %where_5 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_97, %cat_13, %arg11_1), kwargs = {})
#   %where_6 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_95, %index_1, %where_5), kwargs = {})
#   %unsqueeze_98 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index_2 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_6, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_100 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_35, 1), kwargs = {})
#   %where_7 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_100, %div_17, %arg1_1), kwargs = {})
#   %where_8 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_98, %index_2, %where_7), kwargs = {})
#   %unsqueeze_101 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_22, 1), kwargs = {})
#   %index_3 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_7, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_103 : Tensor "b8[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_35, 1), kwargs = {})
#   %where_9 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_103, %div_18, %arg21_1), kwargs = {})
#   %where_10 : Tensor "f64[64, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_101, %index_3, %where_9), kwargs = {})
#   return %where_6,%where_8,%where_10
triton_poi_fused_index_unsqueeze_where_26 = async_compile.triton('triton_poi_fused_index_unsqueeze_where_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_index_unsqueeze_where_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 31872}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_unsqueeze_where_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 320
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 5
    x0 = (xindex % 5)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp15 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_ptr5 + (x2), xmask)
    tmp20 = tl.load(in_ptr7 + (x2), xmask)
    tmp21 = tl.load(in_ptr8 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x2), xmask)
    tmp26 = tl.load(in_ptr11 + (x2), xmask)
    tmp2 = (tl.full([XBLOCK], 64, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp5 < 64")
    tmp8 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp7 < 0
    tmp11 = tl.where(tmp10, tmp9, tmp7)
    tl.device_assert(((0 <= tmp11) & (tmp11 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp11 < 9")
    tmp13 = tl.load(in_ptr3 + (x0 + 5*tmp11 + 45*tmp5), xmask)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tl.where(tmp0, tmp13, tmp17)
    tmp19 = tl.load(in_ptr6 + (x0 + 5*tmp11 + 45*tmp5), xmask)
    tmp22 = tl.where(tmp14, tmp20, tmp21)
    tmp23 = tl.where(tmp0, tmp19, tmp22)
    tmp24 = tl.load(in_ptr9 + (x0 + 5*tmp11 + 45*tmp5), xmask)
    tmp27 = tl.where(tmp14, tmp25, tmp26)
    tmp28 = tl.where(tmp0, tmp24, tmp27)
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr0 + (x2), tmp23, xmask)
    tl.store(out_ptr1 + (x2), tmp28, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1 = args
        args.clear()
        assert_size_stride(arg0_1, (64, ), (1, ), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((64, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min], Original ATen: [aten.clamp_min]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_min_0.run(arg0_1, buf0, 64, stream=raw_stream0)
            assert_size_stride_grouped((arg14_1, arg15_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            arg14_1 = copy_if_misaligned(arg14_1)
            arg15_1 = copy_if_misaligned(arg15_1)
            buf30 = empty_strided_cuda((64, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [add_21, age_next], Original ATen: [aten.add, aten.minimum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_minimum_1.run(arg14_1, arg15_1, buf30, 64, stream=raw_stream0)
            assert_size_stride_grouped((arg1_1, arg2_1, arg3_1, arg4_1, arg5_1), ((64, 5), (3, ), (64, 3), (3, ), (64, 3)), ((5, 1), (1, ), (3, 1), (1, ), (3, 1)), 'input')
            arg1_1 = copy_if_misaligned(arg1_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            buf1 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf2 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf3 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf12 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf13 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf4 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf5 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, sub, truediv, getitem_1, getitem_2, v, mul, sub_1, maximum, lower, sub_3, clamp_min_2, mul_3, a_dt, square, clamp_min_3, mul_4, add_1, sqrt, add_2, truediv_2, neg, lower_1, sub_2, truediv_1, mul_1, add, minimum, upper, sub_4, clamp_min_4, mul_6, a_dt_1, square_1, clamp_min_5, mul_7, add_3, sqrt_1, add_4, truediv_3, upper_1, sub_5, requested, bounded, sub_15, clamp_min_6, mul_13, a_dt_2, square_2, clamp_min_7, mul_14, add_11, sqrt_2, add_12, value, sub_16, clamp_min_8, mul_16, a_dt_3, square_3, clamp_min_9, mul_17, add_13, sqrt_3, add_14, value_1], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.slice, aten.cat, aten.mul, aten.maximum, aten.pow, aten.add, aten.sqrt, aten.neg, aten.minimum, aten.clamp_max, aten.clamp]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2.run(arg1_1, arg2_1, arg3_1, buf0, arg4_1, arg5_1, buf1, buf2, buf3, buf12, buf13, buf4, buf5, 192, stream=raw_stream0)
            del arg5_1
            assert_size_stride(arg6_1, (9, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            buf6 = empty_strided_cuda((64, 9, 3), (27, 3, 1), torch.float64)
            buf7 = empty_strided_cuda((64, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, clamp_min, h, getitem_7, zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, mul_9, positions], Original ATen: [aten.unsqueeze, aten.clamp_min, aten.zeros_like, aten.clamp, aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_3.run(buf2, buf3, arg6_1, buf5, arg3_1, buf0, buf6, buf7, 1728, stream=raw_stream0)
            del arg6_1
            buf8 = empty_strided_cuda((64, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_8, cos, sin], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_4.run(buf7, buf8, 1728, stream=raw_stream0)
            buf10 = empty_strided_cuda((64, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t, getitem_9, cos_1, sin_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_5.run(buf7, buf10, 1728, stream=raw_stream0)
            assert_size_stride(arg7_1, (3, 3, 3), (9, 3, 1), 'input')
            buf9 = empty_strided_cuda((576, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_8, cos, sin, einsum], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(reinterpret_tensor(buf8, (576, 3), (3, 1), 0), reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf9)
            buf11 = empty_strided_cuda((576, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, t, getitem_9, cos_1, sin_1], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf9, (576, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf10, (576, 3, 1), (3, 1, 0), 0), out=buf11)
            del buf10
            del buf9
            buf14 = empty_strided_cuda((64, 9, 2), (18, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, unbind, phi, sub_7, radius, ratio, clamp_2, angle, sub_8, roots, add_7, add_8, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_6.run(buf11, buf14, 1152, stream=raw_stream0)
            assert_size_stride_grouped((arg9_1, arg10_1, arg11_1), ((5, ), (5, ), (64, 5)), ((1, ), (1, ), (5, 1)), 'input')
            arg11_1 = copy_if_misaligned(arg11_1)
            buf15 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf16 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf17 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf19 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf18 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf20 = empty_strided_cuda((64, 9, 5), (45, 5, 1), torch.float64)
            buf41 = empty_strided_cuda((64, 9, 53, 5), (2400, 265, 5, 1), torch.float64)
            buf39 = reinterpret_tensor(buf41, (64, 9, 1, 5), (2400, 265, 5, 1), 5)  # alias
            buf62 = empty_strided_cuda((64, 9, 53, 5), (2400, 265, 5, 1), torch.float64)
            buf60 = reinterpret_tensor(buf62, (64, 9, 1, 5), (2400, 265, 5, 1), 5)  # alias
            buf38 = reinterpret_tensor(buf41, (64, 9, 1, 5), (2400, 265, 5, 1), 0)  # alias
            buf59 = reinterpret_tensor(buf62, (64, 9, 1, 5), (2400, 265, 5, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [clamp_min, h, getitem_16, q, getitem_17, abs_1, admissible, getitem_13, getitem_14, getitem_15, e, getitem_18, sub_17, sub_18, value_2, getitem_19, sub_12, getitem_20, rates, abs_6, value_3, getitem_21, sub_13, getitem_22, acceleration, abs_7, value_4, getitem_58, expand_1, getitem_59, trace_sequence, getitem_42, expand, getitem_43, sequence], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.select, aten.stack, aten.abs, aten.le, aten.where, aten.sub, aten.minimum, aten.div, aten.rsub, aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7.run(buf7, buf14, arg9_1, arg10_1, arg11_1, buf0, arg1_1, buf15, buf16, buf17, buf19, buf18, buf20, buf39, buf60, buf38, buf59, 2880, stream=raw_stream0)
            assert_size_stride(arg8_1, (3, ), (1, ), 'input')
            buf44 = empty_strided_cuda((64, 9), (9, 1), torch.bool)
            buf45 = buf44; del buf44  # reuse
            buf46 = buf45; del buf45  # reuse
            buf21 = empty_strided_cuda((64, 9), (9, 1), torch.float64)
            buf22 = empty_strided_cuda((64, 9), (9, 1), torch.float64)
            buf51 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [clamp_min, h, einsum, unbind, sub_7, radius, ratio, abs_1, admissible, abs_5, amax, mul_10, mul_11, ratio_1, sub_14, ceil, length, isfinite, all_1, sub_10, ge, all_2, and_, add_9, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_11, ge_2, all_4, and__6, add_10, le_3, all_5, valid, abs_3, le_4, all_6, valid_1, abs_4, le_5, all_7, valid_2, le_6, all_8, getitem_23, valid_3], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.amax, aten.mul, aten.sub, aten.ceil, aten.clamp, aten.eq, aten.ne, aten.all, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_ceil_clamp_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_8.run(buf51, buf7, arg2_1, arg4_1, buf11, buf14, buf8, arg8_1, buf15, arg9_1, arg10_1, buf17, buf0, buf19, buf2, buf3, buf21, buf22, 576, stream=raw_stream0)
            del buf11
            del buf14
            del buf8
            assert_size_stride(arg12_1, (51, ), (1, ), 'input')
            arg12_1 = copy_if_misaligned(arg12_1)
            buf23 = empty_strided_cuda((64, 9, 51, 3), (1377, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, getitem_27, getitem_28, t_1, getitem_25, age, add_15, mul_18, getitem_26, mul_19, truediv_11, progress, mul_20, getitem_29, getitem_30, mul_21, tail_q], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.minimum, aten.add, aten.mul, aten.div, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_minimum_mul_sub_unsqueeze_9.run(buf7, buf0, arg12_1, buf22, buf6, buf23, 88128, stream=raw_stream0)
            del arg12_1
            buf24 = empty_strided_cuda((64, 9, 51, 3), (1392, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_31, cos_2, sin_2], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_10.run(buf23, buf24, 88128, stream=raw_stream0)
            buf25 = empty_strided_cuda((29376, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11.run(buf24, buf25, 88128, stream=raw_stream0)
            buf27 = empty_strided_cuda((64, 9, 51, 3), (1392, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_12.run(buf23, buf27, 88128, stream=raw_stream0)
            buf28 = empty_strided_cuda((29376, 3, 1), (3, 1, 88128), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_1, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_bmm_cos_select_sin_stack_unsqueeze_view_11.run(buf27, buf28, 88128, stream=raw_stream0)
            del buf27
            buf26 = empty_strided_cuda((29376, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(buf25, reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf26)
            buf29 = reinterpret_tensor(buf25, (29376, 3, 1), (3, 1, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [einsum_1, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf26, (29376, 3, 3), (9, 3, 1), 0), buf28, out=buf29)
            del buf26
            del buf28
            buf36 = empty_strided_cuda((64, 9, 51, 2), (918, 102, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_1, unbind_1, phi_1, sub_22, radius_1, ratio_2, clamp_4, angle_1, sub_23, roots_2, add_17, add_18, remainder_1, roots_3], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_13.run(buf29, buf36, 58752, stream=raw_stream0)
            buf37 = empty_strided_cuda((64, 9, 51, 5), (2295, 255, 5, 1), torch.float64)
            buf40 = reinterpret_tensor(buf41, (64, 9, 51, 5), (2400, 265, 5, 1), 10)  # alias
            buf61 = reinterpret_tensor(buf62, (64, 9, 51, 5), (2400, 265, 5, 1), 10)  # alias
            # Topologically Sorted Source Nodes: [getitem_58, expand_1, getitem_59, getitem_39, q_1, getitem_40, abs_8, admissible_1, getitem_36, getitem_37, getitem_38, e_1, getitem_41, trace_sequence, getitem_42, expand, getitem_43, sequence], Original ATen: [aten.unsqueeze, aten.expand, aten.select, aten.stack, aten.abs, aten.le, aten.where, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_cat_expand_le_select_stack_unsqueeze_where_14.run(buf23, buf36, buf37, buf40, buf61, 146880, stream=raw_stream0)
            buf52 = empty_strided_cuda((64, 9, 51), (459, 51, 1), torch.bool)
            buf53 = buf52; del buf52  # reuse
            buf54 = buf53; del buf53  # reuse
            buf57 = buf54; del buf54  # reuse
            buf58 = empty_strided_cuda((64, 9), (9, 1), torch.bool)
            # Topologically Sorted Source Nodes: [einsum_1, unbind_1, sub_22, radius_1, ratio_2, abs_8, admissible_1, isfinite_2, all_9, sub_25, ge_3, all_10, and__8, add_19, le_8, all_11, and__9, isfinite_3, and__10, abs_9, le_9, and__11, sum_2, eq_1, and__12, elbow_1, ge_4, and__13, sub_26, ge_5, all_12, and__14, add_20, le_10, all_13, valid_4, all_14], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.eq, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15.run(buf57, buf23, arg2_1, arg4_1, buf29, buf36, buf24, arg8_1, buf37, arg9_1, arg10_1, buf58, 576, 51, stream=raw_stream0)
            del buf24
            del buf29
            del buf36
            buf42 = empty_strided_cuda((64, 9, 52, 5), (2340, 260, 5, 1), torch.float64)
            buf63 = empty_strided_cuda((64, 9), (9, 1), torch.bool)
            # Topologically Sorted Source Nodes: [clamp_min, h, diff_2, getitem_60, trace_rates, abs_16, sub_35, diff, getitem_44, sequence_v, abs_10, le_11, all_15], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.slice, aten.sub, aten.div, aten.abs, aten.rsub, aten.le, aten.all]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_abs_all_clamp_min_div_le_rsub_slice_sub_unsqueeze_16.run(buf41, buf0, buf62, buf42, buf63, 576, 260, stream=raw_stream0)
            del buf38
            del buf39
            del buf40
            del buf59
            del buf60
            del buf61
            buf43 = empty_strided_cuda((64, 9, 51, 5), (2295, 255, 5, 1), torch.float64)
            buf65 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [clamp_min, h, diff_2, getitem_60, trace_rates, diff_3, getitem_61, truediv_20, abs_17, sub_36, all_14, valid_5, diff, getitem_44, sequence_v, all_15, valid_6, diff_1, getitem_45, sequence_a, abs_11, le_12, all_16, valid_7], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.slice, aten.sub, aten.div, aten.abs, aten.rsub, aten.all, aten.bitwise_and, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17.run(buf65, buf41, buf0, buf62, buf51, buf63, buf43, 576, 255, stream=raw_stream0)
            del buf41
            del buf62
            del buf63
            assert_size_stride(arg13_1, (64, ), (1, ), 'input')
            arg13_1 = copy_if_misaligned(arg13_1)
            buf66 = empty_strided_cuda((64, ), (1, ), torch.bool)
            buf81 = empty_strided_cuda((64, ), (1, ), torch.int64)
            buf67 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [any_1, accepted, long, chosen], Original ATen: [aten.any, aten.bitwise_and, aten._to_copy, aten.argmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_any_argmax_bitwise_and_18.run(buf67, buf65, arg13_1, buf81, 64, 9, stream=raw_stream0)
            assert_size_stride_grouped((arg18_1, arg16_1, arg17_1, arg20_1), ((64, 3), (64, ), (64, 3), (64, )), ((3, 1), (1, ), (3, 1), (1, )), 'input')
            arg18_1 = copy_if_misaligned(arg18_1)
            arg16_1 = copy_if_misaligned(arg16_1)
            arg17_1 = copy_if_misaligned(arg17_1)
            arg20_1 = copy_if_misaligned(arg20_1)
            buf31 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            buf87 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [add_22, mul_22, mul_23, truediv_15, progress_next, mul_24, getitem_46, mul_25, prior_q, getitem_76, getitem_77, where_12], Original ATen: [aten.add, aten.mul, aten.div, aten.sub, aten.unsqueeze, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_index_mul_sub_unsqueeze_where_19.run(arg18_1, arg16_1, buf30, arg15_1, arg17_1, buf67, arg20_1, buf81, buf6, buf31, buf87, 192, stream=raw_stream0)
            del arg17_1
            buf32 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_2, getitem_47, cos_4, sin_4], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_20.run(buf31, buf32, 192, stream=raw_stream0)
            buf34 = empty_strided_cuda((64, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_3, getitem_48, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_21.run(buf31, buf34, 192, stream=raw_stream0)
            buf33 = empty_strided_cuda((64, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_2, getitem_47, cos_4, sin_4, einsum_2], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(buf32, reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf33)
            del arg7_1
            buf35 = empty_strided_cuda((64, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_2, t_3, getitem_48, cos_5, sin_5], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf33, (64, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf34, (64, 3, 1), (3, 1, 0), 0), out=buf35)
            del buf33
            del buf34
            buf70 = empty_strided_cuda((64, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_2, unbind_2, sub_28, radius_2, ratio_3, phi_2, clamp_5, angle_2, sub_29, roots_4, add_24, add_25, remainder_2, roots_5], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_22.run(buf35, buf70, 128, stream=raw_stream0)
            buf72 = empty_strided_cuda((64, 5), (5, 1), torch.float64)
            buf75 = empty_strided_cuda((64, 5), (5, 1), torch.float64)
            buf77 = empty_strided_cuda((64, 5), (5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, abs_12, admissible_2, getitem_55, q_2, getitem_56, getitem_52, getitem_53, getitem_54, e_2, getitem_57, sub_33, prior_rates, sub_34, prior_accel], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.abs, aten.le, aten.select, aten.stack, aten.where, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_clamp_min_div_le_select_stack_sub_unsqueeze_where_23.run(buf31, buf70, arg11_1, buf0, arg1_1, buf72, buf75, buf77, 320, stream=raw_stream0)
            assert_size_stride(arg19_1, (64, ), (1, ), 'input')
            buf68 = empty_strided_cuda((64, ), (1, ), torch.bool)
            buf69 = buf68; del buf68  # reuse
            buf71 = buf69; del buf69  # reuse
            buf79 = buf71; del buf71  # reuse
            buf80 = empty_strided_cuda((64, ), (1, ), torch.bool)
            buf92 = empty_strided_cuda((64, ), (1, ), torch.bool)
            buf90 = empty_strided_cuda((64, ), (1, ), torch.float64)
            buf88 = empty_strided_cuda((64, ), (1, ), torch.float64)
            buf91 = empty_strided_cuda((64, ), (1, ), torch.bool)
            buf89 = empty_strided_cuda((64, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_2, unbind_2, invert, and__25, and__26, isfinite_4, all_17, sub_31, ge_6, all_18, and__17, add_26, le_14, all_19, and__18, sub_28, radius_2, ratio_3, isfinite_5, and__19, abs_13, le_15, and__20, abs_12, admissible_2, sum_3, eq_2, and__21, elbow_2, ge_7, and__22, sub_32, ge_8, all_20, and__23, add_27, le_16, all_21, valid_8, use_brake, abs_14, le_17, all_22, use_brake_1, abs_15, le_18, all_23, use_brake_2, or_, invert_1, and__28, getitem_78, where_13, where_14, where_16, where_15, ior, sub_37, abs_18, gt, any_2, ne, or__1, and__29, projected, or__3, invert_2, and__30], Original ATen: [aten.view, aten.permute, aten.unbind, aten.bitwise_not, aten.bitwise_and, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.add, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten.bitwise_or, aten.index, aten.where, aten.scalar_tensor, aten.gt, aten.any, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_copy__div_eq_ge_gt_hypot_index_le_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_view_where_24.run(buf79, buf31, arg2_1, arg4_1, buf35, buf70, buf32, arg8_1, buf72, arg9_1, arg10_1, buf75, buf77, arg13_1, buf67, arg19_1, buf30, arg14_1, arg20_1, buf81, buf22, arg15_1, buf5, buf4, arg0_1, arg16_1, buf80, buf92, buf90, buf88, buf91, buf89, arg19_1, 64, stream=raw_stream0)
            del arg0_1
            del arg10_1
            del arg13_1
            del arg14_1
            del arg15_1
            del arg16_1
            del arg2_1
            del arg4_1
            del arg8_1
            del arg9_1
            del buf32
            del buf70
            buf82 = buf31; del buf31  # reuse
            buf86 = reinterpret_tensor(buf35, (64, 3), (3, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [getitem_62, getitem_63, where_3, where_4, getitem_74, getitem_75, where_11], Original ATen: [aten.unsqueeze, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_index_unsqueeze_where_25.run(buf82, buf67, arg20_1, buf81, buf7, buf79, arg3_1, arg18_1, buf86, 192, stream=raw_stream0)
            del arg18_1
            del arg3_1
            assert_size_stride(arg21_1, (64, 5), (5, 1), 'input')
            arg21_1 = copy_if_misaligned(arg21_1)
            buf83 = buf72; del buf72  # reuse
            buf84 = empty_strided_cuda((64, 5), (5, 1), torch.float64)
            buf85 = empty_strided_cuda((64, 5), (5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_65, getitem_66, where_5, where_6, getitem_68, getitem_69, where_7, where_8, getitem_71, getitem_72, where_9, where_10], Original ATen: [aten.unsqueeze, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_index_unsqueeze_where_26.run(buf83, buf67, arg20_1, buf81, buf15, buf79, arg11_1, buf17, buf75, arg1_1, buf19, buf77, arg21_1, buf84, buf85, 320, stream=raw_stream0)
            del arg11_1
            del arg1_1
            del arg20_1
            del arg21_1
        return (buf92, buf91, buf79, arg19_1, buf90, buf89, buf88, buf87, buf86, buf85, buf84, buf83, buf82, reinterpret_tensor(buf0, (64, 1), (1, 1), 0), buf1, buf2, buf3, buf12, buf13, buf4, buf5, buf6, buf7, buf15, buf17, buf19, buf16, buf18, buf20, buf21, buf22, buf51, buf23, buf37, buf57, buf42, buf43, buf65, buf81, buf67, buf80, buf75, buf77, buf30, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((64, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((64, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((64, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((9, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((3, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((64, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((51, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg14_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((64, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg18_1 = rand_strided((64, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg19_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg20_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg21_1 = rand_strided((64, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
