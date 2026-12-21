# AOT ID: ['25_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ea/cearfcdyqqayknm6746brvvwuxmrksi5pq6s2wckl6wziecmc6xr.py
# Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, getitem_4, yaw, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, delta, truediv_4, sinc, add, truediv_3, heading, next_yaw], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.abs, aten.mul, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max, aten.sinc, aten.add]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   add => add
#   ceil => ceil
#   ceil_1 => ceil_1
#   clamp_max => clamp_max
#   count => clamp_min
#   delta => mul_3
#   getitem_2 => unsqueeze
#   getitem_3 => unsqueeze_1
#   getitem_4 => unsqueeze_2
#   getitem_6 => unsqueeze_4
#   heading => add_1
#   maximum => maximum
#   mul => mul
#   mul_1 => mul_1
#   next_yaw => add_2
#   sampled_time => mul_2
#   sinc => div_5, eq, full_default, mul_5, sin, where
#   truediv => div
#   truediv_1 => div_1
#   truediv_2 => div_2
#   truediv_3 => div_3
#   truediv_4 => div_4
#   unbind => unbind
#   unbind_1 => unbind_1
#   yaw => select
# Graph fragment:
#   %arg0_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg5_1 : Tensor "f64[][]cpu" = PlaceHolder[target=arg5_1]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[8, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_4, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[8, 1, 3][3, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select : Tensor "f64[8, 1][3, 3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_2, 2, 2), kwargs = {})
#   %unsqueeze : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %abs_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %clamp_max : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_2, 1.0), kwargs = {})
#   %mul_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %clamp_max), kwargs = {})
#   %mul_3 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_3, %mul_2), kwargs = {})
#   %div_4 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, 6.283185307179586), kwargs = {})
#   %mul_5 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_4, 3.141592653589793), kwargs = {})
#   %eq : Tensor "b8[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_5, 0), kwargs = {})
#   %full_default : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %sin : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_5,), kwargs = {})
#   %div_5 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin, %mul_5), kwargs = {})
#   %where : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default, %div_5), kwargs = {})
#   %add : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select, %arg5_1), kwargs = {})
#   %div_3 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, 2), kwargs = {})
#   %add_1 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %div_3), kwargs = {})
#   %add_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select, %mul_3), kwargs = {})
#   return %where,%add_1,%add_2
triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0 = async_compile.triton('triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': 'fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1632}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (2*x1), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr3 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp31 = in_ptr4
    tmp3 = tmp2.to(tl.float64)
    tmp5 = tl_math.abs(tmp4)
    tmp6 = tmp5 * tmp1
    tmp7 = tl.full([1], 100.0, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = libdevice.ceil(tmp8)
    tmp10 = tl_math.abs(tmp0)
    tmp11 = tmp10 * tmp1
    tmp12 = tmp11 * tmp7
    tmp13 = libdevice.ceil(tmp12)
    tmp14 = tl.maximum(tmp9, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = (tmp3 / tmp16)
    tmp18 = tl.minimum(tmp17, tmp15, tl.PropagateNan.ALL)
    tmp19 = tmp1 * tmp18
    tmp20 = tmp0 * tmp19
    tmp21 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.full([1], 3.141592653589793, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.full([1], 0.0, tl.float64)
    tmp26 = tmp24 == tmp25
    tmp27 = libdevice.sin(tmp24)
    tmp28 = (tmp27 / tmp24)
    tmp29 = tl.where(tmp26, tmp15, tmp28)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp20 * tmp33
    tmp35 = tmp32 + tmp34
    tmp36 = tmp30 + tmp20
    tl.store(out_ptr0 + (x2), tmp29, xmask)
    tl.store(out_ptr1 + (x2), tmp35, xmask)
    tl.store(out_ptr2 + (x2), tmp36, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/bh/cbhhpicllffmfdqovwlnyt5ypl4n7cqfzt5xhwvez2vcjvw45fch.py
# Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, unbind_2, unbind_3, getitem_4, getitem_11, yaw, c, mul_7, s, mul_8, sub, stack_1, mul_9, mul_10, add_3, add_4, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, mul_4, length, getitem_10, cos, stack, sin, translation, add_5, c_1, mul_11, s_1, mul_12, sub_1, stack_2, mul_13, mul_14, add_6, root], Original ATen: [aten.unbind, aten.unsqueeze, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.abs, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   add_3 => add_3
#   add_4 => add_4
#   add_5 => add_5
#   add_6 => add_6
#   c => cos_1
#   c_1 => cos_2
#   ceil => ceil
#   ceil_1 => ceil_1
#   clamp_max => clamp_max
#   cos => cos
#   count => clamp_min
#   getitem_10 => unsqueeze_5
#   getitem_11 => slice_1
#   getitem_2 => unsqueeze
#   getitem_3 => unsqueeze_1
#   getitem_4 => unsqueeze_2
#   getitem_6 => unsqueeze_4
#   length => mul_6
#   maximum => maximum
#   mul => mul
#   mul_1 => mul_1
#   mul_10 => mul_11
#   mul_11 => mul_12
#   mul_12 => mul_13
#   mul_13 => mul_14
#   mul_14 => mul_15
#   mul_4 => mul_4
#   mul_7 => mul_8
#   mul_8 => mul_9
#   mul_9 => mul_10
#   root => sub_2
#   s => sin_2
#   s_1 => sin_3
#   sampled_time => mul_2
#   sin => sin_1
#   stack => cat, unsqueeze_6, unsqueeze_7
#   stack_1 => cat_1, unsqueeze_8, unsqueeze_9
#   stack_2 => cat_2, unsqueeze_10, unsqueeze_11
#   sub => sub
#   sub_1 => sub_1
#   translation => mul_7
#   truediv => div
#   truediv_1 => div_1
#   truediv_2 => div_2
#   unbind => unbind
#   unbind_1 => unbind_1
#   unbind_2 => unbind_2
#   unbind_3 => unbind_3
#   yaw => select
# Graph fragment:
#   %arg0_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %where : Tensor "f64[8, 4][4, 1]cuda:0" = PlaceHolder[target=where]
#   %add_1 : Tensor "f64[8, 4][4, 1]cuda:0" = PlaceHolder[target=add_1]
#   %arg3_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg6_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %mul_7 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=mul_7]
#   %add_2 : Tensor "f64[8, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[8, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_4, -1), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[8, 1, 3][3, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %slice_1 : Tensor "f64[8, 1, 2][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_2, 2, 0, 2), kwargs = {})
#   %select : Tensor "f64[8, 1][3, 3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_2, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %mul_8 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_4), kwargs = {})
#   %sin_2 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %mul_9 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_5), kwargs = {})
#   %sub : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_8, %mul_9), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub, 2), kwargs = {})
#   %mul_10 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_4), kwargs = {})
#   %mul_11 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_5), kwargs = {})
#   %add_3 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %mul_11), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_3, 2), kwargs = {})
#   %cat_1 : Tensor "f64[8, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_8, %unsqueeze_9], -1), kwargs = {})
#   %add_4 : Tensor "f64[8, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_1, %cat_1), kwargs = {})
#   %unsqueeze : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %abs_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %clamp_max : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_2, 1.0), kwargs = {})
#   %mul_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %clamp_max), kwargs = {})
#   %mul_4 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_2, %mul_2), kwargs = {})
#   %mul_6 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %where), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_6, 2), kwargs = {})
#   %cos : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%add_1,), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin_1 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%add_1,), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_6, %unsqueeze_7], -1), kwargs = {})
#   %mul_7 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_5, %cat), kwargs = {})
#   %add_5 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %mul_7), kwargs = {})
#   %cos_2 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%add_2,), kwargs = {})
#   %mul_12 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_6), kwargs = {})
#   %sin_3 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%add_2,), kwargs = {})
#   %mul_13 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_7), kwargs = {})
#   %sub_1 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_12, %mul_13), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 2), kwargs = {})
#   %mul_14 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_6), kwargs = {})
#   %mul_15 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_7), kwargs = {})
#   %add_6 : Tensor "f64[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %mul_15), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %cat_2 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_10, %unsqueeze_11], -1), kwargs = {})
#   %sub_2 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_5, %cat_2), kwargs = {})
#   return %mul_7,%sub_2
triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_1 = async_compile.triton('triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2016}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 8
    x1 = ((xindex // 2) % 4)
    x4 = xindex // 2
    x0 = (xindex % 2)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 2*x2), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (x4), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp3 = tmp2.to(tl.float64)
    tmp4 = tl_math.abs(tmp0)
    tmp5 = tmp4 * tmp1
    tmp6 = tl.full([1], 100.0, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = libdevice.ceil(tmp7)
    tmp10 = tl_math.abs(tmp9)
    tmp11 = tmp10 * tmp1
    tmp12 = tmp11 * tmp6
    tmp13 = libdevice.ceil(tmp12)
    tmp14 = tl.maximum(tmp8, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = (tmp3 / tmp16)
    tmp18 = tl.minimum(tmp17, tmp15, tl.PropagateNan.ALL)
    tmp19 = tmp1 * tmp18
    tmp20 = tmp0 * tmp19
    tmp22 = tmp20 * tmp21
    tmp23 = (x0).to(tl.int32)
    tmp24 = tl.full([1], 0, tl.int64)
    tmp25 = tmp23 >= tmp24
    tmp26 = (x0).to(tl.int64)
    tmp27 = (tmp26).to(tl.int64)
    tmp28 = tl.full([1], 1, tl.int64)
    tmp29 = tmp27 < tmp28
    tmp30 = tl.load(in_ptr4 + (x4), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp29, tmp31, tmp32)
    tmp34 = tmp23 >= tmp28
    tmp35 = tl.full([1], 2, tl.int64)
    tmp36 = tmp23 < tmp35
    tmp37 = tl.load(in_ptr4 + (x4), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = libdevice.sin(tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp34, tmp38, tmp39)
    tmp41 = tl.where(tmp29, tmp33, tmp40)
    tmp42 = tmp22 * tmp41
    tmp44 = tl.load(in_ptr5 + (2 + 3*x2), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = libdevice.cos(tmp44)
    tmp46 = tl.load(in_ptr6 + (0))
    tmp47 = tl.broadcast_to(tmp46, [XBLOCK])
    tmp48 = tl.where(tmp29, tmp47, 0.0)
    tmp49 = tmp45 * tmp48
    tmp50 = libdevice.sin(tmp44)
    tmp51 = tl.load(in_ptr6 + (1))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp53 = tl.where(tmp29, tmp52, 0.0)
    tmp54 = tmp50 * tmp53
    tmp55 = tmp49 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp29, tmp55, tmp56)
    tmp58 = tl.load(in_ptr5 + (2 + 3*x2), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = libdevice.sin(tmp58)
    tmp60 = tl.load(in_ptr6 + (0))
    tmp61 = tl.broadcast_to(tmp60, [XBLOCK])
    tmp62 = tl.where(tmp34, tmp61, 0.0)
    tmp63 = tmp59 * tmp62
    tmp64 = libdevice.cos(tmp58)
    tmp65 = tl.load(in_ptr6 + (1))
    tmp66 = tl.broadcast_to(tmp65, [XBLOCK])
    tmp67 = tl.where(tmp34, tmp66, 0.0)
    tmp68 = tmp64 * tmp67
    tmp69 = tmp63 + tmp68
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp34, tmp69, tmp70)
    tmp72 = tl.where(tmp29, tmp57, tmp71)
    tmp73 = tmp43 + tmp72
    tmp74 = tmp73 + tmp42
    tmp75 = tl.load(in_ptr7 + (x4), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp76 = libdevice.cos(tmp75)
    tmp77 = tmp76 * tmp48
    tmp78 = libdevice.sin(tmp75)
    tmp79 = tmp78 * tmp53
    tmp80 = tmp77 - tmp79
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp29, tmp80, tmp81)
    tmp83 = tl.load(in_ptr7 + (x4), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp84 = libdevice.sin(tmp83)
    tmp85 = tmp84 * tmp62
    tmp86 = libdevice.cos(tmp83)
    tmp87 = tmp86 * tmp67
    tmp88 = tmp85 + tmp87
    tmp89 = tl.full(tmp88.shape, 0.0, tmp88.dtype)
    tmp90 = tl.where(tmp34, tmp88, tmp89)
    tmp91 = tl.where(tmp29, tmp82, tmp90)
    tmp92 = tmp74 - tmp91
    tl.store(in_out_ptr0 + (x5), tmp92, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/4n/c4nnfy7t5u7dcgpqa2i3uygq3uuhyzest7cajgfgbuxogtoaqaig.py
# Topologically Sorted Source Nodes: [getitem_19, unbind_4, getitem_17, pose, getitem_18, c_2, mul_19, s_2, mul_20, sub_4, stack_4, mul_21, mul_22, add_9, getitem_22, parts, triton_kernel_wrapper_mutation], Original ATen: [aten.unsqueeze, aten.unbind, aten.cat, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.slice]
# Source node to ATen node mapping:
#   add_9 => add_9
#   c_2 => cos_3
#   getitem_17 => unsqueeze_15
#   getitem_18 => select_1, unsqueeze_16, unsqueeze_17
#   getitem_19 => unsqueeze_18, unsqueeze_19
#   getitem_22 => slice_2, unsqueeze_22, unsqueeze_23
#   mul_19 => mul_20
#   mul_20 => mul_21
#   mul_21 => mul_22
#   mul_22 => mul_23
#   parts => add_10
#   pose => cat_4
#   s_2 => sin_4
#   stack_4 => cat_5, unsqueeze_20, unsqueeze_21
#   sub_4 => sub_4
#   triton_kernel_wrapper_mutation => triton_kernel_wrapper_mutation
#   unbind_4 => unbind_4
# Graph fragment:
#   %sub_2 : Tensor "f64[8, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %add_2 : Tensor "f64[8, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %arg8_1 : Tensor "f64[3, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_5 : Tensor "f64[8, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %unsqueeze_18 : Tensor "f64[1, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg8_1, 0), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, 1), kwargs = {})
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_19, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_4 : Tensor "f64[8, 4, 3][12, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_2, %unsqueeze_15], -1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[8, 4, 1, 3][12, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[8, 4, 1, 1, 3][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, 3), kwargs = {})
#   %select_1 : Tensor "f64[8, 4, 1, 1][12, 3, 3, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_17, 4, 2), kwargs = {})
#   %cos_3 : Tensor "f64[8, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %mul_20 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_8), kwargs = {})
#   %sin_4 : Tensor "f64[8, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %mul_21 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_9), kwargs = {})
#   %sub_4 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_20, %mul_21), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[8, 4, 3, 4, 1][48, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_4, 4), kwargs = {})
#   %mul_22 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_8), kwargs = {})
#   %mul_23 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_9), kwargs = {})
#   %add_9 : Tensor "f64[8, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %mul_23), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[8, 4, 3, 4, 1][48, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 4), kwargs = {})
#   %cat_5 : Tensor "f64[8, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_20, %unsqueeze_21], -1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[8, 4, 1, 3][12, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[8, 4, 1, 1, 3][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, 3), kwargs = {})
#   %slice_2 : Tensor "f64[8, 4, 1, 1, 2][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_23, 4, 0, 2), kwargs = {})
#   %add_10 : Tensor "f64[8, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_5, %slice_2), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 1, constant_args_idx: 2, grid: [(3, 1, 1)], tma_descriptor_metadata: {}, kwargs: {P: %add_10, Q: %arg9_1, OUT: %empty}, launch_kwargs: (enable_fp_fusion,)})
#   return %cat_5,%buf7
triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2 = async_compile.triton('triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 13056}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x2 = xindex // 24
    x1 = ((xindex // 2) % 12)
    x4 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 2, tl.int64)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp7 < tmp7
    tmp11 = tmp10 & tmp6
    tmp12 = tl.load(in_ptr0 + (2*x2 + (2)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp7 >= tmp7
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp13 & tmp6
    tmp17 = tl.load(in_ptr1 + (x2), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.where(tmp10, tmp12, tmp17)
    tmp19 = libdevice.cos(tmp18)
    tmp20 = tl.load(in_ptr2 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = libdevice.sin(tmp18)
    tmp23 = tl.load(in_ptr2 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 - tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tmp0 >= tmp5
    tmp29 = tl.full([1], 2, tl.int64)
    tmp30 = tmp0 < tmp29
    tmp31 = tl.full([1], 2, tl.int64)
    tmp32 = tl.full([1], 0, tl.int64)
    tmp33 = tmp31 >= tmp32
    tmp34 = tmp31 < tmp31
    tmp35 = tmp34 & tmp28
    tmp36 = tl.load(in_ptr0 + (2*x2 + (2)), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp31 >= tmp31
    tmp38 = tl.full([1], 3, tl.int64)
    tmp39 = tmp31 < tmp38
    tmp40 = tmp37 & tmp28
    tmp41 = tl.load(in_ptr1 + (x2), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp34, tmp36, tmp41)
    tmp43 = libdevice.sin(tmp42)
    tmp44 = tl.load(in_ptr2 + (2*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tmp43 * tmp44
    tmp46 = libdevice.cos(tmp42)
    tmp47 = tl.load(in_ptr2 + (1 + 2*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp45 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp28, tmp49, tmp50)
    tmp52 = tl.where(tmp6, tmp27, tmp51)
    tmp53 = tmp4 < tmp29
    tmp54 = tl.load(in_ptr0 + (2*x2 + (x0)), tmp53 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp0 >= tmp29
    tmp56 = tl.full([1], 3, tl.int64)
    tmp57 = tmp0 < tmp56
    tmp58 = tl.load(in_ptr1 + (x2), tmp55 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = tl.where(tmp53, tmp54, tmp58)
    tmp60 = tmp52 + tmp59
    tl.store(in_out_ptr0 + (x4), tmp60, xmask)
''', device_str='cuda')


# Original path: /tmp/claude-1000/s/844155831944/scratchpad/v2train/cells_Crunawayval2/cell3.py:775
quad_sat_kernel_0 = async_compile.triton('quad_sat_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['pairs', 'tables', 'block'], 'kernel_name': 'quad_sat_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'P': '*fp64', 'Q': '*fp64', 'OUT': '*i1', 'pairs': 'constexpr', 'tables': 'constexpr', 'block': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'pairs': 192, 'tables': 2, 'block': 64}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def quad_sat_kernel(P, Q, OUT, pairs: tl.constexpr, tables: tl.constexpr,
                    block: tl.constexpr):
    pair = tl.program_id(0)*block+tl.arange(0,block)
    left = pair//tables*8
    right = pair%tables*8
    separated = tl.full((block,),False,tl.int1)
    for axis in tl.static_range(8):
        if axis == 0:
            any_unresolved = True
        if axis == 4:
            any_unresolved = tl.sum(((pair<pairs)&~separated).to(tl.int32),0)>0
        if any_unresolved:
            edge = axis%4
            start = edge*2
            end = ((edge+1)%4)*2
            if axis >= 4:
                dx=tl.load(P+left+end,pair<pairs,0)-tl.load(P+left+start,pair<pairs,0)
                dy=tl.load(P+left+end+1,pair<pairs,0)-tl.load(P+left+start+1,pair<pairs,0)
            else:
                dx=tl.load(Q+right+end,pair<pairs,0)-tl.load(Q+right+start,pair<pairs,0)
                dy=tl.load(Q+right+end+1,pair<pairs,0)-tl.load(Q+right+start+1,pair<pairs,0)
            pmin=tl.full((block,),float('inf'),tl.float64)
            pmax=-pmin
            qmin=pmin
            qmax=-qmin
            for vertex in tl.static_range(4):
                x=vertex*2
                p=tl.load(P+left+x,pair<pairs,0)*(-dy)+tl.load(P+left+x+1,pair<pairs,0)*dx
                q=tl.load(Q+right+x,pair<pairs,0)*(-dy)+tl.load(Q+right+x+1,pair<pairs,0)*dx
                pmin=tl.minimum(pmin,p)
                pmax=tl.maximum(pmax,p)
                qmin=tl.minimum(qmin,q)
                qmax=tl.maximum(qmax,q)
            separated=separated|(pmax<qmin-1.e-12)|(qmax<pmin-1.e-12)
    tl.store(OUT+pair,~separated,pair<pairs)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/zf/czf7yeaojoaxevkfx6cpr7a7y4atfnuswl44ykknoauzmmguvsyd.py
# Topologically Sorted Source Nodes: [unbind_5, unbind_6, unbind_7, getitem_30, yaw_1, c_3, mul_27, s_3, mul_28, sub_5, stack_6, mul_29, mul_30, add_14, add_15, mul_24, delta_1, truediv_9, sinc_1, length_1, getitem_29, add_11, truediv_8, heading_1, cos_4, stack_5, sin_4, translation_1, add_16, next_yaw_1, c_4, mul_31, s_4, mul_32, sub_6, stack_7, mul_33, mul_34, add_17, root_1, getitem_38, mul_35, truediv_10, sub_8, sides_1, mul_36, truediv_11, add_18, mul_37, getitem_35, truediv_12, mul_38, wheels_1, where_1], Original ATen: [aten.unbind, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.div, aten.sinc, aten.unsqueeze, aten.where]
# Source node to ATen node mapping:
#   add_11 => add_11
#   add_14 => add_14
#   add_15 => add_15
#   add_16 => add_16
#   add_17 => add_17
#   add_18 => add_18
#   c_3 => cos_5
#   c_4 => cos_6
#   cos_4 => cos_4
#   delta_1 => mul_24
#   getitem_29 => unsqueeze_27
#   getitem_30 => slice_3
#   getitem_35 => unsqueeze_36
#   getitem_38 => unsqueeze_39
#   heading_1 => add_12
#   length_1 => mul_27
#   mul_24 => mul_25
#   mul_27 => mul_29
#   mul_28 => mul_30
#   mul_29 => mul_31
#   mul_30 => mul_32
#   mul_31 => mul_33
#   mul_32 => mul_34
#   mul_33 => mul_35
#   mul_34 => mul_36
#   mul_35 => mul_37
#   mul_36 => mul_38
#   mul_37 => mul_39
#   mul_38 => mul_40
#   next_yaw_1 => add_13
#   root_1 => sub_7
#   s_3 => sin_7
#   s_4 => sin_8
#   sides_1 => cat_9, unsqueeze_34, unsqueeze_35
#   sin_4 => sin_6
#   sinc_1 => div_11, eq_1, full_default_1, mul_26, sin_5, where_1
#   stack_5 => cat_6, unsqueeze_28, unsqueeze_29
#   stack_6 => cat_7, unsqueeze_30, unsqueeze_31
#   stack_7 => cat_8, unsqueeze_32, unsqueeze_33
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sub_8 => sub_8
#   translation_1 => mul_28
#   truediv_10 => div_12
#   truediv_11 => div_13
#   truediv_12 => div_14
#   truediv_8 => div_9
#   truediv_9 => div_10
#   unbind_5 => unbind_5
#   unbind_6 => unbind_6
#   unbind_7 => unbind_7
#   wheels_1 => add_19
#   where_1 => where_3
#   yaw_1 => select_2
# Graph fragment:
#   %arg0_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg5_1 : Tensor "f64[][]cpu" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %mul_28 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=mul_28]
#   %arg10_1 : Tensor "b8[8][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg4_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg7_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unbind_7 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %slice_3 : Tensor "f64[8, 2][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg3_1, 1, 0, 2), kwargs = {})
#   %select_2 : Tensor "f64[8][3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 1, 2), kwargs = {})
#   %cos_5 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_2,), kwargs = {})
#   %mul_29 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_13), kwargs = {})
#   %sin_7 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_2,), kwargs = {})
#   %mul_30 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_14), kwargs = {})
#   %sub_5 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_29, %mul_30), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %mul_31 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_13), kwargs = {})
#   %mul_32 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_14), kwargs = {})
#   %add_14 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %mul_32), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_14, 1), kwargs = {})
#   %cat_7 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_30, %unsqueeze_31], -1), kwargs = {})
#   %add_15 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_3, %cat_7), kwargs = {})
#   %mul_25 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, %arg1_1), kwargs = {})
#   %mul_24 : Tensor "f64[8][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_12, %arg1_1), kwargs = {})
#   %div_10 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 6.283185307179586), kwargs = {})
#   %mul_26 : Tensor "f64[8][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_10, 3.141592653589793), kwargs = {})
#   %eq_1 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_26, 0), kwargs = {})
#   %full_default_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %sin_5 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_26,), kwargs = {})
#   %div_11 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_5, %mul_26), kwargs = {})
#   %where_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_1, %full_default_1, %div_11), kwargs = {})
#   %mul_27 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %where_1), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_27, 1), kwargs = {})
#   %add_11 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_2, %arg5_1), kwargs = {})
#   %div_9 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 2), kwargs = {})
#   %add_12 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %div_9), kwargs = {})
#   %cos_4 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%add_12,), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_4, 1), kwargs = {})
#   %sin_6 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%add_12,), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_28, %unsqueeze_29], -1), kwargs = {})
#   %mul_28 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_27, %cat_6), kwargs = {})
#   %add_16 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %mul_28), kwargs = {})
#   %add_13 : Tensor "f64[8][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_2, %mul_24), kwargs = {})
#   %cos_6 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%add_13,), kwargs = {})
#   %mul_33 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_15), kwargs = {})
#   %sin_8 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%add_13,), kwargs = {})
#   %mul_34 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_16), kwargs = {})
#   %sub_6 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_6, 1), kwargs = {})
#   %mul_35 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_15), kwargs = {})
#   %mul_36 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_16), kwargs = {})
#   %add_17 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %mul_36), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_17, 1), kwargs = {})
#   %cat_8 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_32, %unsqueeze_33], -1), kwargs = {})
#   %sub_7 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_16, %cat_8), kwargs = {})
#   %unsqueeze_39 : Tensor "b8[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %mul_37 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_12, 0.5979999983012029), kwargs = {})
#   %div_12 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_37, 2), kwargs = {})
#   %sub_8 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_11, %div_12), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_8, 1), kwargs = {})
#   %mul_38 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_12, 0.5979999983012029), kwargs = {})
#   %div_13 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_38, 2), kwargs = {})
#   %add_18 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, %div_13), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 1), kwargs = {})
#   %cat_9 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_34, %unsqueeze_35], -1), kwargs = {})
#   %mul_39 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_9, %arg7_1), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %div_14 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_36, 0.1), kwargs = {})
#   %mul_40 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_39, %div_14), kwargs = {})
#   %add_19 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_40), kwargs = {})
#   %where_3 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_39, %add_19, %arg4_1), kwargs = {})
#   return %mul_28,%sub_7,%where_3
triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3 = async_compile.triton('triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': 'fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 856}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x0 = (xindex % 2)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr2 + (x0 + 3*x1), xmask)
    tmp100 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp101 = tl.load(in_ptr6 + (x2), xmask)
    tmp117 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = tmp3 * tmp1
    tmp5 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 3.141592653589793, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tmp8 == tmp9
    tmp11 = libdevice.sin(tmp8)
    tmp12 = (tmp11 / tmp8)
    tmp13 = tl.full([1], 1.0, tl.float64)
    tmp14 = tl.where(tmp10, tmp13, tmp12)
    tmp15 = tmp2 * tmp14
    tmp16 = (x0).to(tl.int32)
    tmp17 = tl.full([1], 0, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = (x0).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 1, tl.int64)
    tmp22 = tmp20 < tmp21
    tmp23 = tl.load(in_ptr2 + (2 + 3*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = in_ptr3
    tmp25 = tmp23 + tmp24
    tmp26 = tl.load(in_ptr0 + (1 + 2*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr1 + (x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 * tmp27
    tmp29 = tl.full([1], 0.5, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp25 + tmp30
    tmp32 = libdevice.cos(tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp22, tmp32, tmp33)
    tmp35 = tmp16 >= tmp21
    tmp36 = tl.full([1], 2, tl.int64)
    tmp37 = tmp16 < tmp36
    tmp38 = tl.load(in_ptr2 + (2 + 3*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = in_ptr3
    tmp40 = tmp38 + tmp39
    tmp41 = tl.load(in_ptr0 + (1 + 2*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.load(in_ptr1 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp41 * tmp42
    tmp44 = tl.full([1], 0.5, tl.float64)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp40 + tmp45
    tmp47 = libdevice.sin(tmp46)
    tmp48 = tl.full(tmp47.shape, 0.0, tmp47.dtype)
    tmp49 = tl.where(tmp35, tmp47, tmp48)
    tmp50 = tl.where(tmp22, tmp34, tmp49)
    tmp51 = tmp15 * tmp50
    tmp53 = libdevice.cos(tmp23)
    tmp54 = tl.load(in_ptr4 + (0))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp56 = tl.where(tmp22, tmp55, 0.0)
    tmp57 = tmp53 * tmp56
    tmp58 = libdevice.sin(tmp23)
    tmp59 = tl.load(in_ptr4 + (1))
    tmp60 = tl.broadcast_to(tmp59, [XBLOCK])
    tmp61 = tl.where(tmp22, tmp60, 0.0)
    tmp62 = tmp58 * tmp61
    tmp63 = tmp57 - tmp62
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp22, tmp63, tmp64)
    tmp66 = libdevice.sin(tmp38)
    tmp67 = tl.load(in_ptr4 + (0))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp69 = tl.where(tmp35, tmp68, 0.0)
    tmp70 = tmp66 * tmp69
    tmp71 = libdevice.cos(tmp38)
    tmp72 = tl.load(in_ptr4 + (1))
    tmp73 = tl.broadcast_to(tmp72, [XBLOCK])
    tmp74 = tl.where(tmp35, tmp73, 0.0)
    tmp75 = tmp71 * tmp74
    tmp76 = tmp70 + tmp75
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp35, tmp76, tmp77)
    tmp79 = tl.where(tmp22, tmp65, tmp78)
    tmp80 = tmp52 + tmp79
    tmp81 = tmp80 + tmp51
    tmp82 = tmp23 + tmp28
    tmp83 = libdevice.cos(tmp82)
    tmp84 = tmp83 * tmp56
    tmp85 = libdevice.sin(tmp82)
    tmp86 = tmp85 * tmp61
    tmp87 = tmp84 - tmp86
    tmp88 = tl.full(tmp87.shape, 0.0, tmp87.dtype)
    tmp89 = tl.where(tmp22, tmp87, tmp88)
    tmp90 = tmp38 + tmp43
    tmp91 = libdevice.sin(tmp90)
    tmp92 = tmp91 * tmp69
    tmp93 = libdevice.cos(tmp90)
    tmp94 = tmp93 * tmp74
    tmp95 = tmp92 + tmp94
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp35, tmp95, tmp96)
    tmp98 = tl.where(tmp22, tmp89, tmp97)
    tmp99 = tmp81 - tmp98
    tmp102 = tl.load(in_ptr0 + (2*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp103 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp104 = tmp26 * tmp103
    tmp105 = tmp104 * tmp29
    tmp106 = tmp102 - tmp105
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp22, tmp106, tmp107)
    tmp109 = tl.load(in_ptr0 + (2*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp110 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp111 = tmp41 * tmp110
    tmp112 = tmp111 * tmp44
    tmp113 = tmp109 + tmp112
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp35, tmp113, tmp114)
    tmp116 = tl.where(tmp22, tmp108, tmp115)
    tmp118 = tmp116 * tmp117
    tmp119 = tl.full([1], 10.0, tl.float64)
    tmp120 = tmp1 * tmp119
    tmp121 = tmp118 * tmp120
    tmp122 = tmp101 + tmp121
    tmp123 = tl.where(tmp100, tmp122, tmp101)
    tl.store(in_out_ptr0 + (x2), tmp99, xmask)
    tl.store(out_ptr0 + (x2), tmp123, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/rm/crm7rmnm3cg3lrxtalennjghtrmsurg4vycilxlvft5faaab2dxl.py
# Topologically Sorted Source Nodes: [unbind, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, unbind_5, getitem_37, yaw_1, delta_1, next_yaw_1, getitem_36, target, where, any_1, getitem_23, le, getitem_24, and_, any_2, getitem_25, per_part], Original ATen: [aten.unbind, aten.abs, aten.mul, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.unsqueeze, aten.select, aten.add, aten.cat, aten.where, aten.any, aten.le, aten.bitwise_and]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   and_ => bitwise_and
#   any_1 => any_1
#   any_2 => any_2
#   ceil => ceil
#   ceil_1 => ceil_1
#   count => clamp_min
#   delta_1 => mul_24
#   getitem_23 => unsqueeze_24
#   getitem_24 => unsqueeze_25
#   getitem_25 => unsqueeze_26
#   getitem_36 => unsqueeze_37
#   getitem_37 => unsqueeze_38
#   le => le
#   maximum => maximum
#   mul => mul
#   mul_1 => mul_1
#   next_yaw_1 => add_13
#   per_part => bitwise_and_1
#   target => cat_10
#   truediv => div
#   truediv_1 => div_1
#   unbind => unbind
#   unbind_5 => unbind_5
#   where => where_2
#   yaw_1 => select_2
# Graph fragment:
#   %arg10_1 : Tensor "b8[8][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %sub_7 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=sub_7]
#   %arg3_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %buf8 : Tensor  = PlaceHolder[target=buf8]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %any_2 : Tensor "b8[8, 3][3, 1]cuda:0" = PlaceHolder[target=any_2]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %abs_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_38 : Tensor "b8[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %select_2 : Tensor "f64[8][3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 1, 2), kwargs = {})
#   %mul_24 : Tensor "f64[8][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_12, %arg1_1), kwargs = {})
#   %add_13 : Tensor "f64[8][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_2, %mul_24), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_13, 1), kwargs = {})
#   %cat_10 : Tensor "f64[8, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_7, %unsqueeze_37], -1), kwargs = {})
#   %where_2 : Tensor "f64[8, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_38, %cat_10, %arg3_1), kwargs = {})
#   %any_1 : Tensor "b8[8, 4, 3][12, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%empty, -1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %le : Tensor "b8[8, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%arg2_1, %unsqueeze_24), kwargs = {})
#   %unsqueeze_25 : Tensor "b8[8, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%le, 2), kwargs = {})
#   %bitwise_and : Tensor "b8[8, 4, 3][12, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%any_1, %unsqueeze_25), kwargs = {})
#   %any_2 : Tensor "b8[8, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and, 1), kwargs = {})
#   %unsqueeze_26 : Tensor "b8[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[8, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%any_2, %unsqueeze_26), kwargs = {})
#   return %where_2,%any_2,%bitwise_and_1
triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4 = async_compile.triton('triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 824}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr2 + (x2), xmask)
    tmp22 = tl.load(in_ptr5 + (2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (1 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp29 = tl.load(in_ptr6 + (0))
    tmp30 = tl.broadcast_to(tmp29, [XBLOCK])
    tmp32 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr3 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr5 + (6 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp54 = tl.load(in_ptr5 + (7 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp58 = tl.load(in_ptr6 + (1))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp66 = tl.load(in_ptr5 + (12 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp69 = tl.load(in_ptr5 + (13 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp73 = tl.load(in_ptr6 + (2))
    tmp74 = tl.broadcast_to(tmp73, [XBLOCK])
    tmp81 = tl.load(in_ptr5 + (18 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr5 + (19 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr6 + (3))
    tmp89 = tl.broadcast_to(tmp88, [XBLOCK])
    tmp1 = (x0).to(tl.int32)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = (x0).to(tl.int64)
    tmp5 = (tmp4).to(tl.int64)
    tmp6 = tl.full([1], 2, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = tl.load(in_ptr1 + (2*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp1 >= tmp6
    tmp10 = tl.full([1], 3, tl.int64)
    tmp11 = tmp1 < tmp10
    tmp12 = tl.load(in_ptr2 + (2 + 3*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (1 + 2*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.load(in_ptr4 + (x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp12 + tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp9, tmp16, tmp17)
    tmp19 = tl.where(tmp7, tmp8, tmp18)
    tmp21 = tl.where(tmp0, tmp19, tmp20)
    tmp23 = tmp22.to(tl.int64)
    tmp24 = (tmp23 != 0)
    tmp26 = tmp25.to(tl.int64)
    tmp27 = (tmp26 != 0)
    tmp28 = tmp24 | tmp27
    tmp31 = tmp30.to(tl.float64)
    tmp33 = tl_math.abs(tmp32)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.full([1], 100.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = libdevice.ceil(tmp37)
    tmp40 = tl_math.abs(tmp39)
    tmp41 = tmp40 * tmp34
    tmp42 = tmp41 * tmp36
    tmp43 = libdevice.ceil(tmp42)
    tmp44 = tl.maximum(tmp38, tmp43, tl.PropagateNan.ALL)
    tmp45 = tl.full([1], 1.0, tl.float64)
    tmp46 = tl.maximum(tmp44, tmp45, tl.PropagateNan.ALL)
    tmp47 = tmp31 <= tmp46
    tmp48 = tmp28 & tmp47
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp52 = tmp51.to(tl.int64)
    tmp53 = (tmp52 != 0)
    tmp55 = tmp54.to(tl.int64)
    tmp56 = (tmp55 != 0)
    tmp57 = tmp53 | tmp56
    tmp60 = tmp59.to(tl.float64)
    tmp61 = tmp60 <= tmp46
    tmp62 = tmp57 & tmp61
    tmp63 = tmp62.to(tl.int64)
    tmp64 = (tmp63 != 0)
    tmp65 = tmp50 | tmp64
    tmp67 = tmp66.to(tl.int64)
    tmp68 = (tmp67 != 0)
    tmp70 = tmp69.to(tl.int64)
    tmp71 = (tmp70 != 0)
    tmp72 = tmp68 | tmp71
    tmp75 = tmp74.to(tl.float64)
    tmp76 = tmp75 <= tmp46
    tmp77 = tmp72 & tmp76
    tmp78 = tmp77.to(tl.int64)
    tmp79 = (tmp78 != 0)
    tmp80 = tmp65 | tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp90 = tmp89.to(tl.float64)
    tmp91 = tmp90 <= tmp46
    tmp92 = tmp87 & tmp91
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp80 | tmp94
    tmp96 = tmp95 & tmp0
    tl.store(out_ptr0 + (x2), tmp21, xmask)
    tl.store(in_out_ptr0 + (x2), tmp96, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ri/cri2sqfdlr4rzkumx2c3kc75xy6xj554l7karltdz4xz7fzx65a7.py
# Topologically Sorted Source Nodes: [unbind_8, gt, lt, and__2, gt_1, and__3, lt_1, and__4, outside, and__5], Original ATen: [aten.unbind, aten.gt, aten.lt, aten.bitwise_and, aten.bitwise_not]
# Source node to ATen node mapping:
#   and__2 => bitwise_and_2
#   and__3 => bitwise_and_3
#   and__4 => bitwise_and_4
#   and__5 => bitwise_and_5
#   gt => gt
#   gt_1 => gt_1
#   lt => lt
#   lt_1 => lt_1
#   outside => bitwise_not
#   unbind_8 => unbind_8
# Graph fragment:
#   %arg10_1 : Tensor "b8[8][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %where_2 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=where_2]
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%where_2, -1), kwargs = {})
#   %gt : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%getitem_17, -3.0), kwargs = {})
#   %lt : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%getitem_17, 5.0), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt, %lt), kwargs = {})
#   %gt_1 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%getitem_18, -4.0), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %gt_1), kwargs = {})
#   %lt_1 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%getitem_18, 3.0), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %lt_1), kwargs = {})
#   %bitwise_not : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_4,), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %bitwise_not), kwargs = {})
#   return %bitwise_and_5
triton_poi_fused_bitwise_and_bitwise_not_gt_lt_unbind_5 = async_compile.triton('triton_poi_fused_bitwise_and_bitwise_not_gt_lt_unbind_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_bitwise_and_bitwise_not_gt_lt_unbind_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_and_bitwise_not_gt_lt_unbind_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], -3.0, tl.float64)
    tmp3 = tmp1 > tmp2
    tmp4 = tl.full([1], 5.0, tl.float64)
    tmp5 = tmp1 < tmp4
    tmp6 = tmp3 & tmp5
    tmp8 = tl.full([1], -4.0, tl.float64)
    tmp9 = tmp7 > tmp8
    tmp10 = tmp6 & tmp9
    tmp11 = tl.full([1], 3.0, tl.float64)
    tmp12 = tmp7 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp0 & tmp14
    tl.store(out_ptr0 + (x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7h/c7hmae5d6acg5wk4yz3pqyqwygexaqpsffkzpm2sytgchrdbyphv.py
# Topologically Sorted Source Nodes: [where_3, add_20, ge, and__6], Original ATen: [aten.scalar_tensor, aten.where, aten.add, aten.ge, aten.bitwise_and]
# Source node to ATen node mapping:
#   add_20 => add_20
#   and__6 => bitwise_and_6
#   ge => ge
#   where_3 => full_default_2, where_5
# Graph fragment:
#   %arg12_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg10_1 : Tensor "b8[8][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg1_1 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %add_20 : Tensor "f64[8][1]cuda:0" = PlaceHolder[target=add_20]
#   %full_default_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%arg10_1, %arg1_1, %full_default_2), kwargs = {})
#   %add_20 : Tensor "f64[8][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %where_5), kwargs = {})
#   %ge : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_20, 14.999999999), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %ge), kwargs = {})
#   return %add_20,%bitwise_and_6
triton_poi_fused_add_bitwise_and_ge_scalar_tensor_where_6 = async_compile.triton('triton_poi_fused_add_bitwise_and_ge_scalar_tensor_where_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*i1', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_bitwise_and_ge_scalar_tensor_where_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 280}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bitwise_and_ge_scalar_tensor_where_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp2 = tl.load(in_ptr2 + (x0), xmask)
    tmp3 = tl.full([1], 0.0, tl.float64)
    tmp4 = tl.where(tmp1, tmp2, tmp3)
    tmp5 = tmp0 + tmp4
    tmp6 = tl.full([1], 14.999999999, tl.float64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp1 & tmp7
    tl.store(out_ptr0 + (x0), tmp5, xmask)
    tl.store(out_ptr1 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ly/clymztqgfhgrjavc6ymxovmvlobs2x5xwj465cwzzm45cwuxabqb.py
# Topologically Sorted Source Nodes: [getitem_39, where_2], Original ATen: [aten.unsqueeze, aten.where]
# Source node to ATen node mapping:
#   getitem_39 => unsqueeze_40
#   where_2 => where_4
# Graph fragment:
#   %arg10_1 : Tensor "b8[8][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg0_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg11_1 : Tensor "f64[8, 2][2, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %unsqueeze_40 : Tensor "b8[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %where_4 : Tensor "f64[8, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_40, %arg0_1, %arg11_1), kwargs = {})
#   return %where_4
triton_poi_fused_unsqueeze_where_7 = async_compile.triton('triton_poi_fused_unsqueeze_where_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_unsqueeze_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 520}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_unsqueeze_where_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tl.load(in_ptr2 + (x2), xmask)
    tmp3 = tl.where(tmp0, tmp1, tmp2)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1, arg2_1, arg3_1, arg5_1), ((8, 2), (8, ), (4, ), (8, 3), ()), ((2, 1), (1, ), (1, ), (3, 1), ()), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            buf0 = empty_strided_cuda((8, 4), (4, 1), torch.float64)
            buf1 = empty_strided_cuda((8, 4), (4, 1), torch.float64)
            buf3 = empty_strided_cuda((8, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, getitem_4, yaw, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, delta, truediv_4, sinc, add, truediv_3, heading, next_yaw], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.abs, aten.mul, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max, aten.sinc, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0.run(arg0_1, arg1_1, arg2_1, arg3_1, arg5_1.item(), buf0, buf1, buf3, 32, stream=raw_stream0)
            assert_size_stride(arg6_1, (2, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            buf2 = empty_strided_cuda((8, 4, 2), (8, 2, 1), torch.float64)
            buf4 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, unbind_2, unbind_3, getitem_4, getitem_11, yaw, c, mul_7, s, mul_8, sub, stack_1, mul_9, mul_10, add_3, add_4, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, mul_4, length, getitem_10, cos, stack, sin, translation, add_5, c_1, mul_11, s_1, mul_12, sub_1, stack_2, mul_13, mul_14, add_6, root], Original ATen: [aten.unbind, aten.unsqueeze, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.abs, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_1.run(buf4, arg0_1, arg1_1, arg2_1, buf0, buf1, arg3_1, arg6_1, buf3, 64, stream=raw_stream0)
            del buf0
            del buf1
            assert_size_stride(arg8_1, (3, 4, 2), (8, 2, 1), 'input')
            arg8_1 = copy_if_misaligned(arg8_1)
            buf5 = empty_strided_cuda((8, 4, 3, 4, 2), (96, 24, 8, 2, 1), torch.float64)
            buf7 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [getitem_19, unbind_4, getitem_17, pose, getitem_18, c_2, mul_19, s_2, mul_20, sub_4, stack_4, mul_21, mul_22, add_9, getitem_22, parts, triton_kernel_wrapper_mutation], Original ATen: [aten.unsqueeze, aten.unbind, aten.cat, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2.run(buf7, buf4, buf3, arg8_1, 768, stream=raw_stream0)
            del arg8_1
            del buf3
            del buf4
            buf6 = empty_strided_cuda((8, 4, 3, 2), (24, 6, 2, 1), torch.bool)
            assert_size_stride(arg9_1, (2, 4, 2), (8, 2, 1), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            # Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, triton_kernel_wrapper_mutation], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add]
            raw_stream0 = get_raw_stream(0)
            quad_sat_kernel_0.run(buf7, arg9_1, buf6, 3, 1, 1, stream=raw_stream0)
            del arg9_1
            del buf7
            assert_size_stride_grouped((arg10_1, arg4_1, arg7_1), ((8, ), (8, 2), (2, )), ((1, ), (2, 1), (1, )), 'input')
            arg10_1 = copy_if_misaligned(arg10_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg7_1 = copy_if_misaligned(arg7_1)
            buf9 = empty_strided_cuda((8, 2), (2, 1), torch.float64)
            buf10 = buf9; del buf9  # reuse
            buf18 = empty_strided_cuda((8, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_5, unbind_6, unbind_7, getitem_30, yaw_1, c_3, mul_27, s_3, mul_28, sub_5, stack_6, mul_29, mul_30, add_14, add_15, mul_24, delta_1, truediv_9, sinc_1, length_1, getitem_29, add_11, truediv_8, heading_1, cos_4, stack_5, sin_4, translation_1, add_16, next_yaw_1, c_4, mul_31, s_4, mul_32, sub_6, stack_7, mul_33, mul_34, add_17, root_1, getitem_38, mul_35, truediv_10, sub_8, sides_1, mul_36, truediv_11, add_18, mul_37, getitem_35, truediv_12, mul_38, wheels_1, where_1], Original ATen: [aten.unbind, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.div, aten.sinc, aten.unsqueeze, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3.run(buf10, arg0_1, arg1_1, arg3_1, arg5_1.item(), arg6_1, arg10_1, arg4_1, arg7_1, buf18, 16, stream=raw_stream0)
            del arg4_1
            del arg5_1
            del arg6_1
            del arg7_1
            buf11 = empty_strided_cuda((8, 3), (3, 1), torch.float64)
            buf12 = empty_strided_cuda((8, 3), (3, 1), torch.bool)
            buf13 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [unbind, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, unbind_5, getitem_37, yaw_1, delta_1, next_yaw_1, getitem_36, target, where, any_1, getitem_23, le, getitem_24, and_, any_2, getitem_25, per_part], Original ATen: [aten.unbind, aten.abs, aten.mul, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.unsqueeze, aten.select, aten.add, aten.cat, aten.where, aten.any, aten.le, aten.bitwise_and]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4.run(buf13, arg10_1, buf10, arg3_1, arg0_1, arg1_1, buf6, arg2_1, buf11, 24, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del buf6
            buf14 = empty_strided_cuda((8, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [unbind_8, gt, lt, and__2, gt_1, and__3, lt_1, and__4, outside, and__5], Original ATen: [aten.unbind, aten.gt, aten.lt, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_and_bitwise_not_gt_lt_unbind_5.run(arg10_1, buf11, buf14, 8, stream=raw_stream0)
            assert_size_stride(arg12_1, (8, ), (1, ), 'input')
            arg12_1 = copy_if_misaligned(arg12_1)
            buf15 = empty_strided_cuda((8, ), (1, ), torch.float64)
            buf16 = empty_strided_cuda((8, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [where_3, add_20, ge, and__6], Original ATen: [aten.scalar_tensor, aten.where, aten.add, aten.ge, aten.bitwise_and]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bitwise_and_ge_scalar_tensor_where_6.run(arg12_1, arg10_1, arg1_1, buf15, buf16, 8, stream=raw_stream0)
            del arg12_1
            del arg1_1
            assert_size_stride(arg11_1, (8, 2), (2, 1), 'input')
            arg11_1 = copy_if_misaligned(arg11_1)
            buf17 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [getitem_39, where_2], Original ATen: [aten.unsqueeze, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_unsqueeze_where_7.run(arg10_1, arg0_1, arg11_1, buf17, 16, stream=raw_stream0)
            del arg0_1
            del arg10_1
            del arg11_1
        return (buf13, buf14, buf16, buf15, buf17, buf18, buf11, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((8, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((8, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((8, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((), (), device='cpu', dtype=torch.float64)
    arg6_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((2, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg11_1 = rand_strided((8, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
