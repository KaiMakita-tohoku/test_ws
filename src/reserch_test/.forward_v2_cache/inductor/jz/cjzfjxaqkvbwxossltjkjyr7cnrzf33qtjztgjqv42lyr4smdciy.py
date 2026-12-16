# AOT ID: ['36_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/gy/cgylliixxftx7ddotzqqgmdvl26rm6ts5bhzvbac2lbvz3uvzayz.py
# Topologically Sorted Source Nodes: [s, getitem_1, mul_1, independent, getitem_2, cos, sin], Original ATen: [aten.stack, aten.slice, aten.mul, aten.add, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos => cos
#   getitem_1 => slice_2
#   getitem_2 => select
#   independent => add_1
#   mul_1 => mul_1
#   s => cat, full_default, unsqueeze_1, unsqueeze_2
#   sin => sin
# Graph fragment:
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %full_default : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2048, 32, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_2 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %select : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 1), kwargs = {})
#   %cos : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 2), kwargs = {})
#   %cat : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %unsqueeze_1, %unsqueeze_2], -1), kwargs = {})
#   return %cat
triton_poi_fused_add_cos_mul_select_sin_slice_stack_0 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145728}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp14 = tl.load(in_ptr0 + (1))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp16 = tl.where(tmp13, tmp15, 0.0)
    tmp17 = tl.load(in_ptr1 + (1))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.where(tmp13, tmp18, 0.0)
    tmp20 = tl.load(in_ptr2 + (4 + 6*x1), tmp13, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp16 + tmp21
    tmp23 = libdevice.cos(tmp22)
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp13, tmp23, tmp24)
    tmp26 = tmp0 >= tmp11
    tmp27 = tl.full([1], 3, tl.int64)
    tmp28 = tmp0 < tmp27
    tmp29 = tl.load(in_ptr0 + (1))
    tmp30 = tl.broadcast_to(tmp29, [XBLOCK])
    tmp31 = tl.where(tmp26, tmp30, 0.0)
    tmp32 = tl.load(in_ptr1 + (1))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp34 = tl.where(tmp26, tmp33, 0.0)
    tmp35 = tl.load(in_ptr2 + (4 + 6*x1), tmp26, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp31 + tmp36
    tmp38 = libdevice.sin(tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp26, tmp38, tmp39)
    tmp41 = tl.where(tmp13, tmp25, tmp40)
    tmp42 = tl.where(tmp6, tmp9, tmp41)
    tl.store(out_ptr0 + (x2), tmp42, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xx/cxxuocfzmujby6kuhzwuvbozxudet5wx2v3qcwe44ns724hplkm2.py
# Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, t, getitem_3, cos_1, sin_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_1 => cos_1
#   getitem_1 => slice_2
#   getitem_3 => select_1
#   independent => add_1
#   mul_1 => mul_1
#   sin_1 => sin_1
#   t => cat_1, full_default_1, unsqueeze_4, unsqueeze_5
# Graph fragment:
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %slice_2 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %full_default_1 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2048, 32, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_1 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_1, 2), kwargs = {})
#   %sin_1 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %unsqueeze_4, %unsqueeze_5], -1), kwargs = {})
#   return %cat_1
triton_poi_fused_add_cos_mul_select_sin_slice_stack_1 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145728}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp14 = tl.load(in_ptr0 + (2))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp16 = tl.where(tmp13, tmp15, 0.0)
    tmp17 = tl.load(in_ptr1 + (2))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.where(tmp13, tmp18, 0.0)
    tmp20 = tl.load(in_ptr2 + (5 + 6*x1), tmp13, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp16 + tmp21
    tmp23 = libdevice.cos(tmp22)
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp13, tmp23, tmp24)
    tmp26 = tmp0 >= tmp11
    tmp27 = tl.full([1], 3, tl.int64)
    tmp28 = tmp0 < tmp27
    tmp29 = tl.load(in_ptr0 + (2))
    tmp30 = tl.broadcast_to(tmp29, [XBLOCK])
    tmp31 = tl.where(tmp26, tmp30, 0.0)
    tmp32 = tl.load(in_ptr1 + (2))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp34 = tl.where(tmp26, tmp33, 0.0)
    tmp35 = tl.load(in_ptr2 + (5 + 6*x1), tmp26, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp31 + tmp36
    tmp38 = libdevice.sin(tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp26, tmp38, tmp39)
    tmp41 = tl.where(tmp13, tmp25, tmp40)
    tmp42 = tl.where(tmp6, tmp9, tmp41)
    tl.store(out_ptr0 + (x2), tmp42, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lk/clk7bsswiaucmpujnvats4gj2ubg5aurev5rw7dfklyjd5grfmpv.py
# Topologically Sorted Source Nodes: [unbind_3, neg_1, stack_6, neg_2, neg_3, neg_4, reshape, local], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
# Source node to ATen node mapping:
#   local => div_1
#   neg_1 => neg_1
#   neg_2 => neg_2
#   neg_3 => neg_3
#   neg_4 => neg_4
#   reshape => view_41
#   stack_6 => cat_16, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40
#   unbind_3 => unbind_3
# Graph fragment:
#   %arg17_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg17_1, -1), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %neg_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_3, 0), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %neg_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 0), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %cat_16 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_33, %unsqueeze_34, %unsqueeze_35, %unsqueeze_36, %unsqueeze_37, %unsqueeze_38, %unsqueeze_39, %unsqueeze_40],), kwargs = {})
#   %view_41 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [4, 2]), kwargs = {})
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_41, 2), kwargs = {})
#   return %div_1
triton_poi_fused_div_neg_stack_unbind_view_2 = async_compile.triton('triton_poi_fused_div_neg_stack_unbind_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_div_neg_stack_unbind_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_neg_stack_unbind_view_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (0))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = -tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp6, tmp10, tmp11)
    tmp13 = tmp4 >= tmp5
    tmp14 = tl.full([1], 2, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr0 + (1))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.where(tmp16, tmp18, 0.0)
    tmp20 = -tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp16, tmp20, tmp21)
    tmp23 = tmp4 >= tmp14
    tmp24 = tl.full([1], 3, tl.int64)
    tmp25 = tmp4 < tmp24
    tmp26 = tmp23 & tmp25
    tmp27 = tl.load(in_ptr0 + (0))
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK])
    tmp29 = tl.where(tmp26, tmp28, 0.0)
    tmp30 = tmp4 >= tmp24
    tmp31 = tl.full([1], 4, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = tl.load(in_ptr0 + (1))
    tmp35 = tl.broadcast_to(tmp34, [XBLOCK])
    tmp36 = tl.where(tmp33, tmp35, 0.0)
    tmp37 = -tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp33, tmp37, tmp38)
    tmp40 = tmp4 >= tmp31
    tmp41 = tl.full([1], 5, tl.int64)
    tmp42 = tmp4 < tmp41
    tmp43 = tmp40 & tmp42
    tmp44 = tl.load(in_ptr0 + (0))
    tmp45 = tl.broadcast_to(tmp44, [XBLOCK])
    tmp46 = tl.where(tmp43, tmp45, 0.0)
    tmp47 = tmp4 >= tmp41
    tmp48 = tl.full([1], 6, tl.int64)
    tmp49 = tmp4 < tmp48
    tmp50 = tmp47 & tmp49
    tmp51 = tl.load(in_ptr0 + (1))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp53 = tl.where(tmp50, tmp52, 0.0)
    tmp54 = tmp4 >= tmp48
    tmp55 = tl.full([1], 7, tl.int64)
    tmp56 = tmp4 < tmp55
    tmp57 = tmp54 & tmp56
    tmp58 = tl.load(in_ptr0 + (0))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp60 = tl.where(tmp57, tmp59, 0.0)
    tmp61 = -tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp57, tmp61, tmp62)
    tmp64 = tmp0 >= tmp55
    tmp65 = tl.full([1], 8, tl.int64)
    tmp66 = tmp0 < tmp65
    tmp67 = tl.load(in_ptr0 + (1))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp69 = tl.where(tmp64, tmp68, 0.0)
    tmp70 = tl.where(tmp57, tmp63, tmp69)
    tmp71 = tl.where(tmp50, tmp53, tmp70)
    tmp72 = tl.where(tmp43, tmp46, tmp71)
    tmp73 = tl.where(tmp33, tmp39, tmp72)
    tmp74 = tl.where(tmp26, tmp29, tmp73)
    tmp75 = tl.where(tmp16, tmp22, tmp74)
    tmp76 = tl.where(tmp6, tmp12, tmp75)
    tmp77 = tl.full([1], 0.5, tl.float64)
    tmp78 = tmp76 * tmp77
    tl.store(out_ptr0 + (x0), tmp78, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/cb/ccb4my3g2ti2qhikzoz5oy4ihzvolywho7aebnogaz5f5bvapjbf.py
# Topologically Sorted Source Nodes: [getitem, mul, pose, unbind_5, getitem_71, c_4, mul_30, s_4, mul_31, sub_15, stack_8, mul_32, mul_33, add_23, getitem_74, parts], Original ATen: [aten.slice, aten.mul, aten.add, aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.sin, aten.sub, aten.stack]
# Source node to ATen node mapping:
#   add_23 => add_23
#   c_4 => cos_10
#   getitem => slice_1
#   getitem_71 => select_40, unsqueeze_45, unsqueeze_46
#   getitem_74 => slice_33, unsqueeze_49, unsqueeze_50
#   mul => mul
#   mul_30 => mul_33
#   mul_31 => mul_34
#   mul_32 => mul_35
#   mul_33 => mul_36
#   parts => add_24
#   pose => add
#   s_4 => sin_10
#   stack_8 => cat_18, unsqueeze_47, unsqueeze_48
#   sub_15 => sub_15
#   unbind_5 => unbind_5
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg18_1 : Tensor "f64[3, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %slice_1 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[2048, 32, 1, 3][96, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[2048, 32, 1, 1, 3][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_45, 3), kwargs = {})
#   %select_40 : Tensor "f64[2048, 32, 1, 1][96, 3, 3, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_46, 4, 2), kwargs = {})
#   %cos_10 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_40,), kwargs = {})
#   %mul_33 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_10, %getitem_11), kwargs = {})
#   %sin_10 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_40,), kwargs = {})
#   %mul_34 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_10, %getitem_12), kwargs = {})
#   %sub_15 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[2048, 32, 3, 4, 1][384, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_15, 4), kwargs = {})
#   %mul_35 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_10, %getitem_11), kwargs = {})
#   %mul_36 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_10, %getitem_12), kwargs = {})
#   %add_23 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %mul_36), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[2048, 32, 3, 4, 1][384, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_23, 4), kwargs = {})
#   %cat_18 : Tensor "f64[2048, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_47, %unsqueeze_48], -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[2048, 32, 1, 3][96, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[2048, 32, 1, 1, 3][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_49, 3), kwargs = {})
#   %slice_33 : Tensor "f64[2048, 32, 1, 1, 2][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_50, 4, 0, 2), kwargs = {})
#   %add_24 : Tensor "f64[2048, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_18, %slice_33), kwargs = {})
#   return %add_24
triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_3 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 26214432}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1572864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x2 = xindex // 24
    x1 = ((xindex // 2) % 12)
    x4 = xindex
    tmp47 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr2 + (x0 + 6*x2), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (2))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp6, tmp11, 0.0)
    tmp13 = tl.load(in_ptr2 + (2 + 6*x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = libdevice.cos(tmp15)
    tmp17 = tl.load(in_ptr3 + (2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 * tmp17
    tmp19 = libdevice.sin(tmp15)
    tmp20 = tl.load(in_ptr3 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp18 - tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp6, tmp22, tmp23)
    tmp25 = tmp0 >= tmp5
    tmp26 = tl.full([1], 2, tl.int64)
    tmp27 = tmp0 < tmp26
    tmp28 = tl.load(in_ptr0 + (2))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp30 = tl.where(tmp25, tmp29, 0.0)
    tmp31 = tl.load(in_ptr1 + (2))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp33 = tl.where(tmp25, tmp32, 0.0)
    tmp34 = tl.load(in_ptr2 + (2 + 6*x2), tmp25, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp30 + tmp35
    tmp37 = libdevice.sin(tmp36)
    tmp38 = tl.load(in_ptr3 + (2*x1), tmp25, eviction_policy='evict_last', other=0.0)
    tmp39 = tmp37 * tmp38
    tmp40 = libdevice.cos(tmp36)
    tmp41 = tl.load(in_ptr3 + (1 + 2*x1), tmp25, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp39 + tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp25, tmp43, tmp44)
    tmp46 = tl.where(tmp6, tmp24, tmp45)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tmp52 = tmp46 + tmp51
    tl.store(out_ptr0 + (x4), tmp52, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/rn/crnmpcyyzl7lvesuyakig5zd5jj3un5kmmyklgpqh6foqys5rvth.py
# Topologically Sorted Source Nodes: [q_1], Original ATen: [aten.expand, aten.clone]
# Source node to ATen node mapping:
#   q_1 => clone_1, expand_17
# Graph fragment:
#   %arg19_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %expand_17 : Tensor "f64[2048, 32, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg19_1, [2048, 32, 3, 2, 4, 2]), kwargs = {})
#   %clone_1 : Tensor "f64[2048, 32, 3, 2, 4, 2][1536, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_17,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_expand_4 = async_compile.triton('triton_poi_fused_clone_expand_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 50331776}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3145728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 16)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x2), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tb/ctbz5on2ndmzpbiqdkjdkdatf6tmzltdijelwx4utwwofjngyqfa.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_14 => select_9
#   t_2 => view_11
#   t_3 => mm, view_12
# Graph fragment:
#   %bmm_2 : Tensor "f64[65536, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   return %mm
triton_poi_fused_mm_select_view_5 = async_compile.triton('triton_poi_fused_mm_select_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (16 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (20 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (24 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (28 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7z/c7znrkzag2de4kt6rvqg54oaind45n3siqbl22ouwwvwzbqsjfdo.py
# Topologically Sorted Source Nodes: [unsqueeze, roll, p_edge, expand_1, roll_1, q_edge, expand_2, edges, getitem_75, neg_5, axes, getitem_76], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes => cat_20, unsqueeze_52, unsqueeze_53
#   edges => cat_19
#   expand_1 => expand_13
#   expand_2 => expand_14
#   getitem_75 => select_41
#   getitem_76 => select_42
#   neg_5 => neg_5
#   p_edge => sub_16
#   q_edge => sub_17
#   roll => add_25, fmod, index, iota
#   roll_1 => add_26, fmod_1, index_1, iota_1
#   unsqueeze => unsqueeze_51
# Graph fragment:
#   %add_24 : Tensor "f64[2048, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=add_24]
#   %arg19_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %unsqueeze_51 : Tensor "f64[2048, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, -3), kwargs = {})
#   %iota : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_25 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_25, 4), kwargs = {})
#   %index : Tensor "f64[2048, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_51, [None, None, None, None, %fmod]), kwargs = {})
#   %sub_16 : Tensor "f64[2048, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %unsqueeze_51), kwargs = {})
#   %expand_13 : Tensor "f64[2048, 32, 3, 2, 4, 2][768, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_16, [2048, 32, 3, 2, 4, 2]), kwargs = {})
#   %iota_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_26 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_26, 4), kwargs = {})
#   %index_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg19_1, [None, %fmod_1]), kwargs = {})
#   %sub_17 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %arg19_1), kwargs = {})
#   %expand_14 : Tensor "f64[2048, 32, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_17, [2048, 32, 3, 2, 4, 2]), kwargs = {})
#   %cat_19 : Tensor "f64[2048, 32, 3, 2, 8, 2][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_13, %expand_14], -2), kwargs = {})
#   %select_41 : Tensor "f64[2048, 32, 3, 2, 8][3072, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_19, 5, 1), kwargs = {})
#   %neg_5 : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_41,), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[2048, 32, 3, 2, 8, 1][1536, 48, 16, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 5), kwargs = {})
#   %select_42 : Tensor "f64[2048, 32, 3, 2, 8][3072, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_19, 5, 0), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[2048, 32, 3, 2, 8, 1][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_42, 5), kwargs = {})
#   %cat_20 : Tensor "f64[2048, 32, 3, 2, 8, 2][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_52, %unsqueeze_53], -1), kwargs = {})
#   return %cat_20
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_6 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 100663296}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_6(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6291456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x3 = xindex // 32
    x2 = ((xindex // 16) % 2)
    x4 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 4, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 8*x3), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 8*x3), tmp14, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2), tmp23, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x2), tmp23, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp24 - tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp23, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp19, tmp28)
    tmp30 = -tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp6, tmp30, tmp31)
    tmp33 = tmp0 >= tmp5
    tmp34 = tl.full([1], 2, tl.int64)
    tmp35 = tmp0 < tmp34
    tmp36 = (x1).to(tl.int32)
    tmp37 = tl.full([1], 0, tl.int64)
    tmp38 = tmp36 >= tmp37
    tmp39 = (x1).to(tl.int64)
    tmp40 = (tmp39).to(tl.int64)
    tmp41 = tl.full([1], 4, tl.int64)
    tmp42 = tmp40 < tmp41
    tmp43 = tmp42 & tmp33
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 8*x3), tmp43, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 8*x3), tmp43, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2), tmp52, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x2), tmp52, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tl.store(out_ptr0 + (x4), tmp61, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/td/ctdgwc5sdfyalw2nse3h2fvh5d4hk55d7jl6gpydw4u662pbllnf.py
# Topologically Sorted Source Nodes: [unsqueeze, p], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   p => clone, expand_15
#   unsqueeze => unsqueeze_51
# Graph fragment:
#   %add_24 : Tensor "f64[2048, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=add_24]
#   %unsqueeze_51 : Tensor "f64[2048, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, -3), kwargs = {})
#   %expand_15 : Tensor "f64[2048, 32, 3, 2, 4, 2][768, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_51, [2048, 32, 3, 2, 4, 2]), kwargs = {})
#   %clone : Tensor "f64[2048, 32, 3, 2, 4, 2][1536, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_15,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_clone_expand_unsqueeze_7 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 62914560}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3145728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 8)
    x2 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/42/c42way7j4hc65fgeub4yojkm3fiijgxj34mzfhbc3yvp5wq3d6ud.py
# Topologically Sorted Source Nodes: [einsum, unbind, phi, sub, radius, ratio, clamp, angle, sub_1, roots, add_2, add_3, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_2 => add_2
#   add_3 => add_3
#   angle => acos
#   clamp => clamp_max, clamp_min
#   einsum => permute_8, view_5, view_6
#   phi => atan2
#   radius => hypot
#   ratio => div
#   remainder => remainder
#   roots => cat_2, unsqueeze_12, unsqueeze_13
#   roots_1 => sub_2
#   sub => sub
#   sub_1 => sub_1
#   unbind => unbind
# Graph fragment:
#   %bmm_1 : Tensor "f64[65536, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_5 : Tensor "f64[2048, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [2048, 32, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[2048, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [2048, 32, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %atan2 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_2, %getitem_1), kwargs = {})
#   %sub : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %hypot), kwargs = {})
#   %clamp_min : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, -1), kwargs = {})
#   %clamp_max : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 1), kwargs = {})
#   %acos : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max,), kwargs = {})
#   %sub_1 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 2), kwargs = {})
#   %add_2 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_2 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_12, %unsqueeze_13], -1), kwargs = {})
#   %add_3 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_2, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_3, 6.283185307179586), kwargs = {})
#   %sub_2 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   return %sub_2
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_8 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2097152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp7 = tl.load(in_ptr0 + (2 + 3*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr0 + (1 + 3*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tl.load(in_ptr0 + (3*x1), tmp6, eviction_policy='evict_last', other=0.0)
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
    tmp26 = tl.load(in_ptr0 + (2 + 3*x1), tmp23, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 3*x1), tmp23, eviction_policy='evict_last', other=0.0)
    tmp28 = libdevice.atan2(tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (3*x1), tmp23, eviction_policy='evict_last', other=0.0)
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
    tl.store(out_ptr0 + (x2), tmp55, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/4w/c4wngqmxf7plyjtd4o5qr3cvdjcne3v4wtipqpyyis2f2dbwyqlu.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_14 => select_9
#   getitem_15 => select_10
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1
# Graph fragment:
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   return %mm_1
triton_poi_fused_mm_select_view_9 = async_compile.triton('triton_poi_fused_mm_select_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_9(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (32 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (36 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (40 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (44 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/rt/crt36cuaf4drlg2i4q2hvkwokd772wzvo6hc77trswypreqbjjha.py
# Topologically Sorted Source Nodes: [p, amax, q_1, amin, sub_18, lt, amax_1, amin_1, sub_19, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   amax => amax
#   amax_1 => amax_1
#   amin => amin
#   amin_1 => amin_1
#   any_1 => any_6
#   gap => bitwise_or
#   lt => lt
#   lt_1 => lt_1
#   p => view_44
#   q_1 => view_47
#   sub_18 => sub_18
#   sub_19 => sub_19
# Graph fragment:
#   %bmm_8 : Tensor "f64[393216, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_8]
#   %bmm_9 : Tensor "f64[393216, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %view_44 : Tensor "f64[2048, 32, 3, 2, 4, 8][6144, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2048, 32, 3, 2, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_44, [-2]), kwargs = {})
#   %view_47 : Tensor "f64[2048, 32, 3, 2, 4, 8][6144, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2048, 32, 3, 2, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_47, [-2]), kwargs = {})
#   %sub_18 : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_18), kwargs = {})
#   %amax_1 : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_47, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_44, [-2]), kwargs = {})
#   %sub_19 : Tensor "f64[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_19), kwargs = {})
#   %bitwise_or : Tensor "b8[2048, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_6 : Tensor "b8[2048, 32, 3, 2][192, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_6
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_10 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 524288, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 786432, 'r0_': 201326592}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_10(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 393216
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (8 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr0 + (16 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr0 + (24 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr1 + (r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (8 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr1 + (16 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr1 + (24 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp14 = tl.full([1, 1], 1e-12, tl.float64)
    tmp15 = tmp13 - tmp14
    tmp16 = tmp6 < tmp15
    tmp17 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp18 = tl.maximum(tmp17, tmp10, tl.PropagateNan.ALL)
    tmp19 = tl.maximum(tmp18, tmp12, tl.PropagateNan.ALL)
    tmp20 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp21 = tl.minimum(tmp20, tmp3, tl.PropagateNan.ALL)
    tmp22 = tl.minimum(tmp21, tmp5, tl.PropagateNan.ALL)
    tmp23 = tmp22 - tmp14
    tmp24 = tmp19 < tmp23
    tmp25 = tmp16 | tmp24
    tmp26 = tmp25.to(tl.int64)
    tmp27 = (tmp26 != 0)
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
    tmp30 = tl.where(r0_mask, tmp28, False)
    tmp31 = triton_helpers.any(tmp30, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp31, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/se/csej55cs4fwtwjxcyurjd564tdtuzubfzwaekzibthsdwz33qblc.py
# Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem_10, q, getitem_11, abs_1, admissible, getitem_7, getitem_8, getitem_9, e, getitem_12], Original ATen: [aten.slice, aten.mul, aten.add, aten.select, aten.stack, aten.abs, aten.le, aten.where]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   admissible => le
#   e => where
#   getitem_1 => slice_2
#   getitem_10 => select_5
#   getitem_11 => select_6
#   getitem_12 => select_7
#   getitem_7 => select_2
#   getitem_8 => select_3
#   getitem_9 => select_4
#   independent => add_1
#   mul_1 => mul_1
#   q => cat_3, full_default_2, unsqueeze_14, unsqueeze_15, unsqueeze_16, unsqueeze_17
# Graph fragment:
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %sub_2 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %slice_2 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %select_5 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 0), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[2048, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_5, 2), kwargs = {})
#   %select_6 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[2048, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %abs_1 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_2,), kwargs = {})
#   %le : Tensor "b8[2048, 32, 2][64, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %select_2 : Tensor "b8[2048, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le, 2, 0), kwargs = {})
#   %select_3 : Tensor "f64[2048, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_2, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[2048, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_2, 2, 1), kwargs = {})
#   %where : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_2, %select_3, %select_4), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 2), kwargs = {})
#   %select_7 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 2), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[2048, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2048, 32, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_3 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_14, %unsqueeze_15, %unsqueeze_16, %unsqueeze_17, %full_default_2], -1), kwargs = {})
#   return %cat_3
triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11 = async_compile.triton('triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5242880}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 327680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 5)
    x1 = xindex // 5
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (0))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp6, tmp11, 0.0)
    tmp13 = tl.load(in_ptr2 + (3 + 6*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp6, tmp15, tmp16)
    tmp18 = tmp4 >= tmp5
    tmp19 = tl.full([1], 2, tl.int64)
    tmp20 = tmp4 < tmp19
    tmp21 = tmp18 & tmp20
    tmp22 = tl.load(in_ptr0 + (1))
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK])
    tmp24 = tl.where(tmp21, tmp23, 0.0)
    tmp25 = tl.load(in_ptr1 + (1))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp27 = tl.where(tmp21, tmp26, 0.0)
    tmp28 = tl.load(in_ptr2 + (4 + 6*x1), tmp21, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp21, tmp30, tmp31)
    tmp33 = tmp4 >= tmp19
    tmp34 = tl.full([1], 3, tl.int64)
    tmp35 = tmp4 < tmp34
    tmp36 = tmp33 & tmp35
    tmp37 = tl.load(in_ptr3 + (2*x1), tmp36, eviction_policy='evict_last', other=0.0)
    tmp38 = tl_math.abs(tmp37)
    tmp39 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp40 = tmp38 <= tmp39
    tmp41 = tl.load(in_ptr3 + (1 + 2*x1), tmp36, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp40, tmp37, tmp41)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp36, tmp42, tmp43)
    tmp45 = tmp4 >= tmp34
    tmp46 = tl.full([1], 4, tl.int64)
    tmp47 = tmp4 < tmp46
    tmp48 = tmp45 & tmp47
    tmp49 = tl.load(in_ptr0 + (2))
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK])
    tmp51 = tl.where(tmp48, tmp50, 0.0)
    tmp52 = tl.load(in_ptr1 + (2))
    tmp53 = tl.broadcast_to(tmp52, [XBLOCK])
    tmp54 = tl.where(tmp48, tmp53, 0.0)
    tmp55 = tl.load(in_ptr2 + (5 + 6*x1), tmp48, eviction_policy='evict_last', other=0.0)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp51 + tmp56
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp48, tmp57, tmp58)
    tmp60 = tmp0 >= tmp46
    tmp61 = tl.full([1], 5, tl.int64)
    tmp62 = tmp0 < tmp61
    tmp63 = tl.full([1], 0.0, tl.float64)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp60, tmp63, tmp64)
    tmp66 = tl.where(tmp48, tmp59, tmp65)
    tmp67 = tl.where(tmp36, tmp44, tmp66)
    tmp68 = tl.where(tmp21, tmp32, tmp67)
    tmp69 = tl.where(tmp6, tmp17, tmp68)
    tl.store(out_ptr0 + (x2), tmp69, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ny/cnysj6r2xq6oiswa52myfpcrhl2taf43xwc34qqazrdpgxe62x7a.py
# Topologically Sorted Source Nodes: [nan_to_num, angle_1, co, mul_2, sub_5, getitem_17, mul_3, add_6, si, getitem_18, mul_4, rot, angle_2, co_1, mul_5, sub_6, getitem_24, mul_6, add_8, si_1, getitem_25, mul_7, rot_1, angle_3, co_2, mul_8, sub_7, getitem_31, mul_9, add_10, si_2, getitem_32, mul_10, rot_2, angle_4, co_3, mul_11, sub_8, getitem_38, mul_12, add_12, si_3, getitem_39, mul_13, rot_3, angle_5, co_4, mul_14, sub_9, getitem_45, mul_15, add_14, si_4, getitem_46, mul_16, rot_4], Original ATen: [aten.nan_to_num, aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
# Source node to ATen node mapping:
#   add_10 => add_10
#   add_12 => add_12
#   add_14 => add_14
#   add_6 => add_6
#   add_8 => add_8
#   angle_1 => select_11, unsqueeze_19, unsqueeze_20
#   angle_2 => select_15, unsqueeze_21, unsqueeze_22
#   angle_3 => select_19, unsqueeze_23, unsqueeze_24
#   angle_4 => select_23, unsqueeze_25, unsqueeze_26
#   angle_5 => select_27, unsqueeze_27, unsqueeze_28
#   co => cos_2
#   co_1 => cos_3
#   co_2 => cos_4
#   co_3 => cos_5
#   co_4 => cos_6
#   getitem_17 => select_12
#   getitem_18 => select_13
#   getitem_24 => select_16
#   getitem_25 => select_17
#   getitem_31 => select_20
#   getitem_32 => select_21
#   getitem_38 => select_24
#   getitem_39 => select_25
#   getitem_45 => select_28
#   getitem_46 => select_29
#   mul_10 => mul_13
#   mul_11 => mul_14
#   mul_12 => mul_15
#   mul_13 => mul_16
#   mul_14 => mul_17
#   mul_15 => mul_18
#   mul_16 => mul_19
#   mul_2 => mul_5
#   mul_3 => mul_6
#   mul_4 => mul_7
#   mul_5 => mul_8
#   mul_6 => mul_9
#   mul_7 => mul_10
#   mul_8 => mul_11
#   mul_9 => mul_12
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   rot => add_7
#   rot_1 => add_9
#   rot_2 => add_11
#   rot_3 => add_13
#   rot_4 => add_15
#   si => sin_2
#   si_1 => sin_3
#   si_2 => sin_4
#   si_3 => sin_5
#   si_4 => sin_6
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sub_7 => sub_7
#   sub_8 => sub_8
#   sub_9 => sub_9
# Graph fragment:
#   %cat_3 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg14_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %eq_4 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %select_11 : Tensor "f64[2048, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 0), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[2048, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_11, 2), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[2048, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_19, 3), kwargs = {})
#   %cos_2 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_20,), kwargs = {})
#   %mul_5 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %arg12_1), kwargs = {})
#   %sub_5 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_2), kwargs = {})
#   %select_12 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 2), kwargs = {})
#   %mul_6 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %select_12), kwargs = {})
#   %add_6 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %sin_2 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_20,), kwargs = {})
#   %select_13 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg15_1, 0, 2), kwargs = {})
#   %mul_7 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %select_13), kwargs = {})
#   %add_7 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %mul_7), kwargs = {})
#   %select_15 : Tensor "f64[2048, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[2048, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_15, 2), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[2048, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_21, 3), kwargs = {})
#   %cos_3 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_22,), kwargs = {})
#   %mul_8 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %arg12_1), kwargs = {})
#   %sub_6 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_3), kwargs = {})
#   %select_16 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 3), kwargs = {})
#   %mul_9 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %select_16), kwargs = {})
#   %add_8 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %mul_9), kwargs = {})
#   %sin_3 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_22,), kwargs = {})
#   %select_17 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg15_1, 0, 3), kwargs = {})
#   %mul_10 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %select_17), kwargs = {})
#   %add_9 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_8, %mul_10), kwargs = {})
#   %select_19 : Tensor "f64[2048, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 2), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[2048, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_19, 2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[2048, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_23, 3), kwargs = {})
#   %cos_4 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_24,), kwargs = {})
#   %mul_11 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_4, %arg12_1), kwargs = {})
#   %sub_7 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_4), kwargs = {})
#   %select_20 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 4), kwargs = {})
#   %mul_12 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %select_20), kwargs = {})
#   %add_10 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %mul_12), kwargs = {})
#   %sin_4 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_24,), kwargs = {})
#   %select_21 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg15_1, 0, 4), kwargs = {})
#   %mul_13 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %select_21), kwargs = {})
#   %add_11 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %mul_13), kwargs = {})
#   %select_23 : Tensor "f64[2048, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 3), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[2048, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_23, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[2048, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_25, 3), kwargs = {})
#   %cos_5 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_26,), kwargs = {})
#   %mul_14 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %arg12_1), kwargs = {})
#   %sub_8 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_5), kwargs = {})
#   %select_24 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 5), kwargs = {})
#   %mul_15 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %select_24), kwargs = {})
#   %add_12 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %mul_15), kwargs = {})
#   %sin_5 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_26,), kwargs = {})
#   %select_25 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg15_1, 0, 5), kwargs = {})
#   %mul_16 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_5, %select_25), kwargs = {})
#   %add_13 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %mul_16), kwargs = {})
#   %select_27 : Tensor "f64[2048, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 4), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[2048, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_27, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[2048, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_27, 3), kwargs = {})
#   %cos_6 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_28,), kwargs = {})
#   %mul_17 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %arg12_1), kwargs = {})
#   %sub_9 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_6), kwargs = {})
#   %select_28 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 6), kwargs = {})
#   %mul_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %select_28), kwargs = {})
#   %add_14 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %mul_18), kwargs = {})
#   %sin_6 : Tensor "f64[2048, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_28,), kwargs = {})
#   %select_29 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg15_1, 0, 6), kwargs = {})
#   %mul_19 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_6, %select_29), kwargs = {})
#   %add_15 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %mul_19), kwargs = {})
#   return %expand_4,%expand_6,%expand_8,%expand_10,%expand_12
triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12 = async_compile.triton('triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 47186712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 589824
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 9
    x0 = (xindex % 9)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x1), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr2 + (18 + x0), None, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (18 + x0), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (1 + 5*x1), None, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (27 + x0), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr3 + (27 + x0), None, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr0 + (2 + 5*x1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr2 + (36 + x0), None, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr3 + (36 + x0), None, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr0 + (3 + 5*x1), None, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr2 + (45 + x0), None, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr3 + (45 + x0), None, eviction_policy='evict_last')
    tmp75 = tl.load(in_ptr0 + (4 + 5*x1), None, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr2 + (54 + x0), None, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr3 + (54 + x0), None, eviction_policy='evict_last')
    tmp1 = tl.full([1], float("inf"), tl.float64)
    tmp2 = tmp0 == tmp1
    tmp3 = tl.full([1], float("-inf"), tl.float64)
    tmp4 = tmp0 == tmp3
    tmp5 = libdevice.isnan(tmp0).to(tl.int1)
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.where(tmp5, tmp6, tmp0)
    tmp8 = tl.full([1], -1.7976931348623157e+308, tl.float64)
    tmp9 = tl.where(tmp4, tmp8, tmp7)
    tmp10 = tl.full([1], 1.7976931348623157e+308, tl.float64)
    tmp11 = tl.where(tmp2, tmp10, tmp9)
    tmp12 = libdevice.cos(tmp11)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tmp15 - tmp12
    tmp18 = tmp16 * tmp17
    tmp19 = tmp14 + tmp18
    tmp20 = libdevice.sin(tmp11)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 + tmp22
    tmp25 = tmp24 == tmp1
    tmp26 = tmp24 == tmp3
    tmp27 = libdevice.isnan(tmp24).to(tl.int1)
    tmp28 = tl.where(tmp27, tmp6, tmp24)
    tmp29 = tl.where(tmp26, tmp8, tmp28)
    tmp30 = tl.where(tmp25, tmp10, tmp29)
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tmp31 * tmp13
    tmp33 = tmp15 - tmp31
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 + tmp35
    tmp37 = libdevice.sin(tmp30)
    tmp39 = tmp37 * tmp38
    tmp40 = tmp36 + tmp39
    tmp42 = tmp41 == tmp1
    tmp43 = tmp41 == tmp3
    tmp44 = libdevice.isnan(tmp41).to(tl.int1)
    tmp45 = tl.where(tmp44, tmp6, tmp41)
    tmp46 = tl.where(tmp43, tmp8, tmp45)
    tmp47 = tl.where(tmp42, tmp10, tmp46)
    tmp48 = libdevice.cos(tmp47)
    tmp49 = tmp48 * tmp13
    tmp50 = tmp15 - tmp48
    tmp52 = tmp50 * tmp51
    tmp53 = tmp49 + tmp52
    tmp54 = libdevice.sin(tmp47)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp53 + tmp56
    tmp59 = tmp58 == tmp1
    tmp60 = tmp58 == tmp3
    tmp61 = libdevice.isnan(tmp58).to(tl.int1)
    tmp62 = tl.where(tmp61, tmp6, tmp58)
    tmp63 = tl.where(tmp60, tmp8, tmp62)
    tmp64 = tl.where(tmp59, tmp10, tmp63)
    tmp65 = libdevice.cos(tmp64)
    tmp66 = tmp65 * tmp13
    tmp67 = tmp15 - tmp65
    tmp69 = tmp67 * tmp68
    tmp70 = tmp66 + tmp69
    tmp71 = libdevice.sin(tmp64)
    tmp73 = tmp71 * tmp72
    tmp74 = tmp70 + tmp73
    tmp76 = tmp75 == tmp1
    tmp77 = tmp75 == tmp3
    tmp78 = libdevice.isnan(tmp75).to(tl.int1)
    tmp79 = tl.where(tmp78, tmp6, tmp75)
    tmp80 = tl.where(tmp77, tmp8, tmp79)
    tmp81 = tl.where(tmp76, tmp10, tmp80)
    tmp82 = libdevice.cos(tmp81)
    tmp83 = tmp82 * tmp13
    tmp84 = tmp15 - tmp82
    tmp86 = tmp84 * tmp85
    tmp87 = tmp83 + tmp86
    tmp88 = libdevice.sin(tmp81)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp87 + tmp90
    tl.store(out_ptr0 + (x2), tmp23, None)
    tl.store(out_ptr1 + (x2), tmp40, None)
    tl.store(out_ptr2 + (x2), tmp57, None)
    tl.store(out_ptr3 + (x2), tmp74, None)
    tl.store(out_ptr4 + (x2), tmp91, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ps/cps7mgeu4d3vnzpavexekyjsillucumsnyq43uddjfut72vywgpk.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   rotation => view_18
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
# Graph fragment:
#   %bmm_3 : Tensor "f64[65536, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   return %cat_5
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 29884416}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 4) % 4)
    x0 = (xindex % 4)
    x2 = xindex // 16
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 3, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 3, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (3*(x1) + 9*x2 + (x0)), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 4, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (3 + 4*(x1) + 16*x2 + ((-3) + x0)), tmp19, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.where(tmp13, tmp15, tmp20)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp6, tmp21, tmp22)
    tmp24 = tmp0 >= tmp5
    tmp25 = tl.full([1], 4, tl.int64)
    tmp26 = tmp0 < tmp25
    tmp27 = tl.load(in_ptr1 + (12 + x0 + 4*((-3) + x1) + 16*x2), tmp24, other=0.0)
    tmp28 = tl.where(tmp6, tmp23, tmp27)
    tl.store(out_ptr0 + (x3), tmp28, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/bo/cbofku755rfbxsj6xmewotuyuylrmshjf6f2sqcznlr3bnyjng2z.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   rotation => view_18
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19
# Graph fragment:
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   return %mm_2
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (48 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (52 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (56 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (60 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6i/c6ide4plhc27jjwbwkhlru6cnaqskwo75ywxxitjg6hqqq5lwc4y.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   cat_2 => cat_6
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   rotation => view_18
#   rotation_1 => view_23
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24
# Graph fragment:
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   return %mm_3
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (64 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (68 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (72 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (76 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tq/ctqddrihc7gojwepwh3a5eiunu43smgc6au5l56w56g6hvciuzk6.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   cat_2 => cat_6
#   cat_4 => cat_8
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   getitem_34 => slice_15, slice_16
#   getitem_35 => slice_17
#   getitem_36 => select_22
#   rotation => view_18
#   rotation_1 => view_23
#   rotation_2 => view_28
#   t_10 => mm_4, view_29
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24, view_25
#   t_9 => cat_9
# Graph fragment:
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   %view_25 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2048, 32, 4, 4]), kwargs = {})
#   %view_28 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [2048, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_28, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_17], -2), kwargs = {})
#   %view_29 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [262144, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_29, %select_22), kwargs = {})
#   return %mm_4
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_16 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_16(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (80 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (84 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (88 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (92 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ko/ckofwgosmp73wuvhkhtlrvqvnmq5jter776djifhwojuywuf5kyn.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   cat_2 => cat_6
#   cat_4 => cat_8
#   cat_6 => cat_10
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   getitem_34 => slice_15, slice_16
#   getitem_35 => slice_17
#   getitem_36 => select_22
#   getitem_41 => slice_20, slice_21
#   getitem_42 => slice_22
#   getitem_43 => select_26
#   rotation => view_18
#   rotation_1 => view_23
#   rotation_2 => view_28
#   rotation_3 => view_33
#   t_10 => mm_4, view_29, view_30
#   t_11 => cat_11
#   t_12 => mm_5, view_34
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24, view_25
#   t_9 => cat_9
# Graph fragment:
#   %cat_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   %view_25 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2048, 32, 4, 4]), kwargs = {})
#   %view_28 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [2048, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_28, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_17], -2), kwargs = {})
#   %view_29 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [262144, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_29, %select_22), kwargs = {})
#   %view_30 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2048, 32, 4, 4]), kwargs = {})
#   %view_33 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [2048, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_10 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_33, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_10, %slice_22], -2), kwargs = {})
#   %view_34 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [262144, 4]), kwargs = {})
#   %select_26 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_34, %select_26), kwargs = {})
#   return %mm_5
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_17 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_17(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (96 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (100 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (104 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (108 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ij/cijzin275i6qm4p6s6fh2u4y4pmw6k56cximjr5gaobj7nxbnkfd.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_4
#   cat_2 => cat_6
#   cat_4 => cat_8
#   cat_6 => cat_10
#   cat_8 => cat_12
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   getitem_34 => slice_15, slice_16
#   getitem_35 => slice_17
#   getitem_36 => select_22
#   getitem_41 => slice_20, slice_21
#   getitem_42 => slice_22
#   getitem_43 => select_26
#   getitem_48 => slice_25, slice_26
#   getitem_49 => slice_27
#   getitem_50 => select_30
#   rotation => view_18
#   rotation_1 => view_23
#   rotation_2 => view_28
#   rotation_3 => view_33
#   rotation_4 => view_38
#   t_10 => mm_4, view_29, view_30
#   t_11 => cat_11
#   t_12 => mm_5, view_34, view_35
#   t_13 => cat_13
#   t_14 => mm_6, view_39
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24, view_25
#   t_9 => cat_9
# Graph fragment:
#   %cat_13 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg13_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   %view_25 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2048, 32, 4, 4]), kwargs = {})
#   %view_28 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [2048, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_28, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_17], -2), kwargs = {})
#   %view_29 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [262144, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_29, %select_22), kwargs = {})
#   %view_30 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2048, 32, 4, 4]), kwargs = {})
#   %view_33 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [2048, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_10 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_33, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_10, %slice_22], -2), kwargs = {})
#   %view_34 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [262144, 4]), kwargs = {})
#   %select_26 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_34, %select_26), kwargs = {})
#   %view_35 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2048, 32, 4, 4]), kwargs = {})
#   %view_38 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [2048, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_38, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_13 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_12, %slice_27], -2), kwargs = {})
#   %view_39 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [262144, 4]), kwargs = {})
#   %select_30 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_39, %select_30), kwargs = {})
#   return %mm_6
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_18 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_18(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (4*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (112 + x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 4*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (116 + x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (2 + 4*x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (120 + x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3 + 4*x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (124 + x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sq/csqvz2tybeyn3blykslbpyl53sqbzsxt6h57hwgjty6wbnn7nzzj.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50, getitem_51, getitem_52, mul_17, tool, getitem_58, unbind_1, getitem_61, getitem, mul, pose, getitem_56, getitem_57, c_1, mul_18, s_1, mul_19, sub_10, stack_4, mul_20, mul_21, add_18, ee, sub_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.unbind, aten.cos, aten.sin, aten.sub, aten.stack]
# Source node to ATen node mapping:
#   add_18 => add_18
#   c_1 => cos_7
#   cat => cat_4
#   cat_2 => cat_6
#   cat_4 => cat_8
#   cat_6 => cat_10
#   cat_8 => cat_12
#   ee => add_19
#   getitem => slice_1
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   getitem_34 => slice_15, slice_16
#   getitem_35 => slice_17
#   getitem_36 => select_22
#   getitem_41 => slice_20, slice_21
#   getitem_42 => slice_22
#   getitem_43 => select_26
#   getitem_48 => slice_25, slice_26
#   getitem_49 => slice_27
#   getitem_50 => select_30
#   getitem_51 => select_31, slice_28
#   getitem_52 => select_32, slice_29
#   getitem_56 => slice_30
#   getitem_57 => select_38
#   getitem_58 => slice_31
#   getitem_61 => slice_32
#   mul => mul
#   mul_17 => mul_20
#   mul_18 => mul_21
#   mul_19 => mul_22
#   mul_20 => mul_23
#   mul_21 => mul_24
#   pose => add
#   rotation => view_18
#   rotation_1 => view_23
#   rotation_2 => view_28
#   rotation_3 => view_33
#   rotation_4 => view_38
#   s_1 => sin_7
#   stack_4 => cat_14, unsqueeze_29, unsqueeze_30
#   sub_10 => sub_10
#   sub_11 => sub_11
#   t_10 => mm_4, view_29, view_30
#   t_11 => cat_11
#   t_12 => mm_5, view_34, view_35
#   t_13 => cat_13
#   t_14 => mm_6, view_39, view_40
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24, view_25
#   t_9 => cat_9
#   tool => add_16
#   unbind_1 => unbind_1
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %mm_6 : Tensor "f64[262144, 4][4, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %arg16_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %cat_14 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   %view_25 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2048, 32, 4, 4]), kwargs = {})
#   %view_28 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [2048, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_28, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_17], -2), kwargs = {})
#   %view_29 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [262144, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_29, %select_22), kwargs = {})
#   %view_30 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2048, 32, 4, 4]), kwargs = {})
#   %view_33 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [2048, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_10 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_33, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_10, %slice_22], -2), kwargs = {})
#   %view_34 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [262144, 4]), kwargs = {})
#   %select_26 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_34, %select_26), kwargs = {})
#   %view_35 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2048, 32, 4, 4]), kwargs = {})
#   %view_38 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [2048, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_38, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_13 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_12, %slice_27], -2), kwargs = {})
#   %view_39 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [262144, 4]), kwargs = {})
#   %select_30 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_39, %select_30), kwargs = {})
#   %view_40 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2048, 32, 4, 4]), kwargs = {})
#   %slice_28 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_40, 2, 0, 3), kwargs = {})
#   %select_31 : Tensor "f64[2048, 32, 3][512, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_28, 3, 3), kwargs = {})
#   %slice_29 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_40, 2, 0, 3), kwargs = {})
#   %select_32 : Tensor "f64[2048, 32, 3][512, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_29, 3, 0), kwargs = {})
#   %mul_20 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_32, 0.11), kwargs = {})
#   %add_16 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_31, %mul_20), kwargs = {})
#   %slice_31 : Tensor "f64[2048, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_16, 2, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%slice_31, -1), kwargs = {})
#   %slice_32 : Tensor "f64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg16_1, 0, 0, 2), kwargs = {})
#   %slice_1 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %slice_30 : Tensor "f64[2048, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add, 2, 0, 2), kwargs = {})
#   %select_38 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add, 2, 2), kwargs = {})
#   %cos_7 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_38,), kwargs = {})
#   %mul_21 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_3), kwargs = {})
#   %sin_7 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_38,), kwargs = {})
#   %mul_22 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_4), kwargs = {})
#   %sub_10 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 2), kwargs = {})
#   %mul_23 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_3), kwargs = {})
#   %mul_24 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_4), kwargs = {})
#   %add_18 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %mul_24), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %cat_14 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_29, %unsqueeze_30], -1), kwargs = {})
#   %add_19 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_30, %cat_14), kwargs = {})
#   %sub_11 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_32, %add_19), kwargs = {})
#   return %cat_14,%sub_11
triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_19 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145776}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp61 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp64 = tl.load(in_ptr2 + (x0 + 6*x1), None)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (2))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp6, tmp11, 0.0)
    tmp13 = tl.load(in_ptr2 + (2 + 6*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = libdevice.cos(tmp15)
    tmp17 = tl.load(in_ptr3 + (3 + 16*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + (16*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp19 = tl.full([1], 0.11, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = tmp17 + tmp20
    tmp22 = tmp16 * tmp21
    tmp23 = libdevice.sin(tmp15)
    tmp24 = tl.load(in_ptr3 + (7 + 16*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr3 + (4 + 16*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp25 * tmp19
    tmp27 = tmp24 + tmp26
    tmp28 = tmp23 * tmp27
    tmp29 = tmp22 - tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp6, tmp29, tmp30)
    tmp32 = tmp0 >= tmp5
    tmp33 = tl.full([1], 2, tl.int64)
    tmp34 = tmp0 < tmp33
    tmp35 = tl.load(in_ptr0 + (2))
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK])
    tmp37 = tl.where(tmp32, tmp36, 0.0)
    tmp38 = tl.load(in_ptr1 + (2))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp40 = tl.where(tmp32, tmp39, 0.0)
    tmp41 = tl.load(in_ptr2 + (2 + 6*x1), tmp32, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp37 + tmp42
    tmp44 = libdevice.sin(tmp43)
    tmp45 = tl.load(in_ptr3 + (3 + 16*x1), tmp32, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr3 + (16*x1), tmp32, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.full([1], 0.11, tl.float64)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp45 + tmp48
    tmp50 = tmp44 * tmp49
    tmp51 = libdevice.cos(tmp43)
    tmp52 = tl.load(in_ptr3 + (7 + 16*x1), tmp32, eviction_policy='evict_last', other=0.0)
    tmp53 = tl.load(in_ptr3 + (4 + 16*x1), tmp32, eviction_policy='evict_last', other=0.0)
    tmp54 = tmp53 * tmp47
    tmp55 = tmp52 + tmp54
    tmp56 = tmp51 * tmp55
    tmp57 = tmp50 + tmp56
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp32, tmp57, tmp58)
    tmp60 = tl.where(tmp6, tmp31, tmp59)
    tmp65 = tmp63 * tmp64
    tmp66 = tmp62 + tmp65
    tmp67 = tmp66 + tmp60
    tmp68 = tmp61 - tmp67
    tl.store(in_out_ptr0 + (x2), tmp68, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/t6/ct6vu5r5v4qa64cz7vrmqog66je5xmsrzctnyhutwa2q3rxbhjvv.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50, getitem, mul, pose, getitem_53, getitem_54, getitem_55, atan2_1, yaw], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.atan2]
# Source node to ATen node mapping:
#   atan2_1 => atan2_1
#   cat => cat_4
#   cat_2 => cat_6
#   cat_4 => cat_8
#   cat_6 => cat_10
#   cat_8 => cat_12
#   getitem => slice_1
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_20 => slice_5, slice_6
#   getitem_21 => slice_7
#   getitem_22 => select_14
#   getitem_27 => slice_10, slice_11
#   getitem_28 => slice_12
#   getitem_29 => select_18
#   getitem_34 => slice_15, slice_16
#   getitem_35 => slice_17
#   getitem_36 => select_22
#   getitem_41 => slice_20, slice_21
#   getitem_42 => slice_22
#   getitem_43 => select_26
#   getitem_48 => slice_25, slice_26
#   getitem_49 => slice_27
#   getitem_50 => select_30
#   getitem_53 => select_33
#   getitem_54 => select_34, select_35
#   getitem_55 => select_36, select_37
#   mul => mul
#   pose => add
#   rotation => view_18
#   rotation_1 => view_23
#   rotation_2 => view_28
#   rotation_3 => view_33
#   rotation_4 => view_38
#   t_10 => mm_4, view_29, view_30
#   t_11 => cat_11
#   t_12 => mm_5, view_34, view_35
#   t_13 => cat_13
#   t_14 => mm_6, view_39, view_40
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_5
#   t_6 => mm_2, view_19, view_20
#   t_7 => cat_7
#   t_8 => mm_3, view_24, view_25
#   t_9 => cat_9
#   yaw => add_17
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %mm_6 : Tensor "f64[262144, 4][4, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %view_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [262144, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2048, 32, 4, 4]), kwargs = {})
#   %view_18 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [2048, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_18, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_7], -2), kwargs = {})
#   %view_19 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [262144, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %select_14), kwargs = {})
#   %view_20 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2048, 32, 4, 4]), kwargs = {})
#   %view_23 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [2048, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_20, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_12], -2), kwargs = {})
#   %view_24 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [262144, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_24, %select_18), kwargs = {})
#   %view_25 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2048, 32, 4, 4]), kwargs = {})
#   %view_28 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [2048, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_28, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_25, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_17], -2), kwargs = {})
#   %view_29 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [262144, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_29, %select_22), kwargs = {})
#   %view_30 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2048, 32, 4, 4]), kwargs = {})
#   %view_33 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [2048, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_10 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_33, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_30, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_10, %slice_22], -2), kwargs = {})
#   %view_34 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [262144, 4]), kwargs = {})
#   %select_26 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_34, %select_26), kwargs = {})
#   %view_35 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2048, 32, 4, 4]), kwargs = {})
#   %view_38 : Tensor "f64[2048, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [2048, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[2048, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[2048, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[2048, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_38, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[2048, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_35, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_13 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_12, %slice_27], -2), kwargs = {})
#   %view_39 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [262144, 4]), kwargs = {})
#   %select_30 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[262144, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_39, %select_30), kwargs = {})
#   %view_40 : Tensor "f64[2048, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2048, 32, 4, 4]), kwargs = {})
#   %slice_1 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %select_33 : Tensor "f64[2048, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add, 2, 2), kwargs = {})
#   %select_34 : Tensor "f64[2048, 32, 4][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_40, 2, 1), kwargs = {})
#   %select_35 : Tensor "f64[2048, 32][512, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_34, 2, 0), kwargs = {})
#   %select_36 : Tensor "f64[2048, 32, 4][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_40, 2, 0), kwargs = {})
#   %select_37 : Tensor "f64[2048, 32][512, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_36, 2, 0), kwargs = {})
#   %atan2_1 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%select_35, %select_37), kwargs = {})
#   %add_17 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_33, %atan2_1), kwargs = {})
#   return %add_17
triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_20 = async_compile.triton('triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (2))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (2 + 6*x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (4 + 16*x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (16*x0), None, eviction_policy='evict_last')
    tmp5 = tmp3 * tmp4
    tmp6 = tmp1 + tmp5
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tmp6 + tmp9
    tl.store(out_ptr0 + (x0), tmp10, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qe/cqefjnwfcu352cwsshhcm7o55udroxyq3v6ow3qu4xn4fm5lwxb7.py
# Topologically Sorted Source Nodes: [getitem_61, getitem, mul, pose, getitem_56, ee, sub_11, unbind_2, unbind_3, neg_1, stack_6, neg_2, neg_3, neg_4, reshape, local, unbind_4, getitem_64, sub_13, getitem_67, c_3, mul_26, s_3, mul_27, sub_14, stack_7, mul_28, mul_29, add_21, neg, c_2, mul_22, s_2, mul_23, sub_12, stack_5, mul_24, mul_25, add_20, getitem_70, box], Original ATen: [aten.slice, aten.mul, aten.add, aten.sub, aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.select, aten.unsqueeze, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   add_20 => add_20
#   add_21 => add_21
#   box => add_22
#   c_2 => cos_8
#   c_3 => cos_9
#   ee => add_19
#   getitem => slice_1
#   getitem_56 => slice_30
#   getitem_61 => slice_32
#   getitem_64 => select_39
#   getitem_67 => unsqueeze_41
#   getitem_70 => unsqueeze_44
#   local => div_1
#   mul => mul
#   mul_22 => mul_25
#   mul_23 => mul_26
#   mul_24 => mul_27
#   mul_25 => mul_28
#   mul_26 => mul_29
#   mul_27 => mul_30
#   mul_28 => mul_31
#   mul_29 => mul_32
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   neg_3 => neg_3
#   neg_4 => neg_4
#   pose => add
#   reshape => view_41
#   s_2 => sin_8
#   s_3 => sin_9
#   stack_5 => cat_15, unsqueeze_31, unsqueeze_32
#   stack_6 => cat_16, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40
#   stack_7 => cat_17, unsqueeze_42, unsqueeze_43
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_14 => sub_14
#   unbind_2 => unbind_2
#   unbind_3 => unbind_3
#   unbind_4 => unbind_4
# Graph fragment:
#   %arg16_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %add_17 : Tensor "f64[2048, 32][32, 1]cuda:0" = PlaceHolder[target=add_17]
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_1]
#   %sub_11 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_11]
#   %slice_32 : Tensor "f64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg16_1, 0, 0, 2), kwargs = {})
#   %slice_1 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %slice_30 : Tensor "f64[2048, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add, 2, 0, 2), kwargs = {})
#   %add_19 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_30, %cat_14), kwargs = {})
#   %sub_11 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_32, %add_19), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%sub_11, -1), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg17_1, -1), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %neg_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_3, 0), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %neg_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 0), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %cat_16 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_33, %unsqueeze_34, %unsqueeze_35, %unsqueeze_36, %unsqueeze_37, %unsqueeze_38, %unsqueeze_39, %unsqueeze_40],), kwargs = {})
#   %view_41 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [4, 2]), kwargs = {})
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_41, 2), kwargs = {})
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_1, -1), kwargs = {})
#   %select_39 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg16_1, 0, 2), kwargs = {})
#   %sub_13 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_39, %add_17), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_13, 2), kwargs = {})
#   %cos_9 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_41,), kwargs = {})
#   %mul_29 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_9, %getitem_9), kwargs = {})
#   %sin_9 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_41,), kwargs = {})
#   %mul_30 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_9, %getitem_10), kwargs = {})
#   %sub_14 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_29, %mul_30), kwargs = {})
#   %unsqueeze_42 : Tensor "f64[2048, 32, 4, 1][128, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_14, 3), kwargs = {})
#   %mul_31 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_9, %getitem_9), kwargs = {})
#   %mul_32 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_9, %getitem_10), kwargs = {})
#   %add_21 : Tensor "f64[2048, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %mul_32), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[2048, 32, 4, 1][128, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_21, 3), kwargs = {})
#   %cat_17 : Tensor "f64[2048, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_42, %unsqueeze_43], -1), kwargs = {})
#   %neg : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%add_17,), kwargs = {})
#   %cos_8 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%neg,), kwargs = {})
#   %mul_25 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_5), kwargs = {})
#   %sin_8 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%neg,), kwargs = {})
#   %mul_26 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_6), kwargs = {})
#   %sub_12 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_25, %mul_26), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_12, 2), kwargs = {})
#   %mul_27 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_5), kwargs = {})
#   %mul_28 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_6), kwargs = {})
#   %add_20 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %mul_28), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[2048, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_20, 2), kwargs = {})
#   %cat_15 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[2048, 32, 1, 2][64, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_15, 2), kwargs = {})
#   %add_22 : Tensor "f64[2048, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_17, %unsqueeze_44), kwargs = {})
#   return %expand_21
triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_21 = async_compile.triton('triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8912896}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x2 = xindex // 8
    x1 = ((xindex // 2) % 4)
    x4 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp11 = tmp9 - tmp10
    tmp12 = libdevice.cos(tmp11)
    tmp13 = tl.load(in_ptr2 + (2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = libdevice.sin(tmp11)
    tmp16 = tl.load(in_ptr2 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 - tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp0 >= tmp5
    tmp22 = tl.full([1], 2, tl.int64)
    tmp23 = tmp0 < tmp22
    tmp24 = tl.load(in_ptr0 + (2))
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK])
    tmp26 = tl.where(tmp21, tmp25, 0.0)
    tmp27 = tl.load(in_ptr1 + (x2), tmp21, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = libdevice.sin(tmp28)
    tmp30 = tl.load(in_ptr2 + (2*x1), tmp21, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp29 * tmp30
    tmp32 = libdevice.cos(tmp28)
    tmp33 = tl.load(in_ptr2 + (1 + 2*x1), tmp21, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp31 + tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp21, tmp35, tmp36)
    tmp38 = tl.where(tmp6, tmp20, tmp37)
    tmp39 = -tmp10
    tmp40 = libdevice.cos(tmp39)
    tmp41 = tl.load(in_ptr3 + (2*x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp40 * tmp41
    tmp43 = libdevice.sin(tmp39)
    tmp44 = tl.load(in_ptr3 + (1 + 2*x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp42 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp6, tmp46, tmp47)
    tmp49 = -tmp27
    tmp50 = libdevice.sin(tmp49)
    tmp51 = tl.load(in_ptr3 + (2*x2), tmp21, eviction_policy='evict_last', other=0.0)
    tmp52 = tmp50 * tmp51
    tmp53 = libdevice.cos(tmp49)
    tmp54 = tl.load(in_ptr3 + (1 + 2*x2), tmp21, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp52 + tmp55
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp21, tmp56, tmp57)
    tmp59 = tl.where(tmp6, tmp48, tmp58)
    tmp60 = tmp38 + tmp59
    tl.store(out_ptr0 + (x4), tmp60, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jn/cjnqw3b6gqallgyxustujsrvbphyrgv5bgezsydelehy6p6rcspn.py
# Topologically Sorted Source Nodes: [roll_2, p_edge_1, roll_3, q_edge_1, expand_4, edges_1, getitem_77, neg_6, axes_1, getitem_78], Original ATen: [aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes_1 => cat_22, unsqueeze_54, unsqueeze_55
#   edges_1 => cat_21
#   expand_4 => expand_20
#   getitem_77 => select_43
#   getitem_78 => select_44
#   neg_6 => neg_6
#   p_edge_1 => sub_20
#   q_edge_1 => sub_21
#   roll_2 => add_27, fmod_2, index_2, iota_2
#   roll_3 => add_28, fmod_3, index_3, iota_3
# Graph fragment:
#   %expand_21 : Tensor "f64[2048, 32, 4, 2][256, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_21]
#   %arg20_1 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=arg20_1]
#   %iota_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_27 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %fmod_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_27, 4), kwargs = {})
#   %index_2 : Tensor "f64[2048, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_22, [None, None, %fmod_2]), kwargs = {})
#   %sub_20 : Tensor "f64[2048, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_2, %add_22), kwargs = {})
#   %iota_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_28 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 1), kwargs = {})
#   %fmod_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_28, 4), kwargs = {})
#   %index_3 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg20_1, [%fmod_3]), kwargs = {})
#   %sub_21 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_3, %arg20_1), kwargs = {})
#   %expand_20 : Tensor "f64[2048, 32, 4, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_21, [2048, 32, 4, 2]), kwargs = {})
#   %cat_21 : Tensor "f64[2048, 32, 8, 2][512, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_19, %expand_20], -2), kwargs = {})
#   %select_43 : Tensor "f64[2048, 32, 8][512, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 3, 1), kwargs = {})
#   %neg_6 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_43,), kwargs = {})
#   %unsqueeze_54 : Tensor "f64[2048, 32, 8, 1][256, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 3), kwargs = {})
#   %select_44 : Tensor "f64[2048, 32, 8][512, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 3, 0), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[2048, 32, 8, 1][512, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_44, 3), kwargs = {})
#   %cat_22 : Tensor "f64[2048, 32, 8, 2][512, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55], -1), kwargs = {})
#   return %cat_22
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_22 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16777216}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_22(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x2 = xindex // 16
    x3 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 4, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 8*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 8*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4)))), tmp23, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1)), tmp23, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp24 - tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp23, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp19, tmp28)
    tmp30 = -tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp6, tmp30, tmp31)
    tmp33 = tmp0 >= tmp5
    tmp34 = tl.full([1], 2, tl.int64)
    tmp35 = tmp0 < tmp34
    tmp36 = (x1).to(tl.int32)
    tmp37 = tl.full([1], 0, tl.int64)
    tmp38 = tmp36 >= tmp37
    tmp39 = (x1).to(tl.int64)
    tmp40 = (tmp39).to(tl.int64)
    tmp41 = tl.full([1], 4, tl.int64)
    tmp42 = tmp40 < tmp41
    tmp43 = tmp42 & tmp33
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 8*x2), tmp43, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 8*x2), tmp43, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4)))), tmp52, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1)), tmp52, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tl.store(out_ptr0 + (x3), tmp61, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ef/cefzkuktwzo72w46xfvnhb3or6chzrlxbti272jff7ptpo7mxut7.py
# Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, einsum, unbind, sub, radius, ratio, abs_1, admissible, isfinite, all_1, sub_3, ge, all_2, and_, add_4, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_4, ge_2, all_4, and__6, add_5, le_3, all_5, valid, invert, collision, invert_1, p_1, amax_2, q_2, amin_2, sub_22, lt_2, amax_3, amin_3, sub_23, lt_3, gap_1, any_3, invert_2, invert_3, and__8, valid_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.eq, aten.ne, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.sum, aten.mv, aten._unsafe_view, aten.bitwise_not, aten.any, aten.amax, aten.amin, aten.lt, aten.bitwise_or]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_4
#   add_4 => add_4
#   add_5 => add_5
#   admissible => le
#   all_1 => any_1, logical_not, logical_not_1
#   all_2 => any_2, logical_not_2, logical_not_3
#   all_3 => any_3, logical_not_4, logical_not_5
#   all_4 => any_4, logical_not_6, logical_not_7
#   all_5 => any_5, logical_not_8, logical_not_9
#   amax_2 => amax_2
#   amax_3 => amax_3
#   amin_2 => amin_2
#   amin_3 => amin_3
#   and_ => bitwise_and
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   and__3 => bitwise_and_3
#   and__4 => bitwise_and_4
#   and__5 => bitwise_and_5
#   and__6 => bitwise_and_6
#   and__8 => bitwise_and_8
#   any_3 => any_8
#   collision => any_7
#   einsum => permute_8, view_5, view_6
#   elbow => mul_2, sum_1, view_7, view_8
#   eq => eq_2
#   gap_1 => bitwise_or_1
#   ge => ge
#   ge_1 => ge_1
#   ge_2 => ge_2
#   getitem_1 => slice_2
#   independent => add_1
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   invert_2 => bitwise_not_2
#   invert_3 => bitwise_not_3
#   isfinite => abs_2, eq, mul_3, ne
#   isfinite_1 => abs_3, eq_1, mul_4, ne_1
#   le_1 => le_1
#   le_2 => le_2
#   le_3 => le_3
#   lt_2 => lt_2
#   lt_3 => lt_3
#   mul_1 => mul_1
#   p_1 => view_50
#   q_2 => view_53
#   radius => hypot
#   ratio => div
#   sub => sub
#   sub_22 => sub_22
#   sub_23 => sub_23
#   sub_3 => sub_3
#   sub_4 => sub_4
#   sum_1 => sum_2
#   unbind => unbind
#   valid => bitwise_and_7
#   valid_1 => bitwise_and_9
# Graph fragment:
#   %bmm_10 : Tensor "f64[65536, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %bmm_11 : Tensor "f64[65536, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_11]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg7_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %any_1 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_1]
#   %any_2 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_2]
#   %any_3 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_3]
#   %bmm_1 : Tensor "f64[65536, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %sub_2 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %cat_3 : Tensor "f64[2048, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bitwise_and_4 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_4]
#   %cat : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0" = PlaceHolder[target=cat]
#   %arg6_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %any_4 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_4]
#   %any_5 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_5]
#   %bitwise_and_7 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_7]
#   %any_6 : Tensor "b8[2048, 32, 3, 2][192, 6, 2, 1]cuda:0" = PlaceHolder[target=any_6]
#   %any_8 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=any_8]
#   %slice_2 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %view_5 : Tensor "f64[2048, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [2048, 32, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[2048, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [2048, 32, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %sub : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %hypot), kwargs = {})
#   %abs_1 : Tensor "f64[2048, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_2,), kwargs = {})
#   %le : Tensor "b8[2048, 32, 2][64, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %eq : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_1, %add_1), kwargs = {})
#   %abs_2 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_1,), kwargs = {})
#   %ne : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_2, inf), kwargs = {})
#   %mul_3 : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %logical_not : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_3,), kwargs = {})
#   %any_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %sub_3 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg7_1, 1e-10), kwargs = {})
#   %ge : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_1, %sub_3), kwargs = {})
#   %logical_not_2 : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge,), kwargs = {})
#   %any_2 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, -1), kwargs = {})
#   %logical_not_3 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %bitwise_and : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_1, %logical_not_3), kwargs = {})
#   %add_4 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-10), kwargs = {})
#   %le_1 : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_1, %add_4), kwargs = {})
#   %logical_not_4 : Tensor "b8[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_1,), kwargs = {})
#   %any_3 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, -1), kwargs = {})
#   %logical_not_5 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %logical_not_5), kwargs = {})
#   %eq_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div, %div), kwargs = {})
#   %abs_3 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %ne_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_3, inf), kwargs = {})
#   %mul_4 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %mul_4), kwargs = {})
#   %abs_4 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %le_2 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_4, 1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %le_2), kwargs = {})
#   %sum_2 : Tensor "i64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le, [-1]), kwargs = {})
#   %eq_2 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_2, 1), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %eq_2), kwargs = {})
#   %view_7 : Tensor "f64[65536, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [65536, 3]), kwargs = {})
#   %mul_2 : Tensor "f64[65536, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %arg6_1), kwargs = {})
#   %sum_1 : Tensor "f64[65536][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_2, [1]), kwargs = {})
#   %view_8 : Tensor "f64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [2048, 32]), kwargs = {})
#   %ge_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_8, 0.7949999999), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ge_1), kwargs = {})
#   %sub_4 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_3, %sub_4), kwargs = {})
#   %logical_not_6 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_2,), kwargs = {})
#   %any_4 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, -1), kwargs = {})
#   %logical_not_7 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_7), kwargs = {})
#   %add_5 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_3 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_3, %add_5), kwargs = {})
#   %logical_not_8 : Tensor "b8[2048, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_3,), kwargs = {})
#   %any_5 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, -1), kwargs = {})
#   %logical_not_9 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %logical_not_9), kwargs = {})
#   %bitwise_not : Tensor "b8[2048, 32, 3, 2][192, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_6,), kwargs = {})
#   %any_7 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%bitwise_not, [-1, -2]), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_7,), kwargs = {})
#   %view_50 : Tensor "f64[2048, 32, 4, 8][1024, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2048, 32, 4, 8]), kwargs = {})
#   %amax_2 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_50, [-2]), kwargs = {})
#   %view_53 : Tensor "f64[2048, 32, 4, 8][1024, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [2048, 32, 4, 8]), kwargs = {})
#   %amin_2 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_53, [-2]), kwargs = {})
#   %sub_22 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_2, 1e-12), kwargs = {})
#   %lt_2 : Tensor "b8[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_2, %sub_22), kwargs = {})
#   %amax_3 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_53, [-2]), kwargs = {})
#   %amin_3 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_50, [-2]), kwargs = {})
#   %sub_23 : Tensor "f64[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_3, 1e-12), kwargs = {})
#   %lt_3 : Tensor "b8[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_3, %sub_23), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[2048, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_2, %lt_3), kwargs = {})
#   %any_8 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_1, -1), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_8,), kwargs = {})
#   %bitwise_not_3 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_not_2,), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_not_1, %bitwise_not_3), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[2048, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %bitwise_and_8), kwargs = {})
#   return %any_8,%any_1,%any_2,%any_3,%bitwise_and_4,%any_4,%any_5,%bitwise_and_7,%bitwise_and_9
triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_23 = async_compile.triton('triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 65536, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 55, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 131072, 'r0_': 33554432}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 65536
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (8 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr0 + (16 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr0 + (24 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr1 + (r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (8 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr1 + (16 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr1 + (24 + r0_1 + 32*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp32 = tl.load(in_ptr2 + (0))
    tmp33 = tl.broadcast_to(tmp32, [1, 1])
    tmp34 = tl.load(in_ptr3 + (0))
    tmp35 = tl.broadcast_to(tmp34, [1, 1])
    tmp36 = tl.load(in_ptr4 + (3 + 6*x0), None, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr2 + (1))
    tmp48 = tl.broadcast_to(tmp47, [1, 1])
    tmp49 = tl.load(in_ptr3 + (1))
    tmp50 = tl.broadcast_to(tmp49, [1, 1])
    tmp51 = tl.load(in_ptr4 + (4 + 6*x0), None, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr2 + (2))
    tmp63 = tl.broadcast_to(tmp62, [1, 1])
    tmp64 = tl.load(in_ptr3 + (2))
    tmp65 = tl.broadcast_to(tmp64, [1, 1])
    tmp66 = tl.load(in_ptr4 + (5 + 6*x0), None, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr5 + (0))
    tmp78 = tl.broadcast_to(tmp77, [1, 1])
    tmp85 = tl.load(in_ptr5 + (1))
    tmp86 = tl.broadcast_to(tmp85, [1, 1])
    tmp93 = tl.load(in_ptr5 + (2))
    tmp94 = tl.broadcast_to(tmp93, [1, 1])
    tmp101 = tl.load(in_ptr6 + (0))
    tmp102 = tl.broadcast_to(tmp101, [1, 1])
    tmp108 = tl.load(in_ptr6 + (1))
    tmp109 = tl.broadcast_to(tmp108, [1, 1])
    tmp116 = tl.load(in_ptr6 + (2))
    tmp117 = tl.broadcast_to(tmp116, [1, 1])
    tmp129 = tl.load(in_ptr7 + (3*x0), None, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr7 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp133 = tl.load(in_ptr7 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr8 + (2*x0), None, eviction_policy='evict_last')
    tmp149 = tl.load(in_ptr8 + (1 + 2*x0), None, eviction_policy='evict_last')
    tmp157 = tl.load(in_ptr9 + (5*x0), None, eviction_policy='evict_last')
    tmp158 = tl.load(in_ptr10 + (0))
    tmp159 = tl.broadcast_to(tmp158, [1, 1])
    tmp166 = tl.load(in_ptr9 + (1 + 5*x0), None, eviction_policy='evict_last')
    tmp167 = tl.load(in_ptr10 + (1))
    tmp168 = tl.broadcast_to(tmp167, [1, 1])
    tmp175 = tl.load(in_ptr9 + (2 + 5*x0), None, eviction_policy='evict_last')
    tmp176 = tl.load(in_ptr10 + (2))
    tmp177 = tl.broadcast_to(tmp176, [1, 1])
    tmp184 = tl.load(in_ptr9 + (3 + 5*x0), None, eviction_policy='evict_last')
    tmp185 = tl.load(in_ptr10 + (3))
    tmp186 = tl.broadcast_to(tmp185, [1, 1])
    tmp193 = tl.load(in_ptr9 + (4 + 5*x0), None, eviction_policy='evict_last')
    tmp194 = tl.load(in_ptr10 + (4))
    tmp195 = tl.broadcast_to(tmp194, [1, 1])
    tmp202 = tl.load(in_ptr11 + (0))
    tmp203 = tl.broadcast_to(tmp202, [1, 1])
    tmp209 = tl.load(in_ptr11 + (1))
    tmp210 = tl.broadcast_to(tmp209, [1, 1])
    tmp217 = tl.load(in_ptr11 + (2))
    tmp218 = tl.broadcast_to(tmp217, [1, 1])
    tmp225 = tl.load(in_ptr11 + (3))
    tmp226 = tl.broadcast_to(tmp225, [1, 1])
    tmp233 = tl.load(in_ptr11 + (4))
    tmp234 = tl.broadcast_to(tmp233, [1, 1])
    tmp241 = tl.load(in_ptr12 + (3*x0), None, eviction_policy='evict_last')
    tmp242 = tl.load(in_ptr13 + (0))
    tmp243 = tl.broadcast_to(tmp242, [1, 1])
    tmp245 = tl.load(in_ptr12 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp246 = tl.load(in_ptr13 + (1))
    tmp247 = tl.broadcast_to(tmp246, [1, 1])
    tmp250 = tl.load(in_ptr12 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp251 = tl.load(in_ptr13 + (2))
    tmp252 = tl.broadcast_to(tmp251, [1, 1])
    tmp262 = tl.load(in_ptr14 + (6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr14 + (1 + 6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp267 = tl.load(in_ptr14 + (2 + 6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr14 + (3 + 6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr14 + (4 + 6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr14 + (5 + 6*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp14 = tl.full([1, 1], 1e-12, tl.float64)
    tmp15 = tmp13 - tmp14
    tmp16 = tmp6 < tmp15
    tmp17 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp18 = tl.maximum(tmp17, tmp10, tl.PropagateNan.ALL)
    tmp19 = tl.maximum(tmp18, tmp12, tl.PropagateNan.ALL)
    tmp20 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp21 = tl.minimum(tmp20, tmp3, tl.PropagateNan.ALL)
    tmp22 = tl.minimum(tmp21, tmp5, tl.PropagateNan.ALL)
    tmp23 = tmp22 - tmp14
    tmp24 = tmp19 < tmp23
    tmp25 = tmp16 | tmp24
    tmp26 = tmp25.to(tl.int64)
    tmp27 = (tmp26 != 0)
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
    tmp30 = tl.where(r0_mask, tmp28, False)
    tmp31 = triton_helpers.any(tmp30, 1)[:, None].to(tl.int1)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp33 + tmp37
    tmp39 = tmp38 == tmp38
    tmp40 = tl_math.abs(tmp38)
    tmp41 = tl.full([1, 1], float("inf"), tl.float64)
    tmp42 = tmp40 != tmp41
    tmp43 = tmp39 & tmp42
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp52 = tmp50 * tmp51
    tmp53 = tmp48 + tmp52
    tmp54 = tmp53 == tmp53
    tmp55 = tl_math.abs(tmp53)
    tmp56 = tmp55 != tmp41
    tmp57 = tmp54 & tmp56
    tmp58 = tmp57 == 0
    tmp59 = tmp58.to(tl.int64)
    tmp60 = (tmp59 != 0)
    tmp61 = tmp46 | tmp60
    tmp67 = tmp65 * tmp66
    tmp68 = tmp63 + tmp67
    tmp69 = tmp68 == tmp68
    tmp70 = tl_math.abs(tmp68)
    tmp71 = tmp70 != tmp41
    tmp72 = tmp69 & tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp73.to(tl.int64)
    tmp75 = (tmp74 != 0)
    tmp76 = tmp61 | tmp75
    tmp79 = tl.full([1, 1], 1e-10, tl.float64)
    tmp80 = tmp78 - tmp79
    tmp81 = tmp38 >= tmp80
    tmp82 = tmp81 == 0
    tmp83 = tmp82.to(tl.int64)
    tmp84 = (tmp83 != 0)
    tmp87 = tmp86 - tmp79
    tmp88 = tmp53 >= tmp87
    tmp89 = tmp88 == 0
    tmp90 = tmp89.to(tl.int64)
    tmp91 = (tmp90 != 0)
    tmp92 = tmp84 | tmp91
    tmp95 = tmp94 - tmp79
    tmp96 = tmp68 >= tmp95
    tmp97 = tmp96 == 0
    tmp98 = tmp97.to(tl.int64)
    tmp99 = (tmp98 != 0)
    tmp100 = tmp92 | tmp99
    tmp103 = tmp102 + tmp79
    tmp104 = tmp38 <= tmp103
    tmp105 = tmp104 == 0
    tmp106 = tmp105.to(tl.int64)
    tmp107 = (tmp106 != 0)
    tmp110 = tmp109 + tmp79
    tmp111 = tmp53 <= tmp110
    tmp112 = tmp111 == 0
    tmp113 = tmp112.to(tl.int64)
    tmp114 = (tmp113 != 0)
    tmp115 = tmp107 | tmp114
    tmp118 = tmp117 + tmp79
    tmp119 = tmp68 <= tmp118
    tmp120 = tmp119 == 0
    tmp121 = tmp120.to(tl.int64)
    tmp122 = (tmp121 != 0)
    tmp123 = tmp115 | tmp122
    tmp124 = tmp76 == 0
    tmp125 = tmp100 == 0
    tmp126 = tmp124 & tmp125
    tmp127 = tmp123 == 0
    tmp128 = tmp126 & tmp127
    tmp130 = tl.full([1, 1], 0.795, tl.float64)
    tmp131 = tmp130 - tmp129
    tmp134 = libdevice.hypot(tmp132, tmp133)
    tmp135 = (tmp131 / tmp134)
    tmp136 = tmp135 == tmp135
    tmp137 = tl_math.abs(tmp135)
    tmp138 = tmp137 != tmp41
    tmp139 = tmp136 & tmp138
    tmp140 = tmp128 & tmp139
    tmp141 = tl.full([1, 1], 1.0, tl.float64)
    tmp142 = tmp137 <= tmp141
    tmp143 = tmp140 & tmp142
    tmp145 = tl_math.abs(tmp144)
    tmp146 = tl.full([1, 1], 1.5707963257948965, tl.float64)
    tmp147 = tmp145 <= tmp146
    tmp148 = tmp147.to(tl.int64)
    tmp150 = tl_math.abs(tmp149)
    tmp151 = tmp150 <= tmp146
    tmp152 = tmp151.to(tl.int64)
    tmp153 = tmp148 + tmp152
    tmp154 = tl.full([1, 1], 1, tl.int64)
    tmp155 = tmp153 == tmp154
    tmp156 = tmp143 & tmp155
    tmp160 = tl.full([1, 1], 1e-09, tl.float64)
    tmp161 = tmp159 - tmp160
    tmp162 = tmp157 >= tmp161
    tmp163 = tmp162 == 0
    tmp164 = tmp163.to(tl.int64)
    tmp165 = (tmp164 != 0)
    tmp169 = tmp168 - tmp160
    tmp170 = tmp166 >= tmp169
    tmp171 = tmp170 == 0
    tmp172 = tmp171.to(tl.int64)
    tmp173 = (tmp172 != 0)
    tmp174 = tmp165 | tmp173
    tmp178 = tmp177 - tmp160
    tmp179 = tmp175 >= tmp178
    tmp180 = tmp179 == 0
    tmp181 = tmp180.to(tl.int64)
    tmp182 = (tmp181 != 0)
    tmp183 = tmp174 | tmp182
    tmp187 = tmp186 - tmp160
    tmp188 = tmp184 >= tmp187
    tmp189 = tmp188 == 0
    tmp190 = tmp189.to(tl.int64)
    tmp191 = (tmp190 != 0)
    tmp192 = tmp183 | tmp191
    tmp196 = tmp195 - tmp160
    tmp197 = tmp193 >= tmp196
    tmp198 = tmp197 == 0
    tmp199 = tmp198.to(tl.int64)
    tmp200 = (tmp199 != 0)
    tmp201 = tmp192 | tmp200
    tmp204 = tmp203 + tmp160
    tmp205 = tmp157 <= tmp204
    tmp206 = tmp205 == 0
    tmp207 = tmp206.to(tl.int64)
    tmp208 = (tmp207 != 0)
    tmp211 = tmp210 + tmp160
    tmp212 = tmp166 <= tmp211
    tmp213 = tmp212 == 0
    tmp214 = tmp213.to(tl.int64)
    tmp215 = (tmp214 != 0)
    tmp216 = tmp208 | tmp215
    tmp219 = tmp218 + tmp160
    tmp220 = tmp175 <= tmp219
    tmp221 = tmp220 == 0
    tmp222 = tmp221.to(tl.int64)
    tmp223 = (tmp222 != 0)
    tmp224 = tmp216 | tmp223
    tmp227 = tmp226 + tmp160
    tmp228 = tmp184 <= tmp227
    tmp229 = tmp228 == 0
    tmp230 = tmp229.to(tl.int64)
    tmp231 = (tmp230 != 0)
    tmp232 = tmp224 | tmp231
    tmp235 = tmp234 + tmp160
    tmp236 = tmp193 <= tmp235
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp232 | tmp239
    tmp244 = tmp241 * tmp243
    tmp248 = tmp245 * tmp247
    tmp249 = tmp244 + tmp248
    tmp253 = tmp250 * tmp252
    tmp254 = tmp249 + tmp253
    tmp255 = tl.full([1, 1], 0.7949999999, tl.float64)
    tmp256 = tmp254 >= tmp255
    tmp257 = tmp156 & tmp256
    tmp258 = tmp201 == 0
    tmp259 = tmp257 & tmp258
    tmp260 = tmp240 == 0
    tmp261 = tmp259 & tmp260
    tmp263 = tmp262 == 0
    tmp265 = tmp264 == 0
    tmp266 = tmp263 | tmp265
    tmp268 = tmp267 == 0
    tmp269 = tmp266 | tmp268
    tmp271 = tmp270 == 0
    tmp272 = tmp269 | tmp271
    tmp274 = tmp273 == 0
    tmp275 = tmp272 | tmp274
    tmp277 = tmp276 == 0
    tmp278 = tmp275 | tmp277
    tmp279 = tmp278 == 0
    tmp280 = tmp31 == 0
    tmp281 = tmp280 == 0
    tmp282 = tmp279 & tmp281
    tmp283 = tmp261 & tmp282
    tl.store(in_out_ptr0 + (x0), tmp283, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/dt/cdtciipm4zpz6mwhmpda2fx65ict63ambyid6yublbxrkiqtj2o6.py
# Topologically Sorted Source Nodes: [any_4, long, choice, any_5], Original ATen: [aten.any, aten._to_copy, aten.argmax]
# Source node to ATen node mapping:
#   any_4 => any_9
#   any_5 => any_10
#   choice => argmax
#   long => convert_element_type
# Graph fragment:
#   %bitwise_and_9 : Tensor "b8[2048, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_9]
#   %any_9 : Tensor "b8[2048][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_9, -1), kwargs = {})
#   %convert_element_type : Tensor "i64[2048, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and_9, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[2048][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type, -1), kwargs = {})
#   %any_10 : Tensor "b8[2048][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_9, -1), kwargs = {})
#   return %any_9,%argmax,%any_10
triton_per_fused__to_copy_any_argmax_24 = async_compile.triton('triton_per_fused__to_copy_any_argmax_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__to_copy_any_argmax_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 40960, 'r0_': 65536}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__to_copy_any_argmax_24(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2048
    r0_numel = 32
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp1 = tmp0.to(tl.int64)
    tmp2 = (tmp1 != 0)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, False)
    tmp6 = triton_helpers.any(tmp5, 1)[:, None].to(tl.int1)
    tmp7 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, -9223372036854775808)
    tmp10 = tl.broadcast_to(rindex, tmp9.shape)
    tmp8_val, tmp8_idx = triton_helpers.max_with_first_index(tmp9, tmp10, 1)
    tmp8 = tmp8_idx[:, None]
    tl.store(out_ptr0 + (x0), tmp6, xmask)
    tl.store(out_ptr1 + (x0), tmp8, xmask)
    tl.store(out_ptr2 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tr/ctrmy4yqf663loqa3m7htlttu4t7ix4ioh35osiij7to4l6rssdg.py
# Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem, mul, pose, getitem_79, getitem_80, selected_pose, getitem_81, getitem_82, selected_q], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.index, aten.where]
# Source node to ATen node mapping:
#   getitem => slice_1
#   getitem_1 => slice_2
#   getitem_79 => unsqueeze_56
#   getitem_80 => index_4
#   getitem_81 => unsqueeze_57
#   getitem_82 => index_5
#   independent => add_1
#   mul => mul
#   mul_1 => mul_1
#   pose => add
#   selected_pose => where_4
#   selected_q => where_5
# Graph fragment:
#   %any_9 : Tensor "b8[2048][1]cuda:0" = PlaceHolder[target=any_9]
#   %arg21_1 : Tensor "i64[2048][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %argmax : Tensor "i64[2048][1]cuda:0" = PlaceHolder[target=argmax]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[2048, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %any_10 : Tensor "b8[2048][1]cuda:0" = PlaceHolder[target=any_10]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %slice_2 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %slice_1 : Tensor "f64[2048, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[2048, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %unsqueeze_56 : Tensor "b8[2048, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%any_9, 1), kwargs = {})
#   %index_4 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add, [%arg21_1, %argmax]), kwargs = {})
#   %where_4 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_56, %index_4, %arg2_1), kwargs = {})
#   %unsqueeze_57 : Tensor "b8[2048, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%any_10, 1), kwargs = {})
#   %index_5 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_1, [%arg21_1, %argmax]), kwargs = {})
#   %where_5 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_57, %index_5, %arg4_1), kwargs = {})
#   return %where_4,%where_5
triton_poi_fused_add_index_mul_slice_unsqueeze_where_25 = async_compile.triton('triton_poi_fused_add_index_mul_slice_unsqueeze_where_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*i1', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_index_mul_slice_unsqueeze_where_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 233568}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_index_mul_slice_unsqueeze_where_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = (tl.full([XBLOCK], 2048, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 2048)) | ~(xmask), "index out of bounds: 0 <= tmp5 < 2048")
    tmp8 = (tl.full([XBLOCK], 32, tl.int32)).to(tl.int32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp7 < 0
    tmp11 = tl.where(tmp10, tmp9, tmp7)
    tl.device_assert(((0 <= tmp11) & (tmp11 < 32)) | ~(xmask), "index out of bounds: 0 <= tmp11 < 32")
    tmp15 = tl.load(in_ptr5 + (x0 + 6*tmp11 + 192*tmp5), xmask)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp13 + tmp16
    tmp18 = tl.where(tmp0, tmp17, tmp13)
    tmp22 = tl.load(in_ptr5 + (3 + x0 + 6*tmp11 + 192*tmp5), xmask)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.where(tmp19, tmp24, tmp20)
    tl.store(out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr1 + (x2), tmp25, xmask)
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
        assert_size_stride_grouped((arg4_1, arg3_1, arg0_1), ((3, ), (3, ), (2048, 32, 6)), ((1, ), (1, ), (192, 6, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((2048, 32, 3), (96, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_1, mul_1, independent, getitem_2, cos, sin], Original ATen: [aten.stack, aten.slice, aten.mul, aten.add, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_0.run(arg4_1, arg3_1, arg0_1, buf0, 196608, stream=raw_stream0)
            buf2 = empty_strided_cuda((2048, 32, 3), (96, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, t, getitem_3, cos_1, sin_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_1.run(arg4_1, arg3_1, arg0_1, buf2, 196608, stream=raw_stream0)
            assert_size_stride_grouped((arg11_1, arg13_1), ((4, 4), (8, 4, 4)), ((4, 1), (16, 4, 1)), 'input')
            buf4 = empty_strided_cuda((65536, 4, 4), (16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_1, t_2, getitem_13], Original ATen: [aten.expand, aten.view, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg11_1, (65536, 4, 4), (0, 4, 1), 0), reinterpret_tensor(arg13_1, (65536, 4, 4), (0, 4, 1), 0), out=buf4)
            del arg11_1
            assert_size_stride(arg17_1, (2, ), (1, ), 'input')
            arg17_1 = copy_if_misaligned(arg17_1)
            buf31 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_3, neg_1, stack_6, neg_2, neg_3, neg_4, reshape, local], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_neg_stack_unbind_view_2.run(arg17_1, buf31, 8, stream=raw_stream0)
            del arg17_1
            assert_size_stride_grouped((arg2_1, arg1_1, arg18_1), ((3, ), (3, ), (3, 4, 2)), ((1, ), (1, ), (8, 2, 1)), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg18_1 = copy_if_misaligned(arg18_1)
            buf39 = empty_strided_cuda((2048, 32, 3, 4, 2), (768, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem, mul, pose, unbind_5, getitem_71, c_4, mul_30, s_4, mul_31, sub_15, stack_8, mul_32, mul_33, add_23, getitem_74, parts], Original ATen: [aten.slice, aten.mul, aten.add, aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.sin, aten.sub, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_3.run(arg2_1, arg1_1, arg0_1, arg18_1, buf39, 1572864, stream=raw_stream0)
            del arg18_1
            assert_size_stride(arg19_1, (2, 4, 2), (8, 2, 1), 'input')
            arg19_1 = copy_if_misaligned(arg19_1)
            buf43 = empty_strided_cuda((2048, 32, 3, 2, 4, 2), (1536, 48, 16, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_1], Original ATen: [aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_4.run(arg19_1, buf43, 3145728, stream=raw_stream0)
            assert_size_stride(arg5_1, (3, 3, 3), (9, 3, 1), 'input')
            buf1 = empty_strided_cuda((65536, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_1, mul_1, independent, getitem_2, cos, sin, einsum], Original ATen: [aten.stack, aten.slice, aten.mul, aten.add, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(reinterpret_tensor(buf0, (65536, 3), (3, 1), 0), reinterpret_tensor(arg5_1, (3, 9), (9, 1), 0), out=buf1)
            del arg5_1
            buf3 = empty_strided_cuda((65536, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, einsum, t, getitem_3, cos_1, sin_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf1, (65536, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf2, (65536, 3, 1), (3, 1, 0), 0), out=buf3)
            del buf1
            del buf2
            buf5 = empty_strided_cuda((262144, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_5.run(buf4, arg13_1, buf5, 1048576, stream=raw_stream0)
            buf40 = empty_strided_cuda((2048, 32, 3, 2, 8, 2), (3072, 96, 32, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, roll, p_edge, expand_1, roll_1, q_edge, expand_2, edges, getitem_75, neg_5, axes, getitem_76], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_6.run(buf39, arg19_1, buf40, 6291456, stream=raw_stream0)
            del arg19_1
            buf41 = empty_strided_cuda((2048, 32, 3, 2, 4, 2), (1536, 48, 16, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, p], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_7.run(buf39, buf41, 3145728, stream=raw_stream0)
            del buf39
            buf44 = empty_strided_cuda((393216, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_1, m_t_1], Original ATen: [aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf43, (393216, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf40, (393216, 2, 8), (16, 1, 2), 0), out=buf44)
            del buf43
            buf7 = empty_strided_cuda((2048, 32, 2), (64, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, unbind, phi, sub, radius, ratio, clamp, angle, sub_1, roots, add_2, add_3, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_8.run(buf3, buf7, 131072, stream=raw_stream0)
            buf6 = reinterpret_tensor(buf4, (262144, 4), (4, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_9.run(buf5, arg13_1, buf6, 1048576, stream=raw_stream0)
            del buf5
            buf42 = empty_strided_cuda((393216, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, p, m_t], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf41, (393216, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf40, (393216, 2, 8), (16, 1, 2), 0), out=buf42)
            del buf40
            del buf41
            buf45 = empty_strided_cuda((2048, 32, 3, 2), (192, 6, 2, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q_1, amin, sub_18, lt, amax_1, amin_1, sub_19, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_10.run(buf42, buf44, buf45, 393216, 8, stream=raw_stream0)
            del buf42
            del buf44
            buf8 = empty_strided_cuda((2048, 32, 5), (160, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem_10, q, getitem_11, abs_1, admissible, getitem_7, getitem_8, getitem_9, e, getitem_12], Original ATen: [aten.slice, aten.mul, aten.add, aten.select, aten.stack, aten.abs, aten.le, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11.run(arg4_1, arg3_1, arg0_1, buf7, buf8, 327680, stream=raw_stream0)
            assert_size_stride_grouped((arg12_1, arg14_1, arg15_1), ((3, 3), (8, 3, 3), (8, 3, 3)), ((3, 1), (9, 3, 1), (9, 3, 1)), 'input')
            buf9 = empty_strided_cuda((2048, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            buf13 = empty_strided_cuda((2048, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            buf17 = empty_strided_cuda((2048, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            buf21 = empty_strided_cuda((2048, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            buf25 = empty_strided_cuda((2048, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [nan_to_num, angle_1, co, mul_2, sub_5, getitem_17, mul_3, add_6, si, getitem_18, mul_4, rot, angle_2, co_1, mul_5, sub_6, getitem_24, mul_6, add_8, si_1, getitem_25, mul_7, rot_1, angle_3, co_2, mul_8, sub_7, getitem_31, mul_9, add_10, si_2, getitem_32, mul_10, rot_2, angle_4, co_3, mul_11, sub_8, getitem_38, mul_12, add_12, si_3, getitem_39, mul_13, rot_3, angle_5, co_4, mul_14, sub_9, getitem_45, mul_15, add_14, si_4, getitem_46, mul_16, rot_4], Original ATen: [aten.nan_to_num, aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12.run(buf8, arg12_1, arg14_1, arg15_1, buf9, buf13, buf17, buf21, buf25, 589824, stream=raw_stream0)
            del arg12_1
            del arg14_1
            del arg15_1
            buf10 = empty_strided_cuda((65536, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, getitem_19, rotation, nan_to_num, angle_1, co, mul_2, sub_5, getitem_17, mul_3, add_6, si, getitem_18, mul_4, rot], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.nan_to_num, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf6, (65536, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf9, (65536, 3, 3), (9, 3, 1), 0), out=buf10)
            del buf9
            buf11 = empty_strided_cuda((2048, 32, 4, 4), (512, 16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf10, buf6, buf11, 1048576, stream=raw_stream0)
            buf12 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14.run(buf11, arg13_1, buf12, 1048576, stream=raw_stream0)
            buf14 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, getitem_26, rotation_1, angle_2, co_1, mul_5, sub_6, getitem_24, mul_6, add_8, si_1, getitem_25, mul_7, rot_1], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf12, (65536, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf13, (65536, 3, 3), (9, 3, 1), 0), out=buf14)
            del buf13
            buf15 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf14, buf12, buf15, 1048576, stream=raw_stream0)
            buf16 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15.run(buf15, arg13_1, buf16, 1048576, stream=raw_stream0)
            buf18 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, getitem_33, rotation_2, angle_3, co_2, mul_8, sub_7, getitem_31, mul_9, add_10, si_2, getitem_32, mul_10, rot_2], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (65536, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf17, (65536, 3, 3), (9, 3, 1), 0), out=buf18)
            del buf17
            buf19 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf18, buf16, buf19, 1048576, stream=raw_stream0)
            buf20 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_16.run(buf19, arg13_1, buf20, 1048576, stream=raw_stream0)
            buf22 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, getitem_40, rotation_3, angle_4, co_3, mul_11, sub_8, getitem_38, mul_12, add_12, si_3, getitem_39, mul_13, rot_3], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf20, (65536, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf21, (65536, 3, 3), (9, 3, 1), 0), out=buf22)
            del buf21
            buf23 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf22, buf20, buf23, 1048576, stream=raw_stream0)
            buf24 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_17.run(buf23, arg13_1, buf24, 1048576, stream=raw_stream0)
            buf26 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, getitem_47, rotation_4, angle_5, co_4, mul_14, sub_9, getitem_45, mul_15, add_14, si_4, getitem_46, mul_16, rot_4], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (65536, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf25, (65536, 3, 3), (9, 3, 1), 0), out=buf26)
            del buf25
            buf27 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf26, buf24, buf27, 1048576, stream=raw_stream0)
            del buf26
            buf28 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_18.run(buf27, arg13_1, buf28, 1048576, stream=raw_stream0)
            del arg13_1
            del buf27
            assert_size_stride(arg16_1, (3, ), (1, ), 'input')
            arg16_1 = copy_if_misaligned(arg16_1)
            buf29 = empty_strided_cuda((2048, 32, 2), (64, 2, 1), torch.float64)
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50, getitem_51, getitem_52, mul_17, tool, getitem_58, unbind_1, getitem_61, getitem, mul, pose, getitem_56, getitem_57, c_1, mul_18, s_1, mul_19, sub_10, stack_4, mul_20, mul_21, add_18, ee, sub_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.unbind, aten.cos, aten.sin, aten.sub, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_19.run(buf30, arg2_1, arg1_1, arg0_1, buf28, arg16_1, 131072, stream=raw_stream0)
            buf46 = empty_strided_cuda((2048, 32), (32, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_20, cat, getitem_21, t_5, t_6, getitem_22, rotation_1, getitem_27, cat_2, getitem_28, t_7, t_8, getitem_29, rotation_2, getitem_34, cat_4, getitem_35, t_9, t_10, getitem_36, rotation_3, getitem_41, cat_6, getitem_42, t_11, t_12, getitem_43, rotation_4, getitem_48, cat_8, getitem_49, t_13, t_14, getitem_50, getitem, mul, pose, getitem_53, getitem_54, getitem_55, atan2_1, yaw], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.atan2]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_20.run(arg2_1, arg1_1, arg0_1, buf28, buf46, 65536, stream=raw_stream0)
            buf47 = empty_strided_cuda((2048, 32, 4, 2), (256, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_61, getitem, mul, pose, getitem_56, ee, sub_11, unbind_2, unbind_3, neg_1, stack_6, neg_2, neg_3, neg_4, reshape, local, unbind_4, getitem_64, sub_13, getitem_67, c_3, mul_26, s_3, mul_27, sub_14, stack_7, mul_28, mul_29, add_21, neg, c_2, mul_22, s_2, mul_23, sub_12, stack_5, mul_24, mul_25, add_20, getitem_70, box], Original ATen: [aten.slice, aten.mul, aten.add, aten.sub, aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.select, aten.unsqueeze, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_21.run(arg16_1, buf46, buf31, buf30, buf47, 524288, stream=raw_stream0)
            del arg16_1
            del buf30
            del buf31
            del buf46
            assert_size_stride(arg20_1, (4, 2), (2, 1), 'input')
            arg20_1 = copy_if_misaligned(arg20_1)
            buf48 = reinterpret_tensor(buf28, (2048, 32, 8, 2), (512, 16, 2, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [roll_2, p_edge_1, roll_3, q_edge_1, expand_4, edges_1, getitem_77, neg_6, axes_1, getitem_78], Original ATen: [aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_22.run(buf47, arg20_1, buf48, 1048576, stream=raw_stream0)
            buf49 = empty_strided_cuda((65536, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_1, m_t_2], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf47, (65536, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf48, (65536, 2, 8), (16, 1, 2), 0), out=buf49)
            del buf47
            buf50 = empty_strided_cuda((65536, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_2, m_t_3], Original ATen: [aten.expand, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg20_1, (65536, 4, 2), (0, 2, 1), 0), reinterpret_tensor(buf48, (65536, 2, 8), (16, 1, 2), 0), out=buf50)
            del arg20_1
            del buf48
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1, arg6_1), ((3, ), (3, ), (5, ), (5, ), (3, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf32 = empty_strided_cuda((2048, 32), (32, 1), torch.bool)
            buf35 = buf32; del buf32  # reuse
            buf38 = buf35; del buf35  # reuse
            buf52 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, einsum, unbind, sub, radius, ratio, abs_1, admissible, isfinite, all_1, sub_3, ge, all_2, and_, add_4, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_4, ge_2, all_4, and__6, add_5, le_3, all_5, valid, invert, collision, invert_1, p_1, amax_2, q_2, amin_2, sub_22, lt_2, amax_3, amin_3, sub_23, lt_3, gap_1, any_3, invert_2, invert_3, and__8, valid_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.eq, aten.ne, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.sum, aten.mv, aten._unsafe_view, aten.bitwise_not, aten.any, aten.amax, aten.amin, aten.lt, aten.bitwise_or]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_23.run(buf52, buf49, buf50, arg4_1, arg3_1, arg0_1, arg7_1, arg8_1, buf3, buf7, buf8, arg9_1, arg10_1, buf0, arg6_1, buf45, 65536, 8, stream=raw_stream0)
            del arg10_1
            del arg6_1
            del arg7_1
            del arg8_1
            del arg9_1
            del buf0
            del buf3
            del buf45
            del buf49
            del buf50
            del buf7
            del buf8
            buf53 = empty_strided_cuda((2048, ), (1, ), torch.bool)
            buf54 = empty_strided_cuda((2048, ), (1, ), torch.int64)
            buf56 = empty_strided_cuda((2048, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [any_4, long, choice, any_5], Original ATen: [aten.any, aten._to_copy, aten.argmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_any_argmax_24.run(buf52, buf53, buf54, buf56, 2048, 32, stream=raw_stream0)
            assert_size_stride(arg21_1, (2048, ), (1, ), 'input')
            arg21_1 = copy_if_misaligned(arg21_1)
            buf55 = empty_strided_cuda((2048, 3), (3, 1), torch.float64)
            buf57 = empty_strided_cuda((2048, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem, mul, pose, getitem_79, getitem_80, selected_pose, getitem_81, getitem_82, selected_q], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_index_mul_slice_unsqueeze_where_25.run(buf53, arg21_1, buf54, arg2_1, arg1_1, arg0_1, buf56, arg4_1, arg3_1, buf55, buf57, 6144, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg21_1
            del arg2_1
            del arg3_1
            del arg4_1
            del buf53
            del buf54
            del buf56
        return (buf55, buf57, buf52, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2048, 32, 6), (192, 6, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((3, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((8, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg14_1 = rand_strided((8, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((8, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg18_1 = rand_strided((3, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg19_1 = rand_strided((2, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg20_1 = rand_strided((4, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg21_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.int64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
