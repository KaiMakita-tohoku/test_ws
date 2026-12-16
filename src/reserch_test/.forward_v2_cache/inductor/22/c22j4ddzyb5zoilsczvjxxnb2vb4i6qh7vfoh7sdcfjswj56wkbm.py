# AOT ID: ['35_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yf/cyfxmulf73qb5li2gaqnewkrqcfqicd366egqz4atudinvf5ejsu.py
# Topologically Sorted Source Nodes: [unbind, getitem, c, mul, s, mul_1, sub, stack, mul_2, mul_3, add, getitem_3, parts, roll, p_edge], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.slice, aten.roll]
# Source node to ATen node mapping:
#   add => add
#   c => cos
#   getitem => select, unsqueeze, unsqueeze_1
#   getitem_3 => slice_1, unsqueeze_4, unsqueeze_5
#   mul => mul
#   mul_1 => mul_1
#   mul_2 => mul_2
#   mul_3 => mul_3
#   p_edge => sub_1
#   parts => add_1
#   roll => add_2, fmod, index, iota
#   s => sin
#   stack => cat, unsqueeze_2, unsqueeze_3
#   sub => sub
#   unbind => unbind
# Graph fragment:
#   %arg0_1 : Tensor "f64[2048, 3][3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[3, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg1_1, -1), kwargs = {})
#   %unsqueeze : Tensor "f64[2048, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[2048, 1, 1, 3][3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %select : Tensor "f64[2048, 1, 1][3, 3, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_1, 3, 2), kwargs = {})
#   %cos : Tensor "f64[2048, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %mul : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos, %getitem), kwargs = {})
#   %sin : Tensor "f64[2048, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %mul_1 : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem_1), kwargs = {})
#   %sub : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul, %mul_1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[2048, 3, 4, 1][12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub, 3), kwargs = {})
#   %mul_2 : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem), kwargs = {})
#   %mul_3 : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos, %getitem_1), kwargs = {})
#   %add : Tensor "f64[2048, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %mul_3), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[2048, 3, 4, 1][12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 3), kwargs = {})
#   %cat : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_2, %unsqueeze_3], -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[2048, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[2048, 1, 1, 3][3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %slice_1 : Tensor "f64[2048, 1, 1, 2][3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_5, 3, 0, 2), kwargs = {})
#   %add_1 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %slice_1), kwargs = {})
#   %iota : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_2, 4), kwargs = {})
#   %index : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_1, [None, None, %fmod]), kwargs = {})
#   %sub_1 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %add_1), kwargs = {})
#   return %expand,%expand_2
triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0 = async_compile.triton('triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1605632}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x3 = xindex // 24
    x1 = ((xindex // 2) % 4)
    x2 = ((xindex // 8) % 3)
    x4 = ((xindex // 2) % 12)
    x6 = xindex
    tmp31 = tl.load(in_ptr0 + (x0 + 3*x3), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x3), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = libdevice.cos(tmp7)
    tmp9 = tl.load(in_ptr1 + (2*(((1 + x1) % 4)) + 8*x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp10 = tmp8 * tmp9
    tmp11 = libdevice.sin(tmp7)
    tmp12 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4)) + 8*x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 - tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp6, tmp14, tmp15)
    tmp17 = tmp0 >= tmp5
    tmp18 = tl.full([1], 2, tl.int64)
    tmp19 = tmp0 < tmp18
    tmp20 = tl.load(in_ptr0 + (2 + 3*x3), tmp17, eviction_policy='evict_last', other=0.0)
    tmp21 = libdevice.sin(tmp20)
    tmp22 = tl.load(in_ptr1 + (2*(((1 + x1) % 4)) + 8*x2), tmp17, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp21 * tmp22
    tmp24 = libdevice.cos(tmp20)
    tmp25 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4)) + 8*x2), tmp17, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp17, tmp27, tmp28)
    tmp30 = tl.where(tmp6, tmp16, tmp29)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.load(in_ptr1 + (2*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp8 * tmp33
    tmp35 = tl.load(in_ptr1 + (1 + 2*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp11 * tmp35
    tmp37 = tmp34 - tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp6, tmp37, tmp38)
    tmp40 = tl.load(in_ptr1 + (2*x4), tmp17, eviction_policy='evict_last', other=0.0)
    tmp41 = tmp21 * tmp40
    tmp42 = tl.load(in_ptr1 + (1 + 2*x4), tmp17, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp24 * tmp42
    tmp44 = tmp41 + tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp17, tmp44, tmp45)
    tmp47 = tl.where(tmp6, tmp39, tmp46)
    tmp48 = tmp47 + tmp31
    tmp49 = tmp32 - tmp48
    tl.store(out_ptr0 + (x6), tmp49, None)
    tl.store(out_ptr1 + (x6), tmp48, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ri/crijukkvv6affgphwe4sbtssrm2adkd62i45v3trhhn2ljcdej32.py
# Topologically Sorted Source Nodes: [getitem_4, table, roll_1, q_edge, expand_1, edges, getitem_5, neg, axes, getitem_6], Original ATen: [aten.select, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes => cat_2, unsqueeze_7, unsqueeze_8
#   edges => cat_1
#   expand_1 => expand_1
#   getitem_4 => select_1
#   getitem_5 => select_2
#   getitem_6 => select_3
#   neg => neg
#   q_edge => sub_2
#   roll_1 => add_3, fmod_1, index_1, iota_1
#   table => unsqueeze_6
# Graph fragment:
#   %expand : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0" = PlaceHolder[target=expand]
#   %arg2_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %select_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg2_1, 0, 0), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, -3), kwargs = {})
#   %iota_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_3, 4), kwargs = {})
#   %index_1 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_6, [None, %fmod_1]), kwargs = {})
#   %sub_2 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %unsqueeze_6), kwargs = {})
#   %expand_1 : Tensor "f64[2048, 3, 4, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_2, [2048, 3, 4, 2]), kwargs = {})
#   %cat_1 : Tensor "f64[2048, 3, 8, 2][48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %expand_1], -2), kwargs = {})
#   %select_2 : Tensor "f64[2048, 3, 8][48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_1, 3, 1), kwargs = {})
#   %neg : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_2,), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[2048, 3, 8, 1][24, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 3), kwargs = {})
#   %select_3 : Tensor "f64[2048, 3, 8][48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_1, 3, 0), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[2048, 3, 8, 1][48, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_3, 3), kwargs = {})
#   %cat_2 : Tensor "f64[2048, 3, 8, 2][48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   return %cat_2
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_1 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(x1) + 8*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 8, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4)))), tmp19, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.load(in_ptr1 + (1 + 2*((-4) + x1)), tmp19, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 - tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp19, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp15, tmp24)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp6, tmp26, tmp27)
    tmp29 = tmp0 >= tmp5
    tmp30 = tl.full([1], 2, tl.int64)
    tmp31 = tmp0 < tmp30
    tmp32 = (x1).to(tl.int32)
    tmp33 = tl.full([1], 0, tl.int64)
    tmp34 = tmp32 >= tmp33
    tmp35 = (x1).to(tl.int64)
    tmp36 = (tmp35).to(tl.int64)
    tmp37 = tl.full([1], 4, tl.int64)
    tmp38 = tmp36 < tmp37
    tmp39 = tmp38 & tmp29
    tmp40 = tl.load(in_ptr0 + (2*(x1) + 8*x2), tmp39, eviction_policy='evict_last', other=0.0)
    tmp41 = tmp32 >= tmp37
    tmp42 = tl.full([1], 8, tl.int64)
    tmp43 = tmp32 < tmp42
    tmp44 = tmp41 & tmp29
    tmp45 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4)))), tmp44, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr1 + (2*((-4) + x1)), tmp44, eviction_policy='evict_last', other=0.0)
    tmp47 = tmp45 - tmp46
    tmp48 = tl.full(tmp47.shape, 0.0, tmp47.dtype)
    tmp49 = tl.where(tmp44, tmp47, tmp48)
    tmp50 = tl.where(tmp38, tmp40, tmp49)
    tmp51 = tl.full(tmp50.shape, 0.0, tmp50.dtype)
    tmp52 = tl.where(tmp29, tmp50, tmp51)
    tmp53 = tl.where(tmp6, tmp28, tmp52)
    tl.store(out_ptr0 + (x3), tmp53, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/la/clahsjqro6qwmbxx3cgecan7m4bgyb3dspv2ne5gw3ljeqbn6qxq.py
# Topologically Sorted Source Nodes: [p, amax, q, amin, sub_3, lt, amax_1, amin_1, sub_4, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   amax => amax
#   amax_1 => amax_1
#   amin => amin
#   amin_1 => amin_1
#   any_1 => any_1
#   gap => bitwise_or
#   lt => lt
#   lt_1 => lt_1
#   p => view_2
#   q => view_5
#   sub_3 => sub_3
#   sub_4 => sub_4
# Graph fragment:
#   %bmm : Tensor "f64[6144, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm]
#   %bmm_1 : Tensor "f64[6144, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_2 : Tensor "f64[2048, 3, 4, 8][96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [2048, 3, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %view_5 : Tensor "f64[2048, 3, 4, 8][96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [2048, 3, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_5, [-2]), kwargs = {})
#   %sub_3 : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_3), kwargs = {})
#   %amax_1 : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_5, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %sub_4 : Tensor "f64[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_4), kwargs = {})
#   %bitwise_or : Tensor "b8[2048, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_1 : Tensor "b8[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_1
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_2 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 12288, 'r0_': 3145728}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 6144
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (8 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr0 + (16 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr0 + (24 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr1 + (r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (8 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr1 + (16 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr1 + (24 + r0_1 + 32*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp30 = tl.where(r0_mask & xmask, tmp28, False)
    tmp31 = triton_helpers.any(tmp30, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp31, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qc/cqcoo7zjkzu4mvp3pt4mxbb2zo2ppjmd4reb4k2qoxjlslf5zxca.py
# Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_1, unsqueeze_2, diff, roll_2, edge, edge_1, mul_4, sum_1, square, sum_2, clamp_min, along, clamp, unsqueeze_4, mul_5], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.roll, aten.mul, aten.sum, aten.pow, aten.clamp_min, aten.div, aten.clamp]
# Source node to ATen node mapping:
#   along => div
#   clamp => clamp_max, clamp_min_1
#   clamp_min => clamp_min
#   diff => sub_6
#   edge => sub_5
#   edge_1 => unsqueeze_11
#   getitem_4 => select_1
#   mul_4 => mul_4
#   mul_5 => mul_5
#   roll_2 => add_4, fmod_2, index_2, iota_2
#   square => pow_1
#   sum_1 => sum_1
#   sum_2 => sum_2
#   table => unsqueeze_6
#   unsqueeze_1 => unsqueeze_9
#   unsqueeze_2 => unsqueeze_10
#   unsqueeze_4 => unsqueeze_12
# Graph fragment:
#   %expand_2 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %arg2_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %select_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg2_1, 0, 0), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, -3), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[2048, 3, 4, 1, 2][24, 8, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_1, -2), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -3), kwargs = {})
#   %sub_6 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_9, %unsqueeze_10), kwargs = {})
#   %iota_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_4 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %fmod_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_4, 4), kwargs = {})
#   %index_2 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_6, [None, %fmod_2]), kwargs = {})
#   %sub_5 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_2, %unsqueeze_6), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, -3), kwargs = {})
#   %mul_4 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_11), kwargs = {})
#   %sum_1 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_4, [-1]), kwargs = {})
#   %pow_1 : Tensor "f64[1, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_11, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1, 1, 4][4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %clamp_min : Tensor "f64[1, 1, 4][4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_2, 2.2250738585072014e-308), kwargs = {})
#   %div : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %clamp_min), kwargs = {})
#   %clamp_min_1 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, 0), kwargs = {})
#   %clamp_max : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 1), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[2048, 3, 4, 4, 1][48, 16, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max, -1), kwargs = {})
#   %mul_5 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_12, %unsqueeze_11), kwargs = {})
#   return %mul_5
triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_3 = async_compile.triton('triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145856}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_3(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 8
    x1 = ((xindex // 2) % 4)
    x0 = (xindex % 2)
    x3 = (xindex % 8)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x1), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (2*(((1 + x1) % 4))), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 2*x2), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 2*x1), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4))), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (x0 + 2*(((1 + x1) % 4))), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr1 + (x3), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp3 - tmp1
    tmp5 = tmp2 * tmp4
    tmp8 = tmp6 - tmp7
    tmp10 = tmp9 - tmp7
    tmp11 = tmp8 * tmp10
    tmp12 = tmp5 + tmp11
    tmp13 = tmp4 * tmp4
    tmp14 = tmp10 * tmp10
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp17 = tl.maximum(tmp15, tmp16, tl.PropagateNan.ALL)
    tmp18 = (tmp12 / tmp17)
    tmp19 = tl.full([1], 0.0, tl.float64)
    tmp20 = tl.maximum(tmp18, tmp19, tl.PropagateNan.ALL)
    tmp21 = tl.full([1], 1.0, tl.float64)
    tmp22 = tl.minimum(tmp20, tmp21, tl.PropagateNan.ALL)
    tmp25 = tmp23 - tmp24
    tmp26 = tmp22 * tmp25
    tl.store(out_ptr0 + (x4), tmp26, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xu/cxu5bbgdm73xp2patyrmlef4dkgcvwjtexvwx5g7jxk4q3jbuw6o.py
# Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_1, unsqueeze_2, diff, sub_7, square_1, sum_3, amin_2], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.pow, aten.sum, aten.amin]
# Source node to ATen node mapping:
#   amin_2 => amin_2
#   diff => sub_6
#   getitem_4 => select_1
#   square_1 => pow_2
#   sub_7 => sub_7
#   sum_3 => sum_3
#   table => unsqueeze_6
#   unsqueeze_1 => unsqueeze_9
#   unsqueeze_2 => unsqueeze_10
# Graph fragment:
#   %expand_2 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %arg2_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %mul_5 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0" = PlaceHolder[target=mul_5]
#   %select_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg2_1, 0, 0), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, -3), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[2048, 3, 4, 1, 2][24, 8, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_1, -2), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -3), kwargs = {})
#   %sub_6 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_9, %unsqueeze_10), kwargs = {})
#   %sub_7 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_6, %mul_5), kwargs = {})
#   %pow_2 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_7, 2), kwargs = {})
#   %sum_3 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_2, [-1]), kwargs = {})
#   %amin_2 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%sum_3, [-1, -2]), kwargs = {})
#   return %amin_2
triton_per_fused_amin_pow_select_sub_sum_unsqueeze_4 = async_compile.triton('triton_per_fused_amin_pow_select_sub_sum_unsqueeze_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amin_pow_select_sub_sum_unsqueeze_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 98304, 'r0_': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amin_pow_select_sub_sum_unsqueeze_4(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 6144
    r0_numel = 16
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
    r0_2 = r0_index // 4
    x0 = xindex
    r0_1 = (r0_index % 4)
    r0_3 = r0_index
    tmp0 = tl.load(in_ptr0 + (2*r0_2 + 8*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (2*r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (2*r0_3 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr0 + (1 + 2*r0_2 + 8*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr1 + (1 + 2*r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + (1 + 2*r0_3 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 - tmp3
    tmp5 = tmp4 * tmp4
    tmp8 = tmp6 - tmp7
    tmp10 = tmp8 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tmp5 + tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, float("inf"))
    tmp16 = triton_helpers.min2(tmp15, 1)[:, None].to(tl.float64)
    tl.store(out_ptr0 + (x0), tmp16, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sh/cshxc3km6rb2dedtuueik7dax3b3inrqe52lokwzz6iqjrmdkwh2.py
# Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_5, unsqueeze_6, diff_1, roll_3, edge_2, edge_3, mul_6, sum_4, square_2, sum_5, clamp_min_1, along_1, clamp_1, unsqueeze_8, mul_7], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.roll, aten.mul, aten.sum, aten.pow, aten.clamp_min, aten.div, aten.clamp]
# Source node to ATen node mapping:
#   along_1 => div_1
#   clamp_1 => clamp_max_1, clamp_min_3
#   clamp_min_1 => clamp_min_2
#   diff_1 => sub_9
#   edge_2 => sub_8
#   edge_3 => unsqueeze_15
#   getitem_4 => select_1
#   mul_6 => mul_6
#   mul_7 => mul_7
#   roll_3 => add_5, fmod_3, index_3, iota_3
#   square_2 => pow_3
#   sum_4 => sum_4
#   sum_5 => sum_5
#   table => unsqueeze_6
#   unsqueeze_5 => unsqueeze_13
#   unsqueeze_6 => unsqueeze_14
#   unsqueeze_8 => unsqueeze_16
# Graph fragment:
#   %arg2_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %expand_2 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %select_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg2_1, 0, 0), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, -3), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1, 4, 1, 2][8, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -2), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[2048, 3, 1, 4, 2][24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_1, -3), kwargs = {})
#   %sub_9 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_13, %unsqueeze_14), kwargs = {})
#   %iota_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_5 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 1), kwargs = {})
#   %fmod_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_5, 4), kwargs = {})
#   %index_3 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_1, [None, None, %fmod_3]), kwargs = {})
#   %sub_8 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_3, %add_1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[2048, 3, 1, 4, 2][24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_8, -3), kwargs = {})
#   %mul_6 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_15), kwargs = {})
#   %sum_4 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_6, [-1]), kwargs = {})
#   %pow_3 : Tensor "f64[2048, 3, 1, 4, 2][24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
#   %sum_5 : Tensor "f64[2048, 3, 1, 4][12, 4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_3, [-1]), kwargs = {})
#   %clamp_min_2 : Tensor "f64[2048, 3, 1, 4][12, 4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_5, 2.2250738585072014e-308), kwargs = {})
#   %div_1 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, %clamp_min_2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_1, 0), kwargs = {})
#   %clamp_max_1 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_3, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[2048, 3, 4, 4, 1][48, 16, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_1, -1), kwargs = {})
#   %mul_7 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_16, %unsqueeze_15), kwargs = {})
#   return %mul_7
triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_5 = async_compile.triton('triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3932160}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = ((xindex // 8) % 4)
    x1 = ((xindex // 2) % 4)
    x3 = xindex // 32
    x0 = (xindex % 2)
    x4 = (xindex % 8)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x1 + 8*x3), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (2*(((1 + x1) % 4)) + 8*x3), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 2*x2), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 2*x1 + 8*x3), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4)) + 8*x3), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (x0 + 2*(((1 + x1) % 4)) + 8*x3), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr1 + (x4 + 8*x3), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp3 - tmp1
    tmp5 = tmp2 * tmp4
    tmp8 = tmp6 - tmp7
    tmp10 = tmp9 - tmp7
    tmp11 = tmp8 * tmp10
    tmp12 = tmp5 + tmp11
    tmp13 = tmp4 * tmp4
    tmp14 = tmp10 * tmp10
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp17 = tl.maximum(tmp15, tmp16, tl.PropagateNan.ALL)
    tmp18 = (tmp12 / tmp17)
    tmp19 = tl.full([1], 0.0, tl.float64)
    tmp20 = tl.maximum(tmp18, tmp19, tl.PropagateNan.ALL)
    tmp21 = tl.full([1], 1.0, tl.float64)
    tmp22 = tl.minimum(tmp20, tmp21, tl.PropagateNan.ALL)
    tmp25 = tmp23 - tmp24
    tmp26 = tmp22 * tmp25
    tl.store(out_ptr0 + (x5), tmp26, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/uq/cuqynkejsyzsyecnh7nbo7g3v7i3ovw5f3hdnrkwwdyhgn4qu3b2.py
# Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_5, unsqueeze_6, diff_1, sub_10, square_3, sum_6, amin_3], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.pow, aten.sum, aten.amin]
# Source node to ATen node mapping:
#   amin_3 => amin_3
#   diff_1 => sub_9
#   getitem_4 => select_1
#   square_3 => pow_4
#   sub_10 => sub_10
#   sum_6 => sum_6
#   table => unsqueeze_6
#   unsqueeze_5 => unsqueeze_13
#   unsqueeze_6 => unsqueeze_14
# Graph fragment:
#   %arg2_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %expand_2 : Tensor "f64[2048, 3, 4, 2][24, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %mul_7 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0" = PlaceHolder[target=mul_7]
#   %select_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg2_1, 0, 0), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 4, 2][8, 2, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, -3), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1, 4, 1, 2][8, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -2), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[2048, 3, 1, 4, 2][24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_1, -3), kwargs = {})
#   %sub_9 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_13, %unsqueeze_14), kwargs = {})
#   %sub_10 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_9, %mul_7), kwargs = {})
#   %pow_4 : Tensor "f64[2048, 3, 4, 4, 2][96, 32, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_10, 2), kwargs = {})
#   %sum_6 : Tensor "f64[2048, 3, 4, 4][48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_4, [-1]), kwargs = {})
#   %amin_3 : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%sum_6, [-1, -2]), kwargs = {})
#   return %amin_3
triton_per_fused_amin_pow_select_sub_sum_unsqueeze_6 = async_compile.triton('triton_per_fused_amin_pow_select_sub_sum_unsqueeze_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amin_pow_select_sub_sum_unsqueeze_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 98304, 'r0_': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amin_pow_select_sub_sum_unsqueeze_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 6144
    r0_numel = 16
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
    r0_2 = r0_index // 4
    r0_1 = (r0_index % 4)
    x0 = xindex
    r0_3 = r0_index
    tmp0 = tl.load(in_ptr0 + (2*r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (2*r0_1 + 8*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (2*r0_3 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr0 + (1 + 2*r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr1 + (1 + 2*r0_1 + 8*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + (1 + 2*r0_3 + 32*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 - tmp3
    tmp5 = tmp4 * tmp4
    tmp8 = tmp6 - tmp7
    tmp10 = tmp8 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tmp5 + tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, float("inf"))
    tmp16 = triton_helpers.min2(tmp15, 1)[:, None].to(tl.float64)
    tl.store(out_ptr0 + (x0), tmp16, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/nt/cntamwaq52bp4wwmle7k7afp64xwxvbmpiystfpxscv37eqad7kp.py
# Topologically Sorted Source Nodes: [touching, where, minimum, distance, amin_4], Original ATen: [aten.bitwise_not, aten.scalar_tensor, aten.minimum, aten.sqrt, aten.where, aten.amin]
# Source node to ATen node mapping:
#   amin_4 => amin_4
#   distance => sqrt
#   minimum => minimum
#   touching => bitwise_not
#   where => full_default, where
# Graph fragment:
#   %any_1 : Tensor "b8[2048, 3][3, 1]cuda:0" = PlaceHolder[target=any_1]
#   %amin_2 : Tensor "f64[2048, 3][3, 1]cuda:0" = PlaceHolder[target=amin_2]
#   %amin_3 : Tensor "f64[2048, 3][3, 1]cuda:0" = PlaceHolder[target=amin_3]
#   %bitwise_not : Tensor "b8[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_1,), kwargs = {})
#   %full_default : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%amin_2, %amin_3), kwargs = {})
#   %sqrt : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%minimum,), kwargs = {})
#   %where : Tensor "f64[2048, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %sqrt), kwargs = {})
#   %amin_4 : Tensor "f64[2048][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%where, [-1]), kwargs = {})
#   return %amin_4
triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7 = async_compile.triton('triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp10 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 == 0
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = libdevice.sqrt(tmp4)
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.where(tmp1, tmp6, tmp5)
    tmp9 = tmp8 == 0
    tmp12 = tl.minimum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = libdevice.sqrt(tmp12)
    tmp14 = tl.where(tmp9, tmp6, tmp13)
    tmp15 = tl.minimum(tmp7, tmp14, tl.PropagateNan.ALL)
    tmp17 = tmp16 == 0
    tmp20 = tl.minimum(tmp18, tmp19, tl.PropagateNan.ALL)
    tmp21 = libdevice.sqrt(tmp20)
    tmp22 = tl.where(tmp17, tmp6, tmp21)
    tmp23 = tl.minimum(tmp15, tmp22, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp23, xmask)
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
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((2048, 3), (3, 4, 2)), ((3, 1), (8, 2, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((2048, 3, 4, 2), (24, 8, 2, 1), torch.float64)
            buf2 = empty_strided_cuda((2048, 3, 4, 2), (24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind, getitem, c, mul, s, mul_1, sub, stack, mul_2, mul_3, add, getitem_3, parts, roll, p_edge], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.slice, aten.roll]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0.run(arg0_1, arg1_1, buf0, buf2, 49152, stream=raw_stream0)
            del arg0_1
            del arg1_1
            assert_size_stride(arg2_1, (2, 4, 2), (8, 2, 1), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            buf1 = empty_strided_cuda((2048, 3, 8, 2), (48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, table, roll_1, q_edge, expand_1, edges, getitem_5, neg, axes, getitem_6], Original ATen: [aten.select, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_1.run(buf0, arg2_1, buf1, 98304, stream=raw_stream0)
            del buf0
            buf3 = empty_strided_cuda((6144, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind, getitem, c, mul, s, mul_1, sub, stack, mul_2, mul_3, add, getitem_3, parts, p, m_t], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.slice, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf2, (6144, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf1, (6144, 2, 8), (16, 1, 2), 0), out=buf3)
            buf4 = empty_strided_cuda((6144, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, table, q, m_t_1], Original ATen: [aten.select, aten.unsqueeze, aten.expand, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg2_1, (6144, 4, 2), (0, 2, 1), 0), reinterpret_tensor(buf1, (6144, 2, 8), (16, 1, 2), 0), out=buf4)
            del buf1
            buf5 = empty_strided_cuda((2048, 3), (3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q, amin, sub_3, lt, amax_1, amin_1, sub_4, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_2.run(buf3, buf4, buf5, 6144, 8, stream=raw_stream0)
            del buf3
            buf6 = reinterpret_tensor(buf4, (2048, 3, 4, 4, 2), (96, 32, 8, 2, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_1, unsqueeze_2, diff, roll_2, edge, edge_1, mul_4, sum_1, square, sum_2, clamp_min, along, clamp, unsqueeze_4, mul_5], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.roll, aten.mul, aten.sum, aten.pow, aten.clamp_min, aten.div, aten.clamp]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_3.run(buf2, arg2_1, buf6, 196608, stream=raw_stream0)
            buf7 = empty_strided_cuda((2048, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_1, unsqueeze_2, diff, sub_7, square_1, sum_3, amin_2], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.pow, aten.sum, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amin_pow_select_sub_sum_unsqueeze_4.run(buf2, arg2_1, buf6, buf7, 6144, 16, stream=raw_stream0)
            buf8 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_5, unsqueeze_6, diff_1, roll_3, edge_2, edge_3, mul_6, sum_4, square_2, sum_5, clamp_min_1, along_1, clamp_1, unsqueeze_8, mul_7], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.roll, aten.mul, aten.sum, aten.pow, aten.clamp_min, aten.div, aten.clamp]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_clamp_min_div_mul_pow_roll_select_sub_sum_unsqueeze_5.run(arg2_1, buf2, buf8, 196608, stream=raw_stream0)
            buf9 = empty_strided_cuda((2048, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, table, unsqueeze_5, unsqueeze_6, diff_1, sub_10, square_3, sum_6, amin_3], Original ATen: [aten.select, aten.unsqueeze, aten.sub, aten.pow, aten.sum, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amin_pow_select_sub_sum_unsqueeze_6.run(arg2_1, buf2, buf8, buf9, 6144, 16, stream=raw_stream0)
            del arg2_1
            del buf2
            del buf8
            buf10 = empty_strided_cuda((2048, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [touching, where, minimum, distance, amin_4], Original ATen: [aten.bitwise_not, aten.scalar_tensor, aten.minimum, aten.sqrt, aten.where, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7.run(buf5, buf7, buf9, buf10, 2048, stream=raw_stream0)
            del buf5
            del buf7
            del buf9
        return (buf10, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2048, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((3, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((2, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
