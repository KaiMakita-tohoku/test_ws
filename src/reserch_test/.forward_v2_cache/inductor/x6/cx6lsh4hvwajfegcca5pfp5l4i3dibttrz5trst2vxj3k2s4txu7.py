# AOT ID: ['20_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/wd/cwdowtujxovaugt5znyqtpi3gh64x63sol2ytiimgm4p3kiopgtl.py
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
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %full_default : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 32, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_2 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %select : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 1), kwargs = {})
#   %cos : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 2), kwargs = {})
#   %cat : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %unsqueeze_1, %unsqueeze_2], -1), kwargs = {})
#   return %cat
triton_poi_fused_add_cos_mul_select_sin_slice_stack_0 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pg/cpg3dr4aggfolewifms557e2b2xpiclxu67cgvleuekpkc6ujqn5.py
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
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %slice_2 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %full_default_1 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 32, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_1 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_1, 2), kwargs = {})
#   %sin_1 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %unsqueeze_4, %unsqueeze_5], -1), kwargs = {})
#   return %cat_1
triton_poi_fused_add_cos_mul_select_sin_slice_stack_1 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ux/cuxz6474jbhmxxeqxatfyaqo3cc2gtia4owwirdhsenkzqbhaao4.py
# Topologically Sorted Source Nodes: [eye], Original ATen: [aten.eye]
# Source node to ATen node mapping:
#   eye => convert_element_type, eq_5, iota, iota_1, unsqueeze_19
# Graph fragment:
#   %iota : Tensor "u8[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_19 : Tensor "u8[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %iota_1 : Tensor "u8[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_5 : Tensor "b8[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_19, %iota_1), kwargs = {})
#   %convert_element_type : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_5, torch.float64), kwargs = {})
#   return %convert_element_type
triton_poi_fused_eye_2 = async_compile.triton('triton_poi_fused_eye_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_eye_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 256}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_eye_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = (x1).to(tl.int16).to(tl.uint8)
    tmp1 = (tmp0).to(tl.uint8)
    tmp2 = (x0).to(tl.int16).to(tl.uint8)
    tmp3 = (tmp2).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tl.store(out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/2c/c2cwdk2z7cwsmvqho4w74qkpz64gkgnmdmqg4ysytohpj63qcxvr.py
# Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_1 => select_11
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   stack_4 => cat_4, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   unbind_1 => unbind_1
#   z => full_3
# Graph fragment:
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_11,), kwargs = {})
#   %full_3 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_21 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 0), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 0), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 0), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 0), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %cat_4 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29],), kwargs = {})
#   return %buf10
triton_poi_fused_neg_select_stack_unbind_zeros_like_3 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_3(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32)), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/mt/cmtttsjv3nxfofxvzhd3im6fu5xymt2hy3goyppwosapwp6hsxet.py
# Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_1 => select_11
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   stack_4 => cat_4, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   unbind_1 => unbind_1
#   z => full_3
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_11,), kwargs = {})
#   %full_3 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_21 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 0), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 0), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 0), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 0), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %cat_4 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29],), kwargs = {})
#   return %buf11
triton_poi_fused_neg_select_stack_unbind_zeros_like_4 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (8))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/2j/c2j7txwhrnpufc2ges5onx6scg4qjeu4cbfuh5hy4s6sp5qu5it7.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_for_fused_5 = async_compile.triton('triton_for_fused_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.foreach(
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'autotune_grouping': True, 'block_arg_names': ('XBLOCK',), 'default_config': {'XBLOCK': 1024}, 'no_x_dim_0': False, 'xnumel_0': 1, 'no_x_dim_1': False, 'xnumel_1': 1, 'no_x_dim_2': False, 'xnumel_2': 1}, 'kernel_name': 'triton_for_fused_5', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
)
@triton.jit
def triton_for_fused_5(in_ptr0, out_ptr0, out_ptr1, out_ptr2):
    pid = tl.program_id(0)
    XBLOCK: tl.constexpr = 1024
    num_xblocks_0 = tl.cdiv(1, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp0 = tl.load(in_ptr0 + (7))
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
        tmp2 = tl.where(xmask, tmp1, 0.0)
        tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp2, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp3 = tl.load(in_ptr0 + (8))
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
        tmp5 = tl.where(xmask, tmp4, 0.0)
        tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp5, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp6 = tl.load(in_ptr0 + (6))
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
        tmp8 = tl.where(xmask, tmp7, 0.0)
        tl.store(out_ptr2 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp8, xmask)
    else:
        pass
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lg/clgjdwzbovqyjdkl7pkxzrwimbqnz74vh5wvfvjwpz6qy4i3zrii.py
# Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_1 => select_11
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   stack_4 => cat_4, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   unbind_1 => unbind_1
#   z => full_3
# Graph fragment:
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_11,), kwargs = {})
#   %full_3 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_21 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 0), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 0), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 0), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 0), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %cat_4 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29],), kwargs = {})
#   return %buf14
triton_poi_fused_neg_select_stack_unbind_zeros_like_6 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_6(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32)), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/zg/czgzoe4qxhj7rmalx6swijsyf5sd532sh77cwvnfhvcixpr3v277.py
# Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_1 => select_11
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   stack_4 => cat_4, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   unbind_1 => unbind_1
#   z => full_3
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_11,), kwargs = {})
#   %full_3 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_21 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 0), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 0), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 0), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 0), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %cat_4 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29],), kwargs = {})
#   return %buf15
triton_poi_fused_neg_select_stack_unbind_zeros_like_7 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (6))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/dv/cdvdsyosj7ricxag77iuoq646gmkhvaglfr5a2xqtenmnci4qc2f.py
# Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_1 => select_11
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   stack_4 => cat_4, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   unbind_1 => unbind_1
#   z => full_3
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_11,), kwargs = {})
#   %full_3 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_21 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 0), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 0), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 0), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %neg_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 0), kwargs = {})
#   %neg_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 0), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 0), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_3, 0), kwargs = {})
#   %cat_4 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29],), kwargs = {})
#   return %buf16
triton_poi_fused_neg_select_stack_unbind_zeros_like_8 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (7))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fr/cfrbb237ewq7tmwlvzngvf7gsvvtnawhauuskmspeulzmm7sw3xi.py
# Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_2 => select_14
#   neg_3 => neg_3
#   neg_4 => neg_4
#   neg_5 => neg_5
#   stack_5 => cat_7, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40
#   unbind_2 => unbind_2
#   z_1 => full_4
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_14 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 3), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_14,), kwargs = {})
#   %full_4 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_32 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_3, 0), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_6,), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 0), kwargs = {})
#   %neg_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 0), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 0), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %cat_7 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_32, %unsqueeze_33, %unsqueeze_34, %unsqueeze_35, %unsqueeze_36, %unsqueeze_37, %unsqueeze_38, %unsqueeze_39, %unsqueeze_40],), kwargs = {})
#   return %buf25
triton_poi_fused_neg_select_stack_unbind_zeros_like_9 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (11))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5o/c5osu33hdrr26fydioows2hy7r4r23pbsqzadknu4rw4kmbyuvze.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_for_fused_10 = async_compile.triton('triton_for_fused_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.foreach(
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'autotune_grouping': True, 'block_arg_names': ('XBLOCK',), 'default_config': {'XBLOCK': 1024}, 'no_x_dim_0': False, 'xnumel_0': 1, 'no_x_dim_1': False, 'xnumel_1': 1, 'no_x_dim_2': False, 'xnumel_2': 1}, 'kernel_name': 'triton_for_fused_10', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
)
@triton.jit
def triton_for_fused_10(in_ptr0, out_ptr0, out_ptr1, out_ptr2):
    pid = tl.program_id(0)
    XBLOCK: tl.constexpr = 1024
    num_xblocks_0 = tl.cdiv(1, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp0 = tl.load(in_ptr0 + (10))
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
        tmp2 = tl.where(xmask, tmp1, 0.0)
        tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp2, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp3 = tl.load(in_ptr0 + (11))
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
        tmp5 = tl.where(xmask, tmp4, 0.0)
        tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp5, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp6 = tl.load(in_ptr0 + (9))
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
        tmp8 = tl.where(xmask, tmp7, 0.0)
        tl.store(out_ptr2 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp8, xmask)
    else:
        pass
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ul/culztiyyb5gztdf2una4fb7wrhazp6ukqt7ikpo3t7gmohp7ysia.py
# Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_2 => select_14
#   neg_3 => neg_3
#   neg_4 => neg_4
#   neg_5 => neg_5
#   stack_5 => cat_7, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40
#   unbind_2 => unbind_2
#   z_1 => full_4
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_14 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 3), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_14,), kwargs = {})
#   %full_4 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_32 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_3, 0), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_6,), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 0), kwargs = {})
#   %neg_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 0), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 0), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %cat_7 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_32, %unsqueeze_33, %unsqueeze_34, %unsqueeze_35, %unsqueeze_36, %unsqueeze_37, %unsqueeze_38, %unsqueeze_39, %unsqueeze_40],), kwargs = {})
#   return %buf29
triton_poi_fused_neg_select_stack_unbind_zeros_like_11 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (9))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7d/c7dwdl5g3t3xm3dmijkqa4raoo6kwthiqdkslv4nkerzj5r2zxwx.py
# Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_2 => select_14
#   neg_3 => neg_3
#   neg_4 => neg_4
#   neg_5 => neg_5
#   stack_5 => cat_7, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40
#   unbind_2 => unbind_2
#   z_1 => full_4
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_14 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 3), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_14,), kwargs = {})
#   %full_4 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_32 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_3, 0), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 0), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %neg_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_6,), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 0), kwargs = {})
#   %neg_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 0), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 0), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 0), kwargs = {})
#   %cat_7 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_32, %unsqueeze_33, %unsqueeze_34, %unsqueeze_35, %unsqueeze_36, %unsqueeze_37, %unsqueeze_38, %unsqueeze_39, %unsqueeze_40],), kwargs = {})
#   return %buf30
triton_poi_fused_neg_select_stack_unbind_zeros_like_12 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_12(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (10))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6o/c6o3rofuzoagia2n2yk4siyhdc4si25nqj2no6tjns6wdilis47w.py
# Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_3 => select_17
#   neg_6 => neg_6
#   neg_7 => neg_7
#   neg_8 => neg_8
#   stack_6 => cat_10, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   unbind_3 => unbind_3
#   z_2 => full_5
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_17 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 4), kwargs = {})
#   %unbind_3 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_17,), kwargs = {})
#   %full_5 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_43 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_6 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_11,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 0), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_10, 0), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_11, 0), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_7 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_7, 0), kwargs = {})
#   %neg_8 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_10,), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_8, 0), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %unsqueeze_51 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %cat_10 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_43, %unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47, %unsqueeze_48, %unsqueeze_49, %unsqueeze_50, %unsqueeze_51],), kwargs = {})
#   return %buf39
triton_poi_fused_neg_select_stack_unbind_zeros_like_13 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_13(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (14))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/wc/cwc76cd34utnim2zg24jhggacgaafia7632j4sb2d2ydvvq4truv.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_for_fused_14 = async_compile.triton('triton_for_fused_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.foreach(
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'autotune_grouping': True, 'block_arg_names': ('XBLOCK',), 'default_config': {'XBLOCK': 1024}, 'no_x_dim_0': False, 'xnumel_0': 1, 'no_x_dim_1': False, 'xnumel_1': 1, 'no_x_dim_2': False, 'xnumel_2': 1}, 'kernel_name': 'triton_for_fused_14', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
)
@triton.jit
def triton_for_fused_14(in_ptr0, out_ptr0, out_ptr1, out_ptr2):
    pid = tl.program_id(0)
    XBLOCK: tl.constexpr = 1024
    num_xblocks_0 = tl.cdiv(1, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp0 = tl.load(in_ptr0 + (13))
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
        tmp2 = tl.where(xmask, tmp1, 0.0)
        tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp2, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp3 = tl.load(in_ptr0 + (14))
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
        tmp5 = tl.where(xmask, tmp4, 0.0)
        tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp5, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp6 = tl.load(in_ptr0 + (12))
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
        tmp8 = tl.where(xmask, tmp7, 0.0)
        tl.store(out_ptr2 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp8, xmask)
    else:
        pass
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/wo/cwogbds5gojdhrf4ahk5f4hs64gpxhvhtfmqohlrshxt3qll3xmp.py
# Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_3 => select_17
#   neg_6 => neg_6
#   neg_7 => neg_7
#   neg_8 => neg_8
#   stack_6 => cat_10, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   unbind_3 => unbind_3
#   z_2 => full_5
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_17 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 4), kwargs = {})
#   %unbind_3 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_17,), kwargs = {})
#   %full_5 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_43 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_6 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_11,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 0), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_10, 0), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_11, 0), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_7 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_7, 0), kwargs = {})
#   %neg_8 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_10,), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_8, 0), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %unsqueeze_51 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %cat_10 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_43, %unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47, %unsqueeze_48, %unsqueeze_49, %unsqueeze_50, %unsqueeze_51],), kwargs = {})
#   return %buf43
triton_poi_fused_neg_select_stack_unbind_zeros_like_15 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_15(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (12))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/am/cam2hxgqos3xpivwh5bcvec7jm3mexxy7vnlp6amlrspyme5k3pp.py
# Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_3 => select_17
#   neg_6 => neg_6
#   neg_7 => neg_7
#   neg_8 => neg_8
#   stack_6 => cat_10, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   unbind_3 => unbind_3
#   z_2 => full_5
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_17 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 4), kwargs = {})
#   %unbind_3 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_17,), kwargs = {})
#   %full_5 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_43 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_6 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_11,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 0), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_10, 0), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_11, 0), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %neg_7 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_7, 0), kwargs = {})
#   %neg_8 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_10,), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_8, 0), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %unsqueeze_51 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 0), kwargs = {})
#   %cat_10 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_43, %unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47, %unsqueeze_48, %unsqueeze_49, %unsqueeze_50, %unsqueeze_51],), kwargs = {})
#   return %buf44
triton_poi_fused_neg_select_stack_unbind_zeros_like_16 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_16(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (13))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/vt/cvt3lfqxokrsqks3ju2byghjvwzf4poavmcvm2wpefk5fkxsxqhl.py
# Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_4 => select_20
#   neg_10 => neg_10
#   neg_11 => neg_11
#   neg_9 => neg_9
#   stack_7 => cat_13, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62
#   unbind_4 => unbind_4
#   z_3 => full_6
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_20 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 5), kwargs = {})
#   %unbind_4 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_20,), kwargs = {})
#   %full_6 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_54 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_9 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_14,), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 0), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_14, 0), kwargs = {})
#   %unsqueeze_58 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_10, 0), kwargs = {})
#   %neg_11 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_11, 0), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %cat_13 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55, %unsqueeze_56, %unsqueeze_57, %unsqueeze_58, %unsqueeze_59, %unsqueeze_60, %unsqueeze_61, %unsqueeze_62],), kwargs = {})
#   return %buf53
triton_poi_fused_neg_select_stack_unbind_zeros_like_17 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_17(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (17))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kr/ckrkswxfidcz7xddetmystvlyiyrywd2yza6k54d5nxwdl64pwkk.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_for_fused_18 = async_compile.triton('triton_for_fused_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.foreach(
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'autotune_grouping': True, 'block_arg_names': ('XBLOCK',), 'default_config': {'XBLOCK': 1024}, 'no_x_dim_0': False, 'xnumel_0': 1, 'no_x_dim_1': False, 'xnumel_1': 1, 'no_x_dim_2': False, 'xnumel_2': 1}, 'kernel_name': 'triton_for_fused_18', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
)
@triton.jit
def triton_for_fused_18(in_ptr0, out_ptr0, out_ptr1, out_ptr2):
    pid = tl.program_id(0)
    XBLOCK: tl.constexpr = 1024
    num_xblocks_0 = tl.cdiv(1, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp0 = tl.load(in_ptr0 + (16))
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
        tmp2 = tl.where(xmask, tmp1, 0.0)
        tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp2, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp3 = tl.load(in_ptr0 + (17))
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
        tmp5 = tl.where(xmask, tmp4, 0.0)
        tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp5, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp6 = tl.load(in_ptr0 + (15))
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
        tmp8 = tl.where(xmask, tmp7, 0.0)
        tl.store(out_ptr2 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp8, xmask)
    else:
        pass
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/nk/cnkuzps2zh6d5s7albtxnu67rzbbgfjozc3ylkpogaulgsb6xvsl.py
# Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_4 => select_20
#   neg_10 => neg_10
#   neg_11 => neg_11
#   neg_9 => neg_9
#   stack_7 => cat_13, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62
#   unbind_4 => unbind_4
#   z_3 => full_6
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_20 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 5), kwargs = {})
#   %unbind_4 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_20,), kwargs = {})
#   %full_6 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_54 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_9 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_14,), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 0), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_14, 0), kwargs = {})
#   %unsqueeze_58 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_10, 0), kwargs = {})
#   %neg_11 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_11, 0), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %cat_13 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55, %unsqueeze_56, %unsqueeze_57, %unsqueeze_58, %unsqueeze_59, %unsqueeze_60, %unsqueeze_61, %unsqueeze_62],), kwargs = {})
#   return %buf57
triton_poi_fused_neg_select_stack_unbind_zeros_like_19 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_19(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (15))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/n7/cn7fyaf2lp47wvvo2ip7h4wvngw3rhx255jocomhjmznqqlhmxld.py
# Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_4 => select_20
#   neg_10 => neg_10
#   neg_11 => neg_11
#   neg_9 => neg_9
#   stack_7 => cat_13, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62
#   unbind_4 => unbind_4
#   z_3 => full_6
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_20 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 5), kwargs = {})
#   %unbind_4 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_20,), kwargs = {})
#   %full_6 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_54 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_9 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_14,), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 0), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_14, 0), kwargs = {})
#   %unsqueeze_58 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %neg_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_10, 0), kwargs = {})
#   %neg_11 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_11, 0), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 0), kwargs = {})
#   %cat_13 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55, %unsqueeze_56, %unsqueeze_57, %unsqueeze_58, %unsqueeze_59, %unsqueeze_60, %unsqueeze_61, %unsqueeze_62],), kwargs = {})
#   return %buf58
triton_poi_fused_neg_select_stack_unbind_zeros_like_20 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_20(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (16))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ne/cnea7pj7rwvs3wll2c5mr4z7bov4h6o2ligsqa7fnxf3djxnzvf3.py
# Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_5 => select_23
#   neg_12 => neg_12
#   neg_13 => neg_13
#   neg_14 => neg_14
#   stack_8 => cat_16, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, unsqueeze_72, unsqueeze_73
#   unbind_5 => unbind_5
#   z_4 => full_7
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_23 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 6), kwargs = {})
#   %unbind_5 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_23,), kwargs = {})
#   %full_7 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_65 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_12 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_12, 0), kwargs = {})
#   %unsqueeze_67 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_16, 0), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_17, 0), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_13 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_15,), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_13, 0), kwargs = {})
#   %neg_14 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_16,), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_14, 0), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_15, 0), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %cat_16 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_65, %unsqueeze_66, %unsqueeze_67, %unsqueeze_68, %unsqueeze_69, %unsqueeze_70, %unsqueeze_71, %unsqueeze_72, %unsqueeze_73],), kwargs = {})
#   return %buf67
triton_poi_fused_neg_select_stack_unbind_zeros_like_21 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_21(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (20))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6t/c6tpvlgnlezf7ciswgo5juk2cozl5qr5xhok4l7f6pailnwfxtmp.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_for_fused_22 = async_compile.triton('triton_for_fused_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.foreach(
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'autotune_grouping': True, 'block_arg_names': ('XBLOCK',), 'default_config': {'XBLOCK': 1024}, 'no_x_dim_0': False, 'xnumel_0': 1, 'no_x_dim_1': False, 'xnumel_1': 1, 'no_x_dim_2': False, 'xnumel_2': 1}, 'kernel_name': 'triton_for_fused_22', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
)
@triton.jit
def triton_for_fused_22(in_ptr0, out_ptr0, out_ptr1, out_ptr2):
    pid = tl.program_id(0)
    XBLOCK: tl.constexpr = 1024
    num_xblocks_0 = tl.cdiv(1, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp0 = tl.load(in_ptr0 + (19))
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
        tmp2 = tl.where(xmask, tmp1, 0.0)
        tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp2, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp3 = tl.load(in_ptr0 + (20))
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
        tmp5 = tl.where(xmask, tmp4, 0.0)
        tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp5, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        xnumel = 1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel
        tmp6 = tl.load(in_ptr0 + (18))
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
        tmp8 = tl.where(xmask, tmp7, 0.0)
        tl.store(out_ptr2 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to([XBLOCK])), tmp8, xmask)
    else:
        pass
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lh/clh736wxvtdhzxbfnd65dygv2ekddpv22dp2hdyqhtqwkmhv7dm3.py
# Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_5 => select_23
#   neg_12 => neg_12
#   neg_13 => neg_13
#   neg_14 => neg_14
#   stack_8 => cat_16, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, unsqueeze_72, unsqueeze_73
#   unbind_5 => unbind_5
#   z_4 => full_7
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_23 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 6), kwargs = {})
#   %unbind_5 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_23,), kwargs = {})
#   %full_7 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_65 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_12 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_12, 0), kwargs = {})
#   %unsqueeze_67 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_16, 0), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_17, 0), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_13 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_15,), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_13, 0), kwargs = {})
#   %neg_14 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_16,), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_14, 0), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_15, 0), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %cat_16 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_65, %unsqueeze_66, %unsqueeze_67, %unsqueeze_68, %unsqueeze_69, %unsqueeze_70, %unsqueeze_71, %unsqueeze_72, %unsqueeze_73],), kwargs = {})
#   return %buf71
triton_poi_fused_neg_select_stack_unbind_zeros_like_23 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_23(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (18))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jb/cjbtqfl5exfe2aeszjdhlyoklvl4g6rpipycz43dzlwikiwhbma7.py
# Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   a_5 => select_23
#   neg_12 => neg_12
#   neg_13 => neg_13
#   neg_14 => neg_14
#   stack_8 => cat_16, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, unsqueeze_72, unsqueeze_73
#   unbind_5 => unbind_5
#   z_4 => full_7
# Graph fragment:
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %select_23 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 6), kwargs = {})
#   %unbind_5 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%select_23,), kwargs = {})
#   %full_7 : Tensor "f64[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_65 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_12 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_12, 0), kwargs = {})
#   %unsqueeze_67 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_16, 0), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_17, 0), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %neg_13 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_15,), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_13, 0), kwargs = {})
#   %neg_14 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_16,), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_14, 0), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_15, 0), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_7, 0), kwargs = {})
#   %cat_16 : Tensor "f64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_65, %unsqueeze_66, %unsqueeze_67, %unsqueeze_68, %unsqueeze_69, %unsqueeze_70, %unsqueeze_71, %unsqueeze_72, %unsqueeze_73],), kwargs = {})
#   return %buf72
triton_poi_fused_neg_select_stack_unbind_zeros_like_24 = async_compile.triton('triton_poi_fused_neg_select_stack_unbind_zeros_like_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_unbind_zeros_like_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_unbind_zeros_like_24(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (19))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = -tmp1
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ra/craktbnle6ruqp3rvvbvjib5c2fxlux3s7gdy7fdgohdgubqjny2.py
# Topologically Sorted Source Nodes: [unbind_8, neg_16, stack_12, neg_17, neg_18, neg_19, reshape_5, local], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
# Source node to ATen node mapping:
#   local => div_1
#   neg_16 => neg_16
#   neg_17 => neg_17
#   neg_18 => neg_18
#   neg_19 => neg_19
#   reshape_5 => view_52
#   stack_12 => cat_22, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
#   unbind_8 => unbind_8
# Graph fragment:
#   %arg14_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg14_1, -1), kwargs = {})
#   %neg_16 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_80 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_16, 0), kwargs = {})
#   %neg_17 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_81 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_17, 0), kwargs = {})
#   %unsqueeze_82 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %neg_18 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_83 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_18, 0), kwargs = {})
#   %unsqueeze_84 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %neg_19 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_19, 0), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %cat_22 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_80, %unsqueeze_81, %unsqueeze_82, %unsqueeze_83, %unsqueeze_84, %unsqueeze_85, %unsqueeze_86, %unsqueeze_87],), kwargs = {})
#   %view_52 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_22, [4, 2]), kwargs = {})
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_52, 2), kwargs = {})
#   return %div_1
triton_poi_fused_div_neg_stack_unbind_view_25 = async_compile.triton('triton_poi_fused_div_neg_stack_unbind_view_25', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_div_neg_stack_unbind_view_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_neg_stack_unbind_view_25(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fv/cfvpsxtj2ysq2t7gfjvqb46hv4ulqtyit6vx4aodrqnrxqlnjeya.py
# Topologically Sorted Source Nodes: [getitem, mul, pose, unbind_10, getitem_81, c_4, mul_30, s_4, mul_31, sub_15, stack_14, mul_32, mul_33, add_23, getitem_84, parts], Original ATen: [aten.slice, aten.mul, aten.add, aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.sin, aten.sub, aten.stack]
# Source node to ATen node mapping:
#   add_23 => add_23
#   c_4 => cos_10
#   getitem => slice_1
#   getitem_81 => select_35, unsqueeze_92, unsqueeze_93
#   getitem_84 => slice_33, unsqueeze_96, unsqueeze_97
#   mul => mul
#   mul_30 => mul_38
#   mul_31 => mul_39
#   mul_32 => mul_40
#   mul_33 => mul_41
#   parts => add_24
#   pose => add
#   s_4 => sin_10
#   stack_14 => cat_24, unsqueeze_94, unsqueeze_95
#   sub_15 => sub_15
#   unbind_10 => unbind_10
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg15_1 : Tensor "f64[3, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %slice_1 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %unbind_10 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_92 : Tensor "f64[1024, 32, 1, 3][96, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %unsqueeze_93 : Tensor "f64[1024, 32, 1, 1, 3][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, 3), kwargs = {})
#   %select_35 : Tensor "f64[1024, 32, 1, 1][96, 3, 3, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_93, 4, 2), kwargs = {})
#   %cos_10 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_35,), kwargs = {})
#   %mul_38 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_10, %getitem_26), kwargs = {})
#   %sin_10 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_35,), kwargs = {})
#   %mul_39 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_10, %getitem_27), kwargs = {})
#   %sub_15 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_38, %mul_39), kwargs = {})
#   %unsqueeze_94 : Tensor "f64[1024, 32, 3, 4, 1][384, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_15, 4), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_10, %getitem_26), kwargs = {})
#   %mul_41 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_10, %getitem_27), kwargs = {})
#   %add_23 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_40, %mul_41), kwargs = {})
#   %unsqueeze_95 : Tensor "f64[1024, 32, 3, 4, 1][384, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_23, 4), kwargs = {})
#   %cat_24 : Tensor "f64[1024, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_94, %unsqueeze_95], -1), kwargs = {})
#   %unsqueeze_96 : Tensor "f64[1024, 32, 1, 3][96, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %unsqueeze_97 : Tensor "f64[1024, 32, 1, 1, 3][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, 3), kwargs = {})
#   %slice_33 : Tensor "f64[1024, 32, 1, 1, 2][96, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_97, 4, 0, 2), kwargs = {})
#   %add_24 : Tensor "f64[1024, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_24, %slice_33), kwargs = {})
#   return %add_24
triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_26 = async_compile.triton('triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 13107232}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_26(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 786432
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/45/c45rgfouyepo3vrmedvwj4znk6faqvf2qpapwlf6rw5h2wmxlzbp.py
# Topologically Sorted Source Nodes: [q_1], Original ATen: [aten.expand, aten.clone]
# Source node to ATen node mapping:
#   q_1 => clone_1, expand_17
# Graph fragment:
#   %arg16_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg16_1]
#   %expand_17 : Tensor "f64[1024, 32, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg16_1, [1024, 32, 3, 2, 4, 2]), kwargs = {})
#   %clone_1 : Tensor "f64[1024, 32, 3, 2, 4, 2][1536, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_17,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_expand_27 = async_compile.triton('triton_poi_fused_clone_expand_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 25165952}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_27(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1572864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 16)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x2), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/66/c66pv4xdde2znvnpr5rt6ohbqgdzxwrxpp3a3z7mowyef625wmj7.py
# Topologically Sorted Source Nodes: [unsqueeze, roll, p_edge, expand_1, roll_1, q_edge, expand_2, edges, getitem_85, neg_20, axes, getitem_86], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes => cat_26, unsqueeze_100, unsqueeze_99
#   edges => cat_25
#   expand_1 => expand_13
#   expand_2 => expand_14
#   getitem_85 => select_36
#   getitem_86 => select_37
#   neg_20 => neg_20
#   p_edge => sub_16
#   q_edge => sub_17
#   roll => add_25, fmod, index, iota_4
#   roll_1 => add_26, fmod_1, index_1, iota_5
#   unsqueeze => unsqueeze_98
# Graph fragment:
#   %add_24 : Tensor "f64[1024, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=add_24]
#   %arg16_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg16_1]
#   %unsqueeze_98 : Tensor "f64[1024, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, -3), kwargs = {})
#   %iota_4 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_25 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_25, 4), kwargs = {})
#   %index : Tensor "f64[1024, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_98, [None, None, None, None, %fmod]), kwargs = {})
#   %sub_16 : Tensor "f64[1024, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %unsqueeze_98), kwargs = {})
#   %expand_13 : Tensor "f64[1024, 32, 3, 2, 4, 2][768, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_16, [1024, 32, 3, 2, 4, 2]), kwargs = {})
#   %iota_5 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_26 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_5, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_26, 4), kwargs = {})
#   %index_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg16_1, [None, %fmod_1]), kwargs = {})
#   %sub_17 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %arg16_1), kwargs = {})
#   %expand_14 : Tensor "f64[1024, 32, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_17, [1024, 32, 3, 2, 4, 2]), kwargs = {})
#   %cat_25 : Tensor "f64[1024, 32, 3, 2, 8, 2][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_13, %expand_14], -2), kwargs = {})
#   %select_36 : Tensor "f64[1024, 32, 3, 2, 8][3072, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_25, 5, 1), kwargs = {})
#   %neg_20 : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_36,), kwargs = {})
#   %unsqueeze_99 : Tensor "f64[1024, 32, 3, 2, 8, 1][1536, 48, 16, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_20, 5), kwargs = {})
#   %select_37 : Tensor "f64[1024, 32, 3, 2, 8][3072, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_25, 5, 0), kwargs = {})
#   %unsqueeze_100 : Tensor "f64[1024, 32, 3, 2, 8, 1][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_37, 5), kwargs = {})
#   %cat_26 : Tensor "f64[1024, 32, 3, 2, 8, 2][3072, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_99, %unsqueeze_100], -1), kwargs = {})
#   return %cat_26
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_28 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 50331648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_28(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3145728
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/23/c23iuxwlhxecegy4uierbmj3iql3s2m45litzvhkecj6trrdffjt.py
# Topologically Sorted Source Nodes: [unsqueeze, p], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   p => clone, expand_15
#   unsqueeze => unsqueeze_98
# Graph fragment:
#   %add_24 : Tensor "f64[1024, 32, 3, 4, 2][768, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=add_24]
#   %unsqueeze_98 : Tensor "f64[1024, 32, 3, 1, 4, 2][768, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, -3), kwargs = {})
#   %expand_15 : Tensor "f64[1024, 32, 3, 2, 4, 2][768, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_98, [1024, 32, 3, 2, 4, 2]), kwargs = {})
#   %clone : Tensor "f64[1024, 32, 3, 2, 4, 2][1536, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_15,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_clone_expand_unsqueeze_29 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 31457280}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_29(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1572864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 8)
    x2 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/r2/cr2kxcmk524ji3wfbssveirta2e5n2lj3tza7swv57aruyck5bhb.py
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
#   %bmm_1 : Tensor "f64[32768, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_5 : Tensor "f64[1024, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 32, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[1024, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [1024, 32, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %atan2 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_2, %getitem_1), kwargs = {})
#   %sub : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %hypot), kwargs = {})
#   %clamp_min : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, -1), kwargs = {})
#   %clamp_max : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 1), kwargs = {})
#   %acos : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max,), kwargs = {})
#   %sub_1 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 2), kwargs = {})
#   %add_2 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_12, %unsqueeze_13], -1), kwargs = {})
#   %add_3 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_2, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_3, 6.283185307179586), kwargs = {})
#   %sub_2 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   return %sub_2
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_30 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_30', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_30(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yb/cybdtzk45r3yzmkjecgboeoa55gom66xujoyb3kljbb3br6i2tli.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_14 => select_9
#   t_2 => view_11
#   t_3 => mm, view_12
# Graph fragment:
#   %bmm_2 : Tensor "f64[32768, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   return %mm
triton_poi_fused_mm_select_view_31 = async_compile.triton('triton_poi_fused_mm_select_view_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_31(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7g/c7gfmv33k2juybwtswhg6fvd5lvnfh7npltijkk3rwef3z6ktzvk.py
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
#   p => view_55
#   q_1 => view_58
#   sub_18 => sub_18
#   sub_19 => sub_19
# Graph fragment:
#   %bmm_8 : Tensor "f64[196608, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_8]
#   %bmm_9 : Tensor "f64[196608, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %view_55 : Tensor "f64[1024, 32, 3, 2, 4, 8][6144, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [1024, 32, 3, 2, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_55, [-2]), kwargs = {})
#   %view_58 : Tensor "f64[1024, 32, 3, 2, 4, 8][6144, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1024, 32, 3, 2, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_58, [-2]), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_18), kwargs = {})
#   %amax_1 : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_58, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_55, [-2]), kwargs = {})
#   %sub_19 : Tensor "f64[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_19), kwargs = {})
#   %bitwise_or : Tensor "b8[1024, 32, 3, 2, 8][1536, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_6 : Tensor "b8[1024, 32, 3, 2][192, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_6
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_32 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 393216, 'r0_': 100663296}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_32(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196608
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ln/clnjfmhzxxekymijutsqysbyvhfwxub4a66lk4sg46yc6s6tjcjk.py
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
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %sub_2 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %slice_2 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %select_5 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 0), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_5, 2), kwargs = {})
#   %select_6 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %abs_1 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_2,), kwargs = {})
#   %le : Tensor "b8[1024, 32, 2][64, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %select_2 : Tensor "b8[1024, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le, 2, 0), kwargs = {})
#   %select_3 : Tensor "f64[1024, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_2, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[1024, 32][64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_2, 2, 1), kwargs = {})
#   %where : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_2, %select_3, %select_4), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 2), kwargs = {})
#   %select_7 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_1, 2, 2), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 32, 1][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 32, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_14, %unsqueeze_15, %unsqueeze_16, %unsqueeze_17, %full_default_2], -1), kwargs = {})
#   return %cat_3
triton_poi_fused_abs_add_le_mul_select_slice_stack_where_33 = async_compile.triton('triton_poi_fused_abs_add_le_mul_select_slice_stack_where_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_le_mul_select_slice_stack_where_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2621440}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_le_mul_select_slice_stack_where_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 163840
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/3l/c3lsriouivq57ug7oxftajkn4g7iazulrfqtdkaaevxrsembwrlv.py
# Topologically Sorted Source Nodes: [a_1, nan_to_num, angle_1, co, eye_2, mul_2, sub_5, outer, mul_3, add_6, si, skew, mul_4, rot], Original ATen: [aten.select, aten.nan_to_num, aten.unsqueeze, aten.cos, aten.eye, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
# Source node to ATen node mapping:
#   a_1 => select_11
#   add_6 => add_6
#   angle_1 => select_12, unsqueeze_30, unsqueeze_31
#   co => cos_2
#   eye_2 => convert_element_type_1, eq_6, iota_2, iota_3, unsqueeze_20
#   mul_2 => mul_5
#   mul_3 => mul_7
#   mul_4 => mul_8
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   outer => mul_6, view_17
#   rot => add_7
#   si => sin_2
#   skew => view_16
#   sub_5 => sub_5
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %cat_4 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=cat_4]
#   %select_11 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %select_12 : Tensor "f64[1024, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 0), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[1024, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_12, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, 3), kwargs = {})
#   %cos_2 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_31,), kwargs = {})
#   %iota_2 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_20 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_6 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_20, %iota_3), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_6, torch.float64), kwargs = {})
#   %mul_5 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %convert_element_type_1), kwargs = {})
#   %sub_5 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_2), kwargs = {})
#   %view_17 : Tensor "f64[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%select_11, [3, 1]), kwargs = {})
#   %mul_6 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %select_11), kwargs = {})
#   %mul_7 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %mul_6), kwargs = {})
#   %add_6 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_7), kwargs = {})
#   %sin_2 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_31,), kwargs = {})
#   %view_16 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [3, 3]), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %view_16), kwargs = {})
#   %add_7 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %mul_8), kwargs = {})
#   return %expand_4
triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_34 = async_compile.triton('triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_34(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (6 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (6 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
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
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ad/cadrctv5ocj6h6cdzuhhypwg3f5hdukfcycdud2rlhuu44actwwe.py
# Topologically Sorted Source Nodes: [a_2, nan_to_num, eye_2, angle_2, co_1, mul_5, sub_6, outer_1, mul_6, add_8, si_1, skew_1, mul_7, rot_1], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
# Source node to ATen node mapping:
#   a_2 => select_14
#   add_8 => add_8
#   angle_2 => select_15, unsqueeze_41, unsqueeze_42
#   co_1 => cos_3
#   eye_2 => convert_element_type_1, eq_6, iota_2, iota_3, unsqueeze_20
#   mul_5 => mul_9
#   mul_6 => mul_11
#   mul_7 => mul_12
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   outer_1 => mul_10, view_24
#   rot_1 => add_9
#   si_1 => sin_3
#   skew_1 => view_23
#   sub_6 => sub_6
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %cat_7 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=cat_7]
#   %select_14 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 3), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %iota_2 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_20 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_6 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_20, %iota_3), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_6, torch.float64), kwargs = {})
#   %select_15 : Tensor "f64[1024, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 1), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[1024, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_15, 2), kwargs = {})
#   %unsqueeze_42 : Tensor "f64[1024, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_41, 3), kwargs = {})
#   %cos_3 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_42,), kwargs = {})
#   %mul_9 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %convert_element_type_1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_3), kwargs = {})
#   %view_24 : Tensor "f64[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%select_14, [3, 1]), kwargs = {})
#   %mul_10 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_24, %select_14), kwargs = {})
#   %mul_11 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %mul_10), kwargs = {})
#   %add_8 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_11), kwargs = {})
#   %sin_3 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_42,), kwargs = {})
#   %view_23 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [3, 3]), kwargs = {})
#   %mul_12 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %view_23), kwargs = {})
#   %add_9 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_8, %mul_12), kwargs = {})
#   return %expand_6
triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_35 = async_compile.triton('triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_35(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + 5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (9 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (9 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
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
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/vh/cvhnvf7tsi6bimlisvocej7i5u2khsz5t5lfyaqg5ut3n4dp2lpm.py
# Topologically Sorted Source Nodes: [a_3, nan_to_num, eye_2, angle_3, co_2, mul_8, sub_7, outer_2, mul_9, add_10, si_2, skew_2, mul_10, rot_2], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
# Source node to ATen node mapping:
#   a_3 => select_17
#   add_10 => add_10
#   angle_3 => select_18, unsqueeze_52, unsqueeze_53
#   co_2 => cos_4
#   eye_2 => convert_element_type_1, eq_6, iota_2, iota_3, unsqueeze_20
#   mul_10 => mul_16
#   mul_8 => mul_13
#   mul_9 => mul_15
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   outer_2 => mul_14, view_31
#   rot_2 => add_11
#   si_2 => sin_4
#   skew_2 => view_30
#   sub_7 => sub_7
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %cat_10 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=cat_10]
#   %select_17 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 4), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %iota_2 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_20 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_6 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_20, %iota_3), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_6, torch.float64), kwargs = {})
#   %select_18 : Tensor "f64[1024, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 2), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[1024, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_18, 2), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[1024, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, 3), kwargs = {})
#   %cos_4 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_53,), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_4, %convert_element_type_1), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_4), kwargs = {})
#   %view_31 : Tensor "f64[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%select_17, [3, 1]), kwargs = {})
#   %mul_14 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %select_17), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %mul_14), kwargs = {})
#   %add_10 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %mul_15), kwargs = {})
#   %sin_4 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_53,), kwargs = {})
#   %view_30 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [3, 3]), kwargs = {})
#   %mul_16 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %view_30), kwargs = {})
#   %add_11 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %mul_16), kwargs = {})
#   return %expand_8
triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_36 = async_compile.triton('triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_36(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (2 + 5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (12 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (12 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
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
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jl/cjlhciag676e42gqcils26wds7izrimfnl76kra6o77gajk3z7om.py
# Topologically Sorted Source Nodes: [a_4, nan_to_num, eye_2, angle_4, co_3, mul_11, sub_8, outer_3, mul_12, add_12, si_3, skew_3, mul_13, rot_3], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
# Source node to ATen node mapping:
#   a_4 => select_20
#   add_12 => add_12
#   angle_4 => select_21, unsqueeze_63, unsqueeze_64
#   co_3 => cos_5
#   eye_2 => convert_element_type_1, eq_6, iota_2, iota_3, unsqueeze_20
#   mul_11 => mul_17
#   mul_12 => mul_19
#   mul_13 => mul_20
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   outer_3 => mul_18, view_38
#   rot_3 => add_13
#   si_3 => sin_5
#   skew_3 => view_37
#   sub_8 => sub_8
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %cat_13 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=cat_13]
#   %select_20 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 5), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %iota_2 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_20 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_6 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_20, %iota_3), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_6, torch.float64), kwargs = {})
#   %select_21 : Tensor "f64[1024, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 3), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[1024, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_21, 2), kwargs = {})
#   %unsqueeze_64 : Tensor "f64[1024, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_63, 3), kwargs = {})
#   %cos_5 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_64,), kwargs = {})
#   %mul_17 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %convert_element_type_1), kwargs = {})
#   %sub_8 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_5), kwargs = {})
#   %view_38 : Tensor "f64[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%select_20, [3, 1]), kwargs = {})
#   %mul_18 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_38, %select_20), kwargs = {})
#   %mul_19 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %mul_18), kwargs = {})
#   %add_12 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %mul_19), kwargs = {})
#   %sin_5 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_64,), kwargs = {})
#   %view_37 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [3, 3]), kwargs = {})
#   %mul_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_5, %view_37), kwargs = {})
#   %add_13 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %mul_20), kwargs = {})
#   return %expand_10
triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_37 = async_compile.triton('triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_37(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (15 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (15 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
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
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/gm/cgm3f3infrmhiwviamxclr7lgxvjqg56dsq6jti3r2lp7lfnmd6d.py
# Topologically Sorted Source Nodes: [a_5, nan_to_num, eye_2, angle_5, co_4, mul_14, sub_9, outer_4, mul_15, add_14, si_4, skew_4, mul_16, rot_4], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
# Source node to ATen node mapping:
#   a_5 => select_23
#   add_14 => add_14
#   angle_5 => select_24, unsqueeze_74, unsqueeze_75
#   co_4 => cos_6
#   eye_2 => convert_element_type_1, eq_6, iota_2, iota_3, unsqueeze_20
#   mul_14 => mul_21
#   mul_15 => mul_23
#   mul_16 => mul_24
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   outer_4 => mul_22, view_45
#   rot_4 => add_15
#   si_4 => sin_6
#   skew_4 => view_44
#   sub_9 => sub_9
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg12_1 : Tensor "f64[8, 3][3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %cat_16 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=cat_16]
#   %select_23 : Tensor "f64[3][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 6), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_3, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_3,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_3), kwargs = {})
#   %where_2 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %iota_2 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_20 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_6 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_20, %iota_3), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_6, torch.float64), kwargs = {})
#   %select_24 : Tensor "f64[1024, 32][160, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 2, 4), kwargs = {})
#   %unsqueeze_74 : Tensor "f64[1024, 32, 1][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_24, 2), kwargs = {})
#   %unsqueeze_75 : Tensor "f64[1024, 32, 1, 1][160, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, 3), kwargs = {})
#   %cos_6 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_75,), kwargs = {})
#   %mul_21 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %convert_element_type_1), kwargs = {})
#   %sub_9 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_6), kwargs = {})
#   %view_45 : Tensor "f64[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%select_23, [3, 1]), kwargs = {})
#   %mul_22 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_45, %select_23), kwargs = {})
#   %mul_23 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %mul_22), kwargs = {})
#   %add_14 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %mul_23), kwargs = {})
#   %sin_6 : Tensor "f64[1024, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_75,), kwargs = {})
#   %view_44 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [3, 3]), kwargs = {})
#   %mul_24 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_6, %view_44), kwargs = {})
#   %add_15 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %mul_24), kwargs = {})
#   return %expand_12
triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38 = async_compile.triton('triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (4 + 5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (18 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (18 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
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
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/25/c25dgzgmpo23kgycrjxeq4bzwtji23udzdwsyd7dfbhkqjfteck2.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_14 => select_9
#   getitem_15 => select_10
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1
# Graph fragment:
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   return %mm_1
triton_poi_fused_mm_select_view_39 = async_compile.triton('triton_poi_fused_mm_select_view_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_39(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/47/c47gqwkcvf3lpdtxd42izue7hxph5pqirfyic4hzmbavgrboely4.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   rotation => view_20
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
# Graph fragment:
#   %bmm_3 : Tensor "f64[32768, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   return %cat_6
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 14942208}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/y3/cy32vnogg7f7l54b2gztceqoflp4ekgxdvnhr3h3d6yr2h6jez67.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   rotation => view_20
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21
# Graph fragment:
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   return %mm_2
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_41 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_41(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/gk/cgkosi5xftu5u7muq5j4or7nxcakklzsvdkn6esotxzulq4t3ue3.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   cat_2 => cat_8
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   rotation => view_20
#   rotation_1 => view_27
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28
# Graph fragment:
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   return %mm_3
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_42 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_42(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yc/cycqowq7hslbjntnomnfu5qlnspviuh2zyg3zjs7jjunruk34zgz.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   cat_2 => cat_8
#   cat_4 => cat_11
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   getitem_40 => slice_15, slice_16
#   getitem_41 => slice_17
#   getitem_42 => select_19
#   rotation => view_20
#   rotation_1 => view_27
#   rotation_2 => view_34
#   t_10 => mm_4, view_35
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28, view_29
#   t_9 => cat_12
# Graph fragment:
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_12]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   %view_29 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 32, 4, 4]), kwargs = {})
#   %view_34 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_34, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_11, %slice_17], -2), kwargs = {})
#   %view_35 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [131072, 4]), kwargs = {})
#   %select_19 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_35, %select_19), kwargs = {})
#   return %mm_4
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_43 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_43(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yh/cyhg64f2xuj4t7dmt433whp74lwewiggfdalgiuabzu5d6e5duxt.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   cat_2 => cat_8
#   cat_4 => cat_11
#   cat_6 => cat_14
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   getitem_40 => slice_15, slice_16
#   getitem_41 => slice_17
#   getitem_42 => select_19
#   getitem_49 => slice_20, slice_21
#   getitem_50 => slice_22
#   getitem_51 => select_22
#   rotation => view_20
#   rotation_1 => view_27
#   rotation_2 => view_34
#   rotation_3 => view_41
#   t_10 => mm_4, view_35, view_36
#   t_11 => cat_15
#   t_12 => mm_5, view_42
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28, view_29
#   t_9 => cat_12
# Graph fragment:
#   %cat_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_15]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   %view_29 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 32, 4, 4]), kwargs = {})
#   %view_34 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_34, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_11, %slice_17], -2), kwargs = {})
#   %view_35 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [131072, 4]), kwargs = {})
#   %select_19 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_35, %select_19), kwargs = {})
#   %view_36 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1024, 32, 4, 4]), kwargs = {})
#   %view_41 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_41, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_14, %slice_22], -2), kwargs = {})
#   %view_42 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_15, [131072, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_42, %select_22), kwargs = {})
#   return %mm_5
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_44 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_44(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7p/c7pfmontixb2uv5vak2tyypwgosbhviabriiqljguas6son35t5o.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat_5
#   cat_2 => cat_8
#   cat_4 => cat_11
#   cat_6 => cat_14
#   cat_8 => cat_17
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   getitem_40 => slice_15, slice_16
#   getitem_41 => slice_17
#   getitem_42 => select_19
#   getitem_49 => slice_20, slice_21
#   getitem_50 => slice_22
#   getitem_51 => select_22
#   getitem_58 => slice_25, slice_26
#   getitem_59 => slice_27
#   getitem_60 => select_25
#   rotation => view_20
#   rotation_1 => view_27
#   rotation_2 => view_34
#   rotation_3 => view_41
#   rotation_4 => view_48
#   t_10 => mm_4, view_35, view_36
#   t_11 => cat_15
#   t_12 => mm_5, view_42, view_43
#   t_13 => cat_18
#   t_14 => mm_6, view_49
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28, view_29
#   t_9 => cat_12
# Graph fragment:
#   %cat_18 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_18]
#   %arg11_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   %view_29 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 32, 4, 4]), kwargs = {})
#   %view_34 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_34, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_11, %slice_17], -2), kwargs = {})
#   %view_35 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [131072, 4]), kwargs = {})
#   %select_19 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_35, %select_19), kwargs = {})
#   %view_36 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1024, 32, 4, 4]), kwargs = {})
#   %view_41 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_41, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_14, %slice_22], -2), kwargs = {})
#   %view_42 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_15, [131072, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_42, %select_22), kwargs = {})
#   %view_43 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [1024, 32, 4, 4]), kwargs = {})
#   %view_48 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [1024, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_48, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_27], -2), kwargs = {})
#   %view_49 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [131072, 4]), kwargs = {})
#   %select_25 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_49, %select_25), kwargs = {})
#   return %mm_6
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_45 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_45', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388736}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_45(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jg/cjgpcwh3qb53ikgrkwfebikilk7tqqzguaow53vmo63pnpkzb2cv.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60, getitem_61, getitem_62, mul_17, tool, getitem_68, unbind_6, getitem_71, getitem, mul, pose, getitem_66, getitem_67, c_1, mul_18, s_1, mul_19, sub_10, stack_10, mul_20, mul_21, add_18, ee, sub_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.unbind, aten.cos, aten.sin, aten.sub, aten.stack]
# Source node to ATen node mapping:
#   add_18 => add_18
#   c_1 => cos_7
#   cat => cat_5
#   cat_2 => cat_8
#   cat_4 => cat_11
#   cat_6 => cat_14
#   cat_8 => cat_17
#   ee => add_19
#   getitem => slice_1
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   getitem_40 => slice_15, slice_16
#   getitem_41 => slice_17
#   getitem_42 => select_19
#   getitem_49 => slice_20, slice_21
#   getitem_50 => slice_22
#   getitem_51 => select_22
#   getitem_58 => slice_25, slice_26
#   getitem_59 => slice_27
#   getitem_60 => select_25
#   getitem_61 => select_26, slice_28
#   getitem_62 => select_27, slice_29
#   getitem_66 => slice_30
#   getitem_67 => select_33
#   getitem_68 => slice_31
#   getitem_71 => slice_32
#   mul => mul
#   mul_17 => mul_25
#   mul_18 => mul_26
#   mul_19 => mul_27
#   mul_20 => mul_28
#   mul_21 => mul_29
#   pose => add
#   rotation => view_20
#   rotation_1 => view_27
#   rotation_2 => view_34
#   rotation_3 => view_41
#   rotation_4 => view_48
#   s_1 => sin_7
#   stack_10 => cat_20, unsqueeze_76, unsqueeze_77
#   sub_10 => sub_10
#   sub_11 => sub_11
#   t_10 => mm_4, view_35, view_36
#   t_11 => cat_15
#   t_12 => mm_5, view_42, view_43
#   t_13 => cat_18
#   t_14 => mm_6, view_49, view_50
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28, view_29
#   t_9 => cat_12
#   tool => add_16
#   unbind_6 => unbind_6
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %mm_6 : Tensor "f64[131072, 4][4, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %arg13_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %cat_20 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=cat_20]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   %view_29 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 32, 4, 4]), kwargs = {})
#   %view_34 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_34, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_11, %slice_17], -2), kwargs = {})
#   %view_35 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [131072, 4]), kwargs = {})
#   %select_19 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_35, %select_19), kwargs = {})
#   %view_36 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1024, 32, 4, 4]), kwargs = {})
#   %view_41 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_41, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_14, %slice_22], -2), kwargs = {})
#   %view_42 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_15, [131072, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_42, %select_22), kwargs = {})
#   %view_43 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [1024, 32, 4, 4]), kwargs = {})
#   %view_48 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [1024, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_48, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_27], -2), kwargs = {})
#   %view_49 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [131072, 4]), kwargs = {})
#   %select_25 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_49, %select_25), kwargs = {})
#   %view_50 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [1024, 32, 4, 4]), kwargs = {})
#   %slice_28 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_50, 2, 0, 3), kwargs = {})
#   %select_26 : Tensor "f64[1024, 32, 3][512, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_28, 3, 3), kwargs = {})
#   %slice_29 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_50, 2, 0, 3), kwargs = {})
#   %select_27 : Tensor "f64[1024, 32, 3][512, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_29, 3, 0), kwargs = {})
#   %mul_25 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_27, 0.11), kwargs = {})
#   %add_16 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_26, %mul_25), kwargs = {})
#   %slice_31 : Tensor "f64[1024, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_16, 2, 0, 2), kwargs = {})
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%slice_31, -1), kwargs = {})
#   %slice_32 : Tensor "f64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg13_1, 0, 0, 2), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %slice_30 : Tensor "f64[1024, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add, 2, 0, 2), kwargs = {})
#   %select_33 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add, 2, 2), kwargs = {})
#   %cos_7 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_33,), kwargs = {})
#   %mul_26 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_18), kwargs = {})
#   %sin_7 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_33,), kwargs = {})
#   %mul_27 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_19), kwargs = {})
#   %sub_10 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_26, %mul_27), kwargs = {})
#   %unsqueeze_76 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 2), kwargs = {})
#   %mul_28 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_18), kwargs = {})
#   %mul_29 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_19), kwargs = {})
#   %add_18 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_28, %mul_29), kwargs = {})
#   %unsqueeze_77 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %cat_20 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_76, %unsqueeze_77], -1), kwargs = {})
#   %add_19 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_30, %cat_20), kwargs = {})
#   %sub_11 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_32, %add_19), kwargs = {})
#   return %cat_20,%sub_11
triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/bm/cbmkuvav5lcqeygfdlfp2i6uuh57je2b2aw6q3jcyt224oivmo6v.py
# Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60, getitem, mul, pose, getitem_63, getitem_64, getitem_65, atan2_1, yaw], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.atan2]
# Source node to ATen node mapping:
#   atan2_1 => atan2_1
#   cat => cat_5
#   cat_2 => cat_8
#   cat_4 => cat_11
#   cat_6 => cat_14
#   cat_8 => cat_17
#   getitem => slice_1
#   getitem_14 => select_9
#   getitem_15 => select_10
#   getitem_22 => slice_5, slice_6
#   getitem_23 => slice_7
#   getitem_24 => select_13
#   getitem_31 => slice_10, slice_11
#   getitem_32 => slice_12
#   getitem_33 => select_16
#   getitem_40 => slice_15, slice_16
#   getitem_41 => slice_17
#   getitem_42 => select_19
#   getitem_49 => slice_20, slice_21
#   getitem_50 => slice_22
#   getitem_51 => select_22
#   getitem_58 => slice_25, slice_26
#   getitem_59 => slice_27
#   getitem_60 => select_25
#   getitem_63 => select_28
#   getitem_64 => select_29, select_30
#   getitem_65 => select_31, select_32
#   mul => mul
#   pose => add
#   rotation => view_20
#   rotation_1 => view_27
#   rotation_2 => view_34
#   rotation_3 => view_41
#   rotation_4 => view_48
#   t_10 => mm_4, view_35, view_36
#   t_11 => cat_15
#   t_12 => mm_5, view_42, view_43
#   t_13 => cat_18
#   t_14 => mm_6, view_49, view_50
#   t_2 => view_11
#   t_3 => mm, view_12
#   t_4 => mm_1, view_15
#   t_5 => cat_6
#   t_6 => mm_2, view_21, view_22
#   t_7 => cat_9
#   t_8 => mm_3, view_28, view_29
#   t_9 => cat_12
#   yaw => add_17
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %mm_6 : Tensor "f64[131072, 4][4, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %view_11 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_12 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [131072, 4]), kwargs = {})
#   %select_9 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_12, %select_9), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_10), kwargs = {})
#   %view_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 32, 4, 4]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 32, 3, 3]), kwargs = {})
#   %slice_5 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 0, 3), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_20, %slice_6], -1), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_15, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_5, %slice_7], -2), kwargs = {})
#   %view_21 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [131072, 4]), kwargs = {})
#   %select_13 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %select_13), kwargs = {})
#   %view_22 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 32, 4, 4]), kwargs = {})
#   %view_27 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 32, 3, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 0, 3), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_10, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_27, %slice_11], -1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_22, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_12], -2), kwargs = {})
#   %view_28 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [131072, 4]), kwargs = {})
#   %select_16 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_28, %select_16), kwargs = {})
#   %view_29 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 32, 4, 4]), kwargs = {})
#   %view_34 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 32, 3, 3]), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 0, 3), kwargs = {})
#   %slice_16 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_34, %slice_16], -1), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_29, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_11, %slice_17], -2), kwargs = {})
#   %view_35 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [131072, 4]), kwargs = {})
#   %select_19 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_35, %select_19), kwargs = {})
#   %view_36 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1024, 32, 4, 4]), kwargs = {})
#   %view_41 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 32, 3, 3]), kwargs = {})
#   %slice_20 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 0, 3), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_20, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_41, %slice_21], -1), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_36, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_14, %slice_22], -2), kwargs = {})
#   %view_42 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_15, [131072, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_42, %select_22), kwargs = {})
#   %view_43 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [1024, 32, 4, 4]), kwargs = {})
#   %view_48 : Tensor "f64[1024, 32, 3, 3][288, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [1024, 32, 3, 3]), kwargs = {})
#   %slice_25 : Tensor "f64[1024, 32, 3, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 0, 3), kwargs = {})
#   %slice_26 : Tensor "f64[1024, 32, 3, 1][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_25, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[1024, 32, 3, 4][384, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_48, %slice_26], -1), kwargs = {})
#   %slice_27 : Tensor "f64[1024, 32, 1, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_43, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_27], -2), kwargs = {})
#   %view_49 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [131072, 4]), kwargs = {})
#   %select_25 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg11_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[131072, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_49, %select_25), kwargs = {})
#   %view_50 : Tensor "f64[1024, 32, 4, 4][512, 16, 4, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [1024, 32, 4, 4]), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %select_28 : Tensor "f64[1024, 32][96, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add, 2, 2), kwargs = {})
#   %select_29 : Tensor "f64[1024, 32, 4][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_50, 2, 1), kwargs = {})
#   %select_30 : Tensor "f64[1024, 32][512, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_29, 2, 0), kwargs = {})
#   %select_31 : Tensor "f64[1024, 32, 4][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_50, 2, 0), kwargs = {})
#   %select_32 : Tensor "f64[1024, 32][512, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_31, 2, 0), kwargs = {})
#   %atan2_1 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%select_30, %select_32), kwargs = {})
#   %add_17 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_28, %atan2_1), kwargs = {})
#   return %add_17
triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_47 = async_compile.triton('triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 524288}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_47(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jv/cjvmuhgeubfmtpfnywwxgmvocqbjrv3isvs4e676qvvwcmf6hldl.py
# Topologically Sorted Source Nodes: [getitem_71, getitem, mul, pose, getitem_66, ee, sub_11, unbind_7, unbind_8, neg_16, stack_12, neg_17, neg_18, neg_19, reshape_5, local, unbind_9, getitem_74, sub_13, getitem_77, c_3, mul_26, s_3, mul_27, sub_14, stack_13, mul_28, mul_29, add_21, neg_15, c_2, mul_22, s_2, mul_23, sub_12, stack_11, mul_24, mul_25, add_20, getitem_80, box], Original ATen: [aten.slice, aten.mul, aten.add, aten.sub, aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.select, aten.unsqueeze, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   add_20 => add_20
#   add_21 => add_21
#   box => add_22
#   c_2 => cos_8
#   c_3 => cos_9
#   ee => add_19
#   getitem => slice_1
#   getitem_66 => slice_30
#   getitem_71 => slice_32
#   getitem_74 => select_34
#   getitem_77 => unsqueeze_88
#   getitem_80 => unsqueeze_91
#   local => div_1
#   mul => mul
#   mul_22 => mul_30
#   mul_23 => mul_31
#   mul_24 => mul_32
#   mul_25 => mul_33
#   mul_26 => mul_34
#   mul_27 => mul_35
#   mul_28 => mul_36
#   mul_29 => mul_37
#   neg_15 => neg_15
#   neg_16 => neg_16
#   neg_17 => neg_17
#   neg_18 => neg_18
#   neg_19 => neg_19
#   pose => add
#   reshape_5 => view_52
#   s_2 => sin_8
#   s_3 => sin_9
#   stack_11 => cat_21, unsqueeze_78, unsqueeze_79
#   stack_12 => cat_22, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
#   stack_13 => cat_23, unsqueeze_89, unsqueeze_90
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_14 => sub_14
#   unbind_7 => unbind_7
#   unbind_8 => unbind_8
#   unbind_9 => unbind_9
# Graph fragment:
#   %arg13_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %add_17 : Tensor "f64[1024, 32][32, 1]cuda:0" = PlaceHolder[target=add_17]
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_1]
#   %sub_11 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_11]
#   %slice_32 : Tensor "f64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg13_1, 0, 0, 2), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %slice_30 : Tensor "f64[1024, 32, 2][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add, 2, 0, 2), kwargs = {})
#   %add_19 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_30, %cat_20), kwargs = {})
#   %sub_11 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_32, %add_19), kwargs = {})
#   %unbind_7 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%sub_11, -1), kwargs = {})
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg14_1, -1), kwargs = {})
#   %neg_16 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_80 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_16, 0), kwargs = {})
#   %neg_17 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_81 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_17, 0), kwargs = {})
#   %unsqueeze_82 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %neg_18 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_83 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_18, 0), kwargs = {})
#   %unsqueeze_84 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %neg_19 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_19, 0), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %cat_22 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_80, %unsqueeze_81, %unsqueeze_82, %unsqueeze_83, %unsqueeze_84, %unsqueeze_85, %unsqueeze_86, %unsqueeze_87],), kwargs = {})
#   %view_52 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_22, [4, 2]), kwargs = {})
#   %div_1 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_52, 2), kwargs = {})
#   %unbind_9 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_1, -1), kwargs = {})
#   %select_34 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 2), kwargs = {})
#   %sub_13 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_34, %add_17), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_13, 2), kwargs = {})
#   %cos_9 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_88,), kwargs = {})
#   %mul_34 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_9, %getitem_24), kwargs = {})
#   %sin_9 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_88,), kwargs = {})
#   %mul_35 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_9, %getitem_25), kwargs = {})
#   %sub_14 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_34, %mul_35), kwargs = {})
#   %unsqueeze_89 : Tensor "f64[1024, 32, 4, 1][128, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_14, 3), kwargs = {})
#   %mul_36 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_9, %getitem_24), kwargs = {})
#   %mul_37 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_9, %getitem_25), kwargs = {})
#   %add_21 : Tensor "f64[1024, 32, 4][128, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %mul_37), kwargs = {})
#   %unsqueeze_90 : Tensor "f64[1024, 32, 4, 1][128, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_21, 3), kwargs = {})
#   %cat_23 : Tensor "f64[1024, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_89, %unsqueeze_90], -1), kwargs = {})
#   %neg_15 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%add_17,), kwargs = {})
#   %cos_8 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%neg_15,), kwargs = {})
#   %mul_30 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_20), kwargs = {})
#   %sin_8 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%neg_15,), kwargs = {})
#   %mul_31 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_21), kwargs = {})
#   %sub_12 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_30, %mul_31), kwargs = {})
#   %unsqueeze_78 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_12, 2), kwargs = {})
#   %mul_32 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_20), kwargs = {})
#   %mul_33 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_21), kwargs = {})
#   %add_20 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_32, %mul_33), kwargs = {})
#   %unsqueeze_79 : Tensor "f64[1024, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_20, 2), kwargs = {})
#   %cat_21 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_78, %unsqueeze_79], -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f64[1024, 32, 1, 2][64, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_21, 2), kwargs = {})
#   %add_22 : Tensor "f64[1024, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_23, %unsqueeze_91), kwargs = {})
#   return %expand_21
triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_48 = async_compile.triton('triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4456448}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_48(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yy/cyywy7gbr6muxwd6h2vuc22lvdv4r5mfrcp27c73jgkdsz32hw5r.py
# Topologically Sorted Source Nodes: [roll_2, p_edge_1, roll_3, q_edge_1, expand_4, edges_1, getitem_87, neg_21, axes_1, getitem_88], Original ATen: [aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes_1 => cat_28, unsqueeze_101, unsqueeze_102
#   edges_1 => cat_27
#   expand_4 => expand_20
#   getitem_87 => select_38
#   getitem_88 => select_39
#   neg_21 => neg_21
#   p_edge_1 => sub_20
#   q_edge_1 => sub_21
#   roll_2 => add_27, fmod_2, index_2, iota_6
#   roll_3 => add_28, fmod_3, index_3, iota_7
# Graph fragment:
#   %expand_21 : Tensor "f64[1024, 32, 4, 2][256, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_21]
#   %arg17_1 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=arg17_1]
#   %iota_6 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_27 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_6, 1), kwargs = {})
#   %fmod_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_27, 4), kwargs = {})
#   %index_2 : Tensor "f64[1024, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_22, [None, None, %fmod_2]), kwargs = {})
#   %sub_20 : Tensor "f64[1024, 32, 4, 2][256, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_2, %add_22), kwargs = {})
#   %iota_7 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_28 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_7, 1), kwargs = {})
#   %fmod_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_28, 4), kwargs = {})
#   %index_3 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg17_1, [%fmod_3]), kwargs = {})
#   %sub_21 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_3, %arg17_1), kwargs = {})
#   %expand_20 : Tensor "f64[1024, 32, 4, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_21, [1024, 32, 4, 2]), kwargs = {})
#   %cat_27 : Tensor "f64[1024, 32, 8, 2][512, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_19, %expand_20], -2), kwargs = {})
#   %select_38 : Tensor "f64[1024, 32, 8][512, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_27, 3, 1), kwargs = {})
#   %neg_21 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_38,), kwargs = {})
#   %unsqueeze_101 : Tensor "f64[1024, 32, 8, 1][256, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_21, 3), kwargs = {})
#   %select_39 : Tensor "f64[1024, 32, 8][512, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_27, 3, 0), kwargs = {})
#   %unsqueeze_102 : Tensor "f64[1024, 32, 8, 1][512, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_39, 3), kwargs = {})
#   %cat_28 : Tensor "f64[1024, 32, 8, 2][512, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_101, %unsqueeze_102], -1), kwargs = {})
#   return %cat_28
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_49 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8388608}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_49(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sq/csqxh5wm5mos2sgwefgff74vfdsxc3a7xw34lzhmh3r3ltxv3fhc.py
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
#   p_1 => view_61
#   q_2 => view_64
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
#   %bmm_10 : Tensor "f64[32768, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %bmm_11 : Tensor "f64[32768, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_11]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg7_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %any_1 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_1]
#   %any_2 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_2]
#   %any_3 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_3]
#   %bmm_1 : Tensor "f64[32768, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %sub_2 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %cat_3 : Tensor "f64[1024, 32, 5][160, 5, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bitwise_and_4 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_4]
#   %cat : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0" = PlaceHolder[target=cat]
#   %arg6_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %any_4 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_4]
#   %any_5 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_5]
#   %bitwise_and_7 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_7]
#   %any_6 : Tensor "b8[1024, 32, 3, 2][192, 6, 2, 1]cuda:0" = PlaceHolder[target=any_6]
#   %any_8 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=any_8]
#   %slice_2 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %view_5 : Tensor "f64[1024, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 32, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[1024, 32, 3, 1, 1][96, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [1024, 32, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %sub : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %hypot), kwargs = {})
#   %abs_1 : Tensor "f64[1024, 32, 2][64, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_2,), kwargs = {})
#   %le : Tensor "b8[1024, 32, 2][64, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %eq : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_1, %add_1), kwargs = {})
#   %abs_2 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_1,), kwargs = {})
#   %ne : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_2, inf), kwargs = {})
#   %mul_3 : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %logical_not : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_3,), kwargs = {})
#   %any_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %sub_3 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg7_1, 1e-10), kwargs = {})
#   %ge : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_1, %sub_3), kwargs = {})
#   %logical_not_2 : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge,), kwargs = {})
#   %any_2 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, -1), kwargs = {})
#   %logical_not_3 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %bitwise_and : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_1, %logical_not_3), kwargs = {})
#   %add_4 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-10), kwargs = {})
#   %le_1 : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_1, %add_4), kwargs = {})
#   %logical_not_4 : Tensor "b8[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_1,), kwargs = {})
#   %any_3 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, -1), kwargs = {})
#   %logical_not_5 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %logical_not_5), kwargs = {})
#   %eq_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div, %div), kwargs = {})
#   %abs_3 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %ne_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_3, inf), kwargs = {})
#   %mul_4 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %mul_4), kwargs = {})
#   %abs_4 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %le_2 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_4, 1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %le_2), kwargs = {})
#   %sum_2 : Tensor "i64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le, [-1]), kwargs = {})
#   %eq_2 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_2, 1), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %eq_2), kwargs = {})
#   %view_7 : Tensor "f64[32768, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [32768, 3]), kwargs = {})
#   %mul_2 : Tensor "f64[32768, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %arg6_1), kwargs = {})
#   %sum_1 : Tensor "f64[32768][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_2, [1]), kwargs = {})
#   %view_8 : Tensor "f64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [1024, 32]), kwargs = {})
#   %ge_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_8, 0.7949999999), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ge_1), kwargs = {})
#   %sub_4 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_3, %sub_4), kwargs = {})
#   %logical_not_6 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_2,), kwargs = {})
#   %any_4 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, -1), kwargs = {})
#   %logical_not_7 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_7), kwargs = {})
#   %add_5 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_3 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_3, %add_5), kwargs = {})
#   %logical_not_8 : Tensor "b8[1024, 32, 5][160, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_3,), kwargs = {})
#   %any_5 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, -1), kwargs = {})
#   %logical_not_9 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %logical_not_9), kwargs = {})
#   %bitwise_not : Tensor "b8[1024, 32, 3, 2][192, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_6,), kwargs = {})
#   %any_7 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%bitwise_not, [-1, -2]), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_7,), kwargs = {})
#   %view_61 : Tensor "f64[1024, 32, 4, 8][1024, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [1024, 32, 4, 8]), kwargs = {})
#   %amax_2 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_61, [-2]), kwargs = {})
#   %view_64 : Tensor "f64[1024, 32, 4, 8][1024, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [1024, 32, 4, 8]), kwargs = {})
#   %amin_2 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_64, [-2]), kwargs = {})
#   %sub_22 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_2, 1e-12), kwargs = {})
#   %lt_2 : Tensor "b8[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_2, %sub_22), kwargs = {})
#   %amax_3 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_64, [-2]), kwargs = {})
#   %amin_3 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_61, [-2]), kwargs = {})
#   %sub_23 : Tensor "f64[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_3, 1e-12), kwargs = {})
#   %lt_3 : Tensor "b8[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_3, %sub_23), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[1024, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_2, %lt_3), kwargs = {})
#   %any_8 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_1, -1), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_8,), kwargs = {})
#   %bitwise_not_3 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_not_2,), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_not_1, %bitwise_not_3), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[1024, 32][32, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %bitwise_and_8), kwargs = {})
#   return %any_8,%any_1,%any_2,%any_3,%bitwise_and_4,%any_4,%any_5,%bitwise_and_7,%bitwise_and_9
triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50 = async_compile.triton('triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32768, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 55, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 65536, 'r0_': 16777216}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32768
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5y/c5y6ckovvofshayajnfhttdyei5vhxk5bsjzgoxesu7kfg62aebu.py
# Topologically Sorted Source Nodes: [any_4, long, choice, any_5], Original ATen: [aten.any, aten._to_copy, aten.argmax]
# Source node to ATen node mapping:
#   any_4 => any_9
#   any_5 => any_10
#   choice => argmax
#   long => convert_element_type_2
# Graph fragment:
#   %bitwise_and_9 : Tensor "b8[1024, 32][32, 1]cuda:0" = PlaceHolder[target=bitwise_and_9]
#   %any_9 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_9, -1), kwargs = {})
#   %convert_element_type_2 : Tensor "i64[1024, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and_9, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type_2, -1), kwargs = {})
#   %any_10 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_9, -1), kwargs = {})
#   return %any_9,%argmax,%any_10
triton_per_fused__to_copy_any_argmax_51 = async_compile.triton('triton_per_fused__to_copy_any_argmax_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__to_copy_any_argmax_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 20480, 'r0_': 32768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__to_copy_any_argmax_51(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/rx/crxejmffgea2sgyfyq5ciu3llzaeimiocsj3eh36yrcfm4cwllrq.py
# Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem, mul, pose, getitem_89, ids, getitem_90, selected_pose, getitem_91, getitem_92, selected_q], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.arange, aten.index, aten.where]
# Source node to ATen node mapping:
#   getitem => slice_1
#   getitem_1 => slice_2
#   getitem_89 => unsqueeze_103
#   getitem_90 => index_4
#   getitem_91 => unsqueeze_104
#   getitem_92 => index_5
#   ids => iota_8
#   independent => add_1
#   mul => mul
#   mul_1 => mul_1
#   pose => add
#   selected_pose => where_4
#   selected_q => where_5
# Graph fragment:
#   %any_9 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_9]
#   %argmax : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=argmax]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[1024, 32, 6][192, 6, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %any_10 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_10]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %slice_2 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 3, 9223372036854775807), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %slice_2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_1), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 32, 3][192, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 2, 0, 3), kwargs = {})
#   %mul : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %slice_1), kwargs = {})
#   %add : Tensor "f64[1024, 32, 3][96, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %unsqueeze_103 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%any_9, 1), kwargs = {})
#   %iota_8 : Tensor "i64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (1024,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %index_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add, [%iota_8, %argmax]), kwargs = {})
#   %where_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_103, %index_4, %arg2_1), kwargs = {})
#   %unsqueeze_104 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%any_10, 1), kwargs = {})
#   %index_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_1, [%iota_8, %argmax]), kwargs = {})
#   %where_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_104, %index_5, %arg4_1), kwargs = {})
#   return %where_4,%where_5
triton_poi_fused_add_arange_index_mul_slice_unsqueeze_where_52 = async_compile.triton('triton_poi_fused_add_arange_index_mul_slice_unsqueeze_where_52', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_index_mul_slice_unsqueeze_where_52', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 108640}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_index_mul_slice_unsqueeze_where_52(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp14 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = (tl.full([XBLOCK], 32, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 32)) | ~(xmask), "index out of bounds: 0 <= tmp5 < 32")
    tmp9 = tl.load(in_ptr4 + (x0 + 6*tmp5 + 192*x1), xmask)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 + tmp10
    tmp12 = tl.where(tmp0, tmp11, tmp7)
    tmp16 = tl.load(in_ptr4 + (3 + x0 + 6*tmp5 + 192*x1), xmask)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.where(tmp13, tmp18, tmp14)
    tl.store(out_ptr0 + (x2), tmp12, xmask)
    tl.store(out_ptr1 + (x2), tmp19, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1 = args
        args.clear()
        assert_size_stride_grouped((arg4_1, arg3_1, arg0_1), ((3, ), (3, ), (1024, 32, 6)), ((1, ), (1, ), (192, 6, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((1024, 32, 3), (96, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_1, mul_1, independent, getitem_2, cos, sin], Original ATen: [aten.stack, aten.slice, aten.mul, aten.add, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_0.run(arg4_1, arg3_1, arg0_1, buf0, 98304, stream=raw_stream0)
            buf2 = empty_strided_cuda((1024, 32, 3), (96, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, t, getitem_3, cos_1, sin_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_1.run(arg4_1, arg3_1, arg0_1, buf2, 98304, stream=raw_stream0)
            buf4 = empty_strided_cuda((4, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [eye], Original ATen: [aten.eye]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_eye_2.run(buf4, 16, stream=raw_stream0)
            buf19 = empty_strided_cuda((9, ), (1, ), torch.float64)
            buf10 = reinterpret_tensor(buf19, (1, ), (1, ), 0)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_3.run(buf10, 1, stream=raw_stream0)
            assert_size_stride(arg12_1, (8, 3), (3, 1), 'input')
            buf11 = reinterpret_tensor(buf19, (1, ), (1, ), 1)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_4.run(arg12_1, buf11, 1, stream=raw_stream0)
            buf12 = reinterpret_tensor(buf19, (1, ), (1, ), 2)  # alias
            buf13 = reinterpret_tensor(buf19, (1, ), (1, ), 3)  # alias
            buf17 = reinterpret_tensor(buf19, (1, ), (1, ), 7)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_5.run(arg12_1, buf12, buf13, buf17, stream=raw_stream0)
            buf14 = reinterpret_tensor(buf19, (1, ), (1, ), 4)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf14, 1, stream=raw_stream0)
            buf15 = reinterpret_tensor(buf19, (1, ), (1, ), 5)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_7.run(arg12_1, buf15, 1, stream=raw_stream0)
            buf16 = reinterpret_tensor(buf19, (1, ), (1, ), 6)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_8.run(arg12_1, buf16, 1, stream=raw_stream0)
            buf18 = reinterpret_tensor(buf19, (1, ), (1, ), 8)  # alias
            # Topologically Sorted Source Nodes: [a_1, unbind_1, z, stack_4, neg, neg_1, neg_2], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf18, 1, stream=raw_stream0)
            buf33 = empty_strided_cuda((9, ), (1, ), torch.float64)
            buf24 = reinterpret_tensor(buf33, (1, ), (1, ), 0)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_3.run(buf24, 1, stream=raw_stream0)
            buf25 = reinterpret_tensor(buf33, (1, ), (1, ), 1)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_9.run(arg12_1, buf25, 1, stream=raw_stream0)
            buf26 = reinterpret_tensor(buf33, (1, ), (1, ), 2)  # alias
            buf27 = reinterpret_tensor(buf33, (1, ), (1, ), 3)  # alias
            buf31 = reinterpret_tensor(buf33, (1, ), (1, ), 7)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_10.run(arg12_1, buf26, buf27, buf31, stream=raw_stream0)
            buf28 = reinterpret_tensor(buf33, (1, ), (1, ), 4)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf28, 1, stream=raw_stream0)
            buf29 = reinterpret_tensor(buf33, (1, ), (1, ), 5)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_11.run(arg12_1, buf29, 1, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf33, (1, ), (1, ), 6)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_12.run(arg12_1, buf30, 1, stream=raw_stream0)
            buf32 = reinterpret_tensor(buf33, (1, ), (1, ), 8)  # alias
            # Topologically Sorted Source Nodes: [a_2, unbind_2, z_1, stack_5, neg_3, neg_4, neg_5], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf32, 1, stream=raw_stream0)
            buf47 = empty_strided_cuda((9, ), (1, ), torch.float64)
            buf38 = reinterpret_tensor(buf47, (1, ), (1, ), 0)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_3.run(buf38, 1, stream=raw_stream0)
            buf39 = reinterpret_tensor(buf47, (1, ), (1, ), 1)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_13.run(arg12_1, buf39, 1, stream=raw_stream0)
            buf40 = reinterpret_tensor(buf47, (1, ), (1, ), 2)  # alias
            buf41 = reinterpret_tensor(buf47, (1, ), (1, ), 3)  # alias
            buf45 = reinterpret_tensor(buf47, (1, ), (1, ), 7)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_14.run(arg12_1, buf40, buf41, buf45, stream=raw_stream0)
            buf42 = reinterpret_tensor(buf47, (1, ), (1, ), 4)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf42, 1, stream=raw_stream0)
            buf43 = reinterpret_tensor(buf47, (1, ), (1, ), 5)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_15.run(arg12_1, buf43, 1, stream=raw_stream0)
            buf44 = reinterpret_tensor(buf47, (1, ), (1, ), 6)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_16.run(arg12_1, buf44, 1, stream=raw_stream0)
            buf46 = reinterpret_tensor(buf47, (1, ), (1, ), 8)  # alias
            # Topologically Sorted Source Nodes: [a_3, unbind_3, z_2, stack_6, neg_6, neg_7, neg_8], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf46, 1, stream=raw_stream0)
            buf61 = empty_strided_cuda((9, ), (1, ), torch.float64)
            buf52 = reinterpret_tensor(buf61, (1, ), (1, ), 0)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_3.run(buf52, 1, stream=raw_stream0)
            buf53 = reinterpret_tensor(buf61, (1, ), (1, ), 1)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_17.run(arg12_1, buf53, 1, stream=raw_stream0)
            buf54 = reinterpret_tensor(buf61, (1, ), (1, ), 2)  # alias
            buf55 = reinterpret_tensor(buf61, (1, ), (1, ), 3)  # alias
            buf59 = reinterpret_tensor(buf61, (1, ), (1, ), 7)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_18.run(arg12_1, buf54, buf55, buf59, stream=raw_stream0)
            buf56 = reinterpret_tensor(buf61, (1, ), (1, ), 4)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf56, 1, stream=raw_stream0)
            buf57 = reinterpret_tensor(buf61, (1, ), (1, ), 5)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_19.run(arg12_1, buf57, 1, stream=raw_stream0)
            buf58 = reinterpret_tensor(buf61, (1, ), (1, ), 6)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_20.run(arg12_1, buf58, 1, stream=raw_stream0)
            buf60 = reinterpret_tensor(buf61, (1, ), (1, ), 8)  # alias
            # Topologically Sorted Source Nodes: [a_4, unbind_4, z_3, stack_7, neg_9, neg_10, neg_11], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf60, 1, stream=raw_stream0)
            buf75 = empty_strided_cuda((9, ), (1, ), torch.float64)
            buf66 = reinterpret_tensor(buf75, (1, ), (1, ), 0)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_3.run(buf66, 1, stream=raw_stream0)
            buf67 = reinterpret_tensor(buf75, (1, ), (1, ), 1)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_21.run(arg12_1, buf67, 1, stream=raw_stream0)
            buf68 = reinterpret_tensor(buf75, (1, ), (1, ), 2)  # alias
            buf69 = reinterpret_tensor(buf75, (1, ), (1, ), 3)  # alias
            buf73 = reinterpret_tensor(buf75, (1, ), (1, ), 7)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_22.run(arg12_1, buf68, buf69, buf73, stream=raw_stream0)
            buf70 = reinterpret_tensor(buf75, (1, ), (1, ), 4)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf70, 1, stream=raw_stream0)
            buf71 = reinterpret_tensor(buf75, (1, ), (1, ), 5)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_23.run(arg12_1, buf71, 1, stream=raw_stream0)
            buf72 = reinterpret_tensor(buf75, (1, ), (1, ), 6)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_24.run(arg12_1, buf72, 1, stream=raw_stream0)
            buf74 = reinterpret_tensor(buf75, (1, ), (1, ), 8)  # alias
            # Topologically Sorted Source Nodes: [a_5, unbind_5, z_4, stack_8, neg_12, neg_13, neg_14], Original ATen: [aten.select, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_unbind_zeros_like_6.run(buf74, 1, stream=raw_stream0)
            assert_size_stride(arg14_1, (2, ), (1, ), 'input')
            arg14_1 = copy_if_misaligned(arg14_1)
            buf82 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_8, neg_16, stack_12, neg_17, neg_18, neg_19, reshape_5, local], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_neg_stack_unbind_view_25.run(arg14_1, buf82, 8, stream=raw_stream0)
            del arg14_1
            assert_size_stride_grouped((arg2_1, arg1_1, arg15_1), ((3, ), (3, ), (3, 4, 2)), ((1, ), (1, ), (8, 2, 1)), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg15_1 = copy_if_misaligned(arg15_1)
            buf90 = empty_strided_cuda((1024, 32, 3, 4, 2), (768, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem, mul, pose, unbind_10, getitem_81, c_4, mul_30, s_4, mul_31, sub_15, stack_14, mul_32, mul_33, add_23, getitem_84, parts], Original ATen: [aten.slice, aten.mul, aten.add, aten.unbind, aten.unsqueeze, aten.select, aten.cos, aten.sin, aten.sub, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_26.run(arg2_1, arg1_1, arg0_1, arg15_1, buf90, 786432, stream=raw_stream0)
            del arg15_1
            assert_size_stride(arg16_1, (2, 4, 2), (8, 2, 1), 'input')
            arg16_1 = copy_if_misaligned(arg16_1)
            buf94 = empty_strided_cuda((1024, 32, 3, 2, 4, 2), (1536, 48, 16, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_1], Original ATen: [aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_27.run(arg16_1, buf94, 1572864, stream=raw_stream0)
            assert_size_stride(arg5_1, (3, 3, 3), (9, 3, 1), 'input')
            buf1 = empty_strided_cuda((32768, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_1, mul_1, independent, getitem_2, cos, sin, einsum], Original ATen: [aten.stack, aten.slice, aten.mul, aten.add, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(reinterpret_tensor(buf0, (32768, 3), (3, 1), 0), reinterpret_tensor(arg5_1, (3, 9), (9, 1), 0), out=buf1)
            del arg5_1
            buf3 = empty_strided_cuda((32768, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, einsum, t, getitem_3, cos_1, sin_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf1, (32768, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf2, (32768, 3, 1), (3, 1, 0), 0), out=buf3)
            del buf1
            del buf2
            assert_size_stride(arg11_1, (8, 4, 4), (16, 4, 1), 'input')
            buf5 = empty_strided_cuda((32768, 4, 4), (16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [eye, t_1, t_2, getitem_13], Original ATen: [aten.eye, aten.expand, aten.view, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf4, (32768, 4, 4), (0, 4, 1), 0), reinterpret_tensor(arg11_1, (32768, 4, 4), (0, 4, 1), 0), out=buf5)
            del buf4
            buf91 = empty_strided_cuda((1024, 32, 3, 2, 8, 2), (3072, 96, 32, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, roll, p_edge, expand_1, roll_1, q_edge, expand_2, edges, getitem_85, neg_20, axes, getitem_86], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_28.run(buf90, arg16_1, buf91, 3145728, stream=raw_stream0)
            del arg16_1
            del buf10
            del buf11
            del buf12
            del buf13
            del buf14
            del buf15
            del buf16
            del buf17
            del buf18
            del buf24
            del buf25
            del buf26
            del buf27
            del buf28
            del buf29
            del buf30
            del buf31
            del buf32
            del buf38
            del buf39
            del buf40
            del buf41
            del buf42
            del buf43
            del buf44
            del buf45
            del buf46
            del buf52
            del buf53
            del buf54
            del buf55
            del buf56
            del buf57
            del buf58
            del buf59
            del buf60
            del buf66
            del buf67
            del buf68
            del buf69
            del buf70
            del buf71
            del buf72
            del buf73
            del buf74
            buf92 = empty_strided_cuda((1024, 32, 3, 2, 4, 2), (1536, 48, 16, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, p], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_29.run(buf90, buf92, 1572864, stream=raw_stream0)
            del buf90
            buf95 = empty_strided_cuda((196608, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_1, m_t_1], Original ATen: [aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf94, (196608, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf91, (196608, 2, 8), (16, 1, 2), 0), out=buf95)
            del buf94
            buf8 = empty_strided_cuda((1024, 32, 2), (64, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, unbind, phi, sub, radius, ratio, clamp, angle, sub_1, roots, add_2, add_3, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_30.run(buf3, buf8, 65536, stream=raw_stream0)
            buf6 = empty_strided_cuda((131072, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_31.run(buf5, arg11_1, buf6, 524288, stream=raw_stream0)
            del buf5
            buf93 = empty_strided_cuda((196608, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unsqueeze, p, m_t], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf92, (196608, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf91, (196608, 2, 8), (16, 1, 2), 0), out=buf93)
            del buf91
            del buf92
            buf96 = empty_strided_cuda((1024, 32, 3, 2), (192, 6, 2, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q_1, amin, sub_18, lt, amax_1, amin_1, sub_19, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_32.run(buf93, buf95, buf96, 196608, 8, stream=raw_stream0)
            del buf93
            del buf95
            buf9 = empty_strided_cuda((1024, 32, 5), (160, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem_10, q, getitem_11, abs_1, admissible, getitem_7, getitem_8, getitem_9, e, getitem_12], Original ATen: [aten.slice, aten.mul, aten.add, aten.select, aten.stack, aten.abs, aten.le, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_le_mul_select_slice_stack_where_33.run(arg4_1, arg3_1, arg0_1, buf8, buf9, 163840, stream=raw_stream0)
            buf20 = empty_strided_cuda((1024, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_1, nan_to_num, angle_1, co, eye_2, mul_2, sub_5, outer, mul_3, add_6, si, skew, mul_4, rot], Original ATen: [aten.select, aten.nan_to_num, aten.unsqueeze, aten.cos, aten.eye, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_34.run(buf9, arg12_1, buf19, buf20, 294912, stream=raw_stream0)
            del buf19
            buf34 = empty_strided_cuda((1024, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_2, nan_to_num, eye_2, angle_2, co_1, mul_5, sub_6, outer_1, mul_6, add_8, si_1, skew_1, mul_7, rot_1], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_35.run(buf9, arg12_1, buf33, buf34, 294912, stream=raw_stream0)
            del buf33
            buf48 = empty_strided_cuda((1024, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_3, nan_to_num, eye_2, angle_3, co_2, mul_8, sub_7, outer_2, mul_9, add_10, si_2, skew_2, mul_10, rot_2], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_36.run(buf9, arg12_1, buf47, buf48, 294912, stream=raw_stream0)
            del buf47
            buf62 = empty_strided_cuda((1024, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_4, nan_to_num, eye_2, angle_4, co_3, mul_11, sub_8, outer_3, mul_12, add_12, si_3, skew_3, mul_13, rot_3], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_37.run(buf9, arg12_1, buf61, buf62, 294912, stream=raw_stream0)
            del buf61
            buf76 = empty_strided_cuda((1024, 32, 3, 3), (288, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_5, nan_to_num, eye_2, angle_5, co_4, mul_14, sub_9, outer_4, mul_15, add_14, si_4, skew_4, mul_16, rot_4], Original ATen: [aten.select, aten.nan_to_num, aten.eye, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.view, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38.run(buf9, arg12_1, buf75, buf76, 294912, stream=raw_stream0)
            del arg12_1
            del buf75
            buf7 = empty_strided_cuda((131072, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_39.run(buf6, arg11_1, buf7, 524288, stream=raw_stream0)
            buf21 = empty_strided_cuda((32768, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [a_1, t_2, t_3, getitem_14, getitem_15, t_4, getitem_21, rotation, nan_to_num, angle_1, co, eye_2, mul_2, sub_5, outer, mul_3, add_6, si, skew, mul_4, rot], Original ATen: [aten.select, aten.view, aten.mm, aten._unsafe_view, aten.slice, aten.nan_to_num, aten.unsqueeze, aten.cos, aten.eye, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf7, (32768, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf20, (32768, 3, 3), (9, 3, 1), 0), out=buf21)
            del buf20
            buf22 = reinterpret_tensor(buf6, (1024, 32, 4, 4), (512, 16, 4, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40.run(buf21, buf7, buf22, 524288, stream=raw_stream0)
            buf23 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_41.run(buf22, arg11_1, buf23, 524288, stream=raw_stream0)
            buf35 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [a_2, t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, eye_2, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, getitem_30, rotation_1, angle_2, co_1, mul_5, sub_6, outer_1, mul_6, add_8, si_1, skew_1, mul_7, rot_1], Original ATen: [aten.select, aten.view, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.eye, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf23, (32768, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf34, (32768, 3, 3), (9, 3, 1), 0), out=buf35)
            del buf34
            buf36 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40.run(buf35, buf23, buf36, 524288, stream=raw_stream0)
            buf37 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_42.run(buf36, arg11_1, buf37, 524288, stream=raw_stream0)
            buf49 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [a_3, t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, eye_2, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, getitem_39, rotation_2, angle_3, co_2, mul_8, sub_7, outer_2, mul_9, add_10, si_2, skew_2, mul_10, rot_2], Original ATen: [aten.select, aten.view, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.eye, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf37, (32768, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf48, (32768, 3, 3), (9, 3, 1), 0), out=buf49)
            del buf48
            buf50 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40.run(buf49, buf37, buf50, 524288, stream=raw_stream0)
            buf51 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_43.run(buf50, arg11_1, buf51, 524288, stream=raw_stream0)
            buf63 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [a_4, t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, eye_2, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, getitem_48, rotation_3, angle_4, co_3, mul_11, sub_8, outer_3, mul_12, add_12, si_3, skew_3, mul_13, rot_3], Original ATen: [aten.select, aten.view, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.eye, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf51, (32768, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf62, (32768, 3, 3), (9, 3, 1), 0), out=buf63)
            del buf62
            buf64 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40.run(buf63, buf51, buf64, 524288, stream=raw_stream0)
            buf65 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_44.run(buf64, arg11_1, buf65, 524288, stream=raw_stream0)
            buf77 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [a_5, t_2, t_3, getitem_14, getitem_15, t_4, nan_to_num, eye_2, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, getitem_57, rotation_4, angle_5, co_4, mul_14, sub_9, outer_4, mul_15, add_14, si_4, skew_4, mul_16, rot_4], Original ATen: [aten.select, aten.view, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.eye, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf65, (32768, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf76, (32768, 3, 3), (9, 3, 1), 0), out=buf77)
            del buf76
            buf78 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_40.run(buf77, buf65, buf78, 524288, stream=raw_stream0)
            del buf77
            buf79 = buf65; del buf65  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_45.run(buf78, arg11_1, buf79, 524288, stream=raw_stream0)
            del arg11_1
            del buf78
            assert_size_stride(arg13_1, (3, ), (1, ), 'input')
            arg13_1 = copy_if_misaligned(arg13_1)
            buf80 = empty_strided_cuda((1024, 32, 2), (64, 2, 1), torch.float64)
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60, getitem_61, getitem_62, mul_17, tool, getitem_68, unbind_6, getitem_71, getitem, mul, pose, getitem_66, getitem_67, c_1, mul_18, s_1, mul_19, sub_10, stack_10, mul_20, mul_21, add_18, ee, sub_11], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.unbind, aten.cos, aten.sin, aten.sub, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46.run(buf81, arg2_1, arg1_1, arg0_1, buf79, arg13_1, 65536, stream=raw_stream0)
            buf97 = empty_strided_cuda((1024, 32), (32, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, t_3, getitem_14, getitem_15, t_4, rotation, getitem_22, cat, getitem_23, t_5, t_6, getitem_24, rotation_1, getitem_31, cat_2, getitem_32, t_7, t_8, getitem_33, rotation_2, getitem_40, cat_4, getitem_41, t_9, t_10, getitem_42, rotation_3, getitem_49, cat_6, getitem_50, t_11, t_12, getitem_51, rotation_4, getitem_58, cat_8, getitem_59, t_13, t_14, getitem_60, getitem, mul, pose, getitem_63, getitem_64, getitem_65, atan2_1, yaw], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.atan2]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_atan2_cat_mm_mul_select_slice_view_47.run(arg2_1, arg1_1, arg0_1, buf79, buf97, 32768, stream=raw_stream0)
            buf98 = empty_strided_cuda((1024, 32, 4, 2), (256, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_71, getitem, mul, pose, getitem_66, ee, sub_11, unbind_7, unbind_8, neg_16, stack_12, neg_17, neg_18, neg_19, reshape_5, local, unbind_9, getitem_74, sub_13, getitem_77, c_3, mul_26, s_3, mul_27, sub_14, stack_13, mul_28, mul_29, add_21, neg_15, c_2, mul_22, s_2, mul_23, sub_12, stack_11, mul_24, mul_25, add_20, getitem_80, box], Original ATen: [aten.slice, aten.mul, aten.add, aten.sub, aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.select, aten.unsqueeze, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_div_mul_neg_select_sin_slice_stack_sub_unbind_unsqueeze_view_48.run(arg13_1, buf97, buf82, buf81, buf98, 262144, stream=raw_stream0)
            del arg13_1
            del buf81
            del buf82
            del buf97
            assert_size_stride(arg17_1, (4, 2), (2, 1), 'input')
            arg17_1 = copy_if_misaligned(arg17_1)
            buf99 = reinterpret_tensor(buf79, (1024, 32, 8, 2), (512, 16, 2, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [roll_2, p_edge_1, roll_3, q_edge_1, expand_4, edges_1, getitem_87, neg_21, axes_1, getitem_88], Original ATen: [aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_49.run(buf98, arg17_1, buf99, 524288, stream=raw_stream0)
            buf100 = empty_strided_cuda((32768, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_1, m_t_2], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf98, (32768, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf99, (32768, 2, 8), (16, 1, 2), 0), out=buf100)
            del buf98
            buf101 = empty_strided_cuda((32768, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q_2, m_t_3], Original ATen: [aten.expand, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg17_1, (32768, 4, 2), (0, 2, 1), 0), reinterpret_tensor(buf99, (32768, 2, 8), (16, 1, 2), 0), out=buf101)
            del arg17_1
            del buf99
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1, arg6_1), ((3, ), (3, ), (5, ), (5, ), (3, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = empty_strided_cuda((1024, 32), (32, 1), torch.bool)
            buf86 = buf83; del buf83  # reuse
            buf89 = buf86; del buf86  # reuse
            buf103 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, einsum, unbind, sub, radius, ratio, abs_1, admissible, isfinite, all_1, sub_3, ge, all_2, and_, add_4, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_4, ge_2, all_4, and__6, add_5, le_3, all_5, valid, invert, collision, invert_1, p_1, amax_2, q_2, amin_2, sub_22, lt_2, amax_3, amin_3, sub_23, lt_3, gap_1, any_3, invert_2, invert_3, and__8, valid_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.eq, aten.ne, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.sum, aten.mv, aten._unsafe_view, aten.bitwise_not, aten.any, aten.amax, aten.amin, aten.lt, aten.bitwise_or]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50.run(buf103, buf100, buf101, arg4_1, arg3_1, arg0_1, arg7_1, arg8_1, buf3, buf8, buf9, arg9_1, arg10_1, buf0, arg6_1, buf96, 32768, 8, stream=raw_stream0)
            del arg10_1
            del arg6_1
            del arg7_1
            del arg8_1
            del arg9_1
            del buf0
            del buf100
            del buf101
            del buf3
            del buf8
            del buf9
            del buf96
            buf104 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf105 = empty_strided_cuda((1024, ), (1, ), torch.int64)
            buf107 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [any_4, long, choice, any_5], Original ATen: [aten.any, aten._to_copy, aten.argmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_any_argmax_51.run(buf103, buf104, buf105, buf107, 1024, 32, stream=raw_stream0)
            buf106 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            buf108 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_1, mul_1, independent, getitem, mul, pose, getitem_89, ids, getitem_90, selected_pose, getitem_91, getitem_92, selected_q], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.arange, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_index_mul_slice_unsqueeze_where_52.run(buf104, buf105, arg2_1, arg1_1, arg0_1, buf107, arg4_1, arg3_1, buf106, buf108, 3072, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            del arg3_1
            del arg4_1
            del buf104
            del buf105
            del buf107
        return (buf106, buf108, buf103, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1024, 32, 6), (192, 6, 1), device='cuda:0', dtype=torch.float64)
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
    arg11_1 = rand_strided((8, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((8, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg14_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((3, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((2, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((4, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
