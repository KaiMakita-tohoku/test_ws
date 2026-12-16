# AOT ID: ['37_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/he/chelt7len455s265pnktfuosw6yexbhgszj4zwbt2ctiihmylqk4.py
# Topologically Sorted Source Nodes: [getitem_42, mul_16, add_11, hi, getitem_43, mul_17, sub_5, lo], Original ATen: [aten.unsqueeze, aten.mul, aten.add, aten.clamp, aten.sub]
# Source node to ATen node mapping:
#   add_11 => add_11
#   getitem_42 => unsqueeze_10
#   getitem_43 => unsqueeze_11
#   hi => clamp_max, clamp_min
#   lo => clamp_max_1, clamp_min_1
#   mul_16 => mul_16
#   mul_17 => mul_17
#   sub_5 => sub_5
# Graph fragment:
#   %arg7_1 : Tensor "f64[4096, 3][3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg6_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %unsqueeze_10 : Tensor "f64[4096, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, 1), kwargs = {})
#   %mul_16 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg6_1, 1e-05), kwargs = {})
#   %add_11 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_10, %mul_16), kwargs = {})
#   %clamp_min : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%add_11, %arg8_1), kwargs = {})
#   %clamp_max : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min, %arg9_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[4096, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, 1), kwargs = {})
#   %mul_17 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg6_1, 1e-05), kwargs = {})
#   %sub_5 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_11, %mul_17), kwargs = {})
#   %clamp_min_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%sub_5, %arg8_1), kwargs = {})
#   %clamp_max_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_1, %arg9_1), kwargs = {})
#   return %clamp_max,%clamp_max_1
triton_poi_fused_add_clamp_mul_sub_unsqueeze_0 = async_compile.triton('triton_poi_fused_add_clamp_mul_sub_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_mul_sub_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1278072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_mul_sub_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 3)
    x2 = xindex // 9
    x3 = (xindex % 9)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x3), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tl.full([1], 1e-05, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp8 = tl.minimum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = tmp0 - tmp3
    tmp10 = tl.maximum(tmp9, tmp5, tl.PropagateNan.ALL)
    tmp11 = tl.minimum(tmp10, tmp7, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x4), tmp8, None)
    tl.store(out_ptr1 + (x4), tmp11, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/zf/czfnqi7azqwd4lgr2icdyrwhd5eervz5ptdvwn6xtjfwpzvbmjla.py
# Topologically Sorted Source Nodes: [s, stack, getitem_44, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_5 => cos_5
#   getitem_44 => select_29
#   s => cat_11, full_default, unsqueeze_13, unsqueeze_14
#   sin_5 => sin_5
#   stack => view_32
# Graph fragment:
#   %cat_10 : Tensor "f64[8192, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_default : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 4096, 3, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_32 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [2, 4096, 3, 3]), kwargs = {})
#   %select_29 : Tensor "f64[2, 4096, 3][36864, 9, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%view_32, 3, 1), kwargs = {})
#   %cos_5 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_29,), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_5, 3), kwargs = {})
#   %sin_5 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_29,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_5, 3), kwargs = {})
#   %cat_11 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %unsqueeze_13, %unsqueeze_14], -1), kwargs = {})
#   return %cat_11
triton_poi_fused_cos_select_sin_stack_1 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1179648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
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
    tmp14 = tl.load(in_ptr0 + (1 + 3*x1), tmp13, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (1 + 3*x1), tmp18, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/df/cdfdul7oxew45rsbvpcq4zshahqs6v2f5uuqev5hp5ezgppmodha.py
# Topologically Sorted Source Nodes: [stack, t_14, getitem_45, cos_6, sin_6], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_6 => cos_6
#   getitem_45 => select_30
#   sin_6 => sin_6
#   stack => view_32
#   t_14 => cat_12, full_default_1, unsqueeze_16, unsqueeze_17
# Graph fragment:
#   %cat_10 : Tensor "f64[8192, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %view_32 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [2, 4096, 3, 3]), kwargs = {})
#   %full_default_1 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 4096, 3, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_30 : Tensor "f64[2, 4096, 3][36864, 9, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%view_32, 3, 2), kwargs = {})
#   %cos_6 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_30,), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_6, 3), kwargs = {})
#   %sin_6 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_30,), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_6, 3), kwargs = {})
#   %cat_12 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %unsqueeze_16, %unsqueeze_17], -1), kwargs = {})
#   return %cat_12
triton_poi_fused_cos_select_sin_stack_2 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1179648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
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
    tmp14 = tl.load(in_ptr0 + (2 + 3*x1), tmp13, eviction_policy='evict_last', other=0.0)
    tmp15 = libdevice.cos(tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp0 >= tmp11
    tmp19 = tl.full([1], 3, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (2 + 3*x1), tmp18, eviction_policy='evict_last', other=0.0)
    tmp22 = libdevice.sin(tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.where(tmp13, tmp17, tmp24)
    tmp26 = tl.where(tmp6, tmp9, tmp25)
    tl.store(out_ptr0 + (x2), tmp26, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/w5/cw552lbyhulp2aj2goinbioyckqsosznex7dppyjguxyxfbumxrr.py
# Topologically Sorted Source Nodes: [einsum, unbind, sub_6, radius, ratio, phi, clamp_2, angle_5, sub_7, roots, add_12, add_13, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_12 => add_12
#   add_13 => add_13
#   angle_5 => acos
#   clamp_2 => clamp_max_2, clamp_min_2
#   einsum => permute_8, view_38, view_39
#   phi => atan2_1
#   radius => hypot
#   ratio => div
#   remainder => remainder
#   roots => cat_13, unsqueeze_25, unsqueeze_26
#   roots_1 => sub_8
#   sub_6 => sub_6
#   sub_7 => sub_7
#   unbind => unbind
# Graph fragment:
#   %bmm_7 : Tensor "f64[24576, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_7]
#   %view_38 : Tensor "f64[2, 4096, 3, 3, 1, 1][36864, 9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [2, 4096, 3, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[2, 4096, 3, 3, 1, 1][36864, 9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_38, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_39 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [2, 4096, 3, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_39, -1), kwargs = {})
#   %sub_6 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_6, %hypot), kwargs = {})
#   %atan2_1 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_2, %getitem_1), kwargs = {})
#   %clamp_min_2 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, -1), kwargs = {})
#   %clamp_max_2 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1), kwargs = {})
#   %acos : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_2,), kwargs = {})
#   %sub_7 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2_1, %acos), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_7, 3), kwargs = {})
#   %add_12 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2_1, %acos), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_12, 3), kwargs = {})
#   %cat_13 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26], -1), kwargs = {})
#   %add_13 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_13, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_13, 6.283185307179586), kwargs = {})
#   %sub_8 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   return %sub_8
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_3 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786432}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/e3/ce3z7l2kz3rqgairuqkymhetgsryri32vqqoc4os7j2lxdavsbwu.py
# Topologically Sorted Source Nodes: [stack, einsum, unbind, isfinite, all_1, sub_9, ge, all_2, and_, add_14, le_1, all_3, and__1, sub_6, radius, ratio, isfinite_1, and__2, abs_2, le_2, and__3, abs_1, admissible, sum_1, eq, and__4, elbow, ge_1, and__5], Original ATen: [aten.stack, aten.view, aten.permute, aten.unbind, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.add, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten._unsafe_view]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_4
#   add_14 => add_14
#   admissible => le
#   all_1 => any_1, logical_not, logical_not_1
#   all_2 => any_2, logical_not_2, logical_not_3
#   all_3 => any_3, logical_not_4, logical_not_5
#   and_ => bitwise_and
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   and__3 => bitwise_and_3
#   and__4 => bitwise_and_4
#   and__5 => bitwise_and_5
#   einsum => permute_8, view_38, view_39
#   elbow => mul_18, sum_1, view_40, view_41
#   eq => eq_2
#   ge => ge
#   ge_1 => ge_1
#   isfinite => abs_2, eq, mul_19, ne
#   isfinite_1 => abs_3, eq_1, mul_20, ne_1
#   le_1 => le_1
#   le_2 => le_2
#   radius => hypot
#   ratio => div
#   stack => view_32
#   sub_6 => sub_6
#   sub_9 => sub_9
#   sum_1 => sum_2
#   unbind => unbind
# Graph fragment:
#   %cat_10 : Tensor "f64[8192, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %bitwise_and : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0" = PlaceHolder[target=bitwise_and]
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %bmm_7 : Tensor "f64[24576, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_7]
#   %bitwise_and_2 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0" = PlaceHolder[target=bitwise_and_2]
#   %sub_8 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0" = PlaceHolder[target=sub_8]
#   %cat_11 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %arg11_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %view_32 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [2, 4096, 3, 3]), kwargs = {})
#   %view_38 : Tensor "f64[2, 4096, 3, 3, 1, 1][36864, 9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [2, 4096, 3, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[2, 4096, 3, 3, 1, 1][36864, 9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_38, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_39 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [2, 4096, 3, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_39, -1), kwargs = {})
#   %eq : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_32, %view_32), kwargs = {})
#   %abs_2 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_32,), kwargs = {})
#   %ne : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_2, inf), kwargs = {})
#   %mul_19 : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %logical_not : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_19,), kwargs = {})
#   %any_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %sub_9 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg8_1, 1e-10), kwargs = {})
#   %ge : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%view_32, %sub_9), kwargs = {})
#   %logical_not_2 : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge,), kwargs = {})
#   %any_2 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, -1), kwargs = {})
#   %logical_not_3 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_1, %logical_not_3), kwargs = {})
#   %add_14 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg9_1, 1e-10), kwargs = {})
#   %le_1 : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%view_32, %add_14), kwargs = {})
#   %logical_not_4 : Tensor "b8[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_1,), kwargs = {})
#   %any_3 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, -1), kwargs = {})
#   %logical_not_5 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %logical_not_5), kwargs = {})
#   %sub_6 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_6, %hypot), kwargs = {})
#   %eq_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div, %div), kwargs = {})
#   %abs_3 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %ne_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_3, inf), kwargs = {})
#   %mul_20 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %mul_20), kwargs = {})
#   %abs_4 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div,), kwargs = {})
#   %le_2 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_4, 1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %le_2), kwargs = {})
#   %abs_1 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_8,), kwargs = {})
#   %le : Tensor "b8[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %sum_2 : Tensor "i64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le, [-1]), kwargs = {})
#   %eq_2 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_2, 1), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %eq_2), kwargs = {})
#   %view_40 : Tensor "f64[24576, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [24576, 3]), kwargs = {})
#   %mul_18 : Tensor "f64[24576, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_40, %arg11_1), kwargs = {})
#   %sum_1 : Tensor "f64[24576][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_18, [1]), kwargs = {})
#   %view_41 : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [2, 4096, 3]), kwargs = {})
#   %ge_1 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_41, 0.7949999999), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ge_1), kwargs = {})
#   return %bitwise_and,%bitwise_and_2,%bitwise_and_5
triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_stack_sub_sum_unbind_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_stack_sub_sum_unbind_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_stack_sub_sum_unbind_view_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 20, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 49152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_stack_sub_sum_unbind_view_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr0 + (2 + 3*x0), None, eviction_policy='evict_last')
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
    tmp79 = tl.load(in_ptr3 + (3*x0), None, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr3 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr3 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr4 + (2*x0), None, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr4 + (1 + 2*x0), None, eviction_policy='evict_last')
    tmp107 = tl.load(in_ptr5 + (3*x0), None, eviction_policy='evict_last')
    tmp108 = tl.load(in_ptr6 + (0))
    tmp109 = tl.broadcast_to(tmp108, [XBLOCK])
    tmp111 = tl.load(in_ptr5 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp112 = tl.load(in_ptr6 + (1))
    tmp113 = tl.broadcast_to(tmp112, [XBLOCK])
    tmp116 = tl.load(in_ptr5 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr6 + (2))
    tmp118 = tl.broadcast_to(tmp117, [XBLOCK])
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
    tl.store(in_out_ptr0 + (x0), tmp123, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jn/cjnybihycmnzxvgxkk7l6ymtklapxt6yzqxc5n53bkxkz6rsa523.py
# Topologically Sorted Source Nodes: [stack, abs_1, admissible, getitem_52, q, getitem_53, getitem_49, getitem_50, getitem_51, e, getitem_54], Original ATen: [aten.stack, aten.abs, aten.le, aten.select, aten.where]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   admissible => le
#   e => where
#   getitem_49 => select_31
#   getitem_50 => select_32
#   getitem_51 => select_33
#   getitem_52 => select_34
#   getitem_53 => select_35
#   getitem_54 => select_36
#   q => cat_14, full_default_2, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30
#   stack => view_32
# Graph fragment:
#   %cat_10 : Tensor "f64[8192, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %sub_8 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0" = PlaceHolder[target=sub_8]
#   %view_32 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [2, 4096, 3, 3]), kwargs = {})
#   %abs_1 : Tensor "f64[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_8,), kwargs = {})
#   %le : Tensor "b8[2, 4096, 3, 2][24576, 6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %select_34 : Tensor "f64[2, 4096, 3][36864, 9, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_32, 3, 0), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[2, 4096, 3, 1][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_34, 3), kwargs = {})
#   %select_35 : Tensor "f64[2, 4096, 3][36864, 9, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_32, 3, 1), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[2, 4096, 3, 1][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_35, 3), kwargs = {})
#   %select_31 : Tensor "b8[2, 4096, 3][24576, 6, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le, 3, 0), kwargs = {})
#   %select_32 : Tensor "f64[2, 4096, 3][24576, 6, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_8, 3, 0), kwargs = {})
#   %select_33 : Tensor "f64[2, 4096, 3][24576, 6, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_8, 3, 1), kwargs = {})
#   %where : Tensor "f64[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_31, %select_32, %select_33), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 3), kwargs = {})
#   %select_36 : Tensor "f64[2, 4096, 3][36864, 9, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_32, 3, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[2, 4096, 3, 1][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_36, 3), kwargs = {})
#   %full_default_2 : Tensor "f64[2, 4096, 3, 1][12288, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 4096, 3, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_14 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30, %full_default_2], -1), kwargs = {})
#   return %cat_14
triton_poi_fused_abs_le_select_stack_where_5 = async_compile.triton('triton_poi_fused_abs_le_select_stack_where_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_le_select_stack_where_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1966080}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_le_select_stack_where_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 122880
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
    tmp7 = tl.load(in_ptr0 + (3*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 2, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (1 + 3*x1), tmp11, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr1 + (2*x1), tmp16, eviction_policy='evict_last', other=0.0)
    tmp18 = tl_math.abs(tmp17)
    tmp19 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp20 = tmp18 <= tmp19
    tmp21 = tl.load(in_ptr1 + (1 + 2*x1), tmp16, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp20, tmp17, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp16, tmp22, tmp23)
    tmp25 = tmp4 >= tmp14
    tmp26 = tl.full([1], 4, tl.int64)
    tmp27 = tmp4 < tmp26
    tmp28 = tmp25 & tmp27
    tmp29 = tl.load(in_ptr0 + (2 + 3*x1), tmp28, eviction_policy='evict_last', other=0.0)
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
    tl.store(out_ptr0 + (x2), tmp39, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ki/ckinkg5ssooaqgatyc3jrycclaopyeumq2dcry5n34edzyyf4gc5.py
# Topologically Sorted Source Nodes: [sub_10, ge_2, all_4, add_15, le_3, all_5], Original ATen: [aten.sub, aten.ge, aten.all, aten.add, aten.le]
# Source node to ATen node mapping:
#   add_15 => add_15
#   all_4 => any_4, logical_not_6
#   all_5 => any_5, logical_not_8
#   ge_2 => ge_2
#   le_3 => le_3
#   sub_10 => sub_10
# Graph fragment:
#   %cat_14 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %arg12_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %sub_10 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg12_1, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_14, %sub_10), kwargs = {})
#   %logical_not_6 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_2,), kwargs = {})
#   %any_4 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, -1), kwargs = {})
#   %add_15 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-09), kwargs = {})
#   %le_3 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_14, %add_15), kwargs = {})
#   %logical_not_8 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_3,), kwargs = {})
#   %any_5 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, -1), kwargs = {})
#   return %any_4,%any_5
triton_poi_fused_add_all_ge_le_sub_6 = async_compile.triton('triton_poi_fused_add_all_ge_le_sub_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_all_ge_le_sub_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 98304}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_ge_le_sub_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp9 = tl.load(in_ptr0 + (1 + 5*x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (1))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp18 = tl.load(in_ptr0 + (2 + 5*x0), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr1 + (2))
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK])
    tmp27 = tl.load(in_ptr0 + (3 + 5*x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (3))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp36 = tl.load(in_ptr0 + (4 + 5*x0), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr1 + (4))
    tmp38 = tl.broadcast_to(tmp37, [XBLOCK])
    tmp45 = tl.load(in_ptr2 + (0))
    tmp46 = tl.broadcast_to(tmp45, [XBLOCK])
    tmp52 = tl.load(in_ptr2 + (1))
    tmp53 = tl.broadcast_to(tmp52, [XBLOCK])
    tmp60 = tl.load(in_ptr2 + (2))
    tmp61 = tl.broadcast_to(tmp60, [XBLOCK])
    tmp68 = tl.load(in_ptr2 + (3))
    tmp69 = tl.broadcast_to(tmp68, [XBLOCK])
    tmp76 = tl.load(in_ptr2 + (4))
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK])
    tmp3 = tl.full([1], 1e-09, tl.float64)
    tmp4 = tmp2 - tmp3
    tmp5 = tmp0 >= tmp4
    tmp6 = tmp5 == 0
    tmp7 = tmp6.to(tl.int64)
    tmp8 = (tmp7 != 0)
    tmp12 = tmp11 - tmp3
    tmp13 = tmp9 >= tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp8 | tmp16
    tmp21 = tmp20 - tmp3
    tmp22 = tmp18 >= tmp21
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp26 = tmp17 | tmp25
    tmp30 = tmp29 - tmp3
    tmp31 = tmp27 >= tmp30
    tmp32 = tmp31 == 0
    tmp33 = tmp32.to(tl.int64)
    tmp34 = (tmp33 != 0)
    tmp35 = tmp26 | tmp34
    tmp39 = tmp38 - tmp3
    tmp40 = tmp36 >= tmp39
    tmp41 = tmp40 == 0
    tmp42 = tmp41.to(tl.int64)
    tmp43 = (tmp42 != 0)
    tmp44 = tmp35 | tmp43
    tmp47 = tmp46 + tmp3
    tmp48 = tmp0 <= tmp47
    tmp49 = tmp48 == 0
    tmp50 = tmp49.to(tl.int64)
    tmp51 = (tmp50 != 0)
    tmp54 = tmp53 + tmp3
    tmp55 = tmp9 <= tmp54
    tmp56 = tmp55 == 0
    tmp57 = tmp56.to(tl.int64)
    tmp58 = (tmp57 != 0)
    tmp59 = tmp51 | tmp58
    tmp62 = tmp61 + tmp3
    tmp63 = tmp18 <= tmp62
    tmp64 = tmp63 == 0
    tmp65 = tmp64.to(tl.int64)
    tmp66 = (tmp65 != 0)
    tmp67 = tmp59 | tmp66
    tmp70 = tmp69 + tmp3
    tmp71 = tmp27 <= tmp70
    tmp72 = tmp71 == 0
    tmp73 = tmp72.to(tl.int64)
    tmp74 = (tmp73 != 0)
    tmp75 = tmp67 | tmp74
    tmp78 = tmp77 + tmp3
    tmp79 = tmp36 <= tmp78
    tmp80 = tmp79 == 0
    tmp81 = tmp80.to(tl.int64)
    tmp82 = (tmp81 != 0)
    tmp83 = tmp75 | tmp82
    tl.store(out_ptr0 + (x0), tmp44, None)
    tl.store(out_ptr1 + (x0), tmp83, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ch/cchogos5ftszbyubdzbcurknzmimthsc4dzsntyjxfaazf2whiv2.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_56 => select_38
#   t_16 => view_44
#   t_17 => mm_7, view_45
# Graph fragment:
#   %bmm_8 : Tensor "f64[24576, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=bmm_8]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   return %mm_7
triton_poi_fused_mm_select_view_7 = async_compile.triton('triton_poi_fused_mm_select_view_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/h6/ch6qi45nrbxeoxd73ykx53mlownkk6twhiz3pfhij2yk77bm5ndb.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_56 => select_38
#   getitem_57 => select_39
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8
# Graph fragment:
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0" = PlaceHolder[target=mm_7]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   return %mm_8
triton_poi_fused_mm_select_view_8 = async_compile.triton('triton_poi_fused_mm_select_view_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/n7/cn72n5vtq47vvp76wtgyrzejy2hc2arlqwh2pkbeyan7zkng7ynk.py
# Topologically Sorted Source Nodes: [nan_to_num, angle_6, co_5, mul_18, sub_11, getitem_59, mul_19, add_16, si_5, getitem_60, mul_20, rot_5, angle_7, co_6, mul_21, sub_12, getitem_66, mul_22, add_18, si_6, getitem_67, mul_23, rot_6, angle_8, co_7, mul_24, sub_13, getitem_73, mul_25, add_20, si_7, getitem_74, mul_26, rot_7, angle_9, co_8, mul_27, sub_14, getitem_80, mul_28, add_22, si_8, getitem_81, mul_29, rot_8, angle_10, co_9, mul_30, sub_15, getitem_87, mul_31, add_24, si_9, getitem_88, mul_32, rot_9], Original ATen: [aten.nan_to_num, aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
# Source node to ATen node mapping:
#   add_16 => add_16
#   add_18 => add_18
#   add_20 => add_20
#   add_22 => add_22
#   add_24 => add_24
#   angle_10 => select_56, unsqueeze_40, unsqueeze_41
#   angle_6 => select_40, unsqueeze_32, unsqueeze_33
#   angle_7 => select_44, unsqueeze_34, unsqueeze_35
#   angle_8 => select_48, unsqueeze_36, unsqueeze_37
#   angle_9 => select_52, unsqueeze_38, unsqueeze_39
#   co_5 => cos_7
#   co_6 => cos_8
#   co_7 => cos_9
#   co_8 => cos_10
#   co_9 => cos_11
#   getitem_59 => select_41
#   getitem_60 => select_42
#   getitem_66 => select_45
#   getitem_67 => select_46
#   getitem_73 => select_49
#   getitem_74 => select_50
#   getitem_80 => select_53
#   getitem_81 => select_54
#   getitem_87 => select_57
#   getitem_88 => select_58
#   mul_18 => mul_21
#   mul_19 => mul_22
#   mul_20 => mul_23
#   mul_21 => mul_24
#   mul_22 => mul_25
#   mul_23 => mul_26
#   mul_24 => mul_27
#   mul_25 => mul_28
#   mul_26 => mul_29
#   mul_27 => mul_30
#   mul_28 => mul_31
#   mul_29 => mul_32
#   mul_30 => mul_33
#   mul_31 => mul_34
#   mul_32 => mul_35
#   nan_to_num => eq_3, eq_4, full_default_3, full_default_4, full_default_5, isnan, where_1, where_2, where_3
#   rot_5 => add_17
#   rot_6 => add_19
#   rot_7 => add_21
#   rot_8 => add_23
#   rot_9 => add_25
#   si_5 => sin_7
#   si_6 => sin_8
#   si_7 => sin_9
#   si_8 => sin_10
#   si_9 => sin_11
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_14 => sub_14
#   sub_15 => sub_15
# Graph fragment:
#   %cat_14 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %arg2_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %eq_4 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_14, inf), kwargs = {})
#   %full_default_5 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_3 : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%cat_14, -inf), kwargs = {})
#   %full_default_4 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1.7976931348623157e+308), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%cat_14,), kwargs = {})
#   %full_default_3 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_3, %cat_14), kwargs = {})
#   %where_2 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_3, %full_default_4, %where_1), kwargs = {})
#   %where_3 : Tensor "f64[2, 4096, 3, 5][61440, 15, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.where.self](args = (%eq_4, %full_default_5, %where_2), kwargs = {})
#   %select_40 : Tensor "f64[2, 4096, 3][61440, 15, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 3, 0), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[2, 4096, 3, 1][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_40, 3), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[2, 4096, 3, 1, 1][61440, 15, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, 4), kwargs = {})
#   %cos_7 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_33,), kwargs = {})
#   %mul_21 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %arg2_1), kwargs = {})
#   %sub_11 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_7), kwargs = {})
#   %select_41 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 2), kwargs = {})
#   %mul_22 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %select_41), kwargs = {})
#   %add_16 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %sin_7 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_33,), kwargs = {})
#   %select_42 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 2), kwargs = {})
#   %mul_23 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %select_42), kwargs = {})
#   %add_17 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_16, %mul_23), kwargs = {})
#   %select_44 : Tensor "f64[2, 4096, 3][61440, 15, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 3, 1), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[2, 4096, 3, 1][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_44, 3), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[2, 4096, 3, 1, 1][61440, 15, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, 4), kwargs = {})
#   %cos_8 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_35,), kwargs = {})
#   %mul_24 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %arg2_1), kwargs = {})
#   %sub_12 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_8), kwargs = {})
#   %select_45 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 3), kwargs = {})
#   %mul_25 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %select_45), kwargs = {})
#   %add_18 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %mul_25), kwargs = {})
#   %sin_8 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_35,), kwargs = {})
#   %select_46 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 3), kwargs = {})
#   %mul_26 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %select_46), kwargs = {})
#   %add_19 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %mul_26), kwargs = {})
#   %select_48 : Tensor "f64[2, 4096, 3][61440, 15, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 3, 2), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[2, 4096, 3, 1][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_48, 3), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[2, 4096, 3, 1, 1][61440, 15, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, 4), kwargs = {})
#   %cos_9 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_37,), kwargs = {})
#   %mul_27 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_9, %arg2_1), kwargs = {})
#   %sub_13 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_9), kwargs = {})
#   %select_49 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 4), kwargs = {})
#   %mul_28 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %select_49), kwargs = {})
#   %add_20 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %mul_28), kwargs = {})
#   %sin_9 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_37,), kwargs = {})
#   %select_50 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 4), kwargs = {})
#   %mul_29 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_9, %select_50), kwargs = {})
#   %add_21 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %mul_29), kwargs = {})
#   %select_52 : Tensor "f64[2, 4096, 3][61440, 15, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 3, 3), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[2, 4096, 3, 1][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_52, 3), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[2, 4096, 3, 1, 1][61440, 15, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, 4), kwargs = {})
#   %cos_10 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_39,), kwargs = {})
#   %mul_30 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_10, %arg2_1), kwargs = {})
#   %sub_14 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_10), kwargs = {})
#   %select_53 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 5), kwargs = {})
#   %mul_31 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %select_53), kwargs = {})
#   %add_22 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_30, %mul_31), kwargs = {})
#   %sin_10 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_39,), kwargs = {})
#   %select_54 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 5), kwargs = {})
#   %mul_32 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_10, %select_54), kwargs = {})
#   %add_23 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_22, %mul_32), kwargs = {})
#   %select_56 : Tensor "f64[2, 4096, 3][61440, 15, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%where_3, 3, 4), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[2, 4096, 3, 1][61440, 15, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_56, 3), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[2, 4096, 3, 1, 1][61440, 15, 5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, 4), kwargs = {})
#   %cos_11 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_41,), kwargs = {})
#   %mul_33 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_11, %arg2_1), kwargs = {})
#   %sub_15 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_11), kwargs = {})
#   %select_57 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 6), kwargs = {})
#   %mul_34 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %select_57), kwargs = {})
#   %add_24 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %sin_11 : Tensor "f64[2, 4096, 3, 1, 1][12288, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_41,), kwargs = {})
#   %select_58 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 6), kwargs = {})
#   %mul_35 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_11, %select_58), kwargs = {})
#   %add_25 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %mul_35), kwargs = {})
#   return %expand_17,%expand_19,%expand_21,%expand_23,%expand_25
triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_9 = async_compile.triton('triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17695512}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 221184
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/bi/cbirvjyvby373zks4xpd4xamnvdb2hkkytbi2sluz5hh3jnf7lsr.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   rotation_5 => view_51
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
# Graph fragment:
#   %bmm_9 : Tensor "f64[24576, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   return %cat_16
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 11206656}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/bq/cbqtsvqgt5t3cjrvh2gwnijdbvuojgh6hpu2r7rpuiqbsyhguqyr.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   rotation_5 => view_51
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52
# Graph fragment:
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_16]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   return %mm_9
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_11 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_11(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xl/cxloarhuosbhf564skc3osa5k3yu4vimvhzhaewtfudgpmilj374.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   cat_12 => cat_17
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   getitem_69 => slice_35, slice_36
#   getitem_70 => slice_37
#   getitem_71 => select_47
#   rotation_5 => view_51
#   rotation_6 => view_56
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52, view_53
#   t_21 => cat_18
#   t_22 => mm_10, view_57
# Graph fragment:
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_18]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   %view_53 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_56 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 0, 3), kwargs = {})
#   %slice_36 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_35, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_56, %slice_36], -1), kwargs = {})
#   %slice_37 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_37], -2), kwargs = {})
#   %view_57 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [98304, 4]), kwargs = {})
#   %select_47 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_10 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_57, %select_47), kwargs = {})
#   return %mm_10
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_12 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_12(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pr/cprm6mtxmwswn5xatizcpnj3fjgcnt7b3ayduqvoyzlage3pousa.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   cat_12 => cat_17
#   cat_14 => cat_19
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   getitem_69 => slice_35, slice_36
#   getitem_70 => slice_37
#   getitem_71 => select_47
#   getitem_76 => slice_40, slice_41
#   getitem_77 => slice_42
#   getitem_78 => select_51
#   rotation_5 => view_51
#   rotation_6 => view_56
#   rotation_7 => view_61
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52, view_53
#   t_21 => cat_18
#   t_22 => mm_10, view_57, view_58
#   t_23 => cat_20
#   t_24 => mm_11, view_62
# Graph fragment:
#   %cat_20 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_20]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   %view_53 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_56 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 0, 3), kwargs = {})
#   %slice_36 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_35, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_56, %slice_36], -1), kwargs = {})
#   %slice_37 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_37], -2), kwargs = {})
#   %view_57 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [98304, 4]), kwargs = {})
#   %select_47 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_10 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_57, %select_47), kwargs = {})
#   %view_58 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_61 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_40 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 0, 3), kwargs = {})
#   %slice_41 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_40, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_19 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_61, %slice_41], -1), kwargs = {})
#   %slice_42 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_20 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %slice_42], -2), kwargs = {})
#   %view_62 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_20, [98304, 4]), kwargs = {})
#   %select_51 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_11 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_62, %select_51), kwargs = {})
#   return %mm_11
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/h7/ch7cwfzmvv7ksdnr72spmmwhbjo3i6u4mgyevdclcipcdikxlnxy.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   cat_12 => cat_17
#   cat_14 => cat_19
#   cat_16 => cat_21
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   getitem_69 => slice_35, slice_36
#   getitem_70 => slice_37
#   getitem_71 => select_47
#   getitem_76 => slice_40, slice_41
#   getitem_77 => slice_42
#   getitem_78 => select_51
#   getitem_83 => slice_45, slice_46
#   getitem_84 => slice_47
#   getitem_85 => select_55
#   rotation_5 => view_51
#   rotation_6 => view_56
#   rotation_7 => view_61
#   rotation_8 => view_66
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52, view_53
#   t_21 => cat_18
#   t_22 => mm_10, view_57, view_58
#   t_23 => cat_20
#   t_24 => mm_11, view_62, view_63
#   t_25 => cat_22
#   t_26 => mm_12, view_67
# Graph fragment:
#   %cat_22 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_22]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   %view_53 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_56 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 0, 3), kwargs = {})
#   %slice_36 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_35, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_56, %slice_36], -1), kwargs = {})
#   %slice_37 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_37], -2), kwargs = {})
#   %view_57 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [98304, 4]), kwargs = {})
#   %select_47 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_10 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_57, %select_47), kwargs = {})
#   %view_58 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_61 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_40 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 0, 3), kwargs = {})
#   %slice_41 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_40, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_19 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_61, %slice_41], -1), kwargs = {})
#   %slice_42 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_20 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %slice_42], -2), kwargs = {})
#   %view_62 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_20, [98304, 4]), kwargs = {})
#   %select_51 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_11 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_62, %select_51), kwargs = {})
#   %view_63 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_66 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_12, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_45 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 0, 3), kwargs = {})
#   %slice_46 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_45, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_21 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_66, %slice_46], -1), kwargs = {})
#   %slice_47 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_22 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_21, %slice_47], -2), kwargs = {})
#   %view_67 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_22, [98304, 4]), kwargs = {})
#   %select_55 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_12 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_67, %select_55), kwargs = {})
#   return %mm_12
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/hg/chg2nsjogrdxcunet43r22t4t4vd5qhp26t4goysmundn6yuixpe.py
# Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, rotation_9, getitem_90, cat_18, getitem_91, t_27, t_28, getitem_92], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat_10 => cat_15
#   cat_12 => cat_17
#   cat_14 => cat_19
#   cat_16 => cat_21
#   cat_18 => cat_23
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   getitem_69 => slice_35, slice_36
#   getitem_70 => slice_37
#   getitem_71 => select_47
#   getitem_76 => slice_40, slice_41
#   getitem_77 => slice_42
#   getitem_78 => select_51
#   getitem_83 => slice_45, slice_46
#   getitem_84 => slice_47
#   getitem_85 => select_55
#   getitem_90 => slice_50, slice_51
#   getitem_91 => slice_52
#   getitem_92 => select_59
#   rotation_5 => view_51
#   rotation_6 => view_56
#   rotation_7 => view_61
#   rotation_8 => view_66
#   rotation_9 => view_71
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52, view_53
#   t_21 => cat_18
#   t_22 => mm_10, view_57, view_58
#   t_23 => cat_20
#   t_24 => mm_11, view_62, view_63
#   t_25 => cat_22
#   t_26 => mm_12, view_67, view_68
#   t_27 => cat_24
#   t_28 => mm_13, view_72
# Graph fragment:
#   %cat_24 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0" = PlaceHolder[target=cat_24]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   %view_53 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_56 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 0, 3), kwargs = {})
#   %slice_36 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_35, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_56, %slice_36], -1), kwargs = {})
#   %slice_37 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_37], -2), kwargs = {})
#   %view_57 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [98304, 4]), kwargs = {})
#   %select_47 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_10 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_57, %select_47), kwargs = {})
#   %view_58 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_61 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_40 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 0, 3), kwargs = {})
#   %slice_41 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_40, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_19 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_61, %slice_41], -1), kwargs = {})
#   %slice_42 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_20 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %slice_42], -2), kwargs = {})
#   %view_62 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_20, [98304, 4]), kwargs = {})
#   %select_51 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_11 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_62, %select_51), kwargs = {})
#   %view_63 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_66 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_12, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_45 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 0, 3), kwargs = {})
#   %slice_46 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_45, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_21 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_66, %slice_46], -1), kwargs = {})
#   %slice_47 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_22 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_21, %slice_47], -2), kwargs = {})
#   %view_67 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_22, [98304, 4]), kwargs = {})
#   %select_55 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_12 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_67, %select_55), kwargs = {})
#   %view_68 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_71 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_13, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_50 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_68, 3, 0, 3), kwargs = {})
#   %slice_51 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_50, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_23 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_71, %slice_51], -1), kwargs = {})
#   %slice_52 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_68, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_24 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_23, %slice_52], -2), kwargs = {})
#   %view_72 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_24, [98304, 4]), kwargs = {})
#   %select_59 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 7), kwargs = {})
#   %mm_13 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_72, %select_59), kwargs = {})
#   return %mm_13
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291584}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pg/cpga43olk4l6wv74vywfuduwexyegwrlbfiyrieietjd3xjpdks5.py
# Topologically Sorted Source Nodes: [all_4, and__6, all_5, valid, all_6, getitem_96, t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, rotation_9, getitem_90, cat_18, getitem_91, t_27, t_28, getitem_92, getitem_93, getitem_94, mul_33, tool_1, xy, getitem_97, getitem_98, sub_17, sub_16, diagonal, span, getitem_99, truediv_1, where_1], Original ATen: [aten.all, aten.bitwise_and, aten.unsqueeze, aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.sub, aten.diagonal, aten.clamp_min, aten.div, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   all_4 => logical_not_7
#   all_5 => logical_not_9
#   all_6 => any_6, logical_not_10, logical_not_11
#   and__6 => bitwise_and_6
#   cat_10 => cat_15
#   cat_12 => cat_17
#   cat_14 => cat_19
#   cat_16 => cat_21
#   cat_18 => cat_23
#   diagonal => diagonal
#   getitem_56 => select_38
#   getitem_57 => select_39
#   getitem_62 => slice_30, slice_31
#   getitem_63 => slice_32
#   getitem_64 => select_43
#   getitem_69 => slice_35, slice_36
#   getitem_70 => slice_37
#   getitem_71 => select_47
#   getitem_76 => slice_40, slice_41
#   getitem_77 => slice_42
#   getitem_78 => select_51
#   getitem_83 => slice_45, slice_46
#   getitem_84 => slice_47
#   getitem_85 => select_55
#   getitem_90 => slice_50, slice_51
#   getitem_91 => slice_52
#   getitem_92 => select_59
#   getitem_93 => select_60, slice_53
#   getitem_94 => select_61, slice_54
#   getitem_96 => unsqueeze_42
#   getitem_97 => select_62
#   getitem_98 => select_63
#   getitem_99 => unsqueeze_43
#   mul_33 => mul_36
#   rotation_5 => view_51
#   rotation_6 => view_56
#   rotation_7 => view_61
#   rotation_8 => view_66
#   rotation_9 => view_71
#   span => clamp_min_3
#   sub_16 => sub_16
#   sub_17 => sub_17
#   t_16 => view_44
#   t_17 => mm_7, view_45
#   t_18 => mm_8, view_48
#   t_19 => cat_16
#   t_20 => mm_9, view_52, view_53
#   t_21 => cat_18
#   t_22 => mm_10, view_57, view_58
#   t_23 => cat_20
#   t_24 => mm_11, view_62, view_63
#   t_25 => cat_22
#   t_26 => mm_12, view_67, view_68
#   t_27 => cat_24
#   t_28 => mm_13, view_72, view_73
#   tool_1 => add_26
#   truediv_1 => div_1
#   valid => bitwise_and_7
#   where_1 => full_default_6, where_4
#   xy => slice_55
# Graph fragment:
#   %bitwise_and_5 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0" = PlaceHolder[target=bitwise_and_5]
#   %any_4 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0" = PlaceHolder[target=any_4]
#   %any_5 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0" = PlaceHolder[target=any_5]
#   %mm_13 : Tensor "f64[98304, 4][4, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %clamp_max : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=clamp_max]
#   %clamp_max_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %logical_not_7 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_7), kwargs = {})
#   %logical_not_9 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %logical_not_9), kwargs = {})
#   %logical_not_10 : Tensor "b8[2, 4096, 3][12288, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%bitwise_and_7,), kwargs = {})
#   %any_6 : Tensor "b8[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_10, 0), kwargs = {})
#   %logical_not_11 : Tensor "b8[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_6,), kwargs = {})
#   %unsqueeze_42 : Tensor "b8[4096, 3, 1][3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%logical_not_11, 2), kwargs = {})
#   %view_44 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_45 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_44, [98304, 4]), kwargs = {})
#   %select_38 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm_7 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_45, %select_38), kwargs = {})
#   %select_39 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_8 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm_7, %select_39), kwargs = {})
#   %view_48 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_51 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_30 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 0, 3), kwargs = {})
#   %slice_31 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_30, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_15 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_51, %slice_31], -1), kwargs = {})
#   %slice_32 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_48, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_16 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_15, %slice_32], -2), kwargs = {})
#   %view_52 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_16, [98304, 4]), kwargs = {})
#   %select_43 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_9 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_52, %select_43), kwargs = {})
#   %view_53 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_56 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 0, 3), kwargs = {})
#   %slice_36 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_35, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_56, %slice_36], -1), kwargs = {})
#   %slice_37 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_53, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_17, %slice_37], -2), kwargs = {})
#   %view_57 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_18, [98304, 4]), kwargs = {})
#   %select_47 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_10 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_57, %select_47), kwargs = {})
#   %view_58 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_61 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_40 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 0, 3), kwargs = {})
#   %slice_41 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_40, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_19 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_61, %slice_41], -1), kwargs = {})
#   %slice_42 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_58, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_20 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %slice_42], -2), kwargs = {})
#   %view_62 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_20, [98304, 4]), kwargs = {})
#   %select_51 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_11 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_62, %select_51), kwargs = {})
#   %view_63 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_66 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_12, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_45 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 0, 3), kwargs = {})
#   %slice_46 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_45, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_21 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_66, %slice_46], -1), kwargs = {})
#   %slice_47 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_63, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_22 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_21, %slice_47], -2), kwargs = {})
#   %view_67 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_22, [98304, 4]), kwargs = {})
#   %select_55 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_12 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_67, %select_55), kwargs = {})
#   %view_68 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [2, 4096, 3, 4, 4]), kwargs = {})
#   %view_71 : Tensor "f64[2, 4096, 3, 3, 3][110592, 27, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_13, [2, 4096, 3, 3, 3]), kwargs = {})
#   %slice_50 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_68, 3, 0, 3), kwargs = {})
#   %slice_51 : Tensor "f64[2, 4096, 3, 3, 1][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_50, 4, 3, 9223372036854775807), kwargs = {})
#   %cat_23 : Tensor "f64[2, 4096, 3, 3, 4][147456, 36, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_71, %slice_51], -1), kwargs = {})
#   %slice_52 : Tensor "f64[2, 4096, 3, 1, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_68, 3, 3, 9223372036854775807), kwargs = {})
#   %cat_24 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_23, %slice_52], -2), kwargs = {})
#   %view_72 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_24, [98304, 4]), kwargs = {})
#   %select_59 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 7), kwargs = {})
#   %mm_13 : Tensor "f64[98304, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_72, %select_59), kwargs = {})
#   %view_73 : Tensor "f64[2, 4096, 3, 4, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [2, 4096, 3, 4, 4]), kwargs = {})
#   %slice_53 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_73, 3, 0, 3), kwargs = {})
#   %select_60 : Tensor "f64[2, 4096, 3, 3][196608, 48, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_53, 4, 3), kwargs = {})
#   %slice_54 : Tensor "f64[2, 4096, 3, 3, 4][196608, 48, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_73, 3, 0, 3), kwargs = {})
#   %select_61 : Tensor "f64[2, 4096, 3, 3][196608, 48, 16, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_54, 4, 0), kwargs = {})
#   %mul_36 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_61, 0.11), kwargs = {})
#   %add_26 : Tensor "f64[2, 4096, 3, 3][36864, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_60, %mul_36), kwargs = {})
#   %slice_55 : Tensor "f64[2, 4096, 3, 2][36864, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_26, 3, 0, 2), kwargs = {})
#   %select_62 : Tensor "f64[4096, 3, 2][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_55, 0, 0), kwargs = {})
#   %select_63 : Tensor "f64[4096, 3, 2][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%slice_55, 0, 1), kwargs = {})
#   %sub_17 : Tensor "f64[4096, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_62, %select_63), kwargs = {})
#   %sub_16 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max, %clamp_max_1), kwargs = {})
#   %diagonal : Tensor "f64[4096, 3][9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%sub_16, 0, -2, -1), kwargs = {})
#   %clamp_min_3 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%diagonal, 1e-12), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[4096, 3, 1][3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 2), kwargs = {})
#   %div_1 : Tensor "f64[4096, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_17, %unsqueeze_43), kwargs = {})
#   %full_default_6 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_4 : Tensor "f64[4096, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_42, %div_1, %full_default_6), kwargs = {})
#   return %where_4
triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16 = async_compile.triton('triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 466944}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex // 2
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 3)
    x2 = xindex // 6
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp10 = tl.load(in_ptr0 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp11 = tl.load(in_ptr1 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp14 = tl.load(in_ptr2 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp22 = tl.load(in_ptr3 + (3 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr3 + (4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr3 + (196611 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr3 + (196608 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (4*x1 + 9*x2), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (4*x1 + 9*x2), None, eviction_policy='evict_last')
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp6 = tmp3 & tmp5
    tmp7 = tmp6 == 0
    tmp8 = tmp7.to(tl.int64)
    tmp9 = (tmp8 != 0)
    tmp12 = tmp11 == 0
    tmp13 = tmp10 & tmp12
    tmp15 = tmp14 == 0
    tmp16 = tmp13 & tmp15
    tmp17 = tmp16 == 0
    tmp18 = tmp17.to(tl.int64)
    tmp19 = (tmp18 != 0)
    tmp20 = tmp9 | tmp19
    tmp21 = tmp20 == 0
    tmp24 = tl.full([1], 0.11, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp29 = tmp28 * tmp24
    tmp30 = tmp27 + tmp29
    tmp31 = tmp26 - tmp30
    tmp34 = tmp32 - tmp33
    tmp35 = tl.full([1], 1e-12, tl.float64)
    tmp36 = tl.maximum(tmp34, tmp35, tl.PropagateNan.ALL)
    tmp37 = (tmp31 / tmp36)
    tmp38 = tl.full([1], 0.0, tl.float64)
    tmp39 = tl.where(tmp21, tmp37, tmp38)
    tl.store(out_ptr0 + (x4), tmp39, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/57/c57nuaht4wsvdkpbga47hhmkwhocdh7sek6qodkvqqtus3z7b6gc.py
# Topologically Sorted Source Nodes: [t_2, getitem_1], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_1 => select_1
#   t_2 => mm, view_3
# Graph fragment:
#   %bmm : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   return %mm
triton_poi_fused_mm_select_view_17 = async_compile.triton('triton_poi_fused_mm_select_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_17(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kc/ckcwykchjtzyrg4mk5xhs6snmdi3pri6ik2o4ihletc6g34bvlg5.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3], Original ATen: [aten.view, aten.select, aten.mm]
# Source node to ATen node mapping:
#   getitem_1 => select_1
#   getitem_2 => select_2
#   t_2 => mm, view_3
#   t_3 => mm_1
# Graph fragment:
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   return %mm_1
triton_poi_fused_mm_select_view_18 = async_compile.triton('triton_poi_fused_mm_select_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mm_select_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_select_view_18(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/cp/ccp4cyyyo2ujqjepo5b6qiw2uu4zx6ghy4h33l6tg5wquylcvpxt.py
# Topologically Sorted Source Nodes: [angle, co, mul, sub, getitem_4, mul_1, add, si, getitem_5, mul_2, rot, angle_1, co_1, mul_3, sub_1, getitem_11, mul_4, add_2, si_1, getitem_12, mul_5, rot_1, angle_2, co_2, mul_6, sub_2, getitem_18, mul_7, add_4, si_2, getitem_19, mul_8, rot_2, angle_3, co_3, mul_9, sub_3, getitem_25, mul_10, add_6, si_3, getitem_26, mul_11, rot_3, angle_4, co_4, mul_12, sub_4, getitem_32, mul_13, add_8, si_4, getitem_33, mul_14, rot_4], Original ATen: [aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
# Source node to ATen node mapping:
#   add => add
#   add_2 => add_2
#   add_4 => add_4
#   add_6 => add_6
#   add_8 => add_8
#   angle => select_3, unsqueeze, unsqueeze_1
#   angle_1 => select_7, unsqueeze_2, unsqueeze_3
#   angle_2 => select_11, unsqueeze_4, unsqueeze_5
#   angle_3 => select_15, unsqueeze_6, unsqueeze_7
#   angle_4 => select_19, unsqueeze_8, unsqueeze_9
#   co => cos
#   co_1 => cos_1
#   co_2 => cos_2
#   co_3 => cos_3
#   co_4 => cos_4
#   getitem_11 => select_8
#   getitem_12 => select_9
#   getitem_18 => select_12
#   getitem_19 => select_13
#   getitem_25 => select_16
#   getitem_26 => select_17
#   getitem_32 => select_20
#   getitem_33 => select_21
#   getitem_4 => select_4
#   getitem_5 => select_5
#   mul => mul
#   mul_1 => mul_1
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_2 => mul_2
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   mul_9 => mul_9
#   rot => add_1
#   rot_1 => add_3
#   rot_2 => add_5
#   rot_3 => add_7
#   rot_4 => add_9
#   si => sin
#   si_1 => sin_1
#   si_2 => sin_2
#   si_3 => sin_3
#   si_4 => sin_4
#   sub => sub
#   sub_1 => sub_1
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sub_4 => sub_4
# Graph fragment:
#   %arg1_1 : Tensor "f64[4096, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f64[8, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %select_3 : Tensor "f64[4096][5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %unsqueeze : Tensor "f64[4096, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[4096, 1, 1][5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %cos : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_1,), kwargs = {})
#   %mul : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos, %arg2_1), kwargs = {})
#   %sub : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos), kwargs = {})
#   %select_4 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 2), kwargs = {})
#   %mul_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %select_4), kwargs = {})
#   %add : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %mul_1), kwargs = {})
#   %sin : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_1,), kwargs = {})
#   %select_5 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 2), kwargs = {})
#   %mul_2 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %select_5), kwargs = {})
#   %add_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_2), kwargs = {})
#   %select_7 : Tensor "f64[4096][5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[4096, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[4096, 1, 1][5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_3,), kwargs = {})
#   %mul_3 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %arg2_1), kwargs = {})
#   %sub_1 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_1), kwargs = {})
#   %select_8 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 3), kwargs = {})
#   %mul_4 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %select_8), kwargs = {})
#   %add_2 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %mul_4), kwargs = {})
#   %sin_1 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_3,), kwargs = {})
#   %select_9 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 3), kwargs = {})
#   %mul_5 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_1, %select_9), kwargs = {})
#   %add_3 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_2, %mul_5), kwargs = {})
#   %select_11 : Tensor "f64[4096][5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 2), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[4096, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_11, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[4096, 1, 1][5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %cos_2 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_5,), kwargs = {})
#   %mul_6 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %arg2_1), kwargs = {})
#   %sub_2 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_2), kwargs = {})
#   %select_12 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 4), kwargs = {})
#   %mul_7 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %select_12), kwargs = {})
#   %add_4 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %sin_2 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_5,), kwargs = {})
#   %select_13 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 4), kwargs = {})
#   %mul_8 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %select_13), kwargs = {})
#   %add_5 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %mul_8), kwargs = {})
#   %select_15 : Tensor "f64[4096][5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 3), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[4096, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_15, 1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[4096, 1, 1][5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 2), kwargs = {})
#   %cos_3 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_7,), kwargs = {})
#   %mul_9 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %arg2_1), kwargs = {})
#   %sub_3 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_3), kwargs = {})
#   %select_16 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 5), kwargs = {})
#   %mul_10 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %select_16), kwargs = {})
#   %add_6 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %sin_3 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_7,), kwargs = {})
#   %select_17 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 5), kwargs = {})
#   %mul_11 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %select_17), kwargs = {})
#   %add_7 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %mul_11), kwargs = {})
#   %select_19 : Tensor "f64[4096][5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 4), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[4096, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_19, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[4096, 1, 1][5, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, 2), kwargs = {})
#   %cos_4 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_9,), kwargs = {})
#   %mul_12 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_4, %arg2_1), kwargs = {})
#   %sub_4 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos_4), kwargs = {})
#   %select_20 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg4_1, 0, 6), kwargs = {})
#   %mul_13 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %select_20), kwargs = {})
#   %add_8 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %mul_13), kwargs = {})
#   %sin_4 : Tensor "f64[4096, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_9,), kwargs = {})
#   %select_21 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg5_1, 0, 6), kwargs = {})
#   %mul_14 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %select_21), kwargs = {})
#   %add_9 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_8, %mul_14), kwargs = {})
#   return %expand_4,%expand_6,%expand_8,%expand_10,%expand_12
triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19 = async_compile.triton('triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2949912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 9
    x0 = (xindex % 9)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (18 + x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (18 + x0), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (1 + 5*x1), None, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr2 + (27 + x0), None, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (27 + x0), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (2 + 5*x1), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (36 + x0), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr3 + (36 + x0), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr0 + (3 + 5*x1), None, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr2 + (45 + x0), None, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr3 + (45 + x0), None, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr0 + (4 + 5*x1), None, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr2 + (54 + x0), None, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr3 + (54 + x0), None, eviction_policy='evict_last')
    tmp1 = libdevice.cos(tmp0)
    tmp3 = tmp1 * tmp2
    tmp4 = tl.full([1], 1.0, tl.float64)
    tmp5 = tmp4 - tmp1
    tmp7 = tmp5 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = libdevice.sin(tmp0)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 + tmp11
    tmp14 = libdevice.cos(tmp13)
    tmp15 = tmp14 * tmp2
    tmp16 = tmp4 - tmp14
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = libdevice.sin(tmp13)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 + tmp22
    tmp25 = libdevice.cos(tmp24)
    tmp26 = tmp25 * tmp2
    tmp27 = tmp4 - tmp25
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tmp31 = libdevice.sin(tmp24)
    tmp33 = tmp31 * tmp32
    tmp34 = tmp30 + tmp33
    tmp36 = libdevice.cos(tmp35)
    tmp37 = tmp36 * tmp2
    tmp38 = tmp4 - tmp36
    tmp40 = tmp38 * tmp39
    tmp41 = tmp37 + tmp40
    tmp42 = libdevice.sin(tmp35)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp41 + tmp44
    tmp47 = libdevice.cos(tmp46)
    tmp48 = tmp47 * tmp2
    tmp49 = tmp4 - tmp47
    tmp51 = tmp49 * tmp50
    tmp52 = tmp48 + tmp51
    tmp53 = libdevice.sin(tmp46)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp52 + tmp55
    tl.store(out_ptr0 + (x2), tmp12, None)
    tl.store(out_ptr1 + (x2), tmp23, None)
    tl.store(out_ptr2 + (x2), tmp34, None)
    tl.store(out_ptr3 + (x2), tmp45, None)
    tl.store(out_ptr4 + (x2), tmp56, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7d/c7dcepizd6duz54yofesmr2ul2nmzxr3ojvsos7dayrlkcdkrpu3.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   getitem_1 => select_1
#   getitem_2 => select_2
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
# Graph fragment:
#   %bmm_1 : Tensor "f64[4096, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   return %cat_1
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1867776}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sk/csks6kl37mthdlcwb5vimlwcvbztlq352cgie2p5wfetr74dqmbr.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   getitem_1 => select_1
#   getitem_2 => select_2
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10
# Graph fragment:
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   return %mm_2
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_21 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_21(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/c5/cc5xi6kqq7t6bpvc2skgywjunu3v7gg5g4lltfasktbcm72ji4yy.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   cat_2 => cat_2
#   getitem_1 => select_1
#   getitem_14 => slice_8, slice_9
#   getitem_15 => slice_10
#   getitem_16 => select_10
#   getitem_2 => select_2
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10, view_11
#   t_6 => cat_3
#   t_7 => mm_3, view_15
# Graph fragment:
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   %view_11 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4096, 4, 4]), kwargs = {})
#   %slice_8 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 0, 3), kwargs = {})
#   %slice_9 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_8, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_2, %slice_9], -1), kwargs = {})
#   %slice_10 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_2, %slice_10], -2), kwargs = {})
#   %view_15 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16384, 4]), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_15, %select_10), kwargs = {})
#   return %mm_3
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_22 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_22(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/t6/ct6sr5v2oahptradgkfcq4q37vkz74apsf4nxxdezphhrrpijlyr.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   cat_2 => cat_2
#   cat_4 => cat_4
#   getitem_1 => select_1
#   getitem_14 => slice_8, slice_9
#   getitem_15 => slice_10
#   getitem_16 => select_10
#   getitem_2 => select_2
#   getitem_21 => slice_13, slice_14
#   getitem_22 => slice_15
#   getitem_23 => select_14
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10, view_11
#   t_6 => cat_3
#   t_7 => mm_3, view_15, view_16
#   t_8 => cat_5
#   t_9 => mm_4, view_20
# Graph fragment:
#   %cat_5 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   %view_11 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4096, 4, 4]), kwargs = {})
#   %slice_8 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 0, 3), kwargs = {})
#   %slice_9 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_8, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_2, %slice_9], -1), kwargs = {})
#   %slice_10 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_2, %slice_10], -2), kwargs = {})
#   %view_15 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16384, 4]), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_15, %select_10), kwargs = {})
#   %view_16 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4096, 4, 4]), kwargs = {})
#   %slice_13 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 0, 3), kwargs = {})
#   %slice_14 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_13, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_3, %slice_14], -1), kwargs = {})
#   %slice_15 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_15], -2), kwargs = {})
#   %view_20 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [16384, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_20, %select_14), kwargs = {})
#   return %mm_4
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_23 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_23(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pb/cpbblyz3fpn2vfll5bqjo4p462nj33ko2rwfn3ivulamh56uftm3.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   cat_2 => cat_2
#   cat_4 => cat_4
#   cat_6 => cat_6
#   getitem_1 => select_1
#   getitem_14 => slice_8, slice_9
#   getitem_15 => slice_10
#   getitem_16 => select_10
#   getitem_2 => select_2
#   getitem_21 => slice_13, slice_14
#   getitem_22 => slice_15
#   getitem_23 => select_14
#   getitem_28 => slice_18, slice_19
#   getitem_29 => slice_20
#   getitem_30 => select_18
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   t_10 => cat_7
#   t_11 => mm_5, view_25
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10, view_11
#   t_6 => cat_3
#   t_7 => mm_3, view_15, view_16
#   t_8 => cat_5
#   t_9 => mm_4, view_20, view_21
# Graph fragment:
#   %cat_7 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   %view_11 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4096, 4, 4]), kwargs = {})
#   %slice_8 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 0, 3), kwargs = {})
#   %slice_9 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_8, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_2, %slice_9], -1), kwargs = {})
#   %slice_10 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_2, %slice_10], -2), kwargs = {})
#   %view_15 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16384, 4]), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_15, %select_10), kwargs = {})
#   %view_16 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4096, 4, 4]), kwargs = {})
#   %slice_13 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 0, 3), kwargs = {})
#   %slice_14 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_13, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_3, %slice_14], -1), kwargs = {})
#   %slice_15 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_15], -2), kwargs = {})
#   %view_20 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [16384, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_20, %select_14), kwargs = {})
#   %view_21 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [4096, 4, 4]), kwargs = {})
#   %slice_18 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 0, 3), kwargs = {})
#   %slice_19 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_18, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_4, %slice_19], -1), kwargs = {})
#   %slice_20 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_20], -2), kwargs = {})
#   %view_25 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16384, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_25, %select_18), kwargs = {})
#   return %mm_5
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_24 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_24(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/h3/ch3slicdvuif537q7k53iwgkmweklqgixnunjqttqrvbdyr7754k.py
# Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_35, cat_8, getitem_36, t_12, t_13, getitem_37], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   cat_2 => cat_2
#   cat_4 => cat_4
#   cat_6 => cat_6
#   cat_8 => cat_8
#   getitem_1 => select_1
#   getitem_14 => slice_8, slice_9
#   getitem_15 => slice_10
#   getitem_16 => select_10
#   getitem_2 => select_2
#   getitem_21 => slice_13, slice_14
#   getitem_22 => slice_15
#   getitem_23 => select_14
#   getitem_28 => slice_18, slice_19
#   getitem_29 => slice_20
#   getitem_30 => select_18
#   getitem_35 => slice_23, slice_24
#   getitem_36 => slice_25
#   getitem_37 => select_22
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   t_10 => cat_7
#   t_11 => mm_5, view_25, view_26
#   t_12 => cat_9
#   t_13 => mm_6, view_30
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10, view_11
#   t_6 => cat_3
#   t_7 => mm_3, view_15, view_16
#   t_8 => cat_5
#   t_9 => mm_4, view_20, view_21
# Graph fragment:
#   %cat_9 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %arg3_1 : Tensor "f64[8, 4, 4][16, 4, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   %view_11 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4096, 4, 4]), kwargs = {})
#   %slice_8 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 0, 3), kwargs = {})
#   %slice_9 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_8, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_2, %slice_9], -1), kwargs = {})
#   %slice_10 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_2, %slice_10], -2), kwargs = {})
#   %view_15 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16384, 4]), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_15, %select_10), kwargs = {})
#   %view_16 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4096, 4, 4]), kwargs = {})
#   %slice_13 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 0, 3), kwargs = {})
#   %slice_14 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_13, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_3, %slice_14], -1), kwargs = {})
#   %slice_15 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_15], -2), kwargs = {})
#   %view_20 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [16384, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_20, %select_14), kwargs = {})
#   %view_21 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [4096, 4, 4]), kwargs = {})
#   %slice_18 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 0, 3), kwargs = {})
#   %slice_19 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_18, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_4, %slice_19], -1), kwargs = {})
#   %slice_20 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_20], -2), kwargs = {})
#   %view_25 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16384, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_25, %select_18), kwargs = {})
#   %view_26 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [4096, 4, 4]), kwargs = {})
#   %slice_23 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_26, 1, 0, 3), kwargs = {})
#   %slice_24 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_23, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_5, %slice_24], -1), kwargs = {})
#   %slice_25 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_26, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_25], -2), kwargs = {})
#   %view_30 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [16384, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_30, %select_22), kwargs = {})
#   return %mm_6
triton_poi_fused__unsafe_view_cat_mm_select_slice_view_25 = async_compile.triton('triton_poi_fused__unsafe_view_cat_mm_select_slice_view_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_mm_select_slice_view_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_mm_select_slice_view_25(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kp/ckprkp5ha6sfuqqcn6qcpdlozfgxqzhqvpqrv2fhshngevnxoq4c.py
# Topologically Sorted Source Nodes: [getitem_100, unbind_1, jac, unbind_2, square_1, sum_3, yy, t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_35, cat_8, getitem_36, t_12, t_13, getitem_37, getitem_40, getitem_41, yaw, c_1, mul_34, s_1, mul_35, sub_18, dx, mul_42, mul_40, cross, mul_37, mul_38, add_27, dy, mul_43, sub_20, square, sum_2, xx, mul_41, square_2, det, u, mul_44, mul_45, sub_21, v], Original ATen: [aten.slice, aten.unbind, aten.transpose, aten.pow, aten.sum, aten.add, aten.view, aten.select, aten.mm, aten._unsafe_view, aten.cat, aten.atan2, aten.cos, aten.mul, aten.sin, aten.sub, aten.div]
# Source node to ATen node mapping:
#   add_27 => add_27
#   c_1 => cos_12
#   cat => cat
#   cat_2 => cat_2
#   cat_4 => cat_4
#   cat_6 => cat_6
#   cat_8 => cat_8
#   cross => sum_5
#   det => sub_19
#   dx => mul_39
#   dy => mul_42
#   getitem_1 => select_1
#   getitem_100 => slice_56
#   getitem_14 => slice_8, slice_9
#   getitem_15 => slice_10
#   getitem_16 => select_10
#   getitem_2 => select_2
#   getitem_21 => slice_13, slice_14
#   getitem_22 => slice_15
#   getitem_23 => select_14
#   getitem_28 => slice_18, slice_19
#   getitem_29 => slice_20
#   getitem_30 => select_18
#   getitem_35 => slice_23, slice_24
#   getitem_36 => slice_25
#   getitem_37 => select_22
#   getitem_40 => select_25, select_26
#   getitem_41 => select_27, select_28
#   getitem_7 => slice_3, slice_4
#   getitem_8 => slice_5
#   getitem_9 => select_6
#   jac => permute_9
#   mul_34 => mul_37
#   mul_35 => mul_38
#   mul_37 => mul_40
#   mul_38 => mul_41
#   mul_40 => mul_43
#   mul_41 => mul_44
#   mul_42 => mul_45
#   mul_43 => mul_46
#   mul_44 => mul_47
#   mul_45 => mul_48
#   s_1 => sin_12
#   square => pow_1
#   square_1 => pow_2
#   square_2 => pow_3
#   sub_18 => sub_18
#   sub_20 => sub_20
#   sub_21 => sub_21
#   sum_2 => sum_3
#   sum_3 => sum_4
#   t_10 => cat_7
#   t_11 => mm_5, view_25, view_26
#   t_12 => cat_9
#   t_13 => mm_6, view_30, view_31
#   t_2 => mm, view_3
#   t_3 => mm_1, view_6
#   t_4 => cat_1
#   t_5 => mm_2, view_10, view_11
#   t_6 => cat_3
#   t_7 => mm_3, view_15, view_16
#   t_8 => cat_5
#   t_9 => mm_4, view_20, view_21
#   u => div_2
#   unbind_1 => unbind_1
#   unbind_2 => unbind_2
#   v => div_3
#   xx => add_28
#   yaw => atan2
#   yy => add_29
# Graph fragment:
#   %where_4 : Tensor "f64[4096, 3, 2][6, 2, 1]cuda:0" = PlaceHolder[target=where_4]
#   %sum_5 : Tensor "f64[4096][1]cuda:0" = PlaceHolder[target=sum_5]
#   %mm_6 : Tensor "f64[16384, 4][4, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %arg14_1 : Tensor "f64[4096, 4][4, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %sub_19 : Tensor "f64[4096][1]cuda:0" = PlaceHolder[target=sub_19]
#   %slice_56 : Tensor "f64[4096, 2][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg14_1, 1, 2, 4), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%slice_56, -1), kwargs = {})
#   %permute_9 : Tensor "f64[4096, 2, 3][6, 1, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%where_4, [0, 2, 1]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_9, -2), kwargs = {})
#   %pow_2 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_6, 2), kwargs = {})
#   %sum_4 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_2, [-1]), kwargs = {})
#   %add_29 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, 0.002025), kwargs = {})
#   %view_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16384, 4]), kwargs = {})
#   %select_1 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 1), kwargs = {})
#   %mm : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_3, %select_1), kwargs = {})
#   %select_2 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 2), kwargs = {})
#   %mm_1 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%mm, %select_2), kwargs = {})
#   %view_6 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4096, 4, 4]), kwargs = {})
#   %slice_3 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 0, 3), kwargs = {})
#   %slice_4 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 3, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_1, %slice_4], -1), kwargs = {})
#   %slice_5 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_6, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %slice_5], -2), kwargs = {})
#   %view_10 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [16384, 4]), kwargs = {})
#   %select_6 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 3), kwargs = {})
#   %mm_2 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_10, %select_6), kwargs = {})
#   %view_11 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4096, 4, 4]), kwargs = {})
#   %slice_8 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 0, 3), kwargs = {})
#   %slice_9 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_8, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_2, %slice_9], -1), kwargs = {})
#   %slice_10 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_11, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_2, %slice_10], -2), kwargs = {})
#   %view_15 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16384, 4]), kwargs = {})
#   %select_10 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 4), kwargs = {})
#   %mm_3 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_15, %select_10), kwargs = {})
#   %view_16 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4096, 4, 4]), kwargs = {})
#   %slice_13 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 0, 3), kwargs = {})
#   %slice_14 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_13, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_3, %slice_14], -1), kwargs = {})
#   %slice_15 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_16, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_5 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %slice_15], -2), kwargs = {})
#   %view_20 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [16384, 4]), kwargs = {})
#   %select_14 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 5), kwargs = {})
#   %mm_4 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_20, %select_14), kwargs = {})
#   %view_21 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [4096, 4, 4]), kwargs = {})
#   %slice_18 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 0, 3), kwargs = {})
#   %slice_19 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_18, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_4, %slice_19], -1), kwargs = {})
#   %slice_20 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_21, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_6, %slice_20], -2), kwargs = {})
#   %view_25 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16384, 4]), kwargs = {})
#   %select_18 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 6), kwargs = {})
#   %mm_5 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_25, %select_18), kwargs = {})
#   %view_26 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [4096, 4, 4]), kwargs = {})
#   %slice_23 : Tensor "f64[4096, 3, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_26, 1, 0, 3), kwargs = {})
#   %slice_24 : Tensor "f64[4096, 3, 1][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_23, 2, 3, 9223372036854775807), kwargs = {})
#   %cat_8 : Tensor "f64[4096, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%bmm_5, %slice_24], -1), kwargs = {})
#   %slice_25 : Tensor "f64[4096, 1, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_26, 1, 3, 9223372036854775807), kwargs = {})
#   %cat_9 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_8, %slice_25], -2), kwargs = {})
#   %view_30 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [16384, 4]), kwargs = {})
#   %select_22 : Tensor "f64[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 0, 7), kwargs = {})
#   %mm_6 : Tensor "f64[16384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_30, %select_22), kwargs = {})
#   %view_31 : Tensor "f64[4096, 4, 4][16, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [4096, 4, 4]), kwargs = {})
#   %select_25 : Tensor "f64[4096, 4][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_31, 1, 1), kwargs = {})
#   %select_26 : Tensor "f64[4096][16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_25, 1, 0), kwargs = {})
#   %select_27 : Tensor "f64[4096, 4][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_31, 1, 0), kwargs = {})
#   %select_28 : Tensor "f64[4096][16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_27, 1, 0), kwargs = {})
#   %atan2 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%select_26, %select_28), kwargs = {})
#   %cos_12 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%atan2,), kwargs = {})
#   %mul_37 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_12, %getitem_3), kwargs = {})
#   %sin_12 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%atan2,), kwargs = {})
#   %mul_38 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_12, %getitem_4), kwargs = {})
#   %sub_18 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_37, %mul_38), kwargs = {})
#   %mul_39 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, 0.04), kwargs = {})
#   %mul_45 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %mul_39), kwargs = {})
#   %mul_43 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_5, %getitem_6), kwargs = {})
#   %sum_5 : Tensor "f64[4096][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_43, [-1]), kwargs = {})
#   %mul_40 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_12, %getitem_3), kwargs = {})
#   %mul_41 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_12, %getitem_4), kwargs = {})
#   %add_27 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_40, %mul_41), kwargs = {})
#   %mul_42 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 0.04), kwargs = {})
#   %mul_46 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_5, %mul_42), kwargs = {})
#   %sub_20 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_45, %mul_46), kwargs = {})
#   %pow_1 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_5, 2), kwargs = {})
#   %sum_3 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %add_28 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_3, 0.002025), kwargs = {})
#   %mul_44 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_28, %add_29), kwargs = {})
#   %pow_3 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_5, 2), kwargs = {})
#   %sub_19 : Tensor "f64[4096][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_44, %pow_3), kwargs = {})
#   %div_2 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_20, %sub_19), kwargs = {})
#   %mul_47 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_28, %mul_42), kwargs = {})
#   %mul_48 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_5, %mul_39), kwargs = {})
#   %sub_21 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_47, %mul_48), kwargs = {})
#   %div_3 : Tensor "f64[4096][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_21, %sub_19), kwargs = {})
#   return %sum_5,%sub_19,%div_2,%div_3
triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26 = async_compile.triton('triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 131072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26(in_ptr0, in_ptr1, in_ptr2, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (6*x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 6*x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (2 + 6*x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (3 + 6*x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (4 + 6*x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (5 + 6*x0), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr1 + (4 + 16*x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (16*x0), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr2 + (2 + 4*x0), None, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (3 + 4*x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp11 = tmp0 * tmp0
    tmp12 = tmp3 * tmp3
    tmp13 = tmp11 + tmp12
    tmp14 = tmp7 * tmp7
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full([1], 0.002025, tl.float64)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp1 * tmp1
    tmp19 = tmp4 * tmp4
    tmp20 = tmp18 + tmp19
    tmp21 = tmp8 * tmp8
    tmp22 = tmp20 + tmp21
    tmp23 = tmp22 + tmp16
    tmp24 = tmp17 * tmp23
    tmp25 = tmp10 * tmp10
    tmp26 = tmp24 - tmp25
    tmp29 = libdevice.atan2(tmp27, tmp28)
    tmp30 = libdevice.cos(tmp29)
    tmp32 = tmp30 * tmp31
    tmp33 = libdevice.sin(tmp29)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 - tmp35
    tmp37 = tl.full([1], 0.04, tl.float64)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp23 * tmp38
    tmp40 = tmp33 * tmp31
    tmp41 = tmp30 * tmp34
    tmp42 = tmp40 + tmp41
    tmp43 = tmp42 * tmp37
    tmp44 = tmp10 * tmp43
    tmp45 = tmp39 - tmp44
    tmp46 = (tmp45 / tmp26)
    tmp47 = tmp17 * tmp43
    tmp48 = tmp10 * tmp38
    tmp49 = tmp47 - tmp48
    tmp50 = (tmp49 / tmp26)
    tl.store(out_ptr2 + (x0), tmp46, None)
    tl.store(out_ptr3 + (x0), tmp50, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5b/c5bgxpzidc6gstdft3ubt2eixlieeig4jocqxgqqh4jjcgqzzdzi.py
# Topologically Sorted Source Nodes: [jac, unbind_2, getitem_107, getitem_105, mul_46, add_30, getitem_106, mul_47, add_31, target, sub_22, mul_48, sub_23, truediv_4, sub_24, cat_20], Original ATen: [aten.transpose, aten.unbind, aten.slice, aten.unsqueeze, aten.mul, aten.add, aten.clamp, aten.sub, aten.div, aten.cat]
# Source node to ATen node mapping:
#   add_30 => add_30
#   add_31 => add_31
#   cat_20 => cat_25
#   getitem_105 => unsqueeze_44
#   getitem_106 => unsqueeze_45
#   getitem_107 => slice_57
#   jac => permute_9
#   mul_46 => mul_49
#   mul_47 => mul_50
#   mul_48 => mul_51
#   sub_22 => sub_22
#   sub_23 => sub_23
#   sub_24 => sub_24
#   target => clamp_max_3, clamp_min_4
#   truediv_4 => div_4
#   unbind_2 => unbind_2
# Graph fragment:
#   %arg14_1 : Tensor "f64[4096, 4][4, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg7_1 : Tensor "f64[4096, 3][3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %where_4 : Tensor "f64[4096, 3, 2][6, 2, 1]cuda:0" = PlaceHolder[target=where_4]
#   %div_2 : Tensor "f64[4096][1]cuda:0" = PlaceHolder[target=div_2]
#   %div_3 : Tensor "f64[4096][1]cuda:0" = PlaceHolder[target=div_3]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %permute_9 : Tensor "f64[4096, 2, 3][6, 1, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%where_4, [0, 2, 1]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_9, -2), kwargs = {})
#   %slice_57 : Tensor "f64[4096, 2][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg14_1, 1, 0, 2), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[4096, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %mul_49 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_5, %unsqueeze_44), kwargs = {})
#   %add_30 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg7_1, %mul_49), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[4096, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_3, 1), kwargs = {})
#   %mul_50 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_6, %unsqueeze_45), kwargs = {})
#   %add_31 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_30, %mul_50), kwargs = {})
#   %clamp_min_4 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%add_31, %arg8_1), kwargs = {})
#   %clamp_max_3 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_4, %arg9_1), kwargs = {})
#   %sub_22 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_3, %arg8_1), kwargs = {})
#   %mul_51 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, 2), kwargs = {})
#   %sub_23 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, %arg8_1), kwargs = {})
#   %div_4 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_51, %sub_23), kwargs = {})
#   %sub_24 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_4, 1), kwargs = {})
#   %cat_25 : Tensor "f64[4096, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_57, %sub_24], -1), kwargs = {})
#   return %cat_25
triton_poi_fused_add_cat_clamp_div_mul_slice_sub_transpose_unbind_unsqueeze_27 = async_compile.triton('triton_poi_fused_add_cat_clamp_div_mul_slice_sub_transpose_unbind_unsqueeze_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_div_mul_slice_sub_transpose_unbind_unsqueeze_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 622640}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_div_mul_slice_sub_transpose_unbind_unsqueeze_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 20480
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
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (4*x1 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 5, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (3*x1 + ((-2) + x0)), tmp8, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (2*((-2) + x0) + 6*x1), tmp8, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (x1), tmp8, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp11 + tmp14
    tmp16 = tl.load(in_ptr2 + (1 + 2*((-2) + x0) + 6*x1), tmp8, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.load(in_ptr4 + (x1), tmp8, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = tl.load(in_ptr5 + ((-2) + x0), tmp8, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.maximum(tmp19, tmp20, tl.PropagateNan.ALL)
    tmp22 = tl.load(in_ptr6 + ((-2) + x0), tmp8, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.minimum(tmp21, tmp22, tl.PropagateNan.ALL)
    tmp24 = tmp23 - tmp20
    tmp25 = tl.full([1], 2.0, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp22 - tmp20
    tmp28 = (tmp26 / tmp27)
    tmp29 = tl.full([1], 1.0, tl.float64)
    tmp30 = tmp28 - tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp8, tmp30, tmp31)
    tmp33 = tl.where(tmp6, tmp7, tmp32)
    tl.store(out_ptr0 + (x2), tmp33, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xd/cxdudidtrkkhf3an4g4dpipjel25v5vatlur74r6hk274eathaj6.py
# Topologically Sorted Source Nodes: [joint, add_32, sub_25, mul_49, truediv_5, add_33], Original ATen: [aten.slice, aten.add, aten.sub, aten.mul, aten.div]
# Source node to ATen node mapping:
#   add_32 => add_32
#   add_33 => add_33
#   joint => slice_58
#   mul_49 => mul_52
#   sub_25 => sub_25
#   truediv_5 => div_5
# Graph fragment:
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_25 : Tensor "f64[4096, 5][5, 1]cuda:0" = PlaceHolder[target=cat_25]
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %slice_58 : Tensor "f64[4096, 3][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 2, 9223372036854775807), kwargs = {})
#   %add_32 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_58, 1.0), kwargs = {})
#   %sub_25 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, %arg8_1), kwargs = {})
#   %mul_52 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_32, %sub_25), kwargs = {})
#   %div_5 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_52, 2.0), kwargs = {})
#   %add_33 : Tensor "f64[4096, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, %div_5), kwargs = {})
#   return %add_33
triton_poi_fused_add_div_mul_slice_sub_28 = async_compile.triton('triton_poi_fused_add_div_mul_slice_sub_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_mul_slice_sub_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 294960}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_slice_sub_28(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2 + x0 + 5*x1), None)
    tmp4 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 + tmp2
    tmp5 = tmp4 - tmp0
    tmp6 = tmp3 * tmp5
    tmp7 = tl.full([1], 0.5, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp0 + tmp8
    tl.store(out_ptr0 + (x2), tmp9, None)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1 = args
        args.clear()
        assert_size_stride_grouped((arg7_1, arg6_1, arg8_1, arg9_1), ((4096, 3), (3, 3), (3, ), (3, )), ((3, 1), (3, 1), (1, ), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg7_1 = copy_if_misaligned(arg7_1)
            buf2 = empty_strided_cuda((8192, 3, 3), (9, 3, 1), torch.float64)
            buf0 = reinterpret_tensor(buf2, (4096, 3, 3), (9, 3, 1), 0)  # alias
            buf1 = reinterpret_tensor(buf2, (4096, 3, 3), (9, 3, 1), 36864)  # alias
            # Topologically Sorted Source Nodes: [getitem_42, mul_16, add_11, hi, getitem_43, mul_17, sub_5, lo], Original ATen: [aten.unsqueeze, aten.mul, aten.add, aten.clamp, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_mul_sub_unsqueeze_0.run(arg7_1, arg6_1, arg8_1, arg9_1, buf0, buf1, 36864, stream=raw_stream0)
            del arg6_1
            buf3 = empty_strided_cuda((2, 4096, 3, 3), (36864, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, stack, getitem_44, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_1.run(buf2, buf3, 73728, stream=raw_stream0)
            assert_size_stride(arg10_1, (3, 3, 3), (9, 3, 1), 'input')
            buf4 = empty_strided_cuda((24576, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, stack, getitem_44, cos_5, sin_5, einsum], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(reinterpret_tensor(buf3, (24576, 3), (3, 1), 0), reinterpret_tensor(arg10_1, (3, 9), (9, 1), 0), out=buf4)
            del arg10_1
            buf5 = empty_strided_cuda((2, 4096, 3, 3), (36864, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stack, t_14, getitem_45, cos_6, sin_6], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_2.run(buf2, buf5, 73728, stream=raw_stream0)
            buf6 = empty_strided_cuda((24576, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stack, einsum, t_14, getitem_45, cos_6, sin_6], Original ATen: [aten.stack, aten.bmm, aten.view, aten.permute, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf4, (24576, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf5, (24576, 3, 1), (3, 1, 0), 0), out=buf6)
            del buf5
            buf9 = empty_strided_cuda((2, 4096, 3, 2), (24576, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, unbind, sub_6, radius, ratio, phi, clamp_2, angle_5, sub_7, roots, add_12, add_13, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_3.run(buf6, buf9, 49152, stream=raw_stream0)
            assert_size_stride(arg11_1, (3, ), (1, ), 'input')
            buf7 = empty_strided_cuda((2, 4096, 3), (12288, 3, 1), torch.bool)
            buf8 = buf7; del buf7  # reuse
            buf10 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [stack, einsum, unbind, isfinite, all_1, sub_9, ge, all_2, and_, add_14, le_1, all_3, and__1, sub_6, radius, ratio, isfinite_1, and__2, abs_2, le_2, and__3, abs_1, admissible, sum_1, eq, and__4, elbow, ge_1, and__5], Original ATen: [aten.stack, aten.view, aten.permute, aten.unbind, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.add, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_stack_sub_sum_unbind_view_4.run(buf10, buf2, arg8_1, arg9_1, buf6, buf9, buf3, arg11_1, 24576, stream=raw_stream0)
            del arg11_1
            del buf3
            del buf6
            buf11 = empty_strided_cuda((2, 4096, 3, 5), (61440, 15, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stack, abs_1, admissible, getitem_52, q, getitem_53, getitem_49, getitem_50, getitem_51, e, getitem_54], Original ATen: [aten.stack, aten.abs, aten.le, aten.select, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_le_select_stack_where_5.run(buf2, buf9, buf11, 122880, stream=raw_stream0)
            del buf9
            assert_size_stride_grouped((arg12_1, arg13_1), ((5, ), (5, )), ((1, ), (1, )), 'input')
            buf12 = empty_strided_cuda((2, 4096, 3), (12288, 3, 1), torch.bool)
            buf13 = empty_strided_cuda((2, 4096, 3), (12288, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [sub_10, ge_2, all_4, add_15, le_3, all_5], Original ATen: [aten.sub, aten.ge, aten.all, aten.add, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_all_ge_le_sub_6.run(buf11, arg12_1, arg13_1, buf12, buf13, 24576, stream=raw_stream0)
            del arg12_1
            del arg13_1
            assert_size_stride_grouped((arg0_1, arg3_1), ((4, 4), (8, 4, 4)), ((4, 1), (16, 4, 1)), 'input')
            buf14 = empty_strided_cuda((24576, 4, 4), (16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_15, t_16, getitem_55], Original ATen: [aten.expand, aten.view, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg0_1, (24576, 4, 4), (0, 4, 1), 0), reinterpret_tensor(arg3_1, (24576, 4, 4), (0, 4, 1), 0), out=buf14)
            buf15 = empty_strided_cuda((98304, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_7.run(buf14, arg3_1, buf15, 393216, stream=raw_stream0)
            buf16 = reinterpret_tensor(buf14, (98304, 4), (4, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_8.run(buf15, arg3_1, buf16, 393216, stream=raw_stream0)
            del buf15
            assert_size_stride_grouped((arg2_1, arg4_1, arg5_1), ((3, 3), (8, 3, 3), (8, 3, 3)), ((3, 1), (9, 3, 1), (9, 3, 1)), 'input')
            buf17 = reinterpret_tensor(buf4, (2, 4096, 3, 3, 3), (110592, 27, 9, 3, 1), 0); del buf4  # reuse
            buf21 = empty_strided_cuda((2, 4096, 3, 3, 3), (110592, 27, 9, 3, 1), torch.float64)
            buf25 = empty_strided_cuda((2, 4096, 3, 3, 3), (110592, 27, 9, 3, 1), torch.float64)
            buf29 = empty_strided_cuda((2, 4096, 3, 3, 3), (110592, 27, 9, 3, 1), torch.float64)
            buf33 = empty_strided_cuda((2, 4096, 3, 3, 3), (110592, 27, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [nan_to_num, angle_6, co_5, mul_18, sub_11, getitem_59, mul_19, add_16, si_5, getitem_60, mul_20, rot_5, angle_7, co_6, mul_21, sub_12, getitem_66, mul_22, add_18, si_6, getitem_67, mul_23, rot_6, angle_8, co_7, mul_24, sub_13, getitem_73, mul_25, add_20, si_7, getitem_74, mul_26, rot_7, angle_9, co_8, mul_27, sub_14, getitem_80, mul_28, add_22, si_8, getitem_81, mul_29, rot_8, angle_10, co_9, mul_30, sub_15, getitem_87, mul_31, add_24, si_9, getitem_88, mul_32, rot_9], Original ATen: [aten.nan_to_num, aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_9.run(buf11, arg2_1, arg4_1, arg5_1, buf17, buf21, buf25, buf29, buf33, 221184, stream=raw_stream0)
            del buf11
            buf18 = empty_strided_cuda((24576, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, getitem_61, rotation_5, nan_to_num, angle_6, co_5, mul_18, sub_11, getitem_59, mul_19, add_16, si_5, getitem_60, mul_20, rot_5], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.nan_to_num, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (24576, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf17, (24576, 3, 3), (9, 3, 1), 0), out=buf18)
            del buf17
            buf19 = empty_strided_cuda((2, 4096, 3, 4, 4), (196608, 48, 16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10.run(buf18, buf16, buf19, 393216, stream=raw_stream0)
            buf20 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_11.run(buf19, arg3_1, buf20, 393216, stream=raw_stream0)
            buf22 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, nan_to_num, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, getitem_68, rotation_6, angle_7, co_6, mul_21, sub_12, getitem_66, mul_22, add_18, si_6, getitem_67, mul_23, rot_6], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf20, (24576, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf21, (24576, 3, 3), (9, 3, 1), 0), out=buf22)
            del buf21
            buf23 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10.run(buf22, buf20, buf23, 393216, stream=raw_stream0)
            buf24 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_12.run(buf23, arg3_1, buf24, 393216, stream=raw_stream0)
            buf26 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, nan_to_num, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, getitem_75, rotation_7, angle_8, co_7, mul_24, sub_13, getitem_73, mul_25, add_20, si_7, getitem_74, mul_26, rot_7], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (24576, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf25, (24576, 3, 3), (9, 3, 1), 0), out=buf26)
            del buf25
            buf27 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10.run(buf26, buf24, buf27, 393216, stream=raw_stream0)
            buf28 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_13.run(buf27, arg3_1, buf28, 393216, stream=raw_stream0)
            buf30 = buf26; del buf26  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, nan_to_num, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, getitem_82, rotation_8, angle_9, co_8, mul_27, sub_14, getitem_80, mul_28, add_22, si_8, getitem_81, mul_29, rot_8], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf28, (24576, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf29, (24576, 3, 3), (9, 3, 1), 0), out=buf30)
            del buf29
            buf31 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10.run(buf30, buf28, buf31, 393216, stream=raw_stream0)
            buf32 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_14.run(buf31, arg3_1, buf32, 393216, stream=raw_stream0)
            buf34 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, nan_to_num, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, getitem_89, rotation_9, angle_10, co_9, mul_30, sub_15, getitem_87, mul_31, add_24, si_9, getitem_88, mul_32, rot_9], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.nan_to_num, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf32, (24576, 3, 3), (16, 4, 1), 0), reinterpret_tensor(buf33, (24576, 3, 3), (9, 3, 1), 0), out=buf34)
            del buf33
            buf35 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, rotation_9, getitem_90, cat_18, getitem_91, t_27], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_10.run(buf34, buf32, buf35, 393216, stream=raw_stream0)
            del buf34
            buf36 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, rotation_9, getitem_90, cat_18, getitem_91, t_27, t_28, getitem_92], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_15.run(buf35, arg3_1, buf36, 393216, stream=raw_stream0)
            del buf35
            buf37 = empty_strided_cuda((4096, 3, 2), (6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [all_4, and__6, all_5, valid, all_6, getitem_96, t_16, t_17, getitem_56, getitem_57, t_18, rotation_5, getitem_62, cat_10, getitem_63, t_19, t_20, getitem_64, rotation_6, getitem_69, cat_12, getitem_70, t_21, t_22, getitem_71, rotation_7, getitem_76, cat_14, getitem_77, t_23, t_24, getitem_78, rotation_8, getitem_83, cat_16, getitem_84, t_25, t_26, getitem_85, rotation_9, getitem_90, cat_18, getitem_91, t_27, t_28, getitem_92, getitem_93, getitem_94, mul_33, tool_1, xy, getitem_97, getitem_98, sub_17, sub_16, diagonal, span, getitem_99, truediv_1, where_1], Original ATen: [aten.all, aten.bitwise_and, aten.unsqueeze, aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.mul, aten.add, aten.sub, aten.diagonal, aten.clamp_min, aten.div, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16.run(buf10, buf12, buf13, buf36, buf0, buf1, buf37, 24576, stream=raw_stream0)
            del buf0
            del buf1
            del buf10
            del buf12
            del buf13
            del buf2
            del buf36
            buf38 = empty_strided_cuda((4096, 4, 4), (16, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t, getitem, t_1], Original ATen: [aten.expand, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg0_1, (4096, 4, 4), (0, 4, 1), 0), reinterpret_tensor(arg3_1, (4096, 4, 4), (0, 4, 1), 0), out=buf38)
            del arg0_1
            buf39 = empty_strided_cuda((16384, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, getitem_1], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_17.run(buf38, arg3_1, buf39, 65536, stream=raw_stream0)
            buf40 = reinterpret_tensor(buf38, (16384, 4), (4, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3], Original ATen: [aten.view, aten.select, aten.mm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mm_select_view_18.run(buf39, arg3_1, buf40, 65536, stream=raw_stream0)
            assert_size_stride(arg1_1, (4096, 5), (5, 1), 'input')
            arg1_1 = copy_if_misaligned(arg1_1)
            buf41 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            buf45 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            buf49 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            buf53 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            buf57 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [angle, co, mul, sub, getitem_4, mul_1, add, si, getitem_5, mul_2, rot, angle_1, co_1, mul_3, sub_1, getitem_11, mul_4, add_2, si_1, getitem_12, mul_5, rot_1, angle_2, co_2, mul_6, sub_2, getitem_18, mul_7, add_4, si_2, getitem_19, mul_8, rot_2, angle_3, co_3, mul_9, sub_3, getitem_25, mul_10, add_6, si_3, getitem_26, mul_11, rot_3, angle_4, co_4, mul_12, sub_4, getitem_32, mul_13, add_8, si_4, getitem_33, mul_14, rot_4], Original ATen: [aten.select, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19.run(arg1_1, arg2_1, arg4_1, arg5_1, buf41, buf45, buf49, buf53, buf57, 36864, stream=raw_stream0)
            del arg1_1
            del arg2_1
            del arg4_1
            del arg5_1
            buf42 = empty_strided_cuda((4096, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_6, angle, co, mul, sub, getitem_4, mul_1, add, si, getitem_5, mul_2, rot, rotation], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf40, (4096, 3, 3), (16, 4, 1), 0), buf41, out=buf42)
            del buf41
            buf43 = reinterpret_tensor(buf39, (4096, 4, 4), (16, 4, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20.run(buf42, buf40, buf43, 65536, stream=raw_stream0)
            buf44 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_21.run(buf43, arg3_1, buf44, 65536, stream=raw_stream0)
            buf46 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_13, angle_1, co_1, mul_3, sub_1, getitem_11, mul_4, add_2, si_1, getitem_12, mul_5, rot_1, rotation_1], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf44, (4096, 3, 3), (16, 4, 1), 0), buf45, out=buf46)
            del buf45
            buf47 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20.run(buf46, buf44, buf47, 65536, stream=raw_stream0)
            buf48 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_22.run(buf47, arg3_1, buf48, 65536, stream=raw_stream0)
            buf50 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_20, angle_2, co_2, mul_6, sub_2, getitem_18, mul_7, add_4, si_2, getitem_19, mul_8, rot_2, rotation_2], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf48, (4096, 3, 3), (16, 4, 1), 0), buf49, out=buf50)
            del buf49
            buf51 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20.run(buf50, buf48, buf51, 65536, stream=raw_stream0)
            buf52 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_23.run(buf51, arg3_1, buf52, 65536, stream=raw_stream0)
            buf54 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_27, angle_3, co_3, mul_9, sub_3, getitem_25, mul_10, add_6, si_3, getitem_26, mul_11, rot_3, rotation_3], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf52, (4096, 3, 3), (16, 4, 1), 0), buf53, out=buf54)
            del buf53
            buf55 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20.run(buf54, buf52, buf55, 65536, stream=raw_stream0)
            buf56 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_24.run(buf55, arg3_1, buf56, 65536, stream=raw_stream0)
            buf58 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_34, angle_4, co_4, mul_12, sub_4, getitem_32, mul_13, add_8, si_4, getitem_33, mul_14, rot_4, rotation_4], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat, aten.unsqueeze, aten.cos, aten.mul, aten.rsub, aten.add, aten.sin, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf56, (4096, 3, 3), (16, 4, 1), 0), buf57, out=buf58)
            del buf57
            buf59 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_35, cat_8, getitem_36, t_12], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_20.run(buf58, buf56, buf59, 65536, stream=raw_stream0)
            del buf58
            buf60 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_35, cat_8, getitem_36, t_12, t_13, getitem_37], Original ATen: [aten.view, aten.select, aten.mm, aten._unsafe_view, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_mm_select_slice_view_25.run(buf59, arg3_1, buf60, 65536, stream=raw_stream0)
            del arg3_1
            del buf59
            assert_size_stride(arg14_1, (4096, 4), (4, 1), 'input')
            arg14_1 = copy_if_misaligned(arg14_1)
            buf63 = empty_strided_cuda((4096, ), (1, ), torch.float64)
            buf64 = empty_strided_cuda((4096, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_100, unbind_1, jac, unbind_2, square_1, sum_3, yy, t_2, getitem_1, getitem_2, t_3, getitem_7, cat, getitem_8, t_4, t_5, getitem_9, getitem_14, cat_2, getitem_15, t_6, t_7, getitem_16, getitem_21, cat_4, getitem_22, t_8, t_9, getitem_23, getitem_28, cat_6, getitem_29, t_10, t_11, getitem_30, getitem_35, cat_8, getitem_36, t_12, t_13, getitem_37, getitem_40, getitem_41, yaw, c_1, mul_34, s_1, mul_35, sub_18, dx, mul_42, mul_40, cross, mul_37, mul_38, add_27, dy, mul_43, sub_20, square, sum_2, xx, mul_41, square_2, det, u, mul_44, mul_45, sub_21, v], Original ATen: [aten.slice, aten.unbind, aten.transpose, aten.pow, aten.sum, aten.add, aten.view, aten.select, aten.mm, aten._unsafe_view, aten.cat, aten.atan2, aten.cos, aten.mul, aten.sin, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26.run(buf37, buf60, arg14_1, buf63, buf64, 4096, stream=raw_stream0)
            del buf60
            buf65 = empty_strided_cuda((4096, 5), (5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [jac, unbind_2, getitem_107, getitem_105, mul_46, add_30, getitem_106, mul_47, add_31, target, sub_22, mul_48, sub_23, truediv_4, sub_24, cat_20], Original ATen: [aten.transpose, aten.unbind, aten.slice, aten.unsqueeze, aten.mul, aten.add, aten.clamp, aten.sub, aten.div, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_div_mul_slice_sub_transpose_unbind_unsqueeze_27.run(arg14_1, arg7_1, buf37, buf63, buf64, arg8_1, arg9_1, buf65, 20480, stream=raw_stream0)
            del arg14_1
            del arg7_1
            del buf37
            del buf63
            del buf64
            buf66 = empty_strided_cuda((4096, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [joint, add_32, sub_25, mul_49, truediv_5, add_33], Original ATen: [aten.slice, aten.add, aten.sub, aten.mul, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_slice_sub_28.run(arg8_1, buf65, arg9_1, buf66, 12288, stream=raw_stream0)
            del arg8_1
            del arg9_1
            del buf65
        return (buf66, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((4096, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((8, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((8, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((8, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((4096, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((3, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg14_1 = rand_strided((4096, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
