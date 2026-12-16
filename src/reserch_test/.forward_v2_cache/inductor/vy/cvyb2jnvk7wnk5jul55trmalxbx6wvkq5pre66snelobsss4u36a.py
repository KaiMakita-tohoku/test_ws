# AOT ID: ['17_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/g2/cg2tticg5yuv3emghs74mgqqeshqripury3zpm4snufnjprslgas.py
# Topologically Sorted Source Nodes: [unbind_5, unbind_6, unbind_7, getitem_32, yaw_1, c_3, mul_27, s_3, mul_28, sub_9, stack_7, mul_29, mul_30, add_14, add_15, mul_24, delta_1, truediv_9, sinc_1, length_1, getitem_31, add_11, truediv_8, heading_1, cos_4, stack_6, sin_4, translation_1, add_16, next_yaw_1, c_4, mul_31, s_4, mul_32, sub_10, stack_8, mul_33, mul_34, add_17, root_1, getitem_41, where_2, getitem_40, mul_35, truediv_10, sub_12, sides_1, mul_36, truediv_11, add_18, mul_37, getitem_37, truediv_12, mul_38, wheels_1, where_1], Original ATen: [aten.unbind, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.div, aten.sinc, aten.unsqueeze, aten.where]
# Source node to ATen node mapping:
#   add_11 => add_13
#   add_14 => add_16
#   add_15 => add_17
#   add_16 => add_18
#   add_17 => add_19
#   add_18 => add_20
#   c_3 => cos_5
#   c_4 => cos_6
#   cos_4 => cos_4
#   delta_1 => mul_24
#   getitem_31 => unsqueeze_30
#   getitem_32 => slice_3
#   getitem_37 => unsqueeze_39
#   getitem_40 => unsqueeze_42
#   getitem_41 => unsqueeze_43
#   heading_1 => add_14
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
#   next_yaw_1 => add_15
#   root_1 => sub_11
#   s_3 => sin_7
#   s_4 => sin_8
#   sides_1 => cat_11, unsqueeze_37, unsqueeze_38
#   sin_4 => sin_6
#   sinc_1 => div_11, eq_1, full_default_1, mul_26, sin_5, where_1
#   stack_6 => cat_8, unsqueeze_31, unsqueeze_32
#   stack_7 => cat_9, unsqueeze_33, unsqueeze_34
#   stack_8 => cat_10, unsqueeze_35, unsqueeze_36
#   sub_10 => sub_10
#   sub_12 => sub_12
#   sub_9 => sub_9
#   translation_1 => mul_28
#   truediv_10 => div_12
#   truediv_11 => div_13
#   truediv_12 => div_14
#   truediv_8 => div_9
#   truediv_9 => div_10
#   unbind_5 => unbind_5
#   unbind_6 => unbind_6
#   unbind_7 => unbind_7
#   wheels_1 => add_21
#   where_1 => where_3
#   where_2 => where_4
#   yaw_1 => select_4
# Graph fragment:
#   %arg10_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg0_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg11_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg5_1 : Tensor "f64[][]cpu" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %mul_28 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=mul_28]
#   %arg4_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg7_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unbind_7 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %slice_3 : Tensor "f64[1024, 2][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg3_1, 1, 0, 2), kwargs = {})
#   %select_4 : Tensor "f64[1024][3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 1, 2), kwargs = {})
#   %cos_5 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_4,), kwargs = {})
#   %mul_29 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_12), kwargs = {})
#   %sin_7 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_4,), kwargs = {})
#   %mul_30 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_13), kwargs = {})
#   %sub_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_29, %mul_30), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_9, 1), kwargs = {})
#   %mul_31 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_12), kwargs = {})
#   %mul_32 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_13), kwargs = {})
#   %add_16 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %mul_32), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_16, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_33, %unsqueeze_34], -1), kwargs = {})
#   %add_17 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_3, %cat_9), kwargs = {})
#   %mul_25 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_10, %arg1_1), kwargs = {})
#   %mul_24 : Tensor "f64[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, %arg1_1), kwargs = {})
#   %div_10 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 6.283185307179586), kwargs = {})
#   %mul_26 : Tensor "f64[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_10, 3.141592653589793), kwargs = {})
#   %eq_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_26, 0), kwargs = {})
#   %full_default_1 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %sin_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_26,), kwargs = {})
#   %div_11 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_5, %mul_26), kwargs = {})
#   %where_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_1, %full_default_1, %div_11), kwargs = {})
#   %mul_27 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %where_1), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_27, 1), kwargs = {})
#   %add_13 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_4, %arg5_1), kwargs = {})
#   %div_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 2), kwargs = {})
#   %add_14 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %div_9), kwargs = {})
#   %cos_4 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%add_14,), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_4, 1), kwargs = {})
#   %sin_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%add_14,), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_6, 1), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   %mul_28 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_30, %cat_8), kwargs = {})
#   %add_18 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %mul_28), kwargs = {})
#   %add_15 : Tensor "f64[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_4, %mul_24), kwargs = {})
#   %cos_6 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%add_15,), kwargs = {})
#   %mul_33 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_14), kwargs = {})
#   %sin_8 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%add_15,), kwargs = {})
#   %mul_34 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_15), kwargs = {})
#   %sub_10 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %mul_35 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_8, %getitem_14), kwargs = {})
#   %mul_36 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_15), kwargs = {})
#   %add_19 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %mul_36), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_19, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_35, %unsqueeze_36], -1), kwargs = {})
#   %sub_11 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_18, %cat_10), kwargs = {})
#   %unsqueeze_43 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %where_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_43, %arg0_1, %arg11_1), kwargs = {})
#   %unsqueeze_42 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %mul_37 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, 0.5979999983012029), kwargs = {})
#   %div_12 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_37, 2), kwargs = {})
#   %sub_12 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_10, %div_12), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_12, 1), kwargs = {})
#   %mul_38 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, 0.5979999983012029), kwargs = {})
#   %div_13 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_38, 2), kwargs = {})
#   %add_20 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, %div_13), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_20, 1), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_37, %unsqueeze_38], -1), kwargs = {})
#   %mul_39 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_11, %arg7_1), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %div_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_39, 0.1), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_39, %div_14), kwargs = {})
#   %add_21 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mul_40), kwargs = {})
#   %where_3 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_42, %add_21, %arg4_1), kwargs = {})
#   return %where_4,%mul_28,%sub_11,%where_3
triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0 = async_compile.triton('triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': 'fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 173072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x2 = xindex
    x0 = (xindex % 2)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tl.load(in_ptr2 + (x2), xmask)
    tmp4 = tl.load(in_ptr1 + (2*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr4 + (x0 + 3*x1), xmask)
    tmp104 = tl.load(in_ptr7 + (x2), xmask)
    tmp120 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.where(tmp0, tmp1, tmp2)
    tmp6 = tmp4 * tmp5
    tmp8 = tmp7 * tmp5
    tmp9 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full([1], 3.141592653589793, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tmp12 == tmp13
    tmp15 = libdevice.sin(tmp12)
    tmp16 = (tmp15 / tmp12)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.where(tmp14, tmp17, tmp16)
    tmp19 = tmp6 * tmp18
    tmp20 = (x0).to(tl.int32)
    tmp21 = tl.full([1], 0, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = (x0).to(tl.int64)
    tmp24 = (tmp23).to(tl.int64)
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 < tmp25
    tmp27 = tl.load(in_ptr4 + (2 + 3*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = in_ptr5
    tmp29 = tmp27 + tmp28
    tmp30 = tl.load(in_ptr1 + (1 + 2*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr3 + (x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp29 + tmp34
    tmp36 = libdevice.cos(tmp35)
    tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
    tmp38 = tl.where(tmp26, tmp36, tmp37)
    tmp39 = tmp20 >= tmp25
    tmp40 = tl.full([1], 2, tl.int64)
    tmp41 = tmp20 < tmp40
    tmp42 = tl.load(in_ptr4 + (2 + 3*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = in_ptr5
    tmp44 = tmp42 + tmp43
    tmp45 = tl.load(in_ptr1 + (1 + 2*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr3 + (x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tmp45 * tmp46
    tmp48 = tl.full([1], 0.5, tl.float64)
    tmp49 = tmp47 * tmp48
    tmp50 = tmp44 + tmp49
    tmp51 = libdevice.sin(tmp50)
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp39, tmp51, tmp52)
    tmp54 = tl.where(tmp26, tmp38, tmp53)
    tmp55 = tmp19 * tmp54
    tmp57 = libdevice.cos(tmp27)
    tmp58 = tl.load(in_ptr6 + (0))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp60 = tl.where(tmp26, tmp59, 0.0)
    tmp61 = tmp57 * tmp60
    tmp62 = libdevice.sin(tmp27)
    tmp63 = tl.load(in_ptr6 + (1))
    tmp64 = tl.broadcast_to(tmp63, [XBLOCK])
    tmp65 = tl.where(tmp26, tmp64, 0.0)
    tmp66 = tmp62 * tmp65
    tmp67 = tmp61 - tmp66
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp26, tmp67, tmp68)
    tmp70 = libdevice.sin(tmp42)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp73 = tl.where(tmp39, tmp72, 0.0)
    tmp74 = tmp70 * tmp73
    tmp75 = libdevice.cos(tmp42)
    tmp76 = tl.load(in_ptr6 + (1))
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK])
    tmp78 = tl.where(tmp39, tmp77, 0.0)
    tmp79 = tmp75 * tmp78
    tmp80 = tmp74 + tmp79
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp39, tmp80, tmp81)
    tmp83 = tl.where(tmp26, tmp69, tmp82)
    tmp84 = tmp56 + tmp83
    tmp85 = tmp84 + tmp55
    tmp86 = tmp27 + tmp32
    tmp87 = libdevice.cos(tmp86)
    tmp88 = tmp87 * tmp60
    tmp89 = libdevice.sin(tmp86)
    tmp90 = tmp89 * tmp65
    tmp91 = tmp88 - tmp90
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp26, tmp91, tmp92)
    tmp94 = tmp42 + tmp47
    tmp95 = libdevice.sin(tmp94)
    tmp96 = tmp95 * tmp73
    tmp97 = libdevice.cos(tmp94)
    tmp98 = tmp97 * tmp78
    tmp99 = tmp96 + tmp98
    tmp100 = tl.full(tmp99.shape, 0.0, tmp99.dtype)
    tmp101 = tl.where(tmp39, tmp99, tmp100)
    tmp102 = tl.where(tmp26, tmp93, tmp101)
    tmp103 = tmp85 - tmp102
    tmp105 = tl.load(in_ptr1 + (2*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp106 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp107 = tmp30 * tmp106
    tmp108 = tmp107 * tmp33
    tmp109 = tmp105 - tmp108
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp26, tmp109, tmp110)
    tmp112 = tl.load(in_ptr1 + (2*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp113 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp114 = tmp45 * tmp113
    tmp115 = tmp114 * tmp48
    tmp116 = tmp112 + tmp115
    tmp117 = tl.full(tmp116.shape, 0.0, tmp116.dtype)
    tmp118 = tl.where(tmp39, tmp116, tmp117)
    tmp119 = tl.where(tmp26, tmp111, tmp118)
    tmp121 = tmp119 * tmp120
    tmp122 = tl.full([1], 10.0, tl.float64)
    tmp123 = tmp5 * tmp122
    tmp124 = tmp121 * tmp123
    tmp125 = tmp104 + tmp124
    tmp126 = tl.where(tmp0, tmp125, tmp104)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
    tl.store(in_out_ptr0 + (x2), tmp103, xmask)
    tl.store(out_ptr1 + (x2), tmp126, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/c2/cc2nudoafzanra4my2uvpyftpa7o7hzelfc2v6bt6cs67dttfmso.py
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
#   %arg0_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg5_1 : Tensor "f64[][]cpu" = PlaceHolder[target=arg5_1]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_4, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select : Tensor "f64[1024, 1][3, 3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_2, 2, 2), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %abs_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %clamp_max : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_2, 1.0), kwargs = {})
#   %mul_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %clamp_max), kwargs = {})
#   %mul_3 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_3, %mul_2), kwargs = {})
#   %div_4 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, 6.283185307179586), kwargs = {})
#   %mul_5 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_4, 3.141592653589793), kwargs = {})
#   %eq : Tensor "b8[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_5, 0), kwargs = {})
#   %full_default : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %sin : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_5,), kwargs = {})
#   %div_5 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin, %mul_5), kwargs = {})
#   %where : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default, %div_5), kwargs = {})
#   %add : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select, %arg5_1), kwargs = {})
#   %div_3 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, 2), kwargs = {})
#   %add_1 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %div_3), kwargs = {})
#   %add_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select, %mul_3), kwargs = {})
#   return %where,%add_1,%add_2
triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_1 = async_compile.triton('triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': 'fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 204832}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + 2*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (2*x1), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr3 + (2 + 3*x1), None, eviction_policy='evict_last')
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
    tl.store(out_ptr0 + (x2), tmp29, None)
    tl.store(out_ptr1 + (x2), tmp35, None)
    tl.store(out_ptr2 + (x2), tmp36, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/u5/cu5k7dqng7nppkfsdnb4xmv3wlk4xi56ysqw2zoit3jpopmrtokc.py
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
#   %arg0_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %where : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=where]
#   %add_1 : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=add_1]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg6_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %mul_7 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=mul_7]
#   %add_2 : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_4, -1), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 1, 2][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_2, 2, 0, 2), kwargs = {})
#   %select : Tensor "f64[1024, 1][3, 3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_2, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_4), kwargs = {})
#   %sin_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %mul_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_5), kwargs = {})
#   %sub : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_8, %mul_9), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub, 2), kwargs = {})
#   %mul_10 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_4), kwargs = {})
#   %mul_11 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_5), kwargs = {})
#   %add_3 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %mul_11), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_3, 2), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_8, %unsqueeze_9], -1), kwargs = {})
#   %add_4 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_1, %cat_1), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %abs_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %clamp_max : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_2, 1.0), kwargs = {})
#   %mul_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %clamp_max), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_2, %mul_2), kwargs = {})
#   %mul_6 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %where), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_6, 2), kwargs = {})
#   %cos : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%add_1,), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin_1 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%add_1,), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_6, %unsqueeze_7], -1), kwargs = {})
#   %mul_7 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_5, %cat), kwargs = {})
#   %add_5 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %mul_7), kwargs = {})
#   %cos_2 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%add_2,), kwargs = {})
#   %mul_12 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_6), kwargs = {})
#   %sin_3 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%add_2,), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_7), kwargs = {})
#   %sub_1 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_12, %mul_13), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_6), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_7), kwargs = {})
#   %add_6 : Tensor "f64[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %mul_15), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_10, %unsqueeze_11], -1), kwargs = {})
#   %sub_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_5, %cat_2), kwargs = {})
#   return %mul_7,%sub_2
triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2 = async_compile.triton('triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 253984}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 8
    x1 = ((xindex // 2) % 4)
    x4 = xindex // 2
    x0 = (xindex % 2)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 2*x2), None, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (x4), None, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (x0 + 3*x2), None, eviction_policy='evict_last')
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
    tmp30 = tl.load(in_ptr4 + (x4), tmp29, eviction_policy='evict_last', other=0.0)
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp29, tmp31, tmp32)
    tmp34 = tmp23 >= tmp28
    tmp35 = tl.full([1], 2, tl.int64)
    tmp36 = tmp23 < tmp35
    tmp37 = tl.load(in_ptr4 + (x4), tmp34, eviction_policy='evict_last', other=0.0)
    tmp38 = libdevice.sin(tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp34, tmp38, tmp39)
    tmp41 = tl.where(tmp29, tmp33, tmp40)
    tmp42 = tmp22 * tmp41
    tmp44 = tl.load(in_ptr5 + (2 + 3*x2), tmp29, eviction_policy='evict_last', other=0.0)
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
    tmp58 = tl.load(in_ptr5 + (2 + 3*x2), tmp34, eviction_policy='evict_last', other=0.0)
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
    tmp75 = tl.load(in_ptr7 + (x4), tmp29, eviction_policy='evict_last', other=0.0)
    tmp76 = libdevice.cos(tmp75)
    tmp77 = tmp76 * tmp48
    tmp78 = libdevice.sin(tmp75)
    tmp79 = tmp78 * tmp53
    tmp80 = tmp77 - tmp79
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp29, tmp80, tmp81)
    tmp83 = tl.load(in_ptr7 + (x4), tmp34, eviction_policy='evict_last', other=0.0)
    tmp84 = libdevice.sin(tmp83)
    tmp85 = tmp84 * tmp62
    tmp86 = libdevice.cos(tmp83)
    tmp87 = tmp86 * tmp67
    tmp88 = tmp85 + tmp87
    tmp89 = tl.full(tmp88.shape, 0.0, tmp88.dtype)
    tmp90 = tl.where(tmp34, tmp88, tmp89)
    tmp91 = tl.where(tmp29, tmp82, tmp90)
    tmp92 = tmp74 - tmp91
    tl.store(in_out_ptr0 + (x5), tmp92, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/js/cjsr65knmaqwke5qwtr7mh5fujbh6vh6j3xmb6xzhlvrbrzgwwfn.py
# Topologically Sorted Source Nodes: [getitem_19, unbind_4, getitem_17, pose, getitem_18, c_2, mul_19, s_2, mul_20, sub_4, stack_4, mul_21, mul_22, add_9], Original ATen: [aten.unsqueeze, aten.unbind, aten.cat, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add]
# Source node to ATen node mapping:
#   add_9 => add_9
#   c_2 => cos_3
#   getitem_17 => unsqueeze_15
#   getitem_18 => select_1, unsqueeze_16, unsqueeze_17
#   getitem_19 => unsqueeze_18, unsqueeze_19
#   mul_19 => mul_20
#   mul_20 => mul_21
#   mul_21 => mul_22
#   mul_22 => mul_23
#   pose => cat_4
#   s_2 => sin_4
#   stack_4 => cat_5, unsqueeze_20, unsqueeze_21
#   sub_4 => sub_4
#   unbind_4 => unbind_4
# Graph fragment:
#   %sub_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %add_2 : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %arg8_1 : Tensor "f64[3, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %unsqueeze_18 : Tensor "f64[1, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg8_1, 0), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, 1), kwargs = {})
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%unsqueeze_19, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 4, 3][12, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_2, %unsqueeze_15], -1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 4, 1, 3][12, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 4, 1, 1, 3][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, 3), kwargs = {})
#   %select_1 : Tensor "f64[1024, 4, 1, 1][12, 3, 3, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_17, 4, 2), kwargs = {})
#   %cos_3 : Tensor "f64[1024, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %mul_20 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_8), kwargs = {})
#   %sin_4 : Tensor "f64[1024, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %mul_21 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_9), kwargs = {})
#   %sub_4 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_20, %mul_21), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 4, 3, 4, 1][48, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_4, 4), kwargs = {})
#   %mul_22 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_8), kwargs = {})
#   %mul_23 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_9), kwargs = {})
#   %add_9 : Tensor "f64[1024, 4, 3, 4][48, 12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %mul_23), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 4, 3, 4, 1][48, 12, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 4), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_20, %unsqueeze_21], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_add_cat_cos_mul_select_sin_stack_sub_unbind_unsqueeze_3 = async_compile.triton('triton_poi_fused_add_cat_cos_mul_select_sin_stack_sub_unbind_unsqueeze_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_cos_mul_select_sin_stack_sub_unbind_unsqueeze_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1605632}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_cos_mul_select_sin_stack_sub_unbind_unsqueeze_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp12 = tl.load(in_ptr0 + (2*x2 + (2)), tmp11, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp7 >= tmp7
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp13 & tmp6
    tmp17 = tl.load(in_ptr1 + (x2), tmp16, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.where(tmp10, tmp12, tmp17)
    tmp19 = libdevice.cos(tmp18)
    tmp20 = tl.load(in_ptr2 + (2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = libdevice.sin(tmp18)
    tmp23 = tl.load(in_ptr2 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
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
    tmp36 = tl.load(in_ptr0 + (2*x2 + (2)), tmp35, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp31 >= tmp31
    tmp38 = tl.full([1], 3, tl.int64)
    tmp39 = tmp31 < tmp38
    tmp40 = tmp37 & tmp28
    tmp41 = tl.load(in_ptr1 + (x2), tmp40, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp34, tmp36, tmp41)
    tmp43 = libdevice.sin(tmp42)
    tmp44 = tl.load(in_ptr2 + (2*x1), tmp28, eviction_policy='evict_last', other=0.0)
    tmp45 = tmp43 * tmp44
    tmp46 = libdevice.cos(tmp42)
    tmp47 = tl.load(in_ptr2 + (1 + 2*x1), tmp28, eviction_policy='evict_last', other=0.0)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp45 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp28, tmp49, tmp50)
    tmp52 = tl.where(tmp6, tmp27, tmp51)
    tl.store(out_ptr0 + (x4), tmp52, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fo/cfo3zutugx44dam4dv6ep3imetctnyb5pse6t6vxyhzzzkmqfypp.py
# Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, unsqueeze, p], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   getitem_17 => unsqueeze_15
#   getitem_22 => slice_2, unsqueeze_22, unsqueeze_23
#   p => clone, expand_2
#   parts => add_10
#   pose => cat_4
#   unsqueeze => unsqueeze_24
# Graph fragment:
#   %cat_5 : Tensor "f64[1024, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %sub_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %add_2 : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %unsqueeze_15 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 4, 3][12, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_2, %unsqueeze_15], -1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 4, 1, 3][12, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 4, 1, 1, 3][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, 3), kwargs = {})
#   %slice_2 : Tensor "f64[1024, 4, 1, 1, 2][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_23, 4, 0, 2), kwargs = {})
#   %add_10 : Tensor "f64[1024, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_5, %slice_2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 4, 3, 1, 4, 2][96, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_10, -3), kwargs = {})
#   %expand_2 : Tensor "f64[1024, 4, 3, 2, 4, 2][96, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_24, [1024, 4, 3, 2, 4, 2]), kwargs = {})
#   %clone : Tensor "f64[1024, 4, 3, 2, 4, 2][192, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_2,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_add_cat_clone_expand_slice_unsqueeze_4 = async_compile.triton('triton_poi_fused_add_cat_clone_expand_slice_unsqueeze_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clone_expand_slice_unsqueeze_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4030464}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clone_expand_slice_unsqueeze_4(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x5 = (xindex % 8)
    x6 = xindex // 16
    x0 = (xindex % 2)
    x4 = xindex // 48
    x8 = xindex
    tmp0 = tl.load(in_ptr0 + (x5 + 8*x6), None, eviction_policy='evict_last')
    tmp1 = (x0).to(tl.int32)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = (x0).to(tl.int64)
    tmp5 = (tmp4).to(tl.int64)
    tmp6 = tl.full([1], 2, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = tl.load(in_ptr1 + (2*x4 + (x0)), tmp7, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp1 >= tmp6
    tmp10 = tl.full([1], 3, tl.int64)
    tmp11 = tmp1 < tmp10
    tmp12 = tl.load(in_ptr2 + (x4), tmp9, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.where(tmp7, tmp8, tmp12)
    tmp14 = tmp0 + tmp13
    tl.store(out_ptr0 + (x8), tmp14, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qb/cqbswg2giyhi52q7vac3ykc63nwlh765dhbu5nzzlltsnhq55jlg.py
# Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, unsqueeze, roll, p_edge, expand, roll_1, q_edge, expand_1, edges], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add, aten.roll, aten.sub, aten.expand]
# Source node to ATen node mapping:
#   edges => cat_6
#   expand => expand
#   expand_1 => expand_1
#   getitem_17 => unsqueeze_15
#   getitem_22 => slice_2, unsqueeze_22, unsqueeze_23
#   p_edge => sub_5
#   parts => add_10
#   pose => cat_4
#   q_edge => sub_6
#   roll => add_11, fmod, index, iota
#   roll_1 => add_12, fmod_1, index_1, iota_1
#   unsqueeze => unsqueeze_24
# Graph fragment:
#   %cat_5 : Tensor "f64[1024, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %sub_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=sub_2]
#   %add_2 : Tensor "f64[1024, 4][4, 1]cuda:0" = PlaceHolder[target=add_2]
#   %arg9_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %unsqueeze_15 : Tensor "f64[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_2, 2), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 4, 3][12, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_2, %unsqueeze_15], -1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 4, 1, 3][12, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_4, 2), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 4, 1, 1, 3][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, 3), kwargs = {})
#   %slice_2 : Tensor "f64[1024, 4, 1, 1, 2][12, 3, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%unsqueeze_23, 4, 0, 2), kwargs = {})
#   %add_10 : Tensor "f64[1024, 4, 3, 4, 2][96, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_5, %slice_2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 4, 3, 1, 4, 2][96, 24, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_10, -3), kwargs = {})
#   %iota : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_11 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_11, 4), kwargs = {})
#   %index : Tensor "f64[1024, 4, 3, 1, 4, 2][96, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_24, [None, None, None, None, %fmod]), kwargs = {})
#   %sub_5 : Tensor "f64[1024, 4, 3, 1, 4, 2][96, 24, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %unsqueeze_24), kwargs = {})
#   %expand : Tensor "f64[1024, 4, 3, 2, 4, 2][96, 24, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_5, [1024, 4, 3, 2, 4, 2]), kwargs = {})
#   %iota_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_12 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_12, 4), kwargs = {})
#   %index_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg9_1, [None, %fmod_1]), kwargs = {})
#   %sub_6 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %arg9_1), kwargs = {})
#   %expand_1 : Tensor "f64[1024, 4, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_6, [1024, 4, 3, 2, 4, 2]), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 4, 3, 2, 8, 2][384, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %expand_1], -2), kwargs = {})
#   return %cat_6
triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5 = async_compile.triton('triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7962880}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 2) % 8)
    x0 = (xindex % 2)
    x5 = xindex // 32
    x4 = xindex // 96
    x2 = ((xindex // 16) % 2)
    x7 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 4, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 2*(((1 + (x1)) % 4)) + 8*x5), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = (x0).to(tl.int32)
    tmp9 = tl.full([1], 0, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = (x0).to(tl.int64)
    tmp12 = (tmp11).to(tl.int64)
    tmp13 = tl.full([1], 2, tl.int64)
    tmp14 = tmp12 < tmp13
    tmp15 = tmp14 & tmp6
    tmp16 = tl.load(in_ptr1 + (2*x4 + (x0)), tmp15, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp8 >= tmp13
    tmp18 = tl.full([1], 3, tl.int64)
    tmp19 = tmp8 < tmp18
    tmp20 = tmp17 & tmp6
    tmp21 = tl.load(in_ptr2 + (x4), tmp20, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp14, tmp16, tmp21)
    tmp23 = tmp7 + tmp22
    tmp24 = tl.load(in_ptr0 + (x0 + 2*(x1) + 8*x5), tmp6, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp24 + tmp22
    tmp26 = tmp23 - tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp6, tmp26, tmp27)
    tmp29 = tmp0 >= tmp5
    tmp30 = tl.full([1], 8, tl.int64)
    tmp31 = tmp0 < tmp30
    tmp32 = tl.load(in_ptr3 + (x0 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2), tmp29, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr3 + (x0 + 2*((-4) + x1) + 8*x2), tmp29, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp32 - tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp29, tmp34, tmp35)
    tmp37 = tl.where(tmp6, tmp28, tmp36)
    tl.store(out_ptr0 + (x7), tmp37, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ay/caybqwsgej3onaplp3erwdzpjjq66r23bmb3idohe5bdfwlsuaox.py
# Topologically Sorted Source Nodes: [getitem_23, neg, axes, getitem_24], Original ATen: [aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes => cat_7, unsqueeze_25, unsqueeze_26
#   getitem_23 => select_2
#   getitem_24 => select_3
#   neg => neg
# Graph fragment:
#   %cat_6 : Tensor "f64[1024, 4, 3, 2, 8, 2][384, 96, 32, 16, 2, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %select_2 : Tensor "f64[1024, 4, 3, 2, 8][384, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_6, 5, 1), kwargs = {})
#   %neg : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_2,), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1024, 4, 3, 2, 8, 1][192, 48, 16, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 5), kwargs = {})
#   %select_3 : Tensor "f64[1024, 4, 3, 2, 8][384, 96, 32, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_6, 5, 0), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 4, 3, 2, 8, 1][384, 96, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_3, 5), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 4, 3, 2, 8, 2][384, 96, 32, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26], -1), kwargs = {})
#   return %cat_7
triton_poi_fused_neg_select_stack_6 = async_compile.triton('triton_poi_fused_neg_select_stack_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_neg_select_stack_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291456}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_select_stack_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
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
    tmp7 = tl.load(in_ptr0 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = -tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp6, tmp8, tmp9)
    tmp11 = tmp0 >= tmp5
    tmp12 = tl.full([1], 2, tl.int64)
    tmp13 = tmp0 < tmp12
    tmp14 = tl.load(in_ptr0 + (2*x1), tmp11, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.where(tmp6, tmp10, tmp14)
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lq/clqjpr5frmt7aizldoaejgjxdx3co53zb3dphlljolcqucbt3qt5.py
# Topologically Sorted Source Nodes: [q], Original ATen: [aten.expand, aten.clone]
# Source node to ATen node mapping:
#   q => clone_1, expand_4
# Graph fragment:
#   %arg9_1 : Tensor "f64[2, 4, 2][8, 2, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %expand_4 : Tensor "f64[1024, 4, 3, 2, 4, 2][0, 0, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg9_1, [1024, 4, 3, 2, 4, 2]), kwargs = {})
#   %clone_1 : Tensor "f64[1024, 4, 3, 2, 4, 2][192, 48, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_expand_7 = async_compile.triton('triton_poi_fused_clone_expand_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145856}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 16)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x2), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5a/c5atzrzhemggrknieklktnx6phqo2zlqu4vghztgirjb3p5crj3u.py
# Topologically Sorted Source Nodes: [p, amax, q, amin, sub_7, lt, amax_1, amin_1, sub_8, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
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
#   sub_7 => sub_7
#   sub_8 => sub_8
# Graph fragment:
#   %bmm : Tensor "f64[24576, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm]
#   %bmm_1 : Tensor "f64[24576, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_2 : Tensor "f64[1024, 4, 3, 2, 4, 8][768, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1024, 4, 3, 2, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %view_5 : Tensor "f64[1024, 4, 3, 2, 4, 8][768, 192, 64, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 4, 3, 2, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_5, [-2]), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_7), kwargs = {})
#   %amax_1 : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_5, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %sub_8 : Tensor "f64[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_8), kwargs = {})
#   %bitwise_or : Tensor "b8[1024, 4, 3, 2, 8][192, 48, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_1 : Tensor "b8[1024, 4, 3, 2][24, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_1
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_8 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 49152, 'r0_': 12582912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_8(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 24576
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sf/csfb6vy3ha7oqussarc2zxb2n3i23euqmucdy2zvwpi2g5n4xehg.py
# Topologically Sorted Source Nodes: [unbind, unbind_5, getitem_39, yaw_1, delta_1, next_yaw_1, getitem_38, target, where, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, collision, any_2, getitem_25, le, getitem_26, and_, any_3, getitem_27, per_part], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.mul, aten.add, aten.cat, aten.where, aten.abs, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.bitwise_not, aten.any, aten.le, aten.bitwise_and]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   and_ => bitwise_and
#   any_2 => any_2
#   any_3 => any_3
#   ceil => ceil
#   ceil_1 => ceil_1
#   collision => bitwise_not
#   count => clamp_min
#   delta_1 => mul_24
#   getitem_25 => unsqueeze_27
#   getitem_26 => unsqueeze_28
#   getitem_27 => unsqueeze_29
#   getitem_38 => unsqueeze_40
#   getitem_39 => unsqueeze_41
#   le => le
#   maximum => maximum
#   mul => mul
#   mul_1 => mul_1
#   next_yaw_1 => add_15
#   per_part => bitwise_and_1
#   target => cat_12
#   truediv => div
#   truediv_1 => div_1
#   unbind => unbind
#   unbind_5 => unbind_5
#   where => where_2
#   yaw_1 => select_4
# Graph fragment:
#   %arg10_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %sub_11 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=sub_11]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %any_1 : Tensor "b8[1024, 4, 3, 2][24, 6, 2, 1]cuda:0" = PlaceHolder[target=any_1]
#   %arg2_1 : Tensor "i64[4][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %any_3 : Tensor "b8[1024, 3][3, 1]cuda:0" = PlaceHolder[target=any_3]
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg0_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %select_4 : Tensor "f64[1024][3]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select.int](args = (%arg3_1, 1, 2), kwargs = {})
#   %mul_24 : Tensor "f64[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, %arg1_1), kwargs = {})
#   %add_15 : Tensor "f64[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_4, %mul_24), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_15, 1), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_11, %unsqueeze_40], -1), kwargs = {})
#   %where_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_41, %cat_12, %arg3_1), kwargs = {})
#   %abs_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem,), kwargs = {})
#   %mul : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, %arg1_1), kwargs = {})
#   %div : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul, 0.01), kwargs = {})
#   %ceil : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %abs_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %mul_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_2, %arg1_1), kwargs = {})
#   %div_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1, 0.01), kwargs = {})
#   %ceil_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_1,), kwargs = {})
#   %maximum : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%ceil, %ceil_1), kwargs = {})
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, 1), kwargs = {})
#   %bitwise_not : Tensor "b8[1024, 4, 3, 2][24, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_1,), kwargs = {})
#   %any_2 : Tensor "b8[1024, 4, 3][12, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %le : Tensor "b8[1024, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%arg2_1, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "b8[1024, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%le, 2), kwargs = {})
#   %bitwise_and : Tensor "b8[1024, 4, 3][12, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%any_2, %unsqueeze_28), kwargs = {})
#   %any_3 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and, 1), kwargs = {})
#   %unsqueeze_29 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, 1), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%any_3, %unsqueeze_29), kwargs = {})
#   return %where_2,%any_3,%bitwise_and_1
triton_poi_fused_abs_add_any_bitwise_and_bitwise_not_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_9 = async_compile.triton('triton_poi_fused_abs_add_any_bitwise_and_bitwise_not_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_any_bitwise_and_bitwise_not_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 105472}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_any_bitwise_and_bitwise_not_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr2 + (x2), xmask)
    tmp22 = tl.load(in_ptr5 + (2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp26 = tl.load(in_ptr5 + (1 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp31 = tl.load(in_ptr6 + (0))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp34 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr3 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr5 + (6 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp57 = tl.load(in_ptr5 + (7 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp62 = tl.load(in_ptr6 + (1))
    tmp63 = tl.broadcast_to(tmp62, [XBLOCK])
    tmp70 = tl.load(in_ptr5 + (12 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp74 = tl.load(in_ptr5 + (13 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp79 = tl.load(in_ptr6 + (2))
    tmp80 = tl.broadcast_to(tmp79, [XBLOCK])
    tmp87 = tl.load(in_ptr5 + (18 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp91 = tl.load(in_ptr5 + (19 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr6 + (3))
    tmp97 = tl.broadcast_to(tmp96, [XBLOCK])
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
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp27 = tmp26 == 0
    tmp28 = tmp27.to(tl.int64)
    tmp29 = (tmp28 != 0)
    tmp30 = tmp25 | tmp29
    tmp33 = tmp32.to(tl.float64)
    tmp35 = tl_math.abs(tmp34)
    tmp37 = tmp35 * tmp36
    tmp38 = tl.full([1], 100.0, tl.float64)
    tmp39 = tmp37 * tmp38
    tmp40 = libdevice.ceil(tmp39)
    tmp42 = tl_math.abs(tmp41)
    tmp43 = tmp42 * tmp36
    tmp44 = tmp43 * tmp38
    tmp45 = libdevice.ceil(tmp44)
    tmp46 = tl.maximum(tmp40, tmp45, tl.PropagateNan.ALL)
    tmp47 = tl.full([1], 1.0, tl.float64)
    tmp48 = tl.maximum(tmp46, tmp47, tl.PropagateNan.ALL)
    tmp49 = tmp33 <= tmp48
    tmp50 = tmp30 & tmp49
    tmp51 = tmp50.to(tl.int64)
    tmp52 = (tmp51 != 0)
    tmp54 = tmp53 == 0
    tmp55 = tmp54.to(tl.int64)
    tmp56 = (tmp55 != 0)
    tmp58 = tmp57 == 0
    tmp59 = tmp58.to(tl.int64)
    tmp60 = (tmp59 != 0)
    tmp61 = tmp56 | tmp60
    tmp64 = tmp63.to(tl.float64)
    tmp65 = tmp64 <= tmp48
    tmp66 = tmp61 & tmp65
    tmp67 = tmp66.to(tl.int64)
    tmp68 = (tmp67 != 0)
    tmp69 = tmp52 | tmp68
    tmp71 = tmp70 == 0
    tmp72 = tmp71.to(tl.int64)
    tmp73 = (tmp72 != 0)
    tmp75 = tmp74 == 0
    tmp76 = tmp75.to(tl.int64)
    tmp77 = (tmp76 != 0)
    tmp78 = tmp73 | tmp77
    tmp81 = tmp80.to(tl.float64)
    tmp82 = tmp81 <= tmp48
    tmp83 = tmp78 & tmp82
    tmp84 = tmp83.to(tl.int64)
    tmp85 = (tmp84 != 0)
    tmp86 = tmp69 | tmp85
    tmp88 = tmp87 == 0
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp92 = tmp91 == 0
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp90 | tmp94
    tmp98 = tmp97.to(tl.float64)
    tmp99 = tmp98 <= tmp48
    tmp100 = tmp95 & tmp99
    tmp101 = tmp100.to(tl.int64)
    tmp102 = (tmp101 != 0)
    tmp103 = tmp86 | tmp102
    tmp104 = tmp103 & tmp0
    tl.store(out_ptr0 + (x2), tmp21, xmask)
    tl.store(in_out_ptr0 + (x2), tmp104, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xo/cxo5h6c36fi2cekvhszeae5j3d3e2rkml2ybl5coxreilxb7wbvw.py
# Topologically Sorted Source Nodes: [unbind_8, gt, lt_2, and__2, gt_1, and__3, lt_3, and__4, outside, and__5, where_3, add_20, ge, and__6], Original ATen: [aten.unbind, aten.gt, aten.lt, aten.bitwise_and, aten.bitwise_not, aten.scalar_tensor, aten.where, aten.add, aten.ge]
# Source node to ATen node mapping:
#   add_20 => add_22
#   and__2 => bitwise_and_2
#   and__3 => bitwise_and_3
#   and__4 => bitwise_and_4
#   and__5 => bitwise_and_5
#   and__6 => bitwise_and_6
#   ge => ge
#   gt => gt
#   gt_1 => gt_1
#   lt_2 => lt_2
#   lt_3 => lt_3
#   outside => bitwise_not_1
#   unbind_8 => unbind_8
#   where_3 => full_default_2, where_5
# Graph fragment:
#   %arg10_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %where_2 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=where_2]
#   %arg12_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %add_22 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=add_22]
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%where_2, -1), kwargs = {})
#   %gt : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%getitem_16, -3.0), kwargs = {})
#   %lt_2 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%getitem_16, 5.0), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt, %lt_2), kwargs = {})
#   %gt_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%getitem_17, -4.0), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %gt_1), kwargs = {})
#   %lt_3 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%getitem_17, 3.0), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %lt_3), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_4,), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %bitwise_not_1), kwargs = {})
#   %full_default_2 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%arg10_1, %arg1_1, %full_default_2), kwargs = {})
#   %add_22 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %where_5), kwargs = {})
#   %ge : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_22, 14.999999999), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %ge), kwargs = {})
#   return %bitwise_and_5,%add_22,%bitwise_and_6
triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_10 = async_compile.triton('triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*fp64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 37888}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (x0), xmask)
    tmp17 = tl.load(in_ptr3 + (x0), xmask)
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
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.where(tmp0, tmp17, tmp18)
    tmp20 = tmp16 + tmp19
    tmp21 = tl.full([1], 14.999999999, tl.float64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp0 & tmp22
    tl.store(out_ptr0 + (x0), tmp15, xmask)
    tl.store(out_ptr1 + (x0), tmp20, xmask)
    tl.store(out_ptr2 + (x0), tmp23, xmask)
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
        assert_size_stride_grouped((arg10_1, arg0_1, arg11_1, arg1_1, arg3_1, arg5_1, arg6_1, arg4_1, arg7_1), ((1024, ), (1024, 2), (1024, 2), (1024, ), (1024, 3), (), (2, ), (1024, 2), (2, )), ((1, ), (2, 1), (2, 1), (1, ), (3, 1), (), (1, ), (2, 1), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg10_1 = copy_if_misaligned(arg10_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg11_1 = copy_if_misaligned(arg11_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg6_1 = copy_if_misaligned(arg6_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg7_1 = copy_if_misaligned(arg7_1)
            buf21 = empty_strided_cuda((1024, 2), (2, 1), torch.float64)
            buf0 = empty_strided_cuda((1024, 2), (2, 1), torch.float64)
            buf1 = buf0; del buf0  # reuse
            buf22 = empty_strided_cuda((1024, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_5, unbind_6, unbind_7, getitem_32, yaw_1, c_3, mul_27, s_3, mul_28, sub_9, stack_7, mul_29, mul_30, add_14, add_15, mul_24, delta_1, truediv_9, sinc_1, length_1, getitem_31, add_11, truediv_8, heading_1, cos_4, stack_6, sin_4, translation_1, add_16, next_yaw_1, c_4, mul_31, s_4, mul_32, sub_10, stack_8, mul_33, mul_34, add_17, root_1, getitem_41, where_2, getitem_40, mul_35, truediv_10, sub_12, sides_1, mul_36, truediv_11, add_18, mul_37, getitem_37, truediv_12, mul_38, wheels_1, where_1], Original ATen: [aten.unbind, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.div, aten.sinc, aten.unsqueeze, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0.run(buf1, arg10_1, arg0_1, arg11_1, arg1_1, arg3_1, arg5_1.item(), arg6_1, arg4_1, arg7_1, buf21, buf22, 2048, stream=raw_stream0)
            del arg11_1
            del arg4_1
            del arg7_1
            assert_size_stride(arg2_1, (4, ), (1, ), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            buf3 = empty_strided_cuda((1024, 4), (4, 1), torch.float64)
            buf4 = empty_strided_cuda((1024, 4), (4, 1), torch.float64)
            buf6 = empty_strided_cuda((1024, 4), (4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, getitem_4, yaw, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, delta, truediv_4, sinc, add, truediv_3, heading, next_yaw], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.abs, aten.mul, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max, aten.sinc, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_1.run(arg0_1, arg1_1, arg2_1, arg3_1, arg5_1.item(), buf3, buf4, buf6, 4096, stream=raw_stream0)
            del arg5_1
            buf5 = empty_strided_cuda((1024, 4, 2), (8, 2, 1), torch.float64)
            buf7 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [unbind, getitem_6, unbind_1, unbind_2, unbind_3, getitem_4, getitem_11, yaw, c, mul_7, s, mul_8, sub, stack_1, mul_9, mul_10, add_3, add_4, getitem_2, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, getitem_3, truediv_2, clamp_max, sampled_time, mul_4, length, getitem_10, cos, stack, sin, translation, add_5, c_1, mul_11, s_1, mul_12, sub_1, stack_2, mul_13, mul_14, add_6, root], Original ATen: [aten.unbind, aten.unsqueeze, aten.slice, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add, aten.abs, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2.run(buf7, arg0_1, arg1_1, arg2_1, buf3, buf4, arg3_1, arg6_1, buf6, 8192, stream=raw_stream0)
            del arg6_1
            del buf3
            del buf4
            assert_size_stride(arg8_1, (3, 4, 2), (8, 2, 1), 'input')
            arg8_1 = copy_if_misaligned(arg8_1)
            buf8 = empty_strided_cuda((1024, 4, 3, 4, 2), (96, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_19, unbind_4, getitem_17, pose, getitem_18, c_2, mul_19, s_2, mul_20, sub_4, stack_4, mul_21, mul_22, add_9], Original ATen: [aten.unsqueeze, aten.unbind, aten.cat, aten.select, aten.cos, aten.mul, aten.sin, aten.sub, aten.stack, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_cos_mul_select_sin_stack_sub_unbind_unsqueeze_3.run(buf7, buf6, arg8_1, buf8, 98304, stream=raw_stream0)
            del arg8_1
            buf10 = empty_strided_cuda((1024, 4, 3, 2, 4, 2), (192, 48, 16, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, unsqueeze, p], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clone_expand_slice_unsqueeze_4.run(buf8, buf7, buf6, buf10, 196608, stream=raw_stream0)
            assert_size_stride(arg9_1, (2, 4, 2), (8, 2, 1), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            buf9 = empty_strided_cuda((1024, 4, 3, 2, 8, 2), (384, 96, 32, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, unsqueeze, roll, p_edge, expand, roll_1, q_edge, expand_1, edges], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add, aten.roll, aten.sub, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5.run(buf8, buf7, buf6, arg9_1, buf9, 393216, stream=raw_stream0)
            del buf6
            del buf7
            del buf8
            buf11 = empty_strided_cuda((1024, 4, 3, 2, 8, 2), (384, 96, 32, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_23, neg, axes, getitem_24], Original ATen: [aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_select_stack_6.run(buf9, buf11, 393216, stream=raw_stream0)
            del buf9
            buf12 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_17, pose, getitem_22, parts, unsqueeze, p, getitem_23, neg, axes, getitem_24, m_t], Original ATen: [aten.unsqueeze, aten.cat, aten.slice, aten.add, aten.expand, aten.clone, aten._unsafe_view, aten.select, aten.neg, aten.stack, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf10, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf11, (24576, 2, 8), (16, 1, 2), 0), out=buf12)
            buf13 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [q], Original ATen: [aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_7.run(arg9_1, buf13, 196608, stream=raw_stream0)
            del arg9_1
            buf14 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [q, m_t_1], Original ATen: [aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf13, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf11, (24576, 2, 8), (16, 1, 2), 0), out=buf14)
            del buf11
            del buf13
            buf15 = empty_strided_cuda((1024, 4, 3, 2), (24, 6, 2, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q, amin, sub_7, lt, amax_1, amin_1, sub_8, lt_1, gap, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_8.run(buf12, buf14, buf15, 24576, 8, stream=raw_stream0)
            del buf12
            del buf14
            buf2 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            buf16 = empty_strided_cuda((1024, 3), (3, 1), torch.bool)
            buf17 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [unbind, unbind_5, getitem_39, yaw_1, delta_1, next_yaw_1, getitem_38, target, where, abs_1, mul, truediv, ceil, abs_2, mul_1, truediv_1, ceil_1, maximum, count, collision, any_2, getitem_25, le, getitem_26, and_, any_3, getitem_27, per_part], Original ATen: [aten.unbind, aten.unsqueeze, aten.select, aten.mul, aten.add, aten.cat, aten.where, aten.abs, aten.div, aten.ceil, aten.maximum, aten.clamp_min, aten.bitwise_not, aten.any, aten.le, aten.bitwise_and]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_any_bitwise_and_bitwise_not_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_9.run(buf17, arg10_1, buf1, arg3_1, arg0_1, arg1_1, buf15, arg2_1, buf2, 3072, stream=raw_stream0)
            del arg0_1
            del arg2_1
            del arg3_1
            del buf1
            del buf15
            assert_size_stride(arg12_1, (1024, ), (1, ), 'input')
            arg12_1 = copy_if_misaligned(arg12_1)
            buf18 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf19 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            buf20 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [unbind_8, gt, lt_2, and__2, gt_1, and__3, lt_3, and__4, outside, and__5, where_3, add_20, ge, and__6], Original ATen: [aten.unbind, aten.gt, aten.lt, aten.bitwise_and, aten.bitwise_not, aten.scalar_tensor, aten.where, aten.add, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_10.run(arg10_1, buf2, arg12_1, arg1_1, buf18, buf19, buf20, 1024, stream=raw_stream0)
            del arg10_1
            del arg12_1
            del arg1_1
        return (buf17, buf18, buf20, buf19, buf21, buf22, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1024, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((1024, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((1024, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((), (), device='cpu', dtype=torch.float64)
    arg6_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((2, 4, 2), (8, 2, 1), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg11_1 = rand_strided((1024, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
