# AOT ID: ['27_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/5q/c5qj3uedepqqsekmid3m4vijideqkdzagig3bmyed6k6hqyndvdw.py
# Topologically Sorted Source Nodes: [clamp_min, h, sub, truediv, getitem_1, getitem_2, v, mul, sub_1, maximum, lower, sub_3, clamp_min_2, mul_3, a_dt, square, clamp_min_3, mul_4, add_1, sqrt, add_2, truediv_2, neg, lower_1, sub_2, truediv_1, mul_1, add, minimum, upper, sub_4, clamp_min_4, mul_6, a_dt_1, square_1, clamp_min_5, mul_7, add_3, sqrt_1, add_4, truediv_3, upper_1, sub_5, requested, bounded], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.slice, aten.cat, aten.mul, aten.maximum, aten.pow, aten.add, aten.sqrt, aten.neg, aten.minimum, aten.clamp_max, aten.clamp]
# Source node to ATen node mapping:
#   a_dt => mul_2
#   a_dt_1 => mul_5
#   add => add
#   add_1 => add_1
#   add_2 => add_2
#   add_3 => add_3
#   add_4 => add_4
#   bounded => clamp_max_1, clamp_min_6
#   clamp_min => clamp_min
#   clamp_min_2 => clamp_min_2
#   clamp_min_3 => clamp_min_3
#   clamp_min_4 => clamp_min_4
#   clamp_min_5 => clamp_min_5
#   getitem_1 => slice_1
#   getitem_2 => slice_2
#   h => unsqueeze
#   lower => clamp_min_1
#   lower_1 => maximum_1
#   maximum => maximum
#   minimum => minimum
#   mul => mul
#   mul_1 => mul_1
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_6 => mul_6
#   mul_7 => mul_7
#   neg => neg
#   requested => div_4
#   sqrt => sqrt
#   sqrt_1 => sqrt_1
#   square => pow_1
#   square_1 => pow_2
#   sub => sub
#   sub_1 => sub_1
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
# Graph fragment:
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %sub : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %div : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %unsqueeze), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 2][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg1_1, 1, 0, 2), kwargs = {})
#   %slice_2 : Tensor "f64[1024, 1][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg1_1, 1, 3, 4), kwargs = {})
#   %cat : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], 1), kwargs = {})
#   %mul : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %sub_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %mul), kwargs = {})
#   %maximum : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%div, %sub_1), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%maximum, -2.0), kwargs = {})
#   %sub_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg3_1, %arg2_1), kwargs = {})
#   %clamp_min_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_3, 0), kwargs = {})
#   %mul_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_2, 8.0), kwargs = {})
#   %mul_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_1 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_2, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_3, 0), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_3, 8.0), kwargs = {})
#   %add_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_1, %mul_4), kwargs = {})
#   %sqrt : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_1,), kwargs = {})
#   %add_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt, %mul_2), kwargs = {})
#   %div_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_3, %add_2), kwargs = {})
#   %neg : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%clamp_min_1, %neg), kwargs = {})
#   %sub_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, %arg3_1), kwargs = {})
#   %div_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_2, %unsqueeze), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %add : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %mul_1), kwargs = {})
#   %minimum : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%div_1, %add), kwargs = {})
#   %clamp_max : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%minimum, 2.0), kwargs = {})
#   %sub_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, %arg3_1), kwargs = {})
#   %clamp_min_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_4, 0), kwargs = {})
#   %mul_6 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_4, 8.0), kwargs = {})
#   %mul_5 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %pow_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %clamp_min_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_4, 0), kwargs = {})
#   %mul_7 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min_5, 8.0), kwargs = {})
#   %add_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_2, %mul_7), kwargs = {})
#   %sqrt_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_3,), kwargs = {})
#   %add_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sqrt_1, %mul_5), kwargs = {})
#   %div_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_6, %add_4), kwargs = {})
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.minimum.default](args = (%clamp_max, %div_3), kwargs = {})
#   %sub_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg5_1, %arg3_1), kwargs = {})
#   %div_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_5, %unsqueeze), kwargs = {})
#   %clamp_min_6 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%div_4, %maximum_1), kwargs = {})
#   %clamp_max_1 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_6, %minimum_1), kwargs = {})
#   return %maximum_1,%minimum_1,%clamp_max_1
triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0 = async_compile.triton('triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 229424}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-12, tl.float64)
    tmp5 = tl.maximum(tmp3, tmp4, tl.PropagateNan.ALL)
    tmp6 = (tmp2 / tmp5)
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 2, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr3 + (5*x1 + (x0)), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp7 >= tmp12
    tmp16 = tl.full([1], 3, tl.int64)
    tmp17 = tmp7 < tmp16
    tmp18 = tl.load(in_ptr3 + (3 + 5*x1), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tl.where(tmp13, tmp14, tmp18)
    tmp20 = tl.full([1], 4.0, tl.float64)
    tmp21 = tmp5 * tmp20
    tmp22 = tmp19 - tmp21
    tmp23 = tl.maximum(tmp6, tmp22, tl.PropagateNan.ALL)
    tmp24 = tl.full([1], -2.0, tl.float64)
    tmp25 = tl.maximum(tmp23, tmp24, tl.PropagateNan.ALL)
    tmp26 = tmp1 - tmp0
    tmp27 = tl.full([1], 0.0, tl.float64)
    tmp28 = tl.maximum(tmp26, tmp27, tl.PropagateNan.ALL)
    tmp29 = tl.full([1], 8.0, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp21 * tmp21
    tmp32 = tmp31 + tmp30
    tmp33 = libdevice.sqrt(tmp32)
    tmp34 = tmp33 + tmp21
    tmp35 = (tmp30 / tmp34)
    tmp36 = -tmp35
    tmp37 = tl.maximum(tmp25, tmp36, tl.PropagateNan.ALL)
    tmp39 = tmp38 - tmp1
    tmp40 = (tmp39 / tmp5)
    tmp41 = tmp19 + tmp21
    tmp42 = tl.minimum(tmp40, tmp41, tl.PropagateNan.ALL)
    tmp43 = tl.full([1], 2.0, tl.float64)
    tmp44 = tl.minimum(tmp42, tmp43, tl.PropagateNan.ALL)
    tmp45 = tl.maximum(tmp39, tmp27, tl.PropagateNan.ALL)
    tmp46 = tmp45 * tmp29
    tmp47 = tmp31 + tmp46
    tmp48 = libdevice.sqrt(tmp47)
    tmp49 = tmp48 + tmp21
    tmp50 = (tmp46 / tmp49)
    tmp51 = tl.minimum(tmp44, tmp50, tl.PropagateNan.ALL)
    tmp53 = tmp52 - tmp1
    tmp54 = (tmp53 / tmp5)
    tmp55 = tl.maximum(tmp54, tmp37, tl.PropagateNan.ALL)
    tmp56 = tl.minimum(tmp55, tmp51, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp37, xmask)
    tl.store(out_ptr1 + (x2), tmp51, xmask)
    tl.store(out_ptr2 + (x2), tmp56, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/xc/cxc7ephbe5t2vius35jbo332omiytizklabbmsw3zw5tmuiv2zwr.py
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
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %arg6_1 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_max_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %unsqueeze_5 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %full_default : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clamp_min_7 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%full_default, %maximum_1), kwargs = {})
#   %clamp_max_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_7, %minimum_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg6_1, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %clamp_max_2), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_6, 1), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %add_5 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_1, %mul_8), kwargs = {})
#   %mul_9 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_6, %add_5), kwargs = {})
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_5, %mul_9), kwargs = {})
#   return %add_6
triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_1 = async_compile.triton('triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 548936}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 27648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex // 27
    x1 = ((xindex // 3) % 9)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr5 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 1e-12, tl.float64)
    tmp3 = tl.maximum(tmp1, tmp2, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 0.0, tl.float64)
    tmp6 = tl.maximum(tmp5, tmp4, tl.PropagateNan.ALL)
    tmp8 = tl.minimum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp11 = tmp10 - tmp8
    tmp12 = tmp9 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = tmp3 * tmp13
    tmp15 = tmp0 + tmp14
    tl.store(out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/3e/c3etsr6zycrvjj7e5pqfhgo5tgmbkrmvmyqc4tbu6xkero26qymn.py
# Topologically Sorted Source Nodes: [s, getitem_8, cos, sin], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos => cos
#   getitem_8 => select
#   s => cat_1, full_default_1, unsqueeze_8, unsqueeze_9
#   sin => sin
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %full_default_1 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select : Tensor "f64[1024, 9][27, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 1), kwargs = {})
#   %cos : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select,), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 2), kwargs = {})
#   %sin : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select,), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 2), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %unsqueeze_8, %unsqueeze_9], -1), kwargs = {})
#   return %cat_1
triton_poi_fused_cos_select_sin_stack_2 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 442368}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 27648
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qk/cqkfln4b2ffmxzfbgq2xwuo27x73rrsatbjqhl2klhuphvvyjyob.py
# Topologically Sorted Source Nodes: [t, getitem_9, cos_1, sin_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_1 => cos_1
#   getitem_9 => select_1
#   sin_1 => sin_1
#   t => cat_2, full_default_2, unsqueeze_11, unsqueeze_12
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %full_default_2 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_1 : Tensor "f64[1024, 9][27, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 2), kwargs = {})
#   %cos_1 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_1, 2), kwargs = {})
#   %sin_1 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_1,), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_11, %unsqueeze_12], -1), kwargs = {})
#   return %cat_2
triton_poi_fused_cos_select_sin_stack_3 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 442368}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 27648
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qo/cqoaic6mxb2zx6zvcobwhcnc24c5bnteanrzerbc5ihh5axywslf.py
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
#   %bmm_1 : Tensor "f64[9216, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_5 : Tensor "f64[1024, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 9, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[1024, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [1024, 9, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %atan2 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_2, %getitem_1), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div_5 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %hypot), kwargs = {})
#   %clamp_min_8 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_5, -1), kwargs = {})
#   %clamp_max_3 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_8, 1), kwargs = {})
#   %acos : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_3,), kwargs = {})
#   %sub_8 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_8, 2), kwargs = {})
#   %add_7 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2, %acos), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_7, 2), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20], -1), kwargs = {})
#   %add_8 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_3, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_8, 6.283185307179586), kwargs = {})
#   %sub_9 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   return %sub_9
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_4 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 294912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18432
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ly/clyozfmqlpw4drof4nwgsr7cqq5q7upikiwqpgbbrd3fp6zq2a47.py
# Topologically Sorted Source Nodes: [getitem_16, q, getitem_17, abs_1, admissible, getitem_13, getitem_14, getitem_15, e, getitem_18], Original ATen: [aten.select, aten.stack, aten.abs, aten.le, aten.where]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   admissible => le
#   e => where
#   getitem_13 => select_2
#   getitem_14 => select_3
#   getitem_15 => select_4
#   getitem_16 => select_5
#   getitem_17 => select_6
#   getitem_18 => select_7
#   q => cat_4, full_default_3, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %sub_9 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0" = PlaceHolder[target=sub_9]
#   %select_5 : Tensor "f64[1024, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 0), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_5, 2), kwargs = {})
#   %select_6 : Tensor "f64[1024, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %abs_1 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_9,), kwargs = {})
#   %le : Tensor "b8[1024, 9, 2][18, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %select_2 : Tensor "b8[1024, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le, 2, 0), kwargs = {})
#   %select_3 : Tensor "f64[1024, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_9, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[1024, 9][18, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_9, 2, 1), kwargs = {})
#   %where : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_2, %select_3, %select_4), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 2), kwargs = {})
#   %select_7 : Tensor "f64[1024, 9][27, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_6, 2, 2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 9, 1][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 2), kwargs = {})
#   %full_default_3 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_4 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %full_default_3], -1), kwargs = {})
#   return %cat_4
triton_poi_fused_abs_le_select_stack_where_5 = async_compile.triton('triton_poi_fused_abs_le_select_stack_where_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_le_select_stack_where_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 737280}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_le_select_stack_where_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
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
    tl.store(out_ptr0 + (x2), tmp39, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/rm/crm3yqcug6xwsfji72tutw6slwaryf2f6cq6lfsdkr5nths4chxy.py
# Topologically Sorted Source Nodes: [clamp_min, h, einsum, unbind, sub_7, radius, ratio, abs_1, admissible, getitem_19, sub_12, getitem_20, rates, abs_5, amax, isfinite, all_1, sub_10, ge, all_2, and_, add_9, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_11, ge_2, all_4, and__6, add_10, le_3, all_5, valid, abs_3, le_4, all_6, valid_1, getitem_21, sub_13, getitem_22, acceleration, abs_4, le_5, all_7, valid_2, le_6, all_8, getitem_23, valid_3], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.sub, aten.amax, aten.eq, aten.ne, aten.mul, aten.all, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_4
#   abs_3 => abs_5
#   abs_4 => abs_6
#   abs_5 => abs_7
#   acceleration => div_7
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
#   clamp_min => clamp_min
#   einsum => permute_8, view_5, view_6
#   elbow => mul_10, sum_1, view_7, view_8
#   eq => eq_2
#   ge => ge
#   ge_1 => ge_1
#   ge_2 => ge_2
#   getitem_19 => unsqueeze_26
#   getitem_20 => unsqueeze_27
#   getitem_21 => unsqueeze_28
#   getitem_22 => unsqueeze_29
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
#   radius => hypot
#   rates => div_6
#   ratio => div_5
#   sub_10 => sub_10
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_7 => sub_7
#   sum_1 => sum_2
#   unbind => unbind
#   valid => bitwise_and_7
#   valid_1 => bitwise_and_8
#   valid_2 => bitwise_and_9
#   valid_3 => bitwise_and_10
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %bitwise_and : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bmm_1 : Tensor "f64[9216, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %bitwise_and_2 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_2]
#   %sub_9 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0" = PlaceHolder[target=sub_9]
#   %cat_1 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_4 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=cat_4]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg11_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %bitwise_and_5 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=bitwise_and_5]
#   %any_4 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=any_4]
#   %any_5 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=any_5]
#   %any_6 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=any_6]
#   %any_7 : Tensor "b8[1024, 9][9, 1]cuda:0" = PlaceHolder[target=any_7]
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %view_5 : Tensor "f64[1024, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 9, 3, 1, 1]), kwargs = {})
#   %permute_8 : Tensor "f64[1024, 9, 3, 1, 1][27, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 1, 2, 4, 3]), kwargs = {})
#   %view_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_8, [1024, 9, 3]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -1), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem), kwargs = {})
#   %hypot : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_1, %getitem_2), kwargs = {})
#   %div_5 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %hypot), kwargs = {})
#   %abs_1 : Tensor "f64[1024, 9, 2][18, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_9,), kwargs = {})
#   %le : Tensor "b8[1024, 9, 2][18, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1.5707963257948965), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %sub_12 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %unsqueeze_26), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_6 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_12, %unsqueeze_27), kwargs = {})
#   %abs_7 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_6,), kwargs = {})
#   %amax : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%abs_7, [-1]), kwargs = {})
#   %eq : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_6, %add_6), kwargs = {})
#   %abs_2 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_6,), kwargs = {})
#   %ne : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_2, inf), kwargs = {})
#   %mul_11 : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %logical_not : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_11,), kwargs = {})
#   %any_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %sub_10 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_6, %sub_10), kwargs = {})
#   %logical_not_2 : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge,), kwargs = {})
#   %any_2 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, -1), kwargs = {})
#   %logical_not_3 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %bitwise_and : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_1, %logical_not_3), kwargs = {})
#   %add_9 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_1 : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_6, %add_9), kwargs = {})
#   %logical_not_4 : Tensor "b8[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_1,), kwargs = {})
#   %any_3 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, -1), kwargs = {})
#   %logical_not_5 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %logical_not_5), kwargs = {})
#   %eq_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_5, %div_5), kwargs = {})
#   %abs_3 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_5,), kwargs = {})
#   %ne_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_3, inf), kwargs = {})
#   %mul_12 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %mul_12), kwargs = {})
#   %abs_4 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_5,), kwargs = {})
#   %le_2 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_4, 1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %le_2), kwargs = {})
#   %sum_2 : Tensor "i64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le, [-1]), kwargs = {})
#   %eq_2 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_2, 1), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %eq_2), kwargs = {})
#   %view_7 : Tensor "f64[9216, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [9216, 3]), kwargs = {})
#   %mul_10 : Tensor "f64[9216, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %arg8_1), kwargs = {})
#   %sum_1 : Tensor "f64[9216][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_10, [1]), kwargs = {})
#   %view_8 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [1024, 9]), kwargs = {})
#   %ge_1 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_8, 0.7949999999), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ge_1), kwargs = {})
#   %sub_11 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_4, %sub_11), kwargs = {})
#   %logical_not_6 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_2,), kwargs = {})
#   %any_4 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, -1), kwargs = {})
#   %logical_not_7 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_7), kwargs = {})
#   %add_10 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_3 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_4, %add_10), kwargs = {})
#   %logical_not_8 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_3,), kwargs = {})
#   %any_5 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, -1), kwargs = {})
#   %logical_not_9 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %logical_not_9), kwargs = {})
#   %abs_5 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_6,), kwargs = {})
#   %le_4 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_5, 2.000000001), kwargs = {})
#   %logical_not_10 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_4,), kwargs = {})
#   %any_6 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_10, -1), kwargs = {})
#   %logical_not_11 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_6,), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %logical_not_11), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1024, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %sub_13 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_6, %unsqueeze_28), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_7 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_13, %unsqueeze_29), kwargs = {})
#   %abs_6 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_7,), kwargs = {})
#   %le_5 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_6, 4.00000001), kwargs = {})
#   %logical_not_12 : Tensor "b8[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_5,), kwargs = {})
#   %any_7 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_12, -1), kwargs = {})
#   %logical_not_13 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_7,), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %logical_not_13), kwargs = {})
#   %le_6 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%maximum_1, %minimum_1), kwargs = {})
#   %logical_not_14 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_6,), kwargs = {})
#   %any_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_14, -1), kwargs = {})
#   %logical_not_15 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_8,), kwargs = {})
#   %unsqueeze_30 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%logical_not_15, 1), kwargs = {})
#   %bitwise_and_10 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %unsqueeze_30), kwargs = {})
#   return %bitwise_and,%bitwise_and_2,%bitwise_and_5,%any_4,%any_5,%amax,%any_6,%any_7,%bitwise_and_10
triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6 = async_compile.triton('triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 52, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 174080}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9216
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
    tmp208 = tl.load(in_ptr10 + (5*x2), xmask, eviction_policy='evict_last')
    tmp210 = tl.load(in_ptr11 + (x2), xmask, eviction_policy='evict_last')
    tmp215 = tl.load(in_ptr10 + (1 + 5*x2), xmask, eviction_policy='evict_last')
    tmp220 = tl.load(in_ptr10 + (2 + 5*x2), xmask, eviction_policy='evict_last')
    tmp225 = tl.load(in_ptr10 + (3 + 5*x2), xmask, eviction_policy='evict_last')
    tmp230 = tl.load(in_ptr10 + (4 + 5*x2), xmask, eviction_policy='evict_last')
    tmp260 = tl.load(in_ptr12 + (5*x2), xmask, eviction_policy='evict_last')
    tmp269 = tl.load(in_ptr12 + (1 + 5*x2), xmask, eviction_policy='evict_last')
    tmp278 = tl.load(in_ptr12 + (2 + 5*x2), xmask, eviction_policy='evict_last')
    tmp287 = tl.load(in_ptr12 + (3 + 5*x2), xmask, eviction_policy='evict_last')
    tmp296 = tl.load(in_ptr12 + (4 + 5*x2), xmask, eviction_policy='evict_last')
    tmp313 = tl.load(in_ptr13 + (3*x2), xmask, eviction_policy='evict_last')
    tmp314 = tl.load(in_ptr14 + (3*x2), xmask, eviction_policy='evict_last')
    tmp319 = tl.load(in_ptr13 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp320 = tl.load(in_ptr14 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp326 = tl.load(in_ptr13 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp327 = tl.load(in_ptr14 + (2 + 3*x2), xmask, eviction_policy='evict_last')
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
    tmp209 = tmp124 - tmp208
    tmp211 = tl.full([1], 1e-12, tl.float64)
    tmp212 = tl.maximum(tmp210, tmp211, tl.PropagateNan.ALL)
    tmp213 = (tmp209 / tmp212)
    tmp214 = tl_math.abs(tmp213)
    tmp216 = tmp133 - tmp215
    tmp217 = (tmp216 / tmp212)
    tmp218 = tl_math.abs(tmp217)
    tmp219 = tl.maximum(tmp214, tmp218, tl.PropagateNan.ALL)
    tmp221 = tmp142 - tmp220
    tmp222 = (tmp221 / tmp212)
    tmp223 = tl_math.abs(tmp222)
    tmp224 = tl.maximum(tmp219, tmp223, tl.PropagateNan.ALL)
    tmp226 = tmp151 - tmp225
    tmp227 = (tmp226 / tmp212)
    tmp228 = tl_math.abs(tmp227)
    tmp229 = tl.maximum(tmp224, tmp228, tl.PropagateNan.ALL)
    tmp231 = tmp160 - tmp230
    tmp232 = (tmp231 / tmp212)
    tmp233 = tl_math.abs(tmp232)
    tmp234 = tl.maximum(tmp229, tmp233, tl.PropagateNan.ALL)
    tmp235 = tl.full([1], 2.000000001, tl.float64)
    tmp236 = tmp214 <= tmp235
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp218 <= tmp235
    tmp241 = tmp240 == 0
    tmp242 = tmp241.to(tl.int64)
    tmp243 = (tmp242 != 0)
    tmp244 = tmp239 | tmp243
    tmp245 = tmp223 <= tmp235
    tmp246 = tmp245 == 0
    tmp247 = tmp246.to(tl.int64)
    tmp248 = (tmp247 != 0)
    tmp249 = tmp244 | tmp248
    tmp250 = tmp228 <= tmp235
    tmp251 = tmp250 == 0
    tmp252 = tmp251.to(tl.int64)
    tmp253 = (tmp252 != 0)
    tmp254 = tmp249 | tmp253
    tmp255 = tmp233 <= tmp235
    tmp256 = tmp255 == 0
    tmp257 = tmp256.to(tl.int64)
    tmp258 = (tmp257 != 0)
    tmp259 = tmp254 | tmp258
    tmp261 = tmp213 - tmp260
    tmp262 = (tmp261 / tmp212)
    tmp263 = tl_math.abs(tmp262)
    tmp264 = tl.full([1], 4.00000001, tl.float64)
    tmp265 = tmp263 <= tmp264
    tmp266 = tmp265 == 0
    tmp267 = tmp266.to(tl.int64)
    tmp268 = (tmp267 != 0)
    tmp270 = tmp217 - tmp269
    tmp271 = (tmp270 / tmp212)
    tmp272 = tl_math.abs(tmp271)
    tmp273 = tmp272 <= tmp264
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp277 = tmp268 | tmp276
    tmp279 = tmp222 - tmp278
    tmp280 = (tmp279 / tmp212)
    tmp281 = tl_math.abs(tmp280)
    tmp282 = tmp281 <= tmp264
    tmp283 = tmp282 == 0
    tmp284 = tmp283.to(tl.int64)
    tmp285 = (tmp284 != 0)
    tmp286 = tmp277 | tmp285
    tmp288 = tmp227 - tmp287
    tmp289 = (tmp288 / tmp212)
    tmp290 = tl_math.abs(tmp289)
    tmp291 = tmp290 <= tmp264
    tmp292 = tmp291 == 0
    tmp293 = tmp292.to(tl.int64)
    tmp294 = (tmp293 != 0)
    tmp295 = tmp286 | tmp294
    tmp297 = tmp232 - tmp296
    tmp298 = (tmp297 / tmp212)
    tmp299 = tl_math.abs(tmp298)
    tmp300 = tmp299 <= tmp264
    tmp301 = tmp300 == 0
    tmp302 = tmp301.to(tl.int64)
    tmp303 = (tmp302 != 0)
    tmp304 = tmp295 | tmp303
    tmp305 = tmp168 == 0
    tmp306 = tmp123 & tmp305
    tmp307 = tmp207 == 0
    tmp308 = tmp306 & tmp307
    tmp309 = tmp259 == 0
    tmp310 = tmp308 & tmp309
    tmp311 = tmp304 == 0
    tmp312 = tmp310 & tmp311
    tmp315 = tmp313 <= tmp314
    tmp316 = tmp315 == 0
    tmp317 = tmp316.to(tl.int64)
    tmp318 = (tmp317 != 0)
    tmp321 = tmp319 <= tmp320
    tmp322 = tmp321 == 0
    tmp323 = tmp322.to(tl.int64)
    tmp324 = (tmp323 != 0)
    tmp325 = tmp318 | tmp324
    tmp328 = tmp326 <= tmp327
    tmp329 = tmp328 == 0
    tmp330 = tmp329.to(tl.int64)
    tmp331 = (tmp330 != 0)
    tmp332 = tmp325 | tmp331
    tmp333 = tmp332 == 0
    tmp334 = tmp312 & tmp333
    tl.store(out_ptr2 + (x0), tmp234, xmask)
    tl.store(in_out_ptr0 + (x0), tmp334, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/4u/c4ux4z4uhsnojiafenm4niyknoo3cguillzkvmp6hnfnbmt4r57i.py
# Topologically Sorted Source Nodes: [clamp_min, h, zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, getitem_28, t_1, mul_10, mul_11, truediv_8, ceil, length, getitem_25, age, add_11, mul_12, getitem_26, mul_13, truediv_9, progress, mul_14, getitem_29, getitem_30, mul_15], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.zeros_like, aten.clamp, aten.sub, aten.mul, aten.add, aten.div, aten.ceil, aten.minimum]
# Source node to ATen node mapping:
#   add_11 => add_11
#   age => minimum_2
#   brake => clamp_max_2, clamp_min_7
#   candidates => add_5
#   ceil => ceil
#   clamp_min => clamp_min
#   getitem_25 => unsqueeze_33
#   getitem_26 => unsqueeze_34
#   getitem_28 => unsqueeze_36
#   getitem_29 => unsqueeze_37
#   getitem_3 => unsqueeze_1
#   getitem_30 => unsqueeze_38
#   getitem_4 => unsqueeze_2, unsqueeze_3
#   getitem_5 => unsqueeze_4
#   h => unsqueeze
#   length => clamp_max_4, clamp_min_9
#   mul_10 => mul_13
#   mul_11 => mul_14
#   mul_12 => mul_15
#   mul_13 => mul_16
#   mul_14 => mul_17
#   mul_15 => mul_18
#   mul_8 => mul_8
#   progress => sub_14
#   sub_6 => sub_6
#   t_1 => unsqueeze_31, unsqueeze_32
#   truediv_8 => div_8
#   truediv_9 => div_9
#   zeros_like => full_default
# Graph fragment:
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg12_1 : Tensor "f64[51][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %amax : Tensor "f64[1024, 9][9, 1]cuda:0" = PlaceHolder[target=amax]
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %arg6_1 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_max_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %full_default : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clamp_min_7 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%full_default, %maximum_1), kwargs = {})
#   %clamp_max_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_7, %minimum_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg6_1, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %clamp_max_2), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_6, 1), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %add_5 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_1, %mul_8), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1, 51][51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, 0), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1, 1, 51][51, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 1), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %div_8 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %ceil : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_8,), kwargs = {})
#   %clamp_min_9 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %clamp_max_4 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_9, 51), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_4, 2), kwargs = {})
#   %minimum_2 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.minimum.default](args = (%unsqueeze_32, %unsqueeze_33), kwargs = {})
#   %add_11 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%minimum_2, 1), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%minimum_2, %add_11), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_4, 2), kwargs = {})
#   %mul_16 : Tensor "f64[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_34, 2), kwargs = {})
#   %div_9 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_15, %mul_16), kwargs = {})
#   %sub_14 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_2, %div_9), kwargs = {})
#   %mul_17 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_36, %sub_14), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_17, 3), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 2), kwargs = {})
#   %mul_18 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_37, %unsqueeze_38), kwargs = {})
#   return %mul_18
triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7 = async_compile.triton('triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22716896}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1410048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 1377
    x1 = ((xindex // 3) % 51)
    x5 = xindex // 153
    x0 = (xindex % 3)
    x2 = ((xindex // 153) % 9)
    x7 = (xindex % 1377)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x5), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr3 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr4 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr5 + (x2), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr6 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 1e-12, tl.float64)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 2.0, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 4.0, tl.float64)
    tmp8 = tmp2 * tmp7
    tmp9 = (tmp6 / tmp8)
    tmp10 = libdevice.ceil(tmp9)
    tmp11 = tl.full([1], 1.0, tl.float64)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 51.0, tl.float64)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp3, tmp14, tl.PropagateNan.ALL)
    tmp16 = tmp15 + tmp11
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 * tmp5
    tmp19 = (tmp17 / tmp18)
    tmp20 = tmp15 - tmp19
    tmp21 = tmp2 * tmp20
    tmp23 = tl.full([1], 0.0, tl.float64)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp26 = tl.minimum(tmp24, tmp25, tl.PropagateNan.ALL)
    tmp29 = tmp28 - tmp26
    tmp30 = tmp27 * tmp29
    tmp31 = tmp26 + tmp30
    tmp32 = tmp21 * tmp31
    tl.store(out_ptr0 + (x7 + 1392*x3), tmp32, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7n/c7nbkroobpogvq6szz4kso23iksornshusi34gpzpay6ara5ri64.py
# Topologically Sorted Source Nodes: [s_1, getitem_27, tail_q, getitem_31, cos_2, sin_2], Original ATen: [aten.stack, aten.unsqueeze, aten.add, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_2 => cos_2
#   getitem_27 => unsqueeze_35
#   getitem_31 => select_8
#   s_1 => cat_5, full_default_4, unsqueeze_40, unsqueeze_41
#   sin_2 => sin_2
#   tail_q => add_12
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %mul_18 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=mul_18]
#   %full_default_4 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_35 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_18), kwargs = {})
#   %select_8 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 1), kwargs = {})
#   %cos_2 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_2, 3), kwargs = {})
#   %sin_2 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_2, 3), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_40, %unsqueeze_41], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_add_cos_select_sin_stack_unsqueeze_8 = async_compile.triton('triton_poi_fused_add_cos_select_sin_stack_unsqueeze_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_select_sin_stack_unsqueeze_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22560768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_select_sin_stack_unsqueeze_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1410048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x5 = xindex // 153
    x3 = xindex // 1377
    x6 = ((xindex // 3) % 459)
    x7 = (xindex % 1377)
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
    tmp14 = tl.load(in_ptr0 + (1 + 3*x5), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.load(in_ptr1 + (1 + 3*x6 + 1392*x3), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.cos(tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp13, tmp17, tmp18)
    tmp20 = tmp0 >= tmp11
    tmp21 = tl.full([1], 3, tl.int64)
    tmp22 = tmp0 < tmp21
    tmp23 = tl.load(in_ptr0 + (1 + 3*x5), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr1 + (1 + 3*x6 + 1392*x3), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = libdevice.sin(tmp25)
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp20, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp19, tmp28)
    tmp30 = tl.where(tmp6, tmp9, tmp29)
    tl.store(out_ptr0 + (x7 + 1392*x3), tmp30, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kq/ckqddetjqp3pn57zyzganuekfvvjjxqakxuxogusgevcagge3tn2.py
# Topologically Sorted Source Nodes: [s_1, getitem_27, tail_q, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.unsqueeze, aten.add, aten.select, aten.cos, aten.sin, aten.view, aten.bmm]
# Source node to ATen node mapping:
#   cos_2 => cos_2
#   einsum_1 => mm_default_1, squeeze_dim_2, squeeze_dim_3, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, view_10, view_9
#   getitem_27 => unsqueeze_35
#   getitem_31 => select_8
#   s_1 => cat_5, full_default_4, unsqueeze_40, unsqueeze_41
#   sin_2 => sin_2
#   tail_q => add_12
# Graph fragment:
#   %cat_5 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %full_default_4 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_35 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_18), kwargs = {})
#   %select_8 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 1), kwargs = {})
#   %cos_2 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_2, 3), kwargs = {})
#   %sin_2 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_2, 3), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_40, %unsqueeze_41], -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1024, 9, 51, 3, 1][1377, 153, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_5, 4), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1024, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_45, 5), kwargs = {})
#   %view_9 : Tensor "f64[1, 470016, 3][1410048, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_46, [1, 470016, 3]), kwargs = {})
#   %squeeze_dim_2 : Tensor "f64[470016, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_9, 0), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[3, 3, 3, 1][9, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, 3), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[3, 3, 3, 1, 1][9, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_47, 4), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[3, 3, 3, 1, 1, 1][9, 3, 1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, 5), kwargs = {})
#   %view_10 : Tensor "f64[1, 3, 9][27, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_49, [1, 3, 9]), kwargs = {})
#   %squeeze_dim_3 : Tensor "f64[3, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_10, 0), kwargs = {})
#   %mm_default_1 : Tensor "f64[470016, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%squeeze_dim_2, %squeeze_dim_3), kwargs = {})
#   return %buf13
triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9 = async_compile.triton('triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 33841152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1410048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*((x1 % 459)) + 1392*(x1 // 459)), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tu/ctuyj7ocawvruz5w6nseohcjfqaeub4ixkv5rvmc4mmlrqcvaydz.py
# Topologically Sorted Source Nodes: [getitem_27, tail_q, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.unsqueeze, aten.add, aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_3 => cos_3
#   getitem_27 => unsqueeze_35
#   getitem_32 => select_9
#   sin_3 => sin_3
#   t_2 => cat_6, full_default_5, unsqueeze_43, unsqueeze_44
#   tail_q => add_12
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %mul_18 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=mul_18]
#   %unsqueeze_35 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_18), kwargs = {})
#   %full_default_5 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 51, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_9 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 2), kwargs = {})
#   %cos_3 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_9,), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_3, 3), kwargs = {})
#   %sin_3 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_9,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_3, 3), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_43, %unsqueeze_44], -1), kwargs = {})
#   return %cat_6
triton_poi_fused_add_cos_select_sin_stack_unsqueeze_10 = async_compile.triton('triton_poi_fused_add_cos_select_sin_stack_unsqueeze_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_select_sin_stack_unsqueeze_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22560768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_select_sin_stack_unsqueeze_10(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1410048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x5 = xindex // 153
    x3 = xindex // 1377
    x6 = ((xindex // 3) % 459)
    x7 = (xindex % 1377)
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
    tmp14 = tl.load(in_ptr0 + (2 + 3*x5), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.load(in_ptr1 + (2 + 3*x6 + 1392*x3), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.cos(tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp13, tmp17, tmp18)
    tmp20 = tmp0 >= tmp11
    tmp21 = tl.full([1], 3, tl.int64)
    tmp22 = tmp0 < tmp21
    tmp23 = tl.load(in_ptr0 + (2 + 3*x5), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr1 + (2 + 3*x6 + 1392*x3), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = libdevice.sin(tmp25)
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp20, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp19, tmp28)
    tmp30 = tl.where(tmp6, tmp9, tmp29)
    tl.store(out_ptr0 + (x7 + 1392*x3), tmp30, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/km/ckmas6gembffql5su6ma23g7w3vnbvypsl4gfgqe6bhmagd5jr7n.py
# Topologically Sorted Source Nodes: [einsum_1, unbind_1, sub_15, radius_1, ratio_1, phi_1, clamp_4, angle_1, sub_16, roots_2, add_13, add_14, remainder_1, roots_3], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_13 => add_13
#   add_14 => add_14
#   angle_1 => acos_1
#   clamp_4 => clamp_max_5, clamp_min_10
#   einsum_1 => permute_17, view_14, view_15
#   phi_1 => atan2_1
#   radius_1 => hypot_1
#   ratio_1 => div_10
#   remainder_1 => remainder_1
#   roots_2 => cat_7, unsqueeze_52, unsqueeze_53
#   roots_3 => sub_17
#   sub_15 => sub_15
#   sub_16 => sub_16
#   unbind_1 => unbind_1
# Graph fragment:
#   %bmm_3 : Tensor "f64[470016, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %view_14 : Tensor "f64[1024, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 9, 51, 3, 1, 1]), kwargs = {})
#   %permute_17 : Tensor "f64[1024, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_15 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [1024, 9, 51, 3]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_15, -1), kwargs = {})
#   %sub_15 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_3), kwargs = {})
#   %hypot_1 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_4, %getitem_5), kwargs = {})
#   %div_10 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_15, %hypot_1), kwargs = {})
#   %atan2_1 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_5, %getitem_4), kwargs = {})
#   %clamp_min_10 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_10, -1), kwargs = {})
#   %clamp_max_5 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_10, 1), kwargs = {})
#   %acos_1 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_5,), kwargs = {})
#   %sub_16 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2_1, %acos_1), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_16, 3), kwargs = {})
#   %add_13 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2_1, %acos_1), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_13, 3), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_52, %unsqueeze_53], -1), kwargs = {})
#   %add_14 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_7, 3.141592653589793), kwargs = {})
#   %remainder_1 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_14, 6.283185307179586), kwargs = {})
#   %sub_17 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder_1, 3.141592653589793), kwargs = {})
#   return %sub_17
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 15040512}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 940032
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qh/cqhi4zxl4ia7utfnspy7zgez7s3xveonfkkmkjy3vju5z7k2uaoo.py
# Topologically Sorted Source Nodes: [getitem_27, tail_q, abs_6, admissible_1, getitem_39, q_1, getitem_40, getitem_36, getitem_37, getitem_38, e_1, getitem_41], Original ATen: [aten.unsqueeze, aten.add, aten.abs, aten.le, aten.select, aten.stack, aten.where]
# Source node to ATen node mapping:
#   abs_6 => abs_8
#   admissible_1 => le_7
#   e_1 => where_1
#   getitem_27 => unsqueeze_35
#   getitem_36 => select_10
#   getitem_37 => select_11
#   getitem_38 => select_12
#   getitem_39 => select_13
#   getitem_40 => select_14
#   getitem_41 => select_15
#   q_1 => cat_8, full_default_6, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57
#   tail_q => add_12
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %mul_18 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=mul_18]
#   %sub_17 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0" = PlaceHolder[target=sub_17]
#   %unsqueeze_35 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_18), kwargs = {})
#   %abs_8 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_17,), kwargs = {})
#   %le_7 : Tensor "b8[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_8, 1.5707963257948965), kwargs = {})
#   %select_13 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 0), kwargs = {})
#   %unsqueeze_54 : Tensor "f64[1024, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_13, 3), kwargs = {})
#   %select_14 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 1), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[1024, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_14, 3), kwargs = {})
#   %select_10 : Tensor "b8[1024, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le_7, 3, 0), kwargs = {})
#   %select_11 : Tensor "f64[1024, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_17, 3, 0), kwargs = {})
#   %select_12 : Tensor "f64[1024, 9, 51][918, 102, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_17, 3, 1), kwargs = {})
#   %where_1 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_10, %select_11, %select_12), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_1, 3), kwargs = {})
#   %select_15 : Tensor "f64[1024, 9, 51][1377, 153, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_12, 3, 2), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[1024, 9, 51, 1][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_15, 3), kwargs = {})
#   %full_default_6 : Tensor "f64[1024, 9, 51, 1][459, 51, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 9, 51, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_8 : Tensor "f64[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_54, %unsqueeze_55, %unsqueeze_56, %unsqueeze_57, %full_default_6], -1), kwargs = {})
#   return %cat_8
triton_poi_fused_abs_add_le_select_stack_unsqueeze_where_12 = async_compile.triton('triton_poi_fused_abs_add_le_select_stack_unsqueeze_where_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_le_select_stack_unsqueeze_where_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 37601280}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_le_select_stack_unsqueeze_where_12(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2350080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x5 = xindex // 255
    x3 = xindex // 2295
    x6 = ((xindex // 5) % 459)
    x7 = xindex // 5
    x8 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (3*x5), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (3*x6 + 1392*x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tmp4 >= tmp5
    tmp13 = tl.full([1], 2, tl.int64)
    tmp14 = tmp4 < tmp13
    tmp15 = tmp12 & tmp14
    tmp16 = tl.load(in_ptr0 + (1 + 3*x5), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.load(in_ptr1 + (1 + 3*x6 + 1392*x3), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp15, tmp18, tmp19)
    tmp21 = tmp4 >= tmp13
    tmp22 = tl.full([1], 3, tl.int64)
    tmp23 = tmp4 < tmp22
    tmp24 = tmp21 & tmp23
    tmp25 = tl.load(in_ptr2 + (2*x7), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl_math.abs(tmp25)
    tmp27 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp28 = tmp26 <= tmp27
    tmp29 = tl.load(in_ptr2 + (1 + 2*x7), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.where(tmp28, tmp25, tmp29)
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp24, tmp30, tmp31)
    tmp33 = tmp4 >= tmp22
    tmp34 = tl.full([1], 4, tl.int64)
    tmp35 = tmp4 < tmp34
    tmp36 = tmp33 & tmp35
    tmp37 = tl.load(in_ptr0 + (2 + 3*x5), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.load(in_ptr1 + (2 + 3*x6 + 1392*x3), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = tmp37 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp36, tmp39, tmp40)
    tmp42 = tmp0 >= tmp34
    tmp43 = tl.full([1], 5, tl.int64)
    tmp44 = tmp0 < tmp43
    tmp45 = tl.full([1], 0.0, tl.float64)
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp42, tmp45, tmp46)
    tmp48 = tl.where(tmp36, tmp41, tmp47)
    tmp49 = tl.where(tmp24, tmp32, tmp48)
    tmp50 = tl.where(tmp15, tmp20, tmp49)
    tmp51 = tl.where(tmp6, tmp11, tmp50)
    tl.store(out_ptr0 + (x8), tmp51, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/3n/c3n3c265ie3ewyparypdzonn3o6ei3fenrnlvpjudugyripksp6v.py
# Topologically Sorted Source Nodes: [getitem_27, tail_q, einsum_1, unbind_1, isfinite_2, all_9, sub_18, ge_3, all_10, and__8, add_15, le_8, all_11, and__9, sub_15, radius_1, ratio_1, isfinite_3, and__10, abs_7, le_9, and__11, abs_6, admissible_1, sum_2, eq_1, and__12, elbow_1, ge_4, and__13, sub_19, ge_5, all_12, and__14, add_16, le_10, all_13, valid_4], Original ATen: [aten.unsqueeze, aten.add, aten.view, aten.permute, aten.unbind, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten._unsafe_view]
# Source node to ATen node mapping:
#   abs_6 => abs_8
#   abs_7 => abs_11
#   add_15 => add_15
#   add_16 => add_16
#   admissible_1 => le_7
#   all_10 => any_10, logical_not_18, logical_not_19
#   all_11 => any_11, logical_not_20, logical_not_21
#   all_12 => any_12, logical_not_22, logical_not_23
#   all_13 => any_13, logical_not_24, logical_not_25
#   all_9 => any_9, logical_not_16, logical_not_17
#   and__10 => bitwise_and_13
#   and__11 => bitwise_and_14
#   and__12 => bitwise_and_15
#   and__13 => bitwise_and_16
#   and__14 => bitwise_and_17
#   and__8 => bitwise_and_11
#   and__9 => bitwise_and_12
#   einsum_1 => permute_17, view_14, view_15
#   elbow_1 => mul_19, sum_3, view_16, view_17
#   eq_1 => eq_5
#   ge_3 => ge_3
#   ge_4 => ge_4
#   ge_5 => ge_5
#   getitem_27 => unsqueeze_35
#   isfinite_2 => abs_9, eq_3, mul_20, ne_2
#   isfinite_3 => abs_10, eq_4, mul_21, ne_3
#   le_10 => le_10
#   le_8 => le_8
#   le_9 => le_9
#   radius_1 => hypot_1
#   ratio_1 => div_10
#   sub_15 => sub_15
#   sub_18 => sub_18
#   sub_19 => sub_19
#   sum_2 => sum_4
#   tail_q => add_12
#   unbind_1 => unbind_1
#   valid_4 => bitwise_and_18
# Graph fragment:
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %mul_18 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=mul_18]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %any_9 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_9]
#   %any_10 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_10]
#   %any_11 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_11]
#   %bmm_3 : Tensor "f64[470016, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %sub_17 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0" = PlaceHolder[target=sub_17]
#   %cat_8 : Tensor "f64[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0" = PlaceHolder[target=cat_8]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bitwise_and_15 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=bitwise_and_15]
#   %cat_5 : Tensor "f64[1024, 9, 51, 3][1392, 153, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %any_12 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_12]
#   %any_13 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0" = PlaceHolder[target=any_13]
#   %unsqueeze_35 : Tensor "f64[1024, 9, 1, 3][27, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_35, %mul_18), kwargs = {})
#   %view_14 : Tensor "f64[1024, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 9, 51, 3, 1, 1]), kwargs = {})
#   %permute_17 : Tensor "f64[1024, 9, 51, 3, 1, 1][1377, 153, 3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %view_15 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [1024, 9, 51, 3]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_15, -1), kwargs = {})
#   %eq_3 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_12, %add_12), kwargs = {})
#   %abs_9 : Tensor "f64[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_12,), kwargs = {})
#   %ne_2 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_9, inf), kwargs = {})
#   %mul_20 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_3, %ne_2), kwargs = {})
#   %logical_not_16 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_20,), kwargs = {})
#   %any_9 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_16, -1), kwargs = {})
#   %logical_not_17 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_9,), kwargs = {})
#   %sub_18 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge_3 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_12, %sub_18), kwargs = {})
#   %logical_not_18 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_3,), kwargs = {})
#   %any_10 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_18, -1), kwargs = {})
#   %logical_not_19 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_10,), kwargs = {})
#   %bitwise_and_11 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_17, %logical_not_19), kwargs = {})
#   %add_15 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_8 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_12, %add_15), kwargs = {})
#   %logical_not_20 : Tensor "b8[1024, 9, 51, 3][1377, 153, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_8,), kwargs = {})
#   %any_11 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_20, -1), kwargs = {})
#   %logical_not_21 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_11,), kwargs = {})
#   %bitwise_and_12 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_11, %logical_not_21), kwargs = {})
#   %sub_15 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_3), kwargs = {})
#   %hypot_1 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_4, %getitem_5), kwargs = {})
#   %div_10 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_15, %hypot_1), kwargs = {})
#   %eq_4 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_10, %div_10), kwargs = {})
#   %abs_10 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_10,), kwargs = {})
#   %ne_3 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_10, inf), kwargs = {})
#   %mul_21 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_4, %ne_3), kwargs = {})
#   %bitwise_and_13 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_12, %mul_21), kwargs = {})
#   %abs_11 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_10,), kwargs = {})
#   %le_9 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_11, 1), kwargs = {})
#   %bitwise_and_14 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %le_9), kwargs = {})
#   %abs_8 : Tensor "f64[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_17,), kwargs = {})
#   %le_7 : Tensor "b8[1024, 9, 51, 2][918, 102, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_8, 1.5707963257948965), kwargs = {})
#   %sum_4 : Tensor "i64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le_7, [-1]), kwargs = {})
#   %eq_5 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_4, 1), kwargs = {})
#   %bitwise_and_15 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_14, %eq_5), kwargs = {})
#   %view_16 : Tensor "f64[470016, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [470016, 3]), kwargs = {})
#   %mul_19 : Tensor "f64[470016, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_16, %arg8_1), kwargs = {})
#   %sum_3 : Tensor "f64[470016][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_19, [1]), kwargs = {})
#   %view_17 : Tensor "f64[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_3, [1024, 9, 51]), kwargs = {})
#   %ge_4 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%view_17, 0.7949999999), kwargs = {})
#   %bitwise_and_16 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_15, %ge_4), kwargs = {})
#   %sub_19 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_5 : Tensor "b8[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_8, %sub_19), kwargs = {})
#   %logical_not_22 : Tensor "b8[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_5,), kwargs = {})
#   %any_12 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_22, -1), kwargs = {})
#   %logical_not_23 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_12,), kwargs = {})
#   %bitwise_and_17 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_16, %logical_not_23), kwargs = {})
#   %add_16 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_10 : Tensor "b8[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_8, %add_16), kwargs = {})
#   %logical_not_24 : Tensor "b8[1024, 9, 51, 5][2295, 255, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_10,), kwargs = {})
#   %any_13 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_24, -1), kwargs = {})
#   %logical_not_25 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_13,), kwargs = {})
#   %bitwise_and_18 : Tensor "b8[1024, 9, 51][459, 51, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_17, %logical_not_25), kwargs = {})
#   return %any_9,%any_10,%any_11,%bitwise_and_15,%any_12,%any_13,%bitwise_and_18
triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13 = async_compile.triton('triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 38, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 940032}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 470016
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x5 = xindex // 51
    x2 = xindex // 459
    x4 = (xindex % 459)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x5), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (1 + 3*x5), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (1 + 3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr0 + (2 + 3*x5), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (2 + 3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr2 + (0))
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK])
    tmp41 = tl.load(in_ptr2 + (1))
    tmp42 = tl.broadcast_to(tmp41, [XBLOCK])
    tmp49 = tl.load(in_ptr2 + (2))
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK])
    tmp57 = tl.load(in_ptr3 + (0))
    tmp58 = tl.broadcast_to(tmp57, [XBLOCK])
    tmp64 = tl.load(in_ptr3 + (1))
    tmp65 = tl.broadcast_to(tmp64, [XBLOCK])
    tmp72 = tl.load(in_ptr3 + (2))
    tmp73 = tl.broadcast_to(tmp72, [XBLOCK])
    tmp85 = tl.load(in_ptr4 + (3*x3), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr4 + (1 + 3*x3), xmask, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr4 + (2 + 3*x3), xmask, eviction_policy='evict_last')
    tmp100 = tl.load(in_ptr5 + (2*x3), xmask, eviction_policy='evict_last')
    tmp105 = tl.load(in_ptr5 + (1 + 2*x3), xmask, eviction_policy='evict_last')
    tmp113 = tl.load(in_ptr6 + (5*x3), xmask, eviction_policy='evict_last')
    tmp114 = tl.load(in_ptr7 + (0))
    tmp115 = tl.broadcast_to(tmp114, [XBLOCK])
    tmp122 = tl.load(in_ptr6 + (1 + 5*x3), xmask, eviction_policy='evict_last')
    tmp123 = tl.load(in_ptr7 + (1))
    tmp124 = tl.broadcast_to(tmp123, [XBLOCK])
    tmp131 = tl.load(in_ptr6 + (2 + 5*x3), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr7 + (2))
    tmp133 = tl.broadcast_to(tmp132, [XBLOCK])
    tmp140 = tl.load(in_ptr6 + (3 + 5*x3), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr7 + (3))
    tmp142 = tl.broadcast_to(tmp141, [XBLOCK])
    tmp149 = tl.load(in_ptr6 + (4 + 5*x3), xmask, eviction_policy='evict_last')
    tmp150 = tl.load(in_ptr7 + (4))
    tmp151 = tl.broadcast_to(tmp150, [XBLOCK])
    tmp158 = tl.load(in_ptr8 + (0))
    tmp159 = tl.broadcast_to(tmp158, [XBLOCK])
    tmp165 = tl.load(in_ptr8 + (1))
    tmp166 = tl.broadcast_to(tmp165, [XBLOCK])
    tmp173 = tl.load(in_ptr8 + (2))
    tmp174 = tl.broadcast_to(tmp173, [XBLOCK])
    tmp181 = tl.load(in_ptr8 + (3))
    tmp182 = tl.broadcast_to(tmp181, [XBLOCK])
    tmp189 = tl.load(in_ptr8 + (4))
    tmp190 = tl.broadcast_to(tmp189, [XBLOCK])
    tmp197 = tl.load(in_ptr9 + (3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp198 = tl.load(in_ptr10 + (0))
    tmp199 = tl.broadcast_to(tmp198, [XBLOCK])
    tmp201 = tl.load(in_ptr9 + (1 + 3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp202 = tl.load(in_ptr10 + (1))
    tmp203 = tl.broadcast_to(tmp202, [XBLOCK])
    tmp206 = tl.load(in_ptr9 + (2 + 3*x4 + 1392*x2), xmask, eviction_policy='evict_last')
    tmp207 = tl.load(in_ptr10 + (2))
    tmp208 = tl.broadcast_to(tmp207, [XBLOCK])
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1], float("inf"), tl.float64)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tmp8.to(tl.int64)
    tmp10 = (tmp9 != 0)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp13 == tmp13
    tmp15 = tl_math.abs(tmp13)
    tmp16 = tmp15 != tmp5
    tmp17 = tmp14 & tmp16
    tmp18 = tmp17 == 0
    tmp19 = tmp18.to(tl.int64)
    tmp20 = (tmp19 != 0)
    tmp21 = tmp10 | tmp20
    tmp24 = tmp22 + tmp23
    tmp25 = tmp24 == tmp24
    tmp26 = tl_math.abs(tmp24)
    tmp27 = tmp26 != tmp5
    tmp28 = tmp25 & tmp27
    tmp29 = tmp28 == 0
    tmp30 = tmp29.to(tl.int64)
    tmp31 = (tmp30 != 0)
    tmp32 = tmp21 | tmp31
    tmp35 = tl.full([1], 1e-10, tl.float64)
    tmp36 = tmp34 - tmp35
    tmp37 = tmp2 >= tmp36
    tmp38 = tmp37 == 0
    tmp39 = tmp38.to(tl.int64)
    tmp40 = (tmp39 != 0)
    tmp43 = tmp42 - tmp35
    tmp44 = tmp13 >= tmp43
    tmp45 = tmp44 == 0
    tmp46 = tmp45.to(tl.int64)
    tmp47 = (tmp46 != 0)
    tmp48 = tmp40 | tmp47
    tmp51 = tmp50 - tmp35
    tmp52 = tmp24 >= tmp51
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp48 | tmp55
    tmp59 = tmp58 + tmp35
    tmp60 = tmp2 <= tmp59
    tmp61 = tmp60 == 0
    tmp62 = tmp61.to(tl.int64)
    tmp63 = (tmp62 != 0)
    tmp66 = tmp65 + tmp35
    tmp67 = tmp13 <= tmp66
    tmp68 = tmp67 == 0
    tmp69 = tmp68.to(tl.int64)
    tmp70 = (tmp69 != 0)
    tmp71 = tmp63 | tmp70
    tmp74 = tmp73 + tmp35
    tmp75 = tmp24 <= tmp74
    tmp76 = tmp75 == 0
    tmp77 = tmp76.to(tl.int64)
    tmp78 = (tmp77 != 0)
    tmp79 = tmp71 | tmp78
    tmp80 = tmp32 == 0
    tmp81 = tmp56 == 0
    tmp82 = tmp80 & tmp81
    tmp83 = tmp79 == 0
    tmp84 = tmp82 & tmp83
    tmp86 = tl.full([1], 0.795, tl.float64)
    tmp87 = tmp86 - tmp85
    tmp90 = libdevice.hypot(tmp88, tmp89)
    tmp91 = (tmp87 / tmp90)
    tmp92 = tmp91 == tmp91
    tmp93 = tl_math.abs(tmp91)
    tmp94 = tmp93 != tmp5
    tmp95 = tmp92 & tmp94
    tmp96 = tmp84 & tmp95
    tmp97 = tl.full([1], 1.0, tl.float64)
    tmp98 = tmp93 <= tmp97
    tmp99 = tmp96 & tmp98
    tmp101 = tl_math.abs(tmp100)
    tmp102 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp103 = tmp101 <= tmp102
    tmp104 = tmp103.to(tl.int64)
    tmp106 = tl_math.abs(tmp105)
    tmp107 = tmp106 <= tmp102
    tmp108 = tmp107.to(tl.int64)
    tmp109 = tmp104 + tmp108
    tmp110 = tl.full([1], 1, tl.int64)
    tmp111 = tmp109 == tmp110
    tmp112 = tmp99 & tmp111
    tmp116 = tl.full([1], 1e-09, tl.float64)
    tmp117 = tmp115 - tmp116
    tmp118 = tmp113 >= tmp117
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp125 = tmp124 - tmp116
    tmp126 = tmp122 >= tmp125
    tmp127 = tmp126 == 0
    tmp128 = tmp127.to(tl.int64)
    tmp129 = (tmp128 != 0)
    tmp130 = tmp121 | tmp129
    tmp134 = tmp133 - tmp116
    tmp135 = tmp131 >= tmp134
    tmp136 = tmp135 == 0
    tmp137 = tmp136.to(tl.int64)
    tmp138 = (tmp137 != 0)
    tmp139 = tmp130 | tmp138
    tmp143 = tmp142 - tmp116
    tmp144 = tmp140 >= tmp143
    tmp145 = tmp144 == 0
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp148 = tmp139 | tmp147
    tmp152 = tmp151 - tmp116
    tmp153 = tmp149 >= tmp152
    tmp154 = tmp153 == 0
    tmp155 = tmp154.to(tl.int64)
    tmp156 = (tmp155 != 0)
    tmp157 = tmp148 | tmp156
    tmp160 = tmp159 + tmp116
    tmp161 = tmp113 <= tmp160
    tmp162 = tmp161 == 0
    tmp163 = tmp162.to(tl.int64)
    tmp164 = (tmp163 != 0)
    tmp167 = tmp166 + tmp116
    tmp168 = tmp122 <= tmp167
    tmp169 = tmp168 == 0
    tmp170 = tmp169.to(tl.int64)
    tmp171 = (tmp170 != 0)
    tmp172 = tmp164 | tmp171
    tmp175 = tmp174 + tmp116
    tmp176 = tmp131 <= tmp175
    tmp177 = tmp176 == 0
    tmp178 = tmp177.to(tl.int64)
    tmp179 = (tmp178 != 0)
    tmp180 = tmp172 | tmp179
    tmp183 = tmp182 + tmp116
    tmp184 = tmp140 <= tmp183
    tmp185 = tmp184 == 0
    tmp186 = tmp185.to(tl.int64)
    tmp187 = (tmp186 != 0)
    tmp188 = tmp180 | tmp187
    tmp191 = tmp190 + tmp116
    tmp192 = tmp149 <= tmp191
    tmp193 = tmp192 == 0
    tmp194 = tmp193.to(tl.int64)
    tmp195 = (tmp194 != 0)
    tmp196 = tmp188 | tmp195
    tmp200 = tmp197 * tmp199
    tmp204 = tmp201 * tmp203
    tmp205 = tmp200 + tmp204
    tmp209 = tmp206 * tmp208
    tmp210 = tmp205 + tmp209
    tmp211 = tl.full([1], 0.7949999999, tl.float64)
    tmp212 = tmp210 >= tmp211
    tmp213 = tmp112 & tmp212
    tmp214 = tmp157 == 0
    tmp215 = tmp213 & tmp214
    tmp216 = tmp196 == 0
    tmp217 = tmp215 & tmp216
    tl.store(in_out_ptr0 + (x3), tmp217, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/en/cenqmvfu7lbpyuvwqrtq77mstvewymnaxseoz5lnwdhyppqup2ld.py
# Topologically Sorted Source Nodes: [clamp_min, h, triton_kernel_wrapper_mutation], Original ATen: [aten.clamp_min, aten.unsqueeze]
# Source node to ATen node mapping:
#   clamp_min => clamp_min
#   h => unsqueeze
#   triton_kernel_wrapper_mutation => triton_kernel_wrapper_mutation
# Graph fragment:
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 0, constant_args_idx: 20, grid: [(9216, 1, 1)], tma_descriptor_metadata: {}, kwargs: {FULL: %arg11_1, FIRST: %cat_4, TAIL: %cat_8, VALID: %bitwise_and_18, TIMESTEP: %unsqueeze, PREVALID: %bitwise_and_10, OUT: %empty}, launch_kwargs: (enable_fp_fusion,)})
#   return %buf36,%clamp_min
triton_poi_fused_clamp_min_unsqueeze_14 = async_compile.triton('triton_poi_fused_clamp_min_unsqueeze_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clamp_min_unsqueeze_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 40960}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_min_unsqueeze_14(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 1e-12, tl.float64)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tl.store(out_ptr1 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jp/cjpsphgtsgf4lh6eyk6llrlx4ftiebrj3m5pirttwjhjcjy7s7wa.py
# Topologically Sorted Source Nodes: [clamp_min, h, getitem_19, sub_12, getitem_20, rates, getitem_21, sub_13, getitem_22, acceleration], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div]
# Source node to ATen node mapping:
#   acceleration => div_7
#   clamp_min => clamp_min
#   getitem_19 => unsqueeze_26
#   getitem_20 => unsqueeze_27
#   getitem_21 => unsqueeze_28
#   getitem_22 => unsqueeze_29
#   h => unsqueeze
#   rates => div_6
#   sub_12 => sub_12
#   sub_13 => sub_13
# Graph fragment:
#   %cat_4 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=cat_4]
#   %arg11_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, 1), kwargs = {})
#   %sub_12 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %unsqueeze_26), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_6 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_12, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1024, 1, 5][5, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %sub_13 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_6, %unsqueeze_28), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %div_7 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_13, %unsqueeze_29), kwargs = {})
#   return %div_6,%div_7
triton_poi_fused_clamp_min_div_sub_unsqueeze_15 = async_compile.triton('triton_poi_fused_clamp_min_div_sub_unsqueeze_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clamp_min_div_sub_unsqueeze_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1933312}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_min_div_sub_unsqueeze_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 5)
    x2 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x0 + 5*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0 + 5*x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-12, tl.float64)
    tmp5 = tl.maximum(tmp3, tmp4, tl.PropagateNan.ALL)
    tmp6 = (tmp2 / tmp5)
    tmp8 = tmp6 - tmp7
    tmp9 = (tmp8 / tmp5)
    tl.store(out_ptr0 + (x3), tmp6, xmask)
    tl.store(out_ptr1 + (x3), tmp9, xmask)
''', device_str='cuda')


# Original path: /tmp/ipykernel_637426/2568131998.py:718
brake_certificate_kernel_0 = async_compile.triton('brake_certificate_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['n', 'candidates', 'ticks', 'joints', 'speed', 'accel', 'width'], 'kernel_name': 'brake_certificate_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'FULL': '*fp64', 'FIRST': '*fp64', 'TAIL': '*fp64', 'VALID': '*i1', 'TIMESTEP': '*fp64', 'PREVALID': '*i1', 'OUT': '*i1', 'n': 'constexpr', 'candidates': 'constexpr', 'ticks': 'constexpr', 'joints': 'constexpr', 'speed': 'constexpr', 'accel': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'n': 1024, 'candidates': 9, 'ticks': 51, 'joints': 5, 'speed': 2.0, 'accel': 4.0, 'width': 512}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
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
    if not tl.load(PREVALID+candidate):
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
        valid_q=tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)
        good=(~valid_tick)|(valid_q&(tl.abs(v)<=speed+1.e-9)&
                           ((tick==0)|(tl.abs(a)<=accel+1.e-8)))
        tl.store(OUT+candidate,tl.min(good.to(tl.int32),0)!=0)

@triton.jit
def div64(numerator,denominator):
    return tl.inline_asm_elementwise(
        'div.rn.f64 $0, $1, $2;', '=d,d,d', [numerator,denominator],
        dtype=tl.float64,is_pure=True,pack=1)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/x5/cx5y7u2a2by5vw6sicrd6vmom54kj77zzxb3ujbkjgeylech5osg.py
# Topologically Sorted Source Nodes: [valid_5, any_1, long, chosen], Original ATen: [aten.bitwise_and, aten.any, aten._to_copy, aten.argmax]
# Source node to ATen node mapping:
#   any_1 => any_14
#   chosen => argmax
#   long => convert_element_type
#   valid_5 => bitwise_and_19
# Graph fragment:
#   %buf61 : Tensor  = PlaceHolder[target=buf61]
#   %buf62 : Tensor  = PlaceHolder[target=buf62]
#   %bitwise_and_19 : Tensor "b8[1024, 9][9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_10, %empty), kwargs = {})
#   %any_14 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_and_19, -1), kwargs = {})
#   %convert_element_type : Tensor "i64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and_19, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[1024][1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type, -1), kwargs = {})
#   return %any_14,%argmax
triton_per_fused__to_copy_any_argmax_bitwise_and_16 = async_compile.triton('triton_per_fused__to_copy_any_argmax_bitwise_and_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__to_copy_any_argmax_bitwise_and_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 18432, 'r0_': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__to_copy_any_argmax_bitwise_and_16(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 9*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp2 = tmp0 & tmp1
    tmp3 = tmp2.to(tl.int64)
    tmp4 = (tmp3 != 0)
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, False)
    tmp8 = triton_helpers.any(tmp7, 1)[:, None].to(tl.int1)
    tmp9 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, -9223372036854775808)
    tmp12 = tl.broadcast_to(rindex, tmp11.shape)
    tmp10_val, tmp10_idx = triton_helpers.max_with_first_index(tmp11, tmp12, 1)
    tmp10 = tmp10_idx[:, None]
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr1 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/hl/chlyxasy624gmcebzo75ptzanrfuwk6ndvc2sxrv6pwztxawiikj.py
# Topologically Sorted Source Nodes: [zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, add_17, age_next, add_18, mul_16, mul_17, truediv_11, progress_next, mul_18, getitem_42, mul_19, prior_q, accepted, getitem_68, getitem_69, where_12], Original ATen: [aten.zeros_like, aten.clamp, aten.unsqueeze, aten.sub, aten.mul, aten.add, aten.minimum, aten.div, aten.bitwise_and, aten.index, aten.where]
# Source node to ATen node mapping:
#   accepted => bitwise_and_20
#   add_17 => add_17
#   add_18 => add_18
#   age_next => minimum_3
#   brake => clamp_max_2, clamp_min_7
#   candidates => add_5
#   getitem_3 => unsqueeze_1
#   getitem_4 => unsqueeze_2, unsqueeze_3
#   getitem_42 => unsqueeze_60
#   getitem_5 => unsqueeze_4
#   getitem_68 => unsqueeze_92
#   getitem_69 => index_5
#   mul_16 => mul_22
#   mul_17 => mul_23
#   mul_18 => mul_24
#   mul_19 => mul_25
#   mul_8 => mul_8
#   prior_q => add_19
#   progress_next => sub_20
#   sub_6 => sub_6
#   truediv_11 => div_11
#   where_12 => where_12
#   zeros_like => full_default
# Graph fragment:
#   %arg18_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg16_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg14_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg17_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg13_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %any_14 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_14]
#   %arg20_1 : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=argmax]
#   %maximum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=maximum_1]
#   %minimum_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=minimum_1]
#   %arg6_1 : Tensor "f64[9][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_max_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %full_default : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clamp_min_7 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.Tensor](args = (%full_default, %maximum_1), kwargs = {})
#   %clamp_max_2 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.Tensor](args = (%clamp_min_7, %minimum_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg6_1, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %clamp_max_2), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_6, 1), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %add_5 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_1, %mul_8), kwargs = {})
#   %add_17 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, 1), kwargs = {})
#   %minimum_3 : Tensor "f64[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.minimum.default](args = (%add_17, %arg15_1), kwargs = {})
#   %add_18 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%minimum_3, 1), kwargs = {})
#   %mul_22 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%minimum_3, %add_18), kwargs = {})
#   %mul_23 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, 2), kwargs = {})
#   %div_11 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_22, %mul_23), kwargs = {})
#   %sub_20 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_3, %div_11), kwargs = {})
#   %mul_24 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg16_1, %sub_20), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_24, 1), kwargs = {})
#   %mul_25 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_60, %arg17_1), kwargs = {})
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mul_25), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0"[num_users=13] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %any_14), kwargs = {})
#   %unsqueeze_92 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_5, [%arg20_1, %argmax]), kwargs = {})
#   %where_12 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_92, %index_5, %arg17_1), kwargs = {})
#   return %add_19,%where_12
triton_poi_fused_add_bitwise_and_clamp_div_index_minimum_mul_sub_unsqueeze_where_zeros_like_17 = async_compile.triton('triton_poi_fused_add_bitwise_and_clamp_div_index_minimum_mul_sub_unsqueeze_where_zeros_like_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i64', 'in_ptr8': '*i64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_bitwise_and_clamp_div_index_minimum_mul_sub_unsqueeze_where_zeros_like_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 190464}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bitwise_and_clamp_div_index_minimum_mul_sub_unsqueeze_where_zeros_like_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x2), xmask)
    tmp17 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr7 + (x1), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr8 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.full([1], 1.0, tl.float64)
    tmp4 = tmp2 + tmp3
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tmp6 + tmp3
    tmp8 = tmp6 * tmp7
    tmp9 = tl.full([1], 2.0, tl.float64)
    tmp10 = tmp5 * tmp9
    tmp11 = (tmp8 / tmp10)
    tmp12 = tmp6 - tmp11
    tmp13 = tmp1 * tmp12
    tmp15 = tmp13 * tmp14
    tmp16 = tmp0 + tmp15
    tmp19 = tmp17 & tmp18
    tmp21 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp22 = tmp20 + tmp21
    tmp23 = tmp20 < 0
    tmp24 = tl.where(tmp23, tmp22, tmp20)
    tl.device_assert(((0 <= tmp24) & (tmp24 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp24 < 1024")
    tmp27 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp28 = tmp26 + tmp27
    tmp29 = tmp26 < 0
    tmp30 = tl.where(tmp29, tmp28, tmp26)
    tl.device_assert(((0 <= tmp30) & (tmp30 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp30 < 9")
    tmp32 = tl.load(in_ptr9 + (x0 + 3*tmp24), xmask)
    tmp33 = tl.full([1], 0.0, tl.float64)
    tmp34 = tl.maximum(tmp33, tmp32, tl.PropagateNan.ALL)
    tmp35 = tl.load(in_ptr10 + (x0 + 3*tmp24), xmask)
    tmp36 = tl.minimum(tmp34, tmp35, tl.PropagateNan.ALL)
    tmp37 = tl.load(in_ptr11 + (tmp30), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr12 + (x0 + 3*tmp24), xmask)
    tmp39 = tmp38 - tmp36
    tmp40 = tmp37 * tmp39
    tmp41 = tmp36 + tmp40
    tmp42 = tl.where(tmp19, tmp41, tmp14)
    tl.store(out_ptr0 + (x2), tmp16, xmask)
    tl.store(out_ptr1 + (x2), tmp42, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/nu/cnugh4lodnhtoua3qhzndijko5dvx535g2y34ddlewfvyxtv7buu.py
# Topologically Sorted Source Nodes: [s_2, getitem_43, cos_4, sin_4], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_4 => cos_4
#   getitem_43 => select_16
#   s_2 => cat_9, full_default_7, unsqueeze_62, unsqueeze_63
#   sin_4 => sin_4
# Graph fragment:
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=add_19]
#   %full_default_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_16 : Tensor "f64[1024][3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_19, 1, 1), kwargs = {})
#   %cos_4 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_16,), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_4, 1), kwargs = {})
#   %sin_4 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_16,), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_4, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_7, %unsqueeze_62, %unsqueeze_63], -1), kwargs = {})
#   return %cat_9
triton_poi_fused_cos_select_sin_stack_18 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 49152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_18(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/2r/c2rl4aftjewiaqccy6xcgkul4vp3emwc6xvbnykqhzp2bpfwsfwr.py
# Topologically Sorted Source Nodes: [t_3, getitem_44, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   cos_5 => cos_5
#   getitem_44 => select_17
#   sin_5 => sin_5
#   t_3 => cat_10, full_default_8, unsqueeze_65, unsqueeze_66
# Graph fragment:
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=add_19]
#   %full_default_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_17 : Tensor "f64[1024][3]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%add_19, 1, 2), kwargs = {})
#   %cos_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%select_17,), kwargs = {})
#   %unsqueeze_65 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_5, 1), kwargs = {})
#   %sin_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%select_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_5, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_8, %unsqueeze_65, %unsqueeze_66], -1), kwargs = {})
#   return %cat_10
triton_poi_fused_cos_select_sin_stack_19 = async_compile.triton('triton_poi_fused_cos_select_sin_stack_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cos_select_sin_stack_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 49152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_select_sin_stack_19(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7r/c7rxxyuadg6qufsk7srqtzdnrfgkod2dcwyzkuopgib7kchz4fyf.py
# Topologically Sorted Source Nodes: [einsum_2, unbind_2, sub_21, radius_2, ratio_2, phi_2, clamp_5, angle_2, sub_22, roots_4, add_20, add_21, remainder_2, roots_5], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
# Source node to ATen node mapping:
#   add_20 => add_20
#   add_21 => add_21
#   angle_2 => acos_2
#   clamp_5 => clamp_max_6, clamp_min_11
#   einsum_2 => permute_26, view_23, view_24
#   phi_2 => atan2_2
#   radius_2 => hypot_2
#   ratio_2 => div_12
#   remainder_2 => remainder_2
#   roots_4 => cat_11, unsqueeze_72, unsqueeze_73
#   roots_5 => sub_23
#   sub_21 => sub_21
#   sub_22 => sub_22
#   unbind_2 => unbind_2
# Graph fragment:
#   %bmm_5 : Tensor "f64[1024, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %view_23 : Tensor "f64[1024, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 3, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "f64[1024, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 1, 3, 2]), kwargs = {})
#   %view_24 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [1024, 3]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_24, -1), kwargs = {})
#   %sub_21 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_13), kwargs = {})
#   %hypot_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_14, %getitem_15), kwargs = {})
#   %div_12 : Tensor "f64[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_21, %hypot_2), kwargs = {})
#   %atan2_2 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.atan2.default](args = (%getitem_15, %getitem_14), kwargs = {})
#   %clamp_min_11 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_12, -1), kwargs = {})
#   %clamp_max_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_11, 1), kwargs = {})
#   %acos_2 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.acos.default](args = (%clamp_max_6,), kwargs = {})
#   %sub_22 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%atan2_2, %acos_2), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_22, 1), kwargs = {})
#   %add_20 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%atan2_2, %acos_2), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_20, 1), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_72, %unsqueeze_73], -1), kwargs = {})
#   %add_21 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_11, 3.141592653589793), kwargs = {})
#   %remainder_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_21, 6.283185307179586), kwargs = {})
#   %sub_23 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder_2, 3.141592653589793), kwargs = {})
#   return %sub_23
triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_20 = async_compile.triton('triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_20(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/wn/cwndcr45fb2et2hujold3zpf4mhpedztzii2dckm6iefcfkqebao.py
# Topologically Sorted Source Nodes: [abs_8, admissible_2, getitem_51, q_2, getitem_52, getitem_48, getitem_49, getitem_50, e_2, getitem_53], Original ATen: [aten.abs, aten.le, aten.select, aten.stack, aten.where]
# Source node to ATen node mapping:
#   abs_8 => abs_12
#   admissible_2 => le_11
#   e_2 => where_2
#   getitem_48 => select_18
#   getitem_49 => select_19
#   getitem_50 => select_20
#   getitem_51 => select_21
#   getitem_52 => select_22
#   getitem_53 => select_23
#   q_2 => cat_12, full_default_9, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77
# Graph fragment:
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=add_19]
#   %sub_23 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=sub_23]
#   %abs_12 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_23,), kwargs = {})
#   %le_11 : Tensor "b8[1024, 2][2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_12, 1.5707963257948965), kwargs = {})
#   %select_21 : Tensor "f64[1024][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_19, 1, 0), kwargs = {})
#   %unsqueeze_74 : Tensor "f64[1024, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_21, 1), kwargs = {})
#   %select_22 : Tensor "f64[1024][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_19, 1, 1), kwargs = {})
#   %unsqueeze_75 : Tensor "f64[1024, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_22, 1), kwargs = {})
#   %select_18 : Tensor "b8[1024][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%le_11, 1, 0), kwargs = {})
#   %select_19 : Tensor "f64[1024][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_23, 1, 0), kwargs = {})
#   %select_20 : Tensor "f64[1024][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_23, 1, 1), kwargs = {})
#   %where_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%select_18, %select_19, %select_20), kwargs = {})
#   %unsqueeze_76 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_2, 1), kwargs = {})
#   %select_23 : Tensor "f64[1024][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_19, 1, 2), kwargs = {})
#   %unsqueeze_77 : Tensor "f64[1024, 1][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_23, 1), kwargs = {})
#   %full_default_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_12 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_74, %unsqueeze_75, %unsqueeze_76, %unsqueeze_77, %full_default_9], -1), kwargs = {})
#   return %cat_12
triton_poi_fused_abs_le_select_stack_where_21 = async_compile.triton('triton_poi_fused_abs_le_select_stack_where_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_le_select_stack_where_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 81920}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_le_select_stack_where_21(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5120
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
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
    tl.store(out_ptr0 + (x2), tmp39, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/lr/clrxra2uuuai2dr26vbngixj4bq5iuxhay4kobqsdtnxqajecbp5.py
# Topologically Sorted Source Nodes: [clamp_min, h, sub_5, requested, mul_10, mul_11, truediv_8, ceil, length, triton_kernel_wrapper_mutation, add_17, age_next, einsum_2, unbind_2, accepted, invert, and__25, and__26, isfinite_4, all_14, sub_24, ge_6, all_15, and__17, add_22, le_12, all_16, and__18, sub_21, radius_2, ratio_2, isfinite_5, and__19, abs_9, le_13, and__20, abs_8, admissible_2, sum_3, eq_2, and__21, elbow_2, ge_7, and__22, sub_25, ge_8, all_17, and__23, add_23, le_14, all_18, valid_6, use_brake, sub_26, prior_rates, abs_10, le_15, all_19, use_brake_1, sub_27, prior_accel, abs_11, le_16, all_20, use_brake_2, getitem_70, where_13, where_14, where_16, where_15, ior, sub_28, abs_12, gt, any_2, ne, or_, and__28, projected, or__2, invert_1, and__29], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.mul, aten.ceil, aten.clamp, aten.add, aten.minimum, aten.view, aten.permute, aten.unbind, aten.bitwise_and, aten.bitwise_not, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.le, aten.rsub, aten.hypot, aten.sum, aten.mv, aten.squeeze, aten.index, aten.where, aten.scalar_tensor, aten.bitwise_or, aten.gt, aten.any, aten.copy_]
# Source node to ATen node mapping:
#   abs_10 => abs_16
#   abs_11 => abs_17
#   abs_12 => abs_18
#   abs_8 => abs_12
#   abs_9 => abs_15
#   accepted => bitwise_and_20
#   add_17 => add_17
#   add_22 => add_22
#   add_23 => add_23
#   admissible_2 => le_11
#   age_next => minimum_3
#   all_14 => any_15, logical_not_26, logical_not_27
#   all_15 => any_16, logical_not_28, logical_not_29
#   all_16 => any_17, logical_not_30, logical_not_31
#   all_17 => any_18, logical_not_32, logical_not_33
#   all_18 => any_19, logical_not_34, logical_not_35
#   all_19 => any_20, logical_not_36, logical_not_37
#   all_20 => any_21, logical_not_38, logical_not_39
#   and__17 => bitwise_and_21
#   and__18 => bitwise_and_22
#   and__19 => bitwise_and_23
#   and__20 => bitwise_and_24
#   and__21 => bitwise_and_25
#   and__22 => bitwise_and_26
#   and__23 => bitwise_and_27
#   and__25 => bitwise_and_29
#   and__26 => bitwise_and_30
#   and__28 => bitwise_and_34
#   and__29 => bitwise_and_35
#   any_2 => any_22
#   ceil => ceil
#   clamp_min => clamp_min
#   einsum_2 => permute_26, view_23, view_24
#   elbow_2 => mul_26, sum_5
#   eq_2 => eq_8
#   ge_6 => ge_6
#   ge_7 => ge_7
#   ge_8 => ge_8
#   getitem_70 => index_6
#   gt => gt
#   h => unsqueeze
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   ior => bitwise_or
#   isfinite_4 => abs_13, eq_6, mul_27, ne_4
#   isfinite_5 => abs_14, eq_7, mul_28, ne_5
#   le_12 => le_12
#   le_13 => le_13
#   le_14 => le_14
#   le_15 => le_15
#   le_16 => le_16
#   length => clamp_max_4, clamp_min_9
#   mul_10 => mul_13
#   mul_11 => mul_14
#   ne => ne_6
#   or_ => bitwise_or_1
#   or__2 => bitwise_or_3
#   prior_accel => div_14
#   prior_rates => div_13
#   projected => bitwise_or_2
#   radius_2 => hypot_2
#   ratio_2 => div_12
#   requested => div_4
#   sub_21 => sub_21
#   sub_24 => sub_24
#   sub_25 => sub_25
#   sub_26 => sub_26
#   sub_27 => sub_27
#   sub_28 => sub_28
#   sub_5 => sub_5
#   sum_3 => sum_6
#   triton_kernel_wrapper_mutation => squeeze, triton_kernel_wrapper_mutation, unsqueeze_59
#   truediv_8 => div_8
#   unbind_2 => unbind_2
#   use_brake => bitwise_and_31
#   use_brake_1 => bitwise_and_32
#   use_brake_2 => bitwise_and_33
#   valid_6 => bitwise_and_28
#   where_13 => where_13
#   where_14 => where_14
#   where_15 => where_15
#   where_16 => full_default_10, where_16
# Graph fragment:
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=add_19]
#   %arg2_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %bitwise_and_21 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_21]
#   %arg4_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bmm_5 : Tensor "f64[1024, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %bitwise_and_23 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_23]
#   %sub_23 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=sub_23]
#   %cat_9 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %arg8_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %buf60 : Tensor  = PlaceHolder[target=buf60]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat_12 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=cat_12]
#   %arg9_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f64[5][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %buf48 : Tensor  = PlaceHolder[target=buf48]
#   %buf64 : Tensor "f64[1024, 1][1]cuda:0" = PlaceHolder[target=buf64]
#   %arg1_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg13_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %any_14 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_14]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg16_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %clamp_max_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=clamp_max_1]
#   %arg5_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %copy__1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=copy__1]
#   %bitwise_and_26 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_26]
#   %any_18 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_18]
#   %any_19 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_19]
#   %any_20 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_20]
#   %any_21 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_21]
#   %arg20_1 : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=argmax]
#   %amax : Tensor "f64[1024, 9][9, 1]cuda:0" = PlaceHolder[target=amax]
#   %arg15_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %bitwise_and_33 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_33]
#   %arg14_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %any_22 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_22]
#   %bitwise_or : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %sub_5 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg5_1, %arg3_1), kwargs = {})
#   %div_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_5, %unsqueeze), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, 4.0), kwargs = {})
#   %div_8 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %ceil : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div_8,), kwargs = {})
#   %clamp_min_9 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %clamp_max_4 : Tensor "f64[1024, 9][9, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_9, 51), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 0, constant_args_idx: 20, grid: [(9216, 1, 1)], tma_descriptor_metadata: {}, kwargs: {FULL: %arg11_1, FIRST: %cat_4, TAIL: %cat_8, VALID: %bitwise_and_18, TIMESTEP: %unsqueeze, PREVALID: %bitwise_and_10, OUT: %empty}, launch_kwargs: (enable_fp_fusion,)})
#   %add_17 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, 1), kwargs = {})
#   %minimum_3 : Tensor "f64[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.minimum.default](args = (%add_17, %arg15_1), kwargs = {})
#   %view_23 : Tensor "f64[1024, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 3, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "f64[1024, 3, 1, 1][3, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 1, 3, 2]), kwargs = {})
#   %view_24 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [1024, 3]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_24, -1), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0"[num_users=13] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %any_14), kwargs = {})
#   %bitwise_not : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_20,), kwargs = {})
#   %bitwise_and_29 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %bitwise_not), kwargs = {})
#   %bitwise_and_30 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_29, %arg19_1), kwargs = {})
#   %eq_6 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%add_19, %add_19), kwargs = {})
#   %abs_13 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_19,), kwargs = {})
#   %ne_4 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_13, inf), kwargs = {})
#   %mul_27 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_6, %ne_4), kwargs = {})
#   %logical_not_26 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_27,), kwargs = {})
#   %any_15 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_26, -1), kwargs = {})
#   %logical_not_27 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_15,), kwargs = {})
#   %sub_24 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, 1e-10), kwargs = {})
#   %ge_6 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%add_19, %sub_24), kwargs = {})
#   %logical_not_28 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_6,), kwargs = {})
#   %any_16 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_28, -1), kwargs = {})
#   %logical_not_29 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_16,), kwargs = {})
#   %bitwise_and_21 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_27, %logical_not_29), kwargs = {})
#   %add_22 : Tensor "f64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-10), kwargs = {})
#   %le_12 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%add_19, %add_22), kwargs = {})
#   %logical_not_30 : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_12,), kwargs = {})
#   %any_17 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_30, -1), kwargs = {})
#   %logical_not_31 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_17,), kwargs = {})
#   %bitwise_and_22 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_21, %logical_not_31), kwargs = {})
#   %sub_21 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.795, %getitem_13), kwargs = {})
#   %hypot_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%getitem_14, %getitem_15), kwargs = {})
#   %div_12 : Tensor "f64[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_21, %hypot_2), kwargs = {})
#   %eq_7 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%div_12, %div_12), kwargs = {})
#   %abs_14 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_12,), kwargs = {})
#   %ne_5 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_14, inf), kwargs = {})
#   %mul_28 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_7, %ne_5), kwargs = {})
#   %bitwise_and_23 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_22, %mul_28), kwargs = {})
#   %abs_15 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_12,), kwargs = {})
#   %le_13 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_15, 1), kwargs = {})
#   %bitwise_and_24 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_23, %le_13), kwargs = {})
#   %abs_12 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_23,), kwargs = {})
#   %le_11 : Tensor "b8[1024, 2][2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_12, 1.5707963257948965), kwargs = {})
#   %sum_6 : Tensor "i64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%le_11, [-1]), kwargs = {})
#   %eq_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sum_6, 1), kwargs = {})
#   %bitwise_and_25 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_24, %eq_8), kwargs = {})
#   %mul_26 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_9, %arg8_1), kwargs = {})
#   %sum_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_26, [1]), kwargs = {})
#   %ge_7 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_5, 0.7949999999), kwargs = {})
#   %bitwise_and_26 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_25, %ge_7), kwargs = {})
#   %sub_25 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, 1e-09), kwargs = {})
#   %ge_8 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%cat_12, %sub_25), kwargs = {})
#   %logical_not_32 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_8,), kwargs = {})
#   %any_18 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_32, -1), kwargs = {})
#   %logical_not_33 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_18,), kwargs = {})
#   %bitwise_and_27 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_26, %logical_not_33), kwargs = {})
#   %add_23 : Tensor "f64[5][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-09), kwargs = {})
#   %le_14 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%cat_12, %add_23), kwargs = {})
#   %logical_not_34 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_14,), kwargs = {})
#   %any_19 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_34, -1), kwargs = {})
#   %logical_not_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_19,), kwargs = {})
#   %bitwise_and_28 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_27, %logical_not_35), kwargs = {})
#   %bitwise_and_31 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_30, %bitwise_and_28), kwargs = {})
#   %sub_26 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_12, %arg11_1), kwargs = {})
#   %squeeze : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze, 1), kwargs = {})
#   %div_13 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_26, %unsqueeze_59), kwargs = {})
#   %abs_16 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_13,), kwargs = {})
#   %le_15 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_16, 2.000000001), kwargs = {})
#   %logical_not_36 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_15,), kwargs = {})
#   %any_20 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_36, -1), kwargs = {})
#   %logical_not_37 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_20,), kwargs = {})
#   %bitwise_and_32 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %logical_not_37), kwargs = {})
#   %sub_27 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_13, %arg1_1), kwargs = {})
#   %div_14 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_27, %unsqueeze_59), kwargs = {})
#   %abs_17 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%div_14,), kwargs = {})
#   %le_16 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_17, 4.00000001), kwargs = {})
#   %logical_not_38 : Tensor "b8[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_16,), kwargs = {})
#   %any_21 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_38, -1), kwargs = {})
#   %logical_not_39 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_21,), kwargs = {})
#   %bitwise_and_33 : Tensor "b8[1024][1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_32, %logical_not_39), kwargs = {})
#   %index_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%clamp_max_4, [%arg20_1, %argmax]), kwargs = {})
#   %where_13 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_20, %index_6, %arg15_1), kwargs = {})
#   %where_14 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_20, %arg0_1, %arg16_1), kwargs = {})
#   %full_default_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_15 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_33, %minimum_3, %arg14_1), kwargs = {})
#   %where_16 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_20, %full_default_10, %where_15), kwargs = {})
#   %bitwise_or : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%arg19_1, %bitwise_and_20), kwargs = {})
#   %sub_28 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_max_1, %div_4), kwargs = {})
#   %abs_18 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_28,), kwargs = {})
#   %gt : Tensor "b8[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_18, 1e-09), kwargs = {})
#   %any_22 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%gt, -1), kwargs = {})
#   %ne_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%argmax, 0), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%any_22, %ne_6), kwargs = {})
#   %bitwise_and_34 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_20, %bitwise_or_1), kwargs = {})
#   %bitwise_or_2 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_34, %bitwise_and_33), kwargs = {})
#   %bitwise_or_3 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_20, %bitwise_and_33), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_3,), kwargs = {})
#   %bitwise_and_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %bitwise_not_1), kwargs = {})
#   %copy__1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy_.default](args = (%arg19_1, %bitwise_or), kwargs = {})
#   return %bitwise_and_21,%bitwise_and_23,%bitwise_and_26,%buf64,%any_18,%any_19,%any_20,%any_21,%where_14,%any_22,%bitwise_and_33,%where_13,%where_16,%bitwise_or_2,%bitwise_and_35,%bitwise_or,%buf98
triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22 = async_compile.triton('triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*i1', 'in_ptr14': '*i1', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*i1', 'in_ptr21': '*i64', 'in_ptr22': '*i64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'in_ptr25': '*fp64', 'out_ptr0': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*i1', 'out_ptr10': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_ptr20', 'out_ptr0', 'out_ptr10'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 64, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 135168}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, in_ptr25, out_ptr0, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp124 = tl.load(in_ptr7 + (x0), xmask)
    tmp125 = tl.load(in_ptr8 + (5*x0), xmask, eviction_policy='evict_last')
    tmp126 = tl.load(in_ptr9 + (0))
    tmp127 = tl.broadcast_to(tmp126, [XBLOCK])
    tmp134 = tl.load(in_ptr8 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp135 = tl.load(in_ptr9 + (1))
    tmp136 = tl.broadcast_to(tmp135, [XBLOCK])
    tmp143 = tl.load(in_ptr8 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr9 + (2))
    tmp145 = tl.broadcast_to(tmp144, [XBLOCK])
    tmp152 = tl.load(in_ptr8 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp153 = tl.load(in_ptr9 + (3))
    tmp154 = tl.broadcast_to(tmp153, [XBLOCK])
    tmp161 = tl.load(in_ptr8 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp162 = tl.load(in_ptr9 + (4))
    tmp163 = tl.broadcast_to(tmp162, [XBLOCK])
    tmp170 = tl.load(in_ptr10 + (0))
    tmp171 = tl.broadcast_to(tmp170, [XBLOCK])
    tmp177 = tl.load(in_ptr10 + (1))
    tmp178 = tl.broadcast_to(tmp177, [XBLOCK])
    tmp185 = tl.load(in_ptr10 + (2))
    tmp186 = tl.broadcast_to(tmp185, [XBLOCK])
    tmp193 = tl.load(in_ptr10 + (3))
    tmp194 = tl.broadcast_to(tmp193, [XBLOCK])
    tmp201 = tl.load(in_ptr10 + (4))
    tmp202 = tl.broadcast_to(tmp201, [XBLOCK])
    tmp209 = tl.load(in_ptr11 + (5*x0), xmask, eviction_policy='evict_last')
    tmp218 = tl.load(in_ptr11 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp227 = tl.load(in_ptr11 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp236 = tl.load(in_ptr11 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp245 = tl.load(in_ptr11 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp254 = tl.load(in_ptr12 + (5*x0), xmask, eviction_policy='evict_last')
    tmp263 = tl.load(in_ptr12 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp272 = tl.load(in_ptr12 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp281 = tl.load(in_ptr12 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp290 = tl.load(in_ptr12 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp299 = tl.load(in_ptr13 + (x0), xmask).to(tl.int1)
    tmp300 = tl.load(in_ptr14 + (x0), xmask).to(tl.int1)
    tmp302 = tl.load(in_ptr15 + (x0), xmask)
    tmp303 = tl.load(in_ptr16 + (x0), xmask)
    tmp305 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp306 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp307 = tl.load(in_ptr19 + (3*x0), xmask, eviction_policy='evict_last')
    tmp317 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp318 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp319 = tl.load(in_ptr19 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp328 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp329 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp330 = tl.load(in_ptr19 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp341 = tl.load(in_ptr20 + (x0), xmask).to(tl.int1)
    tmp352 = tl.load(in_ptr21 + (x0), xmask)
    tmp358 = tl.load(in_ptr22 + (x0), xmask)
    tmp376 = tl.load(in_ptr24 + (x0), xmask)
    tmp378 = tl.load(in_ptr25 + (x0), xmask)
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
    tmp128 = tl.full([1], 1e-09, tl.float64)
    tmp129 = tmp127 - tmp128
    tmp130 = tmp125 >= tmp129
    tmp131 = tmp130 == 0
    tmp132 = tmp131.to(tl.int64)
    tmp133 = (tmp132 != 0)
    tmp137 = tmp136 - tmp128
    tmp138 = tmp134 >= tmp137
    tmp139 = tmp138 == 0
    tmp140 = tmp139.to(tl.int64)
    tmp141 = (tmp140 != 0)
    tmp142 = tmp133 | tmp141
    tmp146 = tmp145 - tmp128
    tmp147 = tmp143 >= tmp146
    tmp148 = tmp147 == 0
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp142 | tmp150
    tmp155 = tmp154 - tmp128
    tmp156 = tmp152 >= tmp155
    tmp157 = tmp156 == 0
    tmp158 = tmp157.to(tl.int64)
    tmp159 = (tmp158 != 0)
    tmp160 = tmp151 | tmp159
    tmp164 = tmp163 - tmp128
    tmp165 = tmp161 >= tmp164
    tmp166 = tmp165 == 0
    tmp167 = tmp166.to(tl.int64)
    tmp168 = (tmp167 != 0)
    tmp169 = tmp160 | tmp168
    tmp172 = tmp171 + tmp128
    tmp173 = tmp125 <= tmp172
    tmp174 = tmp173 == 0
    tmp175 = tmp174.to(tl.int64)
    tmp176 = (tmp175 != 0)
    tmp179 = tmp178 + tmp128
    tmp180 = tmp134 <= tmp179
    tmp181 = tmp180 == 0
    tmp182 = tmp181.to(tl.int64)
    tmp183 = (tmp182 != 0)
    tmp184 = tmp176 | tmp183
    tmp187 = tmp186 + tmp128
    tmp188 = tmp143 <= tmp187
    tmp189 = tmp188 == 0
    tmp190 = tmp189.to(tl.int64)
    tmp191 = (tmp190 != 0)
    tmp192 = tmp184 | tmp191
    tmp195 = tmp194 + tmp128
    tmp196 = tmp152 <= tmp195
    tmp197 = tmp196 == 0
    tmp198 = tmp197.to(tl.int64)
    tmp199 = (tmp198 != 0)
    tmp200 = tmp192 | tmp199
    tmp203 = tmp202 + tmp128
    tmp204 = tmp161 <= tmp203
    tmp205 = tmp204 == 0
    tmp206 = tmp205.to(tl.int64)
    tmp207 = (tmp206 != 0)
    tmp208 = tmp200 | tmp207
    tmp210 = tmp125 - tmp209
    tmp211 = (tmp210 / tmp124)
    tmp212 = tl_math.abs(tmp211)
    tmp213 = tl.full([1], 2.000000001, tl.float64)
    tmp214 = tmp212 <= tmp213
    tmp215 = tmp214 == 0
    tmp216 = tmp215.to(tl.int64)
    tmp217 = (tmp216 != 0)
    tmp219 = tmp134 - tmp218
    tmp220 = (tmp219 / tmp124)
    tmp221 = tl_math.abs(tmp220)
    tmp222 = tmp221 <= tmp213
    tmp223 = tmp222 == 0
    tmp224 = tmp223.to(tl.int64)
    tmp225 = (tmp224 != 0)
    tmp226 = tmp217 | tmp225
    tmp228 = tmp143 - tmp227
    tmp229 = (tmp228 / tmp124)
    tmp230 = tl_math.abs(tmp229)
    tmp231 = tmp230 <= tmp213
    tmp232 = tmp231 == 0
    tmp233 = tmp232.to(tl.int64)
    tmp234 = (tmp233 != 0)
    tmp235 = tmp226 | tmp234
    tmp237 = tmp152 - tmp236
    tmp238 = (tmp237 / tmp124)
    tmp239 = tl_math.abs(tmp238)
    tmp240 = tmp239 <= tmp213
    tmp241 = tmp240 == 0
    tmp242 = tmp241.to(tl.int64)
    tmp243 = (tmp242 != 0)
    tmp244 = tmp235 | tmp243
    tmp246 = tmp161 - tmp245
    tmp247 = (tmp246 / tmp124)
    tmp248 = tl_math.abs(tmp247)
    tmp249 = tmp248 <= tmp213
    tmp250 = tmp249 == 0
    tmp251 = tmp250.to(tl.int64)
    tmp252 = (tmp251 != 0)
    tmp253 = tmp244 | tmp252
    tmp255 = tmp211 - tmp254
    tmp256 = (tmp255 / tmp124)
    tmp257 = tl_math.abs(tmp256)
    tmp258 = tl.full([1], 4.00000001, tl.float64)
    tmp259 = tmp257 <= tmp258
    tmp260 = tmp259 == 0
    tmp261 = tmp260.to(tl.int64)
    tmp262 = (tmp261 != 0)
    tmp264 = tmp220 - tmp263
    tmp265 = (tmp264 / tmp124)
    tmp266 = tl_math.abs(tmp265)
    tmp267 = tmp266 <= tmp258
    tmp268 = tmp267 == 0
    tmp269 = tmp268.to(tl.int64)
    tmp270 = (tmp269 != 0)
    tmp271 = tmp262 | tmp270
    tmp273 = tmp229 - tmp272
    tmp274 = (tmp273 / tmp124)
    tmp275 = tl_math.abs(tmp274)
    tmp276 = tmp275 <= tmp258
    tmp277 = tmp276 == 0
    tmp278 = tmp277.to(tl.int64)
    tmp279 = (tmp278 != 0)
    tmp280 = tmp271 | tmp279
    tmp282 = tmp238 - tmp281
    tmp283 = (tmp282 / tmp124)
    tmp284 = tl_math.abs(tmp283)
    tmp285 = tmp284 <= tmp258
    tmp286 = tmp285 == 0
    tmp287 = tmp286.to(tl.int64)
    tmp288 = (tmp287 != 0)
    tmp289 = tmp280 | tmp288
    tmp291 = tmp247 - tmp290
    tmp292 = (tmp291 / tmp124)
    tmp293 = tl_math.abs(tmp292)
    tmp294 = tmp293 <= tmp258
    tmp295 = tmp294 == 0
    tmp296 = tmp295.to(tl.int64)
    tmp297 = (tmp296 != 0)
    tmp298 = tmp289 | tmp297
    tmp301 = tmp299 & tmp300
    tmp304 = tl.where(tmp301, tmp302, tmp303)
    tmp308 = tmp306 - tmp307
    tmp309 = tl.full([1], 1e-12, tl.float64)
    tmp310 = tl.maximum(tmp302, tmp309, tl.PropagateNan.ALL)
    tmp311 = (tmp308 / tmp310)
    tmp312 = tmp305 - tmp311
    tmp313 = tl_math.abs(tmp312)
    tmp314 = tmp313 > tmp128
    tmp315 = tmp314.to(tl.int64)
    tmp316 = (tmp315 != 0)
    tmp320 = tmp318 - tmp319
    tmp321 = (tmp320 / tmp310)
    tmp322 = tmp317 - tmp321
    tmp323 = tl_math.abs(tmp322)
    tmp324 = tmp323 > tmp128
    tmp325 = tmp324.to(tl.int64)
    tmp326 = (tmp325 != 0)
    tmp327 = tmp316 | tmp326
    tmp331 = tmp329 - tmp330
    tmp332 = (tmp331 / tmp310)
    tmp333 = tmp328 - tmp332
    tmp334 = tl_math.abs(tmp333)
    tmp335 = tmp334 > tmp128
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp338 = tmp327 | tmp337
    tmp339 = tmp301 == 0
    tmp340 = tmp299 & tmp339
    tmp342 = tmp340 & tmp341
    tmp343 = tmp169 == 0
    tmp344 = tmp123 & tmp343
    tmp345 = tmp208 == 0
    tmp346 = tmp344 & tmp345
    tmp347 = tmp342 & tmp346
    tmp348 = tmp253 == 0
    tmp349 = tmp347 & tmp348
    tmp350 = tmp298 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp354 = tmp352 + tmp353
    tmp355 = tmp352 < 0
    tmp356 = tl.where(tmp355, tmp354, tmp352)
    tl.device_assert(((0 <= tmp356) & (tmp356 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp356 < 1024")
    tmp359 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp360 = tmp358 + tmp359
    tmp361 = tmp358 < 0
    tmp362 = tl.where(tmp361, tmp360, tmp358)
    tl.device_assert(((0 <= tmp362) & (tmp362 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp362 < 9")
    tmp364 = tl.load(in_ptr23 + (tmp362 + 9*tmp356), xmask, eviction_policy='evict_last')
    tmp365 = tl.full([1], 2.0, tl.float64)
    tmp366 = tmp364 * tmp365
    tmp367 = tl.load(in_ptr15 + (tmp356), xmask, eviction_policy='evict_last')
    tmp368 = tl.maximum(tmp367, tmp309, tl.PropagateNan.ALL)
    tmp369 = tl.full([1], 4.0, tl.float64)
    tmp370 = tmp368 * tmp369
    tmp371 = (tmp366 / tmp370)
    tmp372 = libdevice.ceil(tmp371)
    tmp373 = tl.maximum(tmp372, tmp91, tl.PropagateNan.ALL)
    tmp374 = tl.full([1], 51.0, tl.float64)
    tmp375 = tl.minimum(tmp373, tmp374, tl.PropagateNan.ALL)
    tmp377 = tl.where(tmp301, tmp375, tmp376)
    tmp379 = tmp378 + tmp91
    tmp380 = tl.minimum(tmp379, tmp376, tl.PropagateNan.ALL)
    tmp381 = tl.where(tmp351, tmp380, tmp378)
    tmp382 = tl.full([1], 0.0, tl.float64)
    tmp383 = tl.where(tmp301, tmp382, tmp381)
    tmp384 = tl.full([1], 0, tl.int64)
    tmp385 = tmp358 != tmp384
    tmp386 = tmp338 | tmp385
    tmp387 = tmp301 & tmp386
    tmp388 = tmp387 | tmp351
    tmp389 = tmp301 | tmp351
    tmp390 = tmp389 == 0
    tmp391 = tmp299 & tmp390
    tmp392 = tmp341 | tmp301
    tl.store(out_ptr0 + (x0), tmp124, xmask)
    tl.store(out_ptr5 + (x0), tmp304, xmask)
    tl.store(in_out_ptr0 + (x0), tmp351, xmask)
    tl.store(out_ptr6 + (x0), tmp377, xmask)
    tl.store(out_ptr7 + (x0), tmp383, xmask)
    tl.store(in_out_ptr1 + (x0), tmp388, xmask)
    tl.store(out_ptr8 + (x0), tmp391, xmask)
    tl.store(out_ptr10 + (x0), tmp392, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/3j/c3jbcqvrfhg6l6rnuuh7vy764yrbtmerl22ucpahenfrcjt6gzvj.py
# Topologically Sorted Source Nodes: [accepted, getitem_54, getitem_55, where_3, where_4, getitem_66, getitem_67, where_11], Original ATen: [aten.bitwise_and, aten.unsqueeze, aten.index, aten.where]
# Source node to ATen node mapping:
#   accepted => bitwise_and_20
#   getitem_54 => unsqueeze_79
#   getitem_55 => index
#   getitem_66 => unsqueeze_91
#   getitem_67 => index_4
#   where_11 => where_11
#   where_3 => unsqueeze_81, where_3
#   where_4 => where_4
# Graph fragment:
#   %arg13_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %any_14 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_14]
#   %arg20_1 : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=argmax]
#   %add_6 : Tensor "f64[1024, 9, 3][27, 3, 1]cuda:0" = PlaceHolder[target=add_6]
#   %bitwise_and_33 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_33]
#   %add_19 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=add_19]
#   %arg3_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg18_1 : Tensor "f64[1024, 3][3, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0"[num_users=13] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %any_14), kwargs = {})
#   %unsqueeze_79 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_6, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_81 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_33, 1), kwargs = {})
#   %where_3 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_81, %add_19, %arg3_1), kwargs = {})
#   %where_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_79, %index, %where_3), kwargs = {})
#   %unsqueeze_91 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index_4 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_6, [%arg20_1, %argmax]), kwargs = {})
#   %where_11 : Tensor "f64[1024, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_91, %index_4, %arg18_1), kwargs = {})
#   return %where_4,%where_11
triton_poi_fused_bitwise_and_index_unsqueeze_where_23 = async_compile.triton('triton_poi_fused_bitwise_and_index_unsqueeze_where_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_bitwise_and_index_unsqueeze_where_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 191488}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_and_index_unsqueeze_where_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp17 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp18 = tl.load(in_ptr6 + (x2), xmask)
    tmp21 = tl.load(in_ptr7 + (x2), xmask)
    tmp2 = tmp0 & tmp1
    tmp4 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp5 = tmp3 + tmp4
    tmp6 = tmp3 < 0
    tmp7 = tl.where(tmp6, tmp5, tmp3)
    tl.device_assert(((0 <= tmp7) & (tmp7 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 1024")
    tmp10 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp9 < 0
    tmp13 = tl.where(tmp12, tmp11, tmp9)
    tl.device_assert(((0 <= tmp13) & (tmp13 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp13 < 9")
    tmp15 = tl.load(in_ptr4 + (x0 + 3*tmp13 + 27*tmp7), xmask)
    tmp19 = tl.where(tmp16, tmp17, tmp18)
    tmp20 = tl.where(tmp2, tmp15, tmp19)
    tmp22 = tl.where(tmp2, tmp15, tmp21)
    tl.store(in_out_ptr0 + (x2), tmp20, xmask)
    tl.store(out_ptr0 + (x2), tmp22, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ln/clnn5pbcv4kjdwsrh52tw4yphmlpor7r5d6zo5fvgxxyokjaivli.py
# Topologically Sorted Source Nodes: [clamp_min, h, accepted, sub_26, triton_kernel_wrapper_mutation, prior_rates, sub_27, prior_accel, getitem_57, getitem_58, where_5, where_6, getitem_60, getitem_61, where_7, where_8, getitem_63, getitem_64, where_9, where_10], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.bitwise_and, aten.sub, aten.squeeze, aten.div, aten.index, aten.where]
# Source node to ATen node mapping:
#   accepted => bitwise_and_20
#   clamp_min => clamp_min
#   getitem_57 => unsqueeze_82
#   getitem_58 => index_1
#   getitem_60 => unsqueeze_85
#   getitem_61 => index_2
#   getitem_63 => unsqueeze_88
#   getitem_64 => index_3
#   h => unsqueeze
#   prior_accel => div_14
#   prior_rates => div_13
#   sub_26 => sub_26
#   sub_27 => sub_27
#   triton_kernel_wrapper_mutation => squeeze, unsqueeze_59
#   where_10 => where_10
#   where_5 => unsqueeze_84, where_5
#   where_6 => where_6
#   where_7 => unsqueeze_87, where_7
#   where_8 => where_8
#   where_9 => unsqueeze_90, where_9
# Graph fragment:
#   %arg13_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %any_14 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=any_14]
#   %arg20_1 : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %argmax : Tensor "i64[1024][1]cuda:0" = PlaceHolder[target=argmax]
#   %buf53 : Tensor  = PlaceHolder[target=buf53]
#   %bitwise_and_33 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_33]
#   %cat_12 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=cat_12]
#   %buf48 : Tensor  = PlaceHolder[target=buf48]
#   %div_6 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_6]
#   %buf64 : Tensor "f64[1024, 1][1]cuda:0" = PlaceHolder[target=buf64]
#   %arg1_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %div_7 : Tensor "f64[1024, 9, 5][45, 5, 1]cuda:0" = PlaceHolder[target=div_7]
#   %arg21_1 : Tensor "f64[1024, 5][5, 1]cuda:0" = PlaceHolder[target=arg21_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%arg0_1, 1e-12), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0"[num_users=13] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg13_1, %any_14), kwargs = {})
#   %sub_26 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_12, %arg11_1), kwargs = {})
#   %squeeze : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze, 1), kwargs = {})
#   %div_13 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_26, %unsqueeze_59), kwargs = {})
#   %sub_27 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_13, %arg1_1), kwargs = {})
#   %div_14 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_27, %unsqueeze_59), kwargs = {})
#   %unsqueeze_82 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index_1 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_4, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_84 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_33, 1), kwargs = {})
#   %where_5 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_84, %cat_12, %arg11_1), kwargs = {})
#   %where_6 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_82, %index_1, %where_5), kwargs = {})
#   %unsqueeze_85 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index_2 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_6, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_87 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_33, 1), kwargs = {})
#   %where_7 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_87, %div_13, %arg1_1), kwargs = {})
#   %where_8 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_85, %index_2, %where_7), kwargs = {})
#   %unsqueeze_88 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_20, 1), kwargs = {})
#   %index_3 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_7, [%arg20_1, %argmax]), kwargs = {})
#   %unsqueeze_90 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_33, 1), kwargs = {})
#   %where_9 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_90, %div_14, %arg21_1), kwargs = {})
#   %where_10 : Tensor "f64[1024, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_88, %index_3, %where_9), kwargs = {})
#   return %where_6,%where_8,%where_10
triton_poi_fused_bitwise_and_clamp_min_div_index_squeeze_sub_unsqueeze_where_24 = async_compile.triton('triton_poi_fused_bitwise_and_clamp_min_div_index_squeeze_sub_unsqueeze_where_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_bitwise_and_clamp_min_div_index_squeeze_sub_unsqueeze_where_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 388096}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_and_clamp_min_div_index_squeeze_sub_unsqueeze_where_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5120
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 5
    x0 = (xindex % 5)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp17 = tl.load(in_ptr6 + (x2), xmask)
    tmp18 = tl.load(in_ptr7 + (x2), xmask)
    tmp23 = tl.load(in_ptr9 + (x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr10 + (x2), xmask)
    tmp31 = tl.load(in_ptr12 + (x2), xmask)
    tmp2 = tmp0 & tmp1
    tmp4 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp5 = tmp3 + tmp4
    tmp6 = tmp3 < 0
    tmp7 = tl.where(tmp6, tmp5, tmp3)
    tl.device_assert(((0 <= tmp7) & (tmp7 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 1024")
    tmp10 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp9 < 0
    tmp13 = tl.where(tmp12, tmp11, tmp9)
    tl.device_assert(((0 <= tmp13) & (tmp13 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp13 < 9")
    tmp15 = tl.load(in_ptr4 + (x0 + 5*tmp13 + 45*tmp7), xmask)
    tmp19 = tl.where(tmp16, tmp17, tmp18)
    tmp20 = tl.where(tmp2, tmp15, tmp19)
    tmp21 = tl.load(in_ptr8 + (x0 + 5*tmp13 + 45*tmp7), xmask)
    tmp22 = tmp17 - tmp18
    tmp24 = (tmp22 / tmp23)
    tmp26 = tl.where(tmp16, tmp24, tmp25)
    tmp27 = tl.where(tmp2, tmp21, tmp26)
    tmp28 = tl.load(in_ptr11 + (x0 + 5*tmp13 + 45*tmp7), xmask)
    tmp29 = tmp24 - tmp25
    tmp30 = (tmp29 / tmp23)
    tmp32 = tl.where(tmp16, tmp30, tmp31)
    tmp33 = tl.where(tmp2, tmp28, tmp32)
    tl.store(out_ptr0 + (x2), tmp20, xmask)
    tl.store(out_ptr1 + (x2), tmp27, xmask)
    tl.store(out_ptr2 + (x2), tmp33, xmask)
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
        assert_size_stride_grouped((arg2_1, arg3_1, arg0_1, arg1_1, arg4_1, arg5_1), ((3, ), (1024, 3), (1024, ), (1024, 5), (3, ), (1024, 3)), ((1, ), (3, 1), (1, ), (5, 1), (1, ), (3, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            buf0 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            buf1 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            buf2 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, sub, truediv, getitem_1, getitem_2, v, mul, sub_1, maximum, lower, sub_3, clamp_min_2, mul_3, a_dt, square, clamp_min_3, mul_4, add_1, sqrt, add_2, truediv_2, neg, lower_1, sub_2, truediv_1, mul_1, add, minimum, upper, sub_4, clamp_min_4, mul_6, a_dt_1, square_1, clamp_min_5, mul_7, add_3, sqrt_1, add_4, truediv_3, upper_1, sub_5, requested, bounded], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.slice, aten.cat, aten.mul, aten.maximum, aten.pow, aten.add, aten.sqrt, aten.neg, aten.minimum, aten.clamp_max, aten.clamp]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0.run(arg2_1, arg3_1, arg0_1, arg1_1, arg4_1, arg5_1, buf0, buf1, buf2, 3072, stream=raw_stream0)
            assert_size_stride(arg6_1, (9, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            buf3 = empty_strided_cuda((1024, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, clamp_min, h, getitem_7, zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, mul_9, positions], Original ATen: [aten.unsqueeze, aten.clamp_min, aten.zeros_like, aten.clamp, aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_clamp_min_mul_sub_unsqueeze_zeros_like_1.run(arg3_1, arg0_1, buf0, buf1, arg6_1, buf2, buf3, 27648, stream=raw_stream0)
            buf4 = empty_strided_cuda((1024, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_8, cos, sin], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_2.run(buf3, buf4, 27648, stream=raw_stream0)
            assert_size_stride(arg7_1, (3, 3, 3), (9, 3, 1), 'input')
            buf5 = empty_strided_cuda((9216, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s, getitem_8, cos, sin, einsum], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(reinterpret_tensor(buf4, (9216, 3), (3, 1), 0), reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf5)
            buf6 = empty_strided_cuda((1024, 9, 3), (27, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [t, getitem_9, cos_1, sin_1], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_3.run(buf3, buf6, 27648, stream=raw_stream0)
            buf7 = empty_strided_cuda((9216, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, t, getitem_9, cos_1, sin_1], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf5, (9216, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf6, (9216, 3, 1), (3, 1, 0), 0), out=buf7)
            del buf5
            del buf6
            buf8 = empty_strided_cuda((1024, 9, 2), (18, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum, unbind, phi, sub_7, radius, ratio, clamp_2, angle, sub_8, roots, add_7, add_8, remainder, roots_1], Original ATen: [aten.view, aten.permute, aten.unbind, aten.atan2, aten.rsub, aten.hypot, aten.div, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_4.run(buf7, buf8, 18432, stream=raw_stream0)
            buf9 = empty_strided_cuda((1024, 9, 5), (45, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_16, q, getitem_17, abs_1, admissible, getitem_13, getitem_14, getitem_15, e, getitem_18], Original ATen: [aten.select, aten.stack, aten.abs, aten.le, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_le_select_stack_where_5.run(buf3, buf8, buf9, 46080, stream=raw_stream0)
            assert_size_stride_grouped((arg8_1, arg9_1, arg10_1, arg11_1), ((3, ), (5, ), (5, ), (1024, 5)), ((1, ), (1, ), (1, ), (5, 1)), 'input')
            buf27 = empty_strided_cuda((1024, 9), (9, 1), torch.bool)
            buf28 = buf27; del buf27  # reuse
            buf29 = buf28; del buf28  # reuse
            buf10 = empty_strided_cuda((1024, 9), (9, 1), torch.float64)
            buf34 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [clamp_min, h, einsum, unbind, sub_7, radius, ratio, abs_1, admissible, getitem_19, sub_12, getitem_20, rates, abs_5, amax, isfinite, all_1, sub_10, ge, all_2, and_, add_9, le_1, all_3, and__1, isfinite_1, and__2, abs_2, le_2, and__3, sum_1, eq, and__4, elbow, ge_1, and__5, sub_11, ge_2, all_4, and__6, add_10, le_3, all_5, valid, abs_3, le_4, all_6, valid_1, getitem_21, sub_13, getitem_22, acceleration, abs_4, le_5, all_7, valid_2, le_6, all_8, getitem_23, valid_3], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.abs, aten.le, aten.sub, aten.amax, aten.eq, aten.ne, aten.mul, aten.all, aten.ge, aten.bitwise_and, aten.add, aten.sum, aten.mv, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6.run(buf34, buf3, arg2_1, arg4_1, buf7, buf8, buf4, arg8_1, buf9, arg9_1, arg10_1, arg11_1, arg0_1, arg1_1, buf0, buf1, buf10, 9216, stream=raw_stream0)
            del buf4
            del buf7
            del buf8
            assert_size_stride(arg12_1, (51, ), (1, ), 'input')
            arg12_1 = copy_if_misaligned(arg12_1)
            buf11 = empty_strided_cuda((1024, 9, 51, 3), (1392, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, getitem_28, t_1, mul_10, mul_11, truediv_8, ceil, length, getitem_25, age, add_11, mul_12, getitem_26, mul_13, truediv_9, progress, mul_14, getitem_29, getitem_30, mul_15], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.zeros_like, aten.clamp, aten.sub, aten.mul, aten.add, aten.div, aten.ceil, aten.minimum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7.run(arg0_1, arg12_1, buf10, buf0, buf1, arg6_1, buf2, buf11, 1410048, stream=raw_stream0)
            del arg12_1
            buf12 = empty_strided_cuda((1024, 9, 51, 3), (1392, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_27, tail_q, getitem_31, cos_2, sin_2], Original ATen: [aten.stack, aten.unsqueeze, aten.add, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_select_sin_stack_unsqueeze_8.run(buf3, buf11, buf12, 1410048, stream=raw_stream0)
            buf13 = empty_strided_cuda((470016, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_27, tail_q, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.unsqueeze, aten.add, aten.select, aten.cos, aten.sin, aten.view, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9.run(buf12, buf13, 1410048, stream=raw_stream0)
            buf14 = empty_strided_cuda((470016, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_1, getitem_27, tail_q, getitem_31, cos_2, sin_2, einsum_1], Original ATen: [aten.stack, aten.unsqueeze, aten.add, aten.select, aten.cos, aten.sin, aten.view, aten.bmm]
            extern_kernels.mm(buf13, reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf14)
            buf15 = empty_strided_cuda((1024, 9, 51, 3), (1392, 153, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_27, tail_q, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.unsqueeze, aten.add, aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cos_select_sin_stack_unsqueeze_10.run(buf3, buf11, buf15, 1410048, stream=raw_stream0)
            buf16 = reinterpret_tensor(buf13, (470016, 3, 1), (3, 1, 1410048), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [getitem_27, tail_q, einsum_1, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.unsqueeze, aten.add, aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_cos_select_sin_stack_unsqueeze_view_9.run(buf15, buf16, 1410048, stream=raw_stream0)
            del buf15
            buf17 = empty_strided_cuda((470016, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_27, tail_q, einsum_1, t_2, getitem_32, cos_3, sin_3], Original ATen: [aten.unsqueeze, aten.add, aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin]
            extern_kernels.bmm(reinterpret_tensor(buf14, (470016, 3, 3), (9, 3, 1), 0), buf16, out=buf17)
            del buf14
            del buf16
            buf21 = empty_strided_cuda((1024, 9, 51, 2), (918, 102, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_1, unbind_1, sub_15, radius_1, ratio_1, phi_1, clamp_4, angle_1, sub_16, roots_2, add_13, add_14, remainder_1, roots_3], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11.run(buf17, buf21, 940032, stream=raw_stream0)
            buf23 = empty_strided_cuda((1024, 9, 51, 5), (2295, 255, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_27, tail_q, abs_6, admissible_1, getitem_39, q_1, getitem_40, getitem_36, getitem_37, getitem_38, e_1, getitem_41], Original ATen: [aten.unsqueeze, aten.add, aten.abs, aten.le, aten.select, aten.stack, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_le_select_stack_unsqueeze_where_12.run(buf3, buf11, buf21, buf23, 2350080, stream=raw_stream0)
            buf18 = empty_strided_cuda((1024, 9, 51), (459, 51, 1), torch.bool)
            buf22 = buf18; del buf18  # reuse
            buf26 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [getitem_27, tail_q, einsum_1, unbind_1, isfinite_2, all_9, sub_18, ge_3, all_10, and__8, add_15, le_8, all_11, and__9, sub_15, radius_1, ratio_1, isfinite_3, and__10, abs_7, le_9, and__11, abs_6, admissible_1, sum_2, eq_1, and__12, elbow_1, ge_4, and__13, sub_19, ge_5, all_12, and__14, add_16, le_10, all_13, valid_4], Original ATen: [aten.unsqueeze, aten.add, aten.view, aten.permute, aten.unbind, aten.eq, aten.abs, aten.ne, aten.mul, aten.all, aten.sub, aten.ge, aten.bitwise_and, aten.le, aten.rsub, aten.hypot, aten.div, aten.sum, aten.mv, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13.run(buf26, buf3, buf11, arg2_1, arg4_1, buf17, buf21, buf23, arg9_1, arg10_1, buf12, arg8_1, 470016, stream=raw_stream0)
            del buf11
            del buf12
            del buf17
            del buf21
            buf35 = empty_strided_cuda((1024, 9), (9, 1), torch.bool)
            buf36 = empty_strided_cuda((1024, 1), (1, 1), torch.float64)
            buf63 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, triton_kernel_wrapper_mutation], Original ATen: [aten.clamp_min, aten.unsqueeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_min_unsqueeze_14.run(arg0_1, buf36, buf63, 1024, stream=raw_stream0)
            buf38 = empty_strided_cuda((1024, 9, 5), (45, 5, 1), torch.float64)
            buf44 = empty_strided_cuda((1024, 9, 5), (45, 5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, getitem_19, sub_12, getitem_20, rates, getitem_21, sub_13, getitem_22, acceleration], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_min_div_sub_unsqueeze_15.run(buf9, arg11_1, arg0_1, arg1_1, buf38, buf44, 46080, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [clamp_min, h, triton_kernel_wrapper_mutation], Original ATen: [aten.clamp_min, aten.unsqueeze]
            raw_stream0 = get_raw_stream(0)
            brake_certificate_kernel_0.run(arg11_1, buf9, buf23, buf26, buf36, buf34, buf35, 9216, 1, 1, stream=raw_stream0)
            del buf23
            del buf26
            buf70 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf71 = empty_strided_cuda((1024, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [valid_5, any_1, long, chosen], Original ATen: [aten.bitwise_and, aten.any, aten._to_copy, aten.argmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_any_argmax_bitwise_and_16.run(buf34, buf35, buf70, buf71, 1024, 9, stream=raw_stream0)
            del buf34
            del buf35
            assert_size_stride_grouped((arg18_1, arg16_1, arg14_1, arg15_1, arg17_1, arg13_1, arg20_1), ((1024, 3), (1024, ), (1024, ), (1024, ), (1024, 3), (1024, ), (1024, )), ((3, 1), (1, ), (1, ), (1, ), (3, 1), (1, ), (1, )), 'input')
            arg18_1 = copy_if_misaligned(arg18_1)
            arg16_1 = copy_if_misaligned(arg16_1)
            arg14_1 = copy_if_misaligned(arg14_1)
            arg15_1 = copy_if_misaligned(arg15_1)
            arg17_1 = copy_if_misaligned(arg17_1)
            arg13_1 = copy_if_misaligned(arg13_1)
            arg20_1 = copy_if_misaligned(arg20_1)
            buf65 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            buf87 = empty_strided_cuda((1024, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like, brake, getitem_3, getitem_4, sub_6, getitem_5, mul_8, candidates, add_17, age_next, add_18, mul_16, mul_17, truediv_11, progress_next, mul_18, getitem_42, mul_19, prior_q, accepted, getitem_68, getitem_69, where_12], Original ATen: [aten.zeros_like, aten.clamp, aten.unsqueeze, aten.sub, aten.mul, aten.add, aten.minimum, aten.div, aten.bitwise_and, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bitwise_and_clamp_div_index_minimum_mul_sub_unsqueeze_where_zeros_like_17.run(arg18_1, arg16_1, arg14_1, arg15_1, arg17_1, arg13_1, buf70, arg20_1, buf71, buf0, buf1, arg6_1, buf2, buf65, buf87, 3072, stream=raw_stream0)
            del arg17_1
            del arg6_1
            buf66 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [s_2, getitem_43, cos_4, sin_4], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_18.run(buf65, buf66, 3072, stream=raw_stream0)
            buf67 = empty_strided_cuda((1024, 9), (9, 1), torch.float64)
            # Topologically Sorted Source Nodes: [s_2, getitem_43, cos_4, sin_4, einsum_2], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.mm(buf66, reinterpret_tensor(arg7_1, (3, 9), (9, 1), 0), out=buf67)
            del arg7_1
            buf68 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [t_3, getitem_44, cos_5, sin_5], Original ATen: [aten.stack, aten.select, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cos_select_sin_stack_19.run(buf65, buf68, 3072, stream=raw_stream0)
            buf69 = empty_strided_cuda((1024, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_2, t_3, getitem_44, cos_5, sin_5], Original ATen: [aten.bmm, aten.view, aten.permute, aten.stack, aten.select, aten.cos, aten.sin, aten.unsqueeze]
            extern_kernels.bmm(reinterpret_tensor(buf67, (1024, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf68, (1024, 3, 1), (3, 1, 0), 0), out=buf69)
            del buf67
            del buf68
            buf74 = empty_strided_cuda((1024, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [einsum_2, unbind_2, sub_21, radius_2, ratio_2, phi_2, clamp_5, angle_2, sub_22, roots_4, add_20, add_21, remainder_2, roots_5], Original ATen: [aten.view, aten.permute, aten.unbind, aten.rsub, aten.hypot, aten.div, aten.atan2, aten.clamp, aten.acos, aten.sub, aten.stack, aten.add, aten.remainder]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_20.run(buf69, buf74, 2048, stream=raw_stream0)
            buf76 = empty_strided_cuda((1024, 5), (5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [abs_8, admissible_2, getitem_51, q_2, getitem_52, getitem_48, getitem_49, getitem_50, e_2, getitem_53], Original ATen: [aten.abs, aten.le, aten.select, aten.stack, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_le_select_stack_where_21.run(buf65, buf74, buf76, 5120, stream=raw_stream0)
            assert_size_stride(arg19_1, (1024, ), (1, ), 'input')
            buf72 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf73 = buf72; del buf72  # reuse
            buf75 = buf73; del buf73  # reuse
            buf89 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            buf91 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf81 = buf75; del buf75  # reuse
            buf88 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            buf90 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            buf92 = buf91; del buf91  # reuse
            buf93 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [clamp_min, h, sub_5, requested, mul_10, mul_11, truediv_8, ceil, length, triton_kernel_wrapper_mutation, add_17, age_next, einsum_2, unbind_2, accepted, invert, and__25, and__26, isfinite_4, all_14, sub_24, ge_6, all_15, and__17, add_22, le_12, all_16, and__18, sub_21, radius_2, ratio_2, isfinite_5, and__19, abs_9, le_13, and__20, abs_8, admissible_2, sum_3, eq_2, and__21, elbow_2, ge_7, and__22, sub_25, ge_8, all_17, and__23, add_23, le_14, all_18, valid_6, use_brake, sub_26, prior_rates, abs_10, le_15, all_19, use_brake_1, sub_27, prior_accel, abs_11, le_16, all_20, use_brake_2, getitem_70, where_13, where_14, where_16, where_15, ior, sub_28, abs_12, gt, any_2, ne, or_, and__28, projected, or__2, invert_1, and__29], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.sub, aten.div, aten.mul, aten.ceil, aten.clamp, aten.add, aten.minimum, aten.view, aten.permute, aten.unbind, aten.bitwise_and, aten.bitwise_not, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.le, aten.rsub, aten.hypot, aten.sum, aten.mv, aten.squeeze, aten.index, aten.where, aten.scalar_tensor, aten.bitwise_or, aten.gt, aten.any, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22.run(buf81, buf92, buf65, arg2_1, arg4_1, buf69, buf74, buf66, arg8_1, buf36, buf76, arg9_1, arg10_1, arg11_1, arg1_1, arg13_1, buf70, arg0_1, arg16_1, buf2, arg5_1, arg3_1, arg19_1, arg20_1, buf71, buf10, arg15_1, arg14_1, buf63, buf89, buf88, buf90, buf93, arg19_1, 1024, stream=raw_stream0)
            del arg0_1
            del arg10_1
            del arg14_1
            del arg15_1
            del arg16_1
            del arg2_1
            del arg4_1
            del arg5_1
            del arg8_1
            del arg9_1
            del buf10
            del buf2
            del buf36
            del buf66
            del buf74
            buf82 = buf65; del buf65  # reuse
            buf86 = reinterpret_tensor(buf69, (1024, 3), (3, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [accepted, getitem_54, getitem_55, where_3, where_4, getitem_66, getitem_67, where_11], Original ATen: [aten.bitwise_and, aten.unsqueeze, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_and_index_unsqueeze_where_23.run(buf82, arg13_1, buf70, arg20_1, buf71, buf3, buf81, arg3_1, arg18_1, buf86, 3072, stream=raw_stream0)
            del arg18_1
            del arg3_1
            del buf3
            assert_size_stride(arg21_1, (1024, 5), (5, 1), 'input')
            arg21_1 = copy_if_misaligned(arg21_1)
            buf83 = empty_strided_cuda((1024, 5), (5, 1), torch.float64)
            buf84 = empty_strided_cuda((1024, 5), (5, 1), torch.float64)
            buf85 = empty_strided_cuda((1024, 5), (5, 1), torch.float64)
            # Topologically Sorted Source Nodes: [clamp_min, h, accepted, sub_26, triton_kernel_wrapper_mutation, prior_rates, sub_27, prior_accel, getitem_57, getitem_58, where_5, where_6, getitem_60, getitem_61, where_7, where_8, getitem_63, getitem_64, where_9, where_10], Original ATen: [aten.clamp_min, aten.unsqueeze, aten.bitwise_and, aten.sub, aten.squeeze, aten.div, aten.index, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_and_clamp_min_div_index_squeeze_sub_unsqueeze_where_24.run(arg13_1, buf70, arg20_1, buf71, buf9, buf81, buf76, arg11_1, buf38, buf63, arg1_1, buf44, arg21_1, buf83, buf84, buf85, 5120, stream=raw_stream0)
            del arg11_1
            del arg13_1
            del arg1_1
            del arg20_1
            del arg21_1
            del buf38
            del buf44
            del buf63
            del buf70
            del buf71
            del buf76
            del buf9
        return (buf93, buf92, buf81, arg19_1, buf90, buf89, buf88, buf87, buf86, buf85, buf84, buf83, buf82, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((1024, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((1024, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((1024, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((9, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((3, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((5, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((1024, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((51, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg14_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((1024, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg18_1 = rand_strided((1024, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg19_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg20_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg21_1 = rand_strided((1024, 5), (5, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
