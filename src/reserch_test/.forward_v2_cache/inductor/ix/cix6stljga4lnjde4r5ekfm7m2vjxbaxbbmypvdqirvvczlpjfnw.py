# AOT ID: ['28_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/eh/cehfr6v6j6s7au4hpghxaqrp7wablydxdq745j6uj3ba3zrsklxw.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, delta, norm, abs_1, mul, add_1, truediv, ceil, count, stack_10, gap, amin_5, getitem_52, amax_3, getitem_53, mul_1, sum_1, neg, square, sum_2, clamp_min_1, truediv_1, alpha, getitem, mul_2, add_2, distance, add_3, new_full, hypot, add_4, near, and__4, and_, gt, overflow, invert_1, and__5, triton_kernel_wrapper_mutation, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_54, getitem_10, add_10, padded_high, getitem_55, and__6, invert_2, and__7, triton_kernel_wrapper_mutation_1, amin_13, getitem_181, amax_9, getitem_182, and__186, invert_117, and__187, triton_kernel_wrapper_mutation_2, getitem_183, getitem_184, and__188, invert_118, and__189, triton_kernel_wrapper_mutation_3, amin_21, getitem_310, amax_15, getitem_311, and__368, invert_233, and__369, triton_kernel_wrapper_mutation_4, getitem_312, getitem_313, and__370, invert_234, and__371, triton_kernel_wrapper_mutation_5], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.remainder, aten.linalg_vector_norm, aten.abs, aten.mul, aten.ceil, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.sum, aten.pow, aten.clamp, aten.hypot, aten.le, aten.bitwise_and, aten.gt, aten.bitwise_not, aten.cos, aten.rsub]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   add => add
#   add_1 => add_1
#   add_10 => add_10
#   add_2 => add_2
#   add_3 => add_3
#   add_4 => add_4
#   add_5 => add_5
#   add_6 => add_6
#   add_7 => add_7
#   alpha => clamp_max, clamp_min_2
#   amax_15 => amax_15
#   amax_3 => amax_3
#   amax_9 => amax_9
#   amin_13 => amin_13
#   amin_21 => amin_21
#   amin_5 => amin_5
#   and_ => bitwise_and
#   and__186 => bitwise_and_190
#   and__187 => bitwise_and_191
#   and__188 => bitwise_and_192
#   and__189 => bitwise_and_193
#   and__368 => bitwise_and_374
#   and__369 => bitwise_and_375
#   and__370 => bitwise_and_376
#   and__371 => bitwise_and_377
#   and__4 => bitwise_and_6
#   and__5 => bitwise_and_7
#   and__6 => bitwise_and_8
#   and__7 => bitwise_and_9
#   cavity_half => clamp_min_3
#   ceil => ceil
#   clamp_min_1 => clamp_min_1
#   cos => cos
#   count => clamp_min
#   delta => sub_2
#   distance => pow_4, pow_5, sum_4
#   dy => sub_1
#   gap => view_2
#   getitem => unsqueeze
#   getitem_10 => unsqueeze_35, unsqueeze_36
#   getitem_181 => unsqueeze_143, unsqueeze_144
#   getitem_182 => unsqueeze_145, unsqueeze_146
#   getitem_183 => unsqueeze_147
#   getitem_184 => unsqueeze_148
#   getitem_310 => unsqueeze_201, unsqueeze_202
#   getitem_311 => unsqueeze_203, unsqueeze_204
#   getitem_312 => unsqueeze_205
#   getitem_313 => unsqueeze_206
#   getitem_52 => unsqueeze_85, unsqueeze_86
#   getitem_53 => unsqueeze_87, unsqueeze_88
#   getitem_54 => unsqueeze_89
#   getitem_55 => unsqueeze_90
#   getitem_9 => unsqueeze_33, unsqueeze_34
#   gt => gt
#   half => div_2
#   high => cat_7, view_1
#   hypot => hypot
#   invert_1 => bitwise_not_1
#   invert_117 => bitwise_not_117
#   invert_118 => bitwise_not_118
#   invert_2 => bitwise_not_2
#   invert_233 => bitwise_not_233
#   invert_234 => bitwise_not_234
#   low => cat_3, view
#   mul => mul
#   mul_1 => mul_1
#   mul_2 => mul_2
#   mul_3 => mul_3
#   near => le
#   neg => neg
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   neg_9 => neg_9
#   new_full => full_default
#   norm => pow_1, pow_2, sum_1
#   overflow => bitwise_and_1
#   padded_high => sub_10
#   padded_low => add_9
#   remainder => remainder
#   sag => mul_4
#   square => pow_3
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub => sub
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sub_8 => sub_8
#   sub_9 => sub_9
#   sum_1 => sum_2
#   sum_2 => sum_3
#   tip => full_2
#   triton_kernel_wrapper_mutation => triton_kernel_wrapper_mutation_7
#   triton_kernel_wrapper_mutation_1 => triton_kernel_wrapper_mutation_6
#   triton_kernel_wrapper_mutation_2 => triton_kernel_wrapper_mutation_5
#   triton_kernel_wrapper_mutation_3 => triton_kernel_wrapper_mutation_4
#   triton_kernel_wrapper_mutation_4 => triton_kernel_wrapper_mutation_3
#   triton_kernel_wrapper_mutation_5 => triton_kernel_wrapper_mutation_2
#   truediv => div
#   truediv_1 => div_1
#   truediv_3 => div_3
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %arg2_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg0_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg4_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=le]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %full_default_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16, 3, 2]), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16, 3, 2]), kwargs = {})
#   %sub : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[16][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %sub_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %pow_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_2, 2), kwargs = {})
#   %sum_1 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [1]), kwargs = {})
#   %pow_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_1, 0.5), kwargs = {})
#   %abs_1 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, 0.0282842712474619), kwargs = {})
#   %add_1 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_2, %mul), kwargs = {})
#   %div : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, 0.002), kwargs = {})
#   %ceil : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %clamp_min : Tensor "f64[16][1]cuda:0"[num_users=42] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %amin_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_5, 1), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 2), kwargs = {})
#   %amax_3 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_3, 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_87, 2), kwargs = {})
#   %mul_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_2), kwargs = {})
#   %sum_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_1, [-1]), kwargs = {})
#   %neg : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_2,), kwargs = {})
#   %pow_3 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_2, 2), kwargs = {})
#   %sum_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_3, [-1]), kwargs = {})
#   %clamp_min_1 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_3, 1e-30), kwargs = {})
#   %div_1 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg, %clamp_min_1), kwargs = {})
#   %clamp_min_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_1, 0), kwargs = {})
#   %clamp_max : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1), kwargs = {})
#   %unsqueeze : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max, 1), kwargs = {})
#   %mul_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %sub_2), kwargs = {})
#   %add_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, %mul_2), kwargs = {})
#   %pow_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_2, 2), kwargs = {})
#   %sum_4 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_4, [1]), kwargs = {})
#   %pow_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 0.5), kwargs = {})
#   %add_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %full_default : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %hypot : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%add_3, %full_default), kwargs = {})
#   %add_4 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%hypot, 0.0282842712474619), kwargs = {})
#   %le : Tensor "b8[16][1]cuda:0"[num_users=43] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_5, %add_4), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_and : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %gt : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%clamp_min, 32), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0"[num_users=41] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %gt), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %bitwise_not_1), kwargs = {})
#   %triton_kernel_wrapper_mutation_7 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 2, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_18, AXES: %cat_20, LOW: %unsqueeze_86, HIGH: %unsqueeze_88, ACTIVE: %bitwise_and_7, OUT: %empty}, launch_kwargs: (enable_fp_fusion,)})
#   %abs_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min, 2), kwargs = {})
#   %div_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_2, %mul_3), kwargs = {})
#   %cos : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%div_3,), kwargs = {})
#   %sub_8 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos), kwargs = {})
#   %mul_4 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.0282842712474619), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_33, 2), kwargs = {})
#   %sub_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %unsqueeze_34), kwargs = {})
#   %add_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_9, 1e-09), kwargs = {})
#   %unsqueeze_89 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_35, 2), kwargs = {})
#   %add_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %unsqueeze_36), kwargs = {})
#   %sub_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, 1e-09), kwargs = {})
#   %unsqueeze_90 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %bitwise_not_2), kwargs = {})
#   %triton_kernel_wrapper_mutation_6 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 3, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_18, AXES: %cat_20, LOW: %unsqueeze_89, HIGH: %unsqueeze_90, ACTIVE: %bitwise_and_9, OUT: %empty_1}, launch_kwargs: (enable_fp_fusion,)})
#   %amin_13 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_143 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_13, 1), kwargs = {})
#   %unsqueeze_144 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_143, 2), kwargs = {})
#   %amax_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_145 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_9, 1), kwargs = {})
#   %unsqueeze_146 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_145, 2), kwargs = {})
#   %bitwise_and_190 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_117 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_191 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_190, %bitwise_not_117), kwargs = {})
#   %triton_kernel_wrapper_mutation_5 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 4, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_29, AXES: %cat_31, LOW: %unsqueeze_144, HIGH: %unsqueeze_146, ACTIVE: %bitwise_and_191, OUT: %empty_2}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_147 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_148 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_192 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_118 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_193 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_192, %bitwise_not_118), kwargs = {})
#   %triton_kernel_wrapper_mutation_4 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 5, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_29, AXES: %cat_31, LOW: %unsqueeze_147, HIGH: %unsqueeze_148, ACTIVE: %bitwise_and_193, OUT: %empty_3}, launch_kwargs: (enable_fp_fusion,)})
#   %amin_21 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_201 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_21, 1), kwargs = {})
#   %unsqueeze_202 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 2), kwargs = {})
#   %amax_15 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_203 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_15, 1), kwargs = {})
#   %unsqueeze_204 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_203, 2), kwargs = {})
#   %bitwise_and_374 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_233 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_375 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_374, %bitwise_not_233), kwargs = {})
#   %triton_kernel_wrapper_mutation_3 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 6, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_40, AXES: %cat_42, LOW: %unsqueeze_202, HIGH: %unsqueeze_204, ACTIVE: %bitwise_and_375, OUT: %empty_4}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_205 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_206 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_376 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_234 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_377 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_376, %bitwise_not_234), kwargs = {})
#   %triton_kernel_wrapper_mutation_2 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 7, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_40, AXES: %cat_42, LOW: %unsqueeze_205, HIGH: %unsqueeze_206, ACTIVE: %bitwise_and_377, OUT: %empty_5}, launch_kwargs: (enable_fp_fusion,)})
#   return %clamp_min,%le,%bitwise_and_1,%buf17,%buf22,%buf35,%buf40,%buf53,%buf58
triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_stack_sub_sum_unbind_unsqueeze_view_0 = async_compile.triton('triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_stack_sub_sum_unbind_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'out_ptr4': '*i1', 'out_ptr5': '*i1', 'out_ptr6': '*i1', 'out_ptr7': '*i1', 'out_ptr8': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_stack_sub_sum_unbind_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 9, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_stack_sub_sum_unbind_unsqueeze_view_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (x0), xmask)
    tmp11 = tl.load(in_ptr3 + (x0), xmask)
    tmp53 = tl.load(in_ptr4 + (x0), xmask)
    tmp62 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp12 = tmp10 - tmp11
    tmp13 = tl.full([1], 3.141592653589793, tl.float64)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 6.283185307179586, tl.float64)
    tmp16 = (tmp14 % tmp15)
    tmp17 = tl.full([1], 0, tl.int32)
    tmp18 = tmp16 != tmp17
    tmp19 = (libdevice.signbit(tmp16) != 0) if (tmp16).dtype is tl.float32 or (tmp16).dtype is tl.float64 else tmp16 < 0
    tmp20 = (libdevice.signbit(tmp15) != 0) if (tmp15).dtype is tl.float32 or (tmp15).dtype is tl.float64 else tmp15 < 0
    tmp21 = tmp19 != tmp20
    tmp22 = tmp18 & tmp21
    tmp23 = tmp16 + tmp15
    tmp24 = tl.where(tmp22, tmp23, tmp16)
    tmp25 = tmp24 - tmp13
    tmp26 = tl_math.abs(tmp25)
    tmp27 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 + tmp28
    tmp30 = tl.full([1], 500.0, tl.float64)
    tmp31 = tmp29 * tmp30
    tmp32 = libdevice.ceil(tmp31)
    tmp33 = tl.full([1], 1.0, tl.float64)
    tmp34 = tl.maximum(tmp32, tmp33, tl.PropagateNan.ALL)
    tmp35 = tmp1 * tmp2
    tmp36 = tmp5 * tmp6
    tmp37 = tmp35 + tmp36
    tmp38 = -tmp37
    tmp39 = tl.full([1], 1e-30, tl.float64)
    tmp40 = tl.maximum(tmp8, tmp39, tl.PropagateNan.ALL)
    tmp41 = (tmp38 / tmp40)
    tmp42 = tl.full([1], 0.0, tl.float64)
    tmp43 = tl.maximum(tmp41, tmp42, tl.PropagateNan.ALL)
    tmp44 = tl.minimum(tmp43, tmp33, tl.PropagateNan.ALL)
    tmp45 = tmp44 * tmp2
    tmp46 = tmp1 + tmp45
    tmp47 = tmp46 * tmp46
    tmp48 = tmp44 * tmp6
    tmp49 = tmp5 + tmp48
    tmp50 = tmp49 * tmp49
    tmp51 = tmp47 + tmp50
    tmp52 = libdevice.sqrt(tmp51)
    tmp54 = tl.full([1], 0.5, tl.float64)
    tmp55 = tmp53 * tmp54
    tmp56 = tl.full([1], 0.005, tl.float64)
    tmp57 = tmp55 + tmp56
    tmp58 = tl.full([1], 0.04, tl.float64)
    tmp59 = libdevice.hypot(tmp57, tmp58)
    tmp60 = tmp59 + tmp27
    tmp61 = tmp52 <= tmp60
    tmp63 = tmp62 & tmp61
    tmp64 = tl.full([1], 32.0, tl.float64)
    tmp65 = tmp34 > tmp64
    tmp66 = tmp63 & tmp65
    tmp67 = tmp66 == 0
    tmp68 = tmp63 & tmp67
    tl.store(out_ptr0 + (x0), tmp34, xmask)
    tl.store(out_ptr1 + (x0), tmp61, xmask)
    tl.store(out_ptr2 + (x0), tmp66, xmask)
    tl.store(out_ptr3 + (x0), tmp68, xmask)
    tl.store(out_ptr4 + (x0), tmp68, xmask)
    tl.store(out_ptr5 + (x0), tmp68, xmask)
    tl.store(out_ptr6 + (x0), tmp68, xmask)
    tl.store(out_ptr7 + (x0), tmp68, xmask)
    tl.store(out_ptr8 + (x0), tmp68, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/g6/cg6ghpzh5tfhgssck5tktwsjubqvgn765euazl74f5kfsuqopwpy.py
# Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_54, getitem_10, add_10, padded_high, getitem_55, and__6, invert_2, and__7, triton_kernel_wrapper_mutation_1, getitem_183, getitem_184, and__188, invert_118, and__189, triton_kernel_wrapper_mutation_3, getitem_312, getitem_313, and__370, invert_234, and__371, triton_kernel_wrapper_mutation_5, getitem_441, getitem_442, and__552, invert_350, and__553, triton_kernel_wrapper_mutation_7], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
# Source node to ATen node mapping:
#   abs_2 => abs_2
#   add => add
#   add_10 => add_10
#   add_5 => add_5
#   add_6 => add_6
#   and__188 => bitwise_and_192
#   and__189 => bitwise_and_193
#   and__370 => bitwise_and_376
#   and__371 => bitwise_and_377
#   and__552 => bitwise_and_560
#   and__553 => bitwise_and_561
#   and__6 => bitwise_and_8
#   and__7 => bitwise_and_9
#   cos => cos
#   dy => sub_1
#   getitem_10 => unsqueeze_35, unsqueeze_36
#   getitem_183 => unsqueeze_147
#   getitem_184 => unsqueeze_148
#   getitem_312 => unsqueeze_205
#   getitem_313 => unsqueeze_206
#   getitem_441 => unsqueeze_263
#   getitem_442 => unsqueeze_264
#   getitem_54 => unsqueeze_89
#   getitem_55 => unsqueeze_90
#   getitem_9 => unsqueeze_33, unsqueeze_34
#   half => div_2
#   high => cat_7, view_1
#   invert_118 => bitwise_not_118
#   invert_2 => bitwise_not_2
#   invert_234 => bitwise_not_234
#   invert_350 => bitwise_not_350
#   low => cat_3, view
#   mul_3 => mul_3
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   padded_high => sub_10
#   padded_low => add_9
#   remainder => remainder
#   sag => mul_4
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   sub => sub
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_8 => sub_8
#   sub_9 => sub_9
#   tip => full_2
#   triton_kernel_wrapper_mutation_1 => triton_kernel_wrapper_mutation_6
#   triton_kernel_wrapper_mutation_3 => triton_kernel_wrapper_mutation_4
#   triton_kernel_wrapper_mutation_5 => triton_kernel_wrapper_mutation_2
#   triton_kernel_wrapper_mutation_7 => triton_kernel_wrapper_mutation
#   truediv_3 => div_3
# Graph fragment:
#   %arg4_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg0_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16, 3, 2]), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16, 3, 2]), kwargs = {})
#   %sub : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[16][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %abs_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min, 2), kwargs = {})
#   %div_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_2, %mul_3), kwargs = {})
#   %cos : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%div_3,), kwargs = {})
#   %sub_8 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos), kwargs = {})
#   %mul_4 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.0282842712474619), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_33, 2), kwargs = {})
#   %sub_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %unsqueeze_34), kwargs = {})
#   %add_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_9, 1e-09), kwargs = {})
#   %unsqueeze_89 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_35, 2), kwargs = {})
#   %add_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %unsqueeze_36), kwargs = {})
#   %sub_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, 1e-09), kwargs = {})
#   %unsqueeze_90 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %bitwise_not_2), kwargs = {})
#   %triton_kernel_wrapper_mutation_6 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 3, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_18, AXES: %cat_20, LOW: %unsqueeze_89, HIGH: %unsqueeze_90, ACTIVE: %bitwise_and_9, OUT: %empty_1}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_147 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_148 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_192 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_118 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_193 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_192, %bitwise_not_118), kwargs = {})
#   %triton_kernel_wrapper_mutation_4 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 5, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_29, AXES: %cat_31, LOW: %unsqueeze_147, HIGH: %unsqueeze_148, ACTIVE: %bitwise_and_193, OUT: %empty_3}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_205 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_206 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_376 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_234 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_377 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_376, %bitwise_not_234), kwargs = {})
#   %triton_kernel_wrapper_mutation_2 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 7, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_40, AXES: %cat_42, LOW: %unsqueeze_205, HIGH: %unsqueeze_206, ACTIVE: %bitwise_and_377, OUT: %empty_5}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_263 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_264 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_560 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_350 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_561 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_560, %bitwise_not_350), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 9, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_51, AXES: %cat_53, LOW: %unsqueeze_263, HIGH: %unsqueeze_264, ACTIVE: %bitwise_and_561, OUT: %empty_7}, launch_kwargs: (enable_fp_fusion,)})
#   return %cat_3,%cat_7,%buf20,%buf38,%buf56,%buf74,%buf21,%buf39,%buf57,%buf75
triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1 = async_compile.triton('triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 10, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17408}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 96
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 6)
    x1 = xindex // 6
    x2 = xindex
    tmp120 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp121 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp137 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.full([1], -0.035, tl.float64)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tmp7 >= tmp12
    tmp19 = tl.full([1], 2, tl.int64)
    tmp20 = tmp7 < tmp19
    tmp21 = tmp18 & tmp6
    tmp22 = tl.load(in_ptr0 + (x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.full([1], 0.5, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp21, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp17, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp6, tmp27, tmp28)
    tmp30 = tmp4 >= tmp5
    tmp31 = tl.full([1], 4, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = ((-2) + x0).to(tl.int32)
    tmp35 = tl.full([1], 0, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = ((-2) + x0).to(tl.int64)
    tmp38 = (tmp37).to(tl.int64)
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 < tmp39
    tmp41 = tmp40 & tmp33
    tmp42 = tl.full([1], -0.035, tl.float64)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp41, tmp42, tmp43)
    tmp45 = tmp34 >= tmp39
    tmp46 = tl.full([1], 2, tl.int64)
    tmp47 = tmp34 < tmp46
    tmp48 = tmp45 & tmp33
    tmp49 = tl.load(in_ptr0 + (x1), tmp48 & xmask, eviction_policy='evict_last', other=0.0)
    tmp50 = tl.full([1], 0.5, tl.float64)
    tmp51 = tmp49 * tmp50
    tmp52 = -tmp51
    tmp53 = tl.full([1], 0.005, tl.float64)
    tmp54 = tmp52 - tmp53
    tmp55 = tl.full(tmp54.shape, 0.0, tmp54.dtype)
    tmp56 = tl.where(tmp48, tmp54, tmp55)
    tmp57 = tl.where(tmp40, tmp44, tmp56)
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp33, tmp57, tmp58)
    tmp60 = tmp0 >= tmp31
    tmp61 = tl.full([1], 6, tl.int64)
    tmp62 = tmp0 < tmp61
    tmp63 = ((-4) + x0).to(tl.int32)
    tmp64 = tl.full([1], 0, tl.int64)
    tmp65 = tmp63 >= tmp64
    tmp66 = ((-4) + x0).to(tl.int64)
    tmp67 = (tmp66).to(tl.int64)
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 < tmp68
    tmp70 = tmp69 & tmp60
    tmp71 = tl.full([1], -0.04, tl.float64)
    tmp72 = tl.full(tmp71.shape, 0.0, tmp71.dtype)
    tmp73 = tl.where(tmp70, tmp71, tmp72)
    tmp74 = tmp63 >= tmp68
    tmp75 = tl.full([1], 2, tl.int64)
    tmp76 = tmp63 < tmp75
    tmp77 = tmp74 & tmp60
    tmp78 = tl.load(in_ptr0 + (x1), tmp77 & xmask, eviction_policy='evict_last', other=0.0)
    tmp79 = tl.full([1], 0.5, tl.float64)
    tmp80 = tmp78 * tmp79
    tmp81 = -tmp80
    tmp82 = tl.full([1], 0.005, tl.float64)
    tmp83 = tmp81 - tmp82
    tmp84 = tl.full(tmp83.shape, 0.0, tmp83.dtype)
    tmp85 = tl.where(tmp77, tmp83, tmp84)
    tmp86 = tl.where(tmp69, tmp73, tmp85)
    tmp87 = tl.full(tmp86.shape, 0.0, tmp86.dtype)
    tmp88 = tl.where(tmp60, tmp86, tmp87)
    tmp89 = tl.where(tmp33, tmp59, tmp88)
    tmp90 = tl.where(tmp6, tmp29, tmp89)
    tmp91 = tl.full([1], 0.035, tl.float64)
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp14, tmp91, tmp92)
    tmp94 = tl.full([1], 0.005, tl.float64)
    tmp95 = tmp24 + tmp94
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp21, tmp95, tmp96)
    tmp98 = tl.where(tmp13, tmp93, tmp97)
    tmp99 = tl.full(tmp98.shape, 0.0, tmp98.dtype)
    tmp100 = tl.where(tmp6, tmp98, tmp99)
    tmp101 = tl.full([1], 0.035, tl.float64)
    tmp102 = tl.full(tmp101.shape, 0.0, tmp101.dtype)
    tmp103 = tl.where(tmp41, tmp101, tmp102)
    tmp104 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp105 = tl.where(tmp48, tmp52, tmp104)
    tmp106 = tl.where(tmp40, tmp103, tmp105)
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp33, tmp106, tmp107)
    tmp109 = tl.full([1], -0.035, tl.float64)
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp70, tmp109, tmp110)
    tmp112 = tmp80 + tmp82
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp77, tmp112, tmp113)
    tmp115 = tl.where(tmp69, tmp111, tmp114)
    tmp116 = tl.full(tmp115.shape, 0.0, tmp115.dtype)
    tmp117 = tl.where(tmp60, tmp115, tmp116)
    tmp118 = tl.where(tmp33, tmp108, tmp117)
    tmp119 = tl.where(tmp6, tmp100, tmp118)
    tmp122 = tmp120 - tmp121
    tmp123 = tl.full([1], 3.141592653589793, tl.float64)
    tmp124 = tmp122 + tmp123
    tmp125 = tl.full([1], 6.283185307179586, tl.float64)
    tmp126 = (tmp124 % tmp125)
    tmp127 = tl.full([1], 0, tl.int32)
    tmp128 = tmp126 != tmp127
    tmp129 = (libdevice.signbit(tmp126) != 0) if (tmp126).dtype is tl.float32 or (tmp126).dtype is tl.float64 else tmp126 < 0
    tmp130 = (libdevice.signbit(tmp125) != 0) if (tmp125).dtype is tl.float32 or (tmp125).dtype is tl.float64 else tmp125 < 0
    tmp131 = tmp129 != tmp130
    tmp132 = tmp128 & tmp131
    tmp133 = tmp126 + tmp125
    tmp134 = tl.where(tmp132, tmp133, tmp126)
    tmp135 = tmp134 - tmp123
    tmp136 = tl_math.abs(tmp135)
    tmp138 = tl.full([1], 2.0, tl.float64)
    tmp139 = tmp137 * tmp138
    tmp140 = (tmp136 / tmp139)
    tmp141 = libdevice.cos(tmp140)
    tmp142 = tl.full([1], 1.0, tl.float64)
    tmp143 = tmp142 - tmp141
    tmp144 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp145 = tmp143 * tmp144
    tmp146 = tmp90 - tmp145
    tmp147 = tl.full([1], 1e-09, tl.float64)
    tmp148 = tmp146 + tmp147
    tmp149 = tmp119 + tmp145
    tmp150 = tmp149 - tmp147
    tl.store(out_ptr0 + (x2), tmp90, xmask)
    tl.store(out_ptr1 + (x2), tmp119, xmask)
    tl.store(out_ptr2 + (x2), tmp148, xmask)
    tl.store(out_ptr3 + (x2), tmp148, xmask)
    tl.store(out_ptr4 + (x2), tmp148, xmask)
    tl.store(out_ptr5 + (x2), tmp148, xmask)
    tl.store(out_ptr6 + (x2), tmp150, xmask)
    tl.store(out_ptr7 + (x2), tmp150, xmask)
    tl.store(out_ptr8 + (x2), tmp150, xmask)
    tl.store(out_ptr9 + (x2), tmp150, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/27/c27t7e2u5vhrorlivhgq4wtwcacgxrru6cgcwkzsbodgno3i3x6h.py
# Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
# Source node to ATen node mapping:
#   local => div_6
#   local_1 => div_7
#   local_2 => div_10
#   local_3 => div_11
#   local_4 => div_14
#   local_5 => div_15
#   local_6 => div_18
#   local_7 => div_19
#   neg_10 => neg_10
#   neg_11 => neg_11
#   neg_12 => neg_12
#   neg_13 => neg_13
#   neg_14 => neg_14
#   neg_15 => neg_15
#   neg_16 => neg_16
#   neg_17 => neg_17
#   neg_22 => neg_22
#   neg_23 => neg_23
#   neg_24 => neg_24
#   neg_25 => neg_25
#   neg_26 => neg_26
#   neg_27 => neg_27
#   neg_28 => neg_28
#   neg_29 => neg_29
#   neg_34 => neg_34
#   neg_35 => neg_35
#   neg_36 => neg_36
#   neg_37 => neg_37
#   neg_38 => neg_38
#   neg_39 => neg_39
#   neg_40 => neg_40
#   neg_41 => neg_41
#   neg_46 => neg_46
#   neg_47 => neg_47
#   neg_48 => neg_48
#   neg_49 => neg_49
#   neg_50 => neg_50
#   neg_51 => neg_51
#   neg_52 => neg_52
#   neg_53 => neg_53
#   reshape_2 => view_4
#   reshape_3 => view_5
#   reshape_4 => view_18
#   reshape_5 => view_19
#   reshape_6 => view_32
#   reshape_7 => view_33
#   reshape_8 => view_46
#   reshape_9 => view_47
#   stack_12 => cat_12, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   stack_14 => cat_14, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68
#   stack_19 => cat_23, unsqueeze_102, unsqueeze_103, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109
#   stack_21 => cat_25, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126
#   stack_26 => cat_34, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   stack_28 => cat_36, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183, unsqueeze_184
#   stack_33 => cat_45, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223, unsqueeze_224, unsqueeze_225
#   stack_35 => cat_47, unsqueeze_235, unsqueeze_236, unsqueeze_237, unsqueeze_238, unsqueeze_239, unsqueeze_240, unsqueeze_241, unsqueeze_242
#   unbind_10 => unbind_10
#   unbind_12 => unbind_12
#   unbind_14 => unbind_14
#   unbind_16 => unbind_16
#   unbind_18 => unbind_18
#   unbind_4 => unbind_4
#   unbind_6 => unbind_6
#   unbind_8 => unbind_8
# Graph fragment:
#   %arg6_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_10, 0), kwargs = {})
#   %neg_11 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_11, 0), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %neg_12 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_12, 0), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %neg_13 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_13, 0), kwargs = {})
#   %unsqueeze_51 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %cat_12 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47, %unsqueeze_48, %unsqueeze_49, %unsqueeze_50, %unsqueeze_51],), kwargs = {})
#   %view_4 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [4, 2]), kwargs = {})
#   %div_6 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_4, 2), kwargs = {})
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_14 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_14, 0), kwargs = {})
#   %neg_15 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_15, 0), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %neg_16 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_64 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_16, 0), kwargs = {})
#   %unsqueeze_65 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %neg_17 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_67 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_17, 0), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %cat_14 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_61, %unsqueeze_62, %unsqueeze_63, %unsqueeze_64, %unsqueeze_65, %unsqueeze_66, %unsqueeze_67, %unsqueeze_68],), kwargs = {})
#   %view_5 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_14, [4, 2]), kwargs = {})
#   %div_7 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_5, 2), kwargs = {})
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_22 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_18,), kwargs = {})
#   %unsqueeze_102 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_22, 0), kwargs = {})
#   %neg_23 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_19,), kwargs = {})
#   %unsqueeze_103 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_23, 0), kwargs = {})
#   %unsqueeze_104 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_18, 0), kwargs = {})
#   %neg_24 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_19,), kwargs = {})
#   %unsqueeze_105 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_24, 0), kwargs = {})
#   %unsqueeze_106 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_18, 0), kwargs = {})
#   %unsqueeze_107 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_19, 0), kwargs = {})
#   %neg_25 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_18,), kwargs = {})
#   %unsqueeze_108 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_25, 0), kwargs = {})
#   %unsqueeze_109 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_19, 0), kwargs = {})
#   %cat_23 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_102, %unsqueeze_103, %unsqueeze_104, %unsqueeze_105, %unsqueeze_106, %unsqueeze_107, %unsqueeze_108, %unsqueeze_109],), kwargs = {})
#   %view_18 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_23, [4, 2]), kwargs = {})
#   %div_10 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_18, 2), kwargs = {})
#   %unbind_10 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_26 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_119 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_26, 0), kwargs = {})
#   %neg_27 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_120 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_27, 0), kwargs = {})
#   %unsqueeze_121 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %neg_28 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_122 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_28, 0), kwargs = {})
#   %unsqueeze_123 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %unsqueeze_124 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %neg_29 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_125 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_29, 0), kwargs = {})
#   %unsqueeze_126 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %cat_25 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_119, %unsqueeze_120, %unsqueeze_121, %unsqueeze_122, %unsqueeze_123, %unsqueeze_124, %unsqueeze_125, %unsqueeze_126],), kwargs = {})
#   %view_19 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_25, [4, 2]), kwargs = {})
#   %div_11 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_19, 2), kwargs = {})
#   %unbind_12 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_34 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_160 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_34, 0), kwargs = {})
#   %neg_35 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_161 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_35, 0), kwargs = {})
#   %unsqueeze_162 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %neg_36 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_163 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_36, 0), kwargs = {})
#   %unsqueeze_164 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %unsqueeze_165 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %neg_37 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_166 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_37, 0), kwargs = {})
#   %unsqueeze_167 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %cat_34 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_160, %unsqueeze_161, %unsqueeze_162, %unsqueeze_163, %unsqueeze_164, %unsqueeze_165, %unsqueeze_166, %unsqueeze_167],), kwargs = {})
#   %view_32 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_34, [4, 2]), kwargs = {})
#   %div_14 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_32, 2), kwargs = {})
#   %unbind_14 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_38 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_177 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_38, 0), kwargs = {})
#   %neg_39 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_178 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_39, 0), kwargs = {})
#   %unsqueeze_179 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %neg_40 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_180 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_40, 0), kwargs = {})
#   %unsqueeze_181 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %unsqueeze_182 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %neg_41 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_183 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_41, 0), kwargs = {})
#   %unsqueeze_184 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %cat_36 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_177, %unsqueeze_178, %unsqueeze_179, %unsqueeze_180, %unsqueeze_181, %unsqueeze_182, %unsqueeze_183, %unsqueeze_184],), kwargs = {})
#   %view_33 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_36, [4, 2]), kwargs = {})
#   %div_15 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_33, 2), kwargs = {})
#   %unbind_16 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_46 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_38,), kwargs = {})
#   %unsqueeze_218 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_46, 0), kwargs = {})
#   %neg_47 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_39,), kwargs = {})
#   %unsqueeze_219 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_47, 0), kwargs = {})
#   %unsqueeze_220 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_38, 0), kwargs = {})
#   %neg_48 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_39,), kwargs = {})
#   %unsqueeze_221 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_48, 0), kwargs = {})
#   %unsqueeze_222 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_38, 0), kwargs = {})
#   %unsqueeze_223 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_39, 0), kwargs = {})
#   %neg_49 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_38,), kwargs = {})
#   %unsqueeze_224 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_49, 0), kwargs = {})
#   %unsqueeze_225 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_39, 0), kwargs = {})
#   %cat_45 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_218, %unsqueeze_219, %unsqueeze_220, %unsqueeze_221, %unsqueeze_222, %unsqueeze_223, %unsqueeze_224, %unsqueeze_225],), kwargs = {})
#   %view_46 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_45, [4, 2]), kwargs = {})
#   %div_18 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_46, 2), kwargs = {})
#   %unbind_18 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_50 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_42,), kwargs = {})
#   %unsqueeze_235 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_50, 0), kwargs = {})
#   %neg_51 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_43,), kwargs = {})
#   %unsqueeze_236 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_51, 0), kwargs = {})
#   %unsqueeze_237 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_42, 0), kwargs = {})
#   %neg_52 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_43,), kwargs = {})
#   %unsqueeze_238 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_52, 0), kwargs = {})
#   %unsqueeze_239 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_42, 0), kwargs = {})
#   %unsqueeze_240 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_43, 0), kwargs = {})
#   %neg_53 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_42,), kwargs = {})
#   %unsqueeze_241 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_53, 0), kwargs = {})
#   %unsqueeze_242 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_43, 0), kwargs = {})
#   %cat_47 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_235, %unsqueeze_236, %unsqueeze_237, %unsqueeze_238, %unsqueeze_239, %unsqueeze_240, %unsqueeze_241, %unsqueeze_242],), kwargs = {})
#   %view_47 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_47, [4, 2]), kwargs = {})
#   %div_19 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_47, 2), kwargs = {})
#   return %div_6,%div_7,%div_10,%div_11,%div_14,%div_15,%div_18,%div_19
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
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_div_neg_stack_unbind_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_neg_stack_unbind_view_2(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr1 + (x0), tmp78, xmask)
    tl.store(out_ptr2 + (x0), tmp78, xmask)
    tl.store(out_ptr3 + (x0), tmp78, xmask)
    tl.store(out_ptr4 + (x0), tmp78, xmask)
    tl.store(out_ptr5 + (x0), tmp78, xmask)
    tl.store(out_ptr6 + (x0), tmp78, xmask)
    tl.store(out_ptr7 + (x0), tmp78, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/z4/cz46jyt6vdbk5awh532oyws3e6wlldlm6yhw4elueodda6ios63z.py
# Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_5, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_7, getitem_16, sub, add, remainder, dy, getitem_17, ticks, sub_11, delta, getitem_12, truediv_5, previous, mul_6, add_12, getitem_20, c, mul_7, s, mul_8, sub_12, stack_13, mul_9, mul_10, add_13, getitem_13, getitem_14, getitem_15, mul_5, add_11, getitem_23, last, getitem_27, getitem_28, getitem_11, truediv_4, fraction, mul_12, add_16, getitem_31, c_1, mul_13, s_1, mul_14, sub_13, stack_15, mul_15, mul_16, add_17, getitem_24, getitem_25, getitem_26, mul_11, add_15, getitem_34, current, unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_9, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_11, getitem_145, getitem_146, ticks_1, sub_26, getitem_141, truediv_9, previous_1, mul_18, add_21, getitem_149, c_2, mul_19, s_2, mul_20, sub_27, stack_20, mul_21, mul_22, add_22, getitem_142, getitem_143, getitem_144, mul_17, add_20, getitem_152, last_1, getitem_156, getitem_157, getitem_140, truediv_8, fraction_1, mul_24, add_25, getitem_160, c_3, mul_25, s_3, mul_26, sub_28, stack_22, mul_27, mul_28, add_26, getitem_153, getitem_154, getitem_155, mul_23, add_24, getitem_163, current_1, unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_13, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_15, getitem_274, getitem_275, ticks_2, sub_41, getitem_270, truediv_13, previous_2, mul_30, add_30, getitem_278, c_4, mul_31, s_4, mul_32, sub_42, stack_27, mul_33, mul_34, add_31, getitem_271, getitem_272, getitem_273, mul_29, add_29, getitem_281, last_2, getitem_285, getitem_286, getitem_269, truediv_12, fraction_2, mul_36, add_34, getitem_289, c_5, mul_37, s_5, mul_38, sub_43, stack_29, mul_39, mul_40, add_35, getitem_282, getitem_283, getitem_284, mul_35, add_33, getitem_292, current_2, unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_17, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7, unbind_19, getitem_403, getitem_404, ticks_3, sub_56, getitem_399, truediv_17, previous_3, mul_42, add_39, getitem_407, c_6, mul_43, s_6, mul_44, sub_57, stack_34, mul_45, mul_46, add_40, getitem_400, getitem_401, getitem_402, mul_41, add_38, getitem_410, last_3, getitem_414, getitem_415, getitem_398, truediv_16, fraction_3, mul_48, add_43, getitem_418, c_7, mul_49, s_7, mul_50, sub_58, stack_36, mul_51, mul_52, add_44, getitem_411, getitem_412, getitem_413, mul_47, add_42, getitem_421, current_3], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.unsqueeze, aten.sub, aten.add, aten.remainder, aten.arange, aten.clamp_max, aten.mul, aten.cos, aten.sin]
# Source node to ATen node mapping:
#   add => add
#   add_11 => add_11
#   add_12 => add_12
#   add_13 => add_13
#   add_15 => add_15
#   add_16 => add_16
#   add_17 => add_17
#   add_20 => add_24
#   add_21 => add_25
#   add_22 => add_26
#   add_24 => add_28
#   add_25 => add_29
#   add_26 => add_30
#   add_29 => add_37
#   add_30 => add_38
#   add_31 => add_39
#   add_33 => add_41
#   add_34 => add_42
#   add_35 => add_43
#   add_38 => add_50
#   add_39 => add_51
#   add_40 => add_52
#   add_42 => add_54
#   add_43 => add_55
#   add_44 => add_56
#   c => cos_1
#   c_1 => cos_2
#   c_2 => cos_3
#   c_3 => cos_4
#   c_4 => cos_5
#   c_5 => cos_6
#   c_6 => cos_7
#   c_7 => cos_8
#   current => add_18
#   current_1 => add_31
#   current_2 => add_44
#   current_3 => add_57
#   delta => sub_2
#   dy => sub_1
#   fraction => clamp_max_1
#   fraction_1 => clamp_max_3
#   fraction_2 => clamp_max_5
#   fraction_3 => clamp_max_7
#   getitem_11 => unsqueeze_37
#   getitem_12 => unsqueeze_38
#   getitem_13 => unsqueeze_39
#   getitem_14 => unsqueeze_40
#   getitem_140 => unsqueeze_95
#   getitem_141 => unsqueeze_96
#   getitem_142 => unsqueeze_97
#   getitem_143 => unsqueeze_98
#   getitem_144 => unsqueeze_99
#   getitem_145 => unsqueeze_100
#   getitem_146 => unsqueeze_101
#   getitem_149 => unsqueeze_110
#   getitem_15 => unsqueeze_41
#   getitem_152 => unsqueeze_113
#   getitem_153 => unsqueeze_114
#   getitem_154 => unsqueeze_115
#   getitem_155 => unsqueeze_116
#   getitem_156 => unsqueeze_117
#   getitem_157 => unsqueeze_118
#   getitem_16 => unsqueeze_42
#   getitem_160 => unsqueeze_127
#   getitem_163 => unsqueeze_130
#   getitem_17 => unsqueeze_43
#   getitem_20 => unsqueeze_52
#   getitem_23 => unsqueeze_55
#   getitem_24 => unsqueeze_56
#   getitem_25 => unsqueeze_57
#   getitem_26 => unsqueeze_58
#   getitem_269 => unsqueeze_153
#   getitem_27 => unsqueeze_59
#   getitem_270 => unsqueeze_154
#   getitem_271 => unsqueeze_155
#   getitem_272 => unsqueeze_156
#   getitem_273 => unsqueeze_157
#   getitem_274 => unsqueeze_158
#   getitem_275 => unsqueeze_159
#   getitem_278 => unsqueeze_168
#   getitem_28 => unsqueeze_60
#   getitem_281 => unsqueeze_171
#   getitem_282 => unsqueeze_172
#   getitem_283 => unsqueeze_173
#   getitem_284 => unsqueeze_174
#   getitem_285 => unsqueeze_175
#   getitem_286 => unsqueeze_176
#   getitem_289 => unsqueeze_185
#   getitem_292 => unsqueeze_188
#   getitem_31 => unsqueeze_69
#   getitem_34 => unsqueeze_72
#   getitem_398 => unsqueeze_211
#   getitem_399 => unsqueeze_212
#   getitem_400 => unsqueeze_213
#   getitem_401 => unsqueeze_214
#   getitem_402 => unsqueeze_215
#   getitem_403 => unsqueeze_216
#   getitem_404 => unsqueeze_217
#   getitem_407 => unsqueeze_226
#   getitem_410 => unsqueeze_229
#   getitem_411 => unsqueeze_230
#   getitem_412 => unsqueeze_231
#   getitem_413 => unsqueeze_232
#   getitem_414 => unsqueeze_233
#   getitem_415 => unsqueeze_234
#   getitem_418 => unsqueeze_243
#   getitem_421 => unsqueeze_246
#   last => add_14
#   last_1 => add_27
#   last_2 => add_40
#   last_3 => add_53
#   local => div_6
#   local_1 => div_7
#   local_2 => div_10
#   local_3 => div_11
#   local_4 => div_14
#   local_5 => div_15
#   local_6 => div_18
#   local_7 => div_19
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_18 => mul_18
#   mul_19 => mul_19
#   mul_20 => mul_20
#   mul_21 => mul_21
#   mul_22 => mul_22
#   mul_23 => mul_23
#   mul_24 => mul_24
#   mul_25 => mul_25
#   mul_26 => mul_26
#   mul_27 => mul_27
#   mul_28 => mul_28
#   mul_29 => mul_29
#   mul_30 => mul_30
#   mul_31 => mul_31
#   mul_32 => mul_32
#   mul_33 => mul_33
#   mul_34 => mul_34
#   mul_35 => mul_35
#   mul_36 => mul_36
#   mul_37 => mul_37
#   mul_38 => mul_38
#   mul_39 => mul_39
#   mul_40 => mul_40
#   mul_41 => mul_41
#   mul_42 => mul_42
#   mul_43 => mul_43
#   mul_44 => mul_44
#   mul_45 => mul_45
#   mul_46 => mul_46
#   mul_47 => mul_47
#   mul_48 => mul_48
#   mul_49 => mul_49
#   mul_5 => mul_5
#   mul_50 => mul_50
#   mul_51 => mul_51
#   mul_52 => mul_52
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   mul_9 => mul_9
#   neg_10 => neg_10
#   neg_11 => neg_11
#   neg_12 => neg_12
#   neg_13 => neg_13
#   neg_14 => neg_14
#   neg_15 => neg_15
#   neg_16 => neg_16
#   neg_17 => neg_17
#   neg_22 => neg_22
#   neg_23 => neg_23
#   neg_24 => neg_24
#   neg_25 => neg_25
#   neg_26 => neg_26
#   neg_27 => neg_27
#   neg_28 => neg_28
#   neg_29 => neg_29
#   neg_34 => neg_34
#   neg_35 => neg_35
#   neg_36 => neg_36
#   neg_37 => neg_37
#   neg_38 => neg_38
#   neg_39 => neg_39
#   neg_40 => neg_40
#   neg_41 => neg_41
#   neg_46 => neg_46
#   neg_47 => neg_47
#   neg_48 => neg_48
#   neg_49 => neg_49
#   neg_50 => neg_50
#   neg_51 => neg_51
#   neg_52 => neg_52
#   neg_53 => neg_53
#   previous => clamp_max_2
#   previous_1 => clamp_max_4
#   previous_2 => clamp_max_6
#   previous_3 => clamp_max_8
#   remainder => remainder
#   reshape_2 => view_4
#   reshape_3 => view_5
#   reshape_4 => view_18
#   reshape_5 => view_19
#   reshape_6 => view_32
#   reshape_7 => view_33
#   reshape_8 => view_46
#   reshape_9 => view_47
#   s => sin
#   s_1 => sin_1
#   s_2 => sin_2
#   s_3 => sin_3
#   s_4 => sin_4
#   s_5 => sin_5
#   s_6 => sin_6
#   s_7 => sin_7
#   stack_12 => cat_12, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   stack_13 => cat_13, unsqueeze_53, unsqueeze_54
#   stack_14 => cat_14, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68
#   stack_15 => cat_15, unsqueeze_70, unsqueeze_71
#   stack_19 => cat_23, unsqueeze_102, unsqueeze_103, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109
#   stack_20 => cat_24, unsqueeze_111, unsqueeze_112
#   stack_21 => cat_25, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126
#   stack_22 => cat_26, unsqueeze_128, unsqueeze_129
#   stack_26 => cat_34, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   stack_27 => cat_35, unsqueeze_169, unsqueeze_170
#   stack_28 => cat_36, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183, unsqueeze_184
#   stack_29 => cat_37, unsqueeze_186, unsqueeze_187
#   stack_33 => cat_45, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223, unsqueeze_224, unsqueeze_225
#   stack_34 => cat_46, unsqueeze_227, unsqueeze_228
#   stack_35 => cat_47, unsqueeze_235, unsqueeze_236, unsqueeze_237, unsqueeze_238, unsqueeze_239, unsqueeze_240, unsqueeze_241, unsqueeze_242
#   stack_36 => cat_48, unsqueeze_244, unsqueeze_245
#   sub => sub
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sub_26 => sub_26
#   sub_27 => sub_27
#   sub_28 => sub_28
#   sub_41 => sub_41
#   sub_42 => sub_42
#   sub_43 => sub_43
#   sub_56 => sub_56
#   sub_57 => sub_57
#   sub_58 => sub_58
#   ticks => iota
#   ticks_1 => iota_7
#   ticks_2 => iota_14
#   ticks_3 => iota_21
#   truediv_12 => div_12
#   truediv_13 => div_13
#   truediv_16 => div_16
#   truediv_17 => div_17
#   truediv_4 => div_4
#   truediv_5 => div_5
#   truediv_8 => div_8
#   truediv_9 => div_9
#   unbind_10 => unbind_10
#   unbind_11 => unbind_11
#   unbind_12 => unbind_12
#   unbind_13 => unbind_13
#   unbind_14 => unbind_14
#   unbind_15 => unbind_15
#   unbind_16 => unbind_16
#   unbind_17 => unbind_17
#   unbind_18 => unbind_18
#   unbind_19 => unbind_19
#   unbind_4 => unbind_4
#   unbind_5 => unbind_5
#   unbind_6 => unbind_6
#   unbind_7 => unbind_7
#   unbind_8 => unbind_8
#   unbind_9 => unbind_9
# Graph fragment:
#   %arg1_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %div_6 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_6]
#   %cat_13 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg3_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg2_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %div_7 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_7]
#   %cat_15 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_15]
#   %div_10 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_10]
#   %cat_24 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_24]
#   %div_11 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_11]
#   %cat_26 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_26]
#   %div_14 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_14]
#   %cat_35 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_35]
#   %div_15 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_15]
#   %cat_37 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_37]
#   %div_18 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_18]
#   %cat_46 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_46]
#   %div_19 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_19]
#   %cat_48 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_48]
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_10 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_10, 0), kwargs = {})
#   %neg_11 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_11, 0), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %neg_12 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_9,), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_12, 0), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 0), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %neg_13 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_50 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_13, 0), kwargs = {})
#   %unsqueeze_51 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_9, 0), kwargs = {})
#   %cat_12 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47, %unsqueeze_48, %unsqueeze_49, %unsqueeze_50, %unsqueeze_51],), kwargs = {})
#   %view_4 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [4, 2]), kwargs = {})
#   %div_6 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_4, 2), kwargs = {})
#   %unbind_5 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_6, -1), kwargs = {})
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_14 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_61 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_14, 0), kwargs = {})
#   %neg_15 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_62 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_15, 0), kwargs = {})
#   %unsqueeze_63 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %neg_16 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_13,), kwargs = {})
#   %unsqueeze_64 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_16, 0), kwargs = {})
#   %unsqueeze_65 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_12, 0), kwargs = {})
#   %unsqueeze_66 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %neg_17 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_12,), kwargs = {})
#   %unsqueeze_67 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_17, 0), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_13, 0), kwargs = {})
#   %cat_14 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_61, %unsqueeze_62, %unsqueeze_63, %unsqueeze_64, %unsqueeze_65, %unsqueeze_66, %unsqueeze_67, %unsqueeze_68],), kwargs = {})
#   %view_5 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_14, [4, 2]), kwargs = {})
#   %div_7 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_5, 2), kwargs = {})
#   %unbind_7 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_7, -1), kwargs = {})
#   %unsqueeze_42 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %sub : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[16][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %iota : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 1, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %sub_11 : Tensor "i64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%iota, 1), kwargs = {})
#   %sub_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_5 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_11, %unsqueeze_38), kwargs = {})
#   %clamp_max_2 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_5, 1.0), kwargs = {})
#   %mul_6 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_43, %clamp_max_2), kwargs = {})
#   %add_12 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_42, %mul_6), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_12, 2), kwargs = {})
#   %cos_1 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_52,), kwargs = {})
#   %mul_7 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_10), kwargs = {})
#   %sin : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_52,), kwargs = {})
#   %mul_8 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem_11), kwargs = {})
#   %sub_12 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_12, 3), kwargs = {})
#   %mul_9 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem_10), kwargs = {})
#   %mul_10 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_11), kwargs = {})
#   %add_13 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %unsqueeze_54 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_13, 3), kwargs = {})
#   %cat_13 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_53, %unsqueeze_54], -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 2), kwargs = {})
#   %mul_5 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_40, %unsqueeze_41), kwargs = {})
#   %add_11 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_39, %mul_5), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_11, 2), kwargs = {})
#   %add_14 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_13, %unsqueeze_55), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_4 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%iota, %unsqueeze_37), kwargs = {})
#   %clamp_max_1 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_4, 1.0), kwargs = {})
#   %mul_12 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_60, %clamp_max_1), kwargs = {})
#   %add_16 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_59, %mul_12), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_16, 2), kwargs = {})
#   %cos_2 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_69,), kwargs = {})
#   %mul_13 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_14), kwargs = {})
#   %sin_1 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_69,), kwargs = {})
#   %mul_14 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_1, %getitem_15), kwargs = {})
#   %sub_13 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_13, 3), kwargs = {})
#   %mul_15 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_1, %getitem_14), kwargs = {})
#   %mul_16 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_15), kwargs = {})
#   %add_17 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %mul_16), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_17, 3), kwargs = {})
#   %cat_15 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_70, %unsqueeze_71], -1), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_58 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_1, 2), kwargs = {})
#   %mul_11 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_57, %unsqueeze_58), kwargs = {})
#   %add_15 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_56, %mul_11), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_15, 2), kwargs = {})
#   %add_18 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_15, %unsqueeze_72), kwargs = {})
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_22 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_18,), kwargs = {})
#   %unsqueeze_102 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_22, 0), kwargs = {})
#   %neg_23 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_19,), kwargs = {})
#   %unsqueeze_103 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_23, 0), kwargs = {})
#   %unsqueeze_104 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_18, 0), kwargs = {})
#   %neg_24 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_19,), kwargs = {})
#   %unsqueeze_105 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_24, 0), kwargs = {})
#   %unsqueeze_106 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_18, 0), kwargs = {})
#   %unsqueeze_107 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_19, 0), kwargs = {})
#   %neg_25 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_18,), kwargs = {})
#   %unsqueeze_108 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_25, 0), kwargs = {})
#   %unsqueeze_109 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_19, 0), kwargs = {})
#   %cat_23 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_102, %unsqueeze_103, %unsqueeze_104, %unsqueeze_105, %unsqueeze_106, %unsqueeze_107, %unsqueeze_108, %unsqueeze_109],), kwargs = {})
#   %view_18 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_23, [4, 2]), kwargs = {})
#   %div_10 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_18, 2), kwargs = {})
#   %unbind_9 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_10, -1), kwargs = {})
#   %unbind_10 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_26 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_119 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_26, 0), kwargs = {})
#   %neg_27 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_120 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_27, 0), kwargs = {})
#   %unsqueeze_121 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %neg_28 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_23,), kwargs = {})
#   %unsqueeze_122 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_28, 0), kwargs = {})
#   %unsqueeze_123 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_22, 0), kwargs = {})
#   %unsqueeze_124 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %neg_29 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_22,), kwargs = {})
#   %unsqueeze_125 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_29, 0), kwargs = {})
#   %unsqueeze_126 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_23, 0), kwargs = {})
#   %cat_25 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_119, %unsqueeze_120, %unsqueeze_121, %unsqueeze_122, %unsqueeze_123, %unsqueeze_124, %unsqueeze_125, %unsqueeze_126],), kwargs = {})
#   %view_19 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_25, [4, 2]), kwargs = {})
#   %div_11 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_19, 2), kwargs = {})
#   %unbind_11 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_11, -1), kwargs = {})
#   %unsqueeze_100 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_101 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %iota_7 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 9, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %sub_26 : Tensor "i64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%iota_7, 1), kwargs = {})
#   %unsqueeze_96 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_9 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_26, %unsqueeze_96), kwargs = {})
#   %clamp_max_4 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_9, 1.0), kwargs = {})
#   %mul_18 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_101, %clamp_max_4), kwargs = {})
#   %add_25 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_100, %mul_18), kwargs = {})
#   %unsqueeze_110 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_25, 2), kwargs = {})
#   %cos_3 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_110,), kwargs = {})
#   %mul_19 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_20), kwargs = {})
#   %sin_2 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_110,), kwargs = {})
#   %mul_20 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_21), kwargs = {})
#   %sub_27 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_19, %mul_20), kwargs = {})
#   %unsqueeze_111 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_27, 3), kwargs = {})
#   %mul_21 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_2, %getitem_20), kwargs = {})
#   %mul_22 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_3, %getitem_21), kwargs = {})
#   %add_26 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %unsqueeze_112 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_26, 3), kwargs = {})
#   %cat_24 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_111, %unsqueeze_112], -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_98 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_99 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_4, 2), kwargs = {})
#   %mul_17 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_98, %unsqueeze_99), kwargs = {})
#   %add_24 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_97, %mul_17), kwargs = {})
#   %unsqueeze_113 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_24, 2), kwargs = {})
#   %add_27 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_24, %unsqueeze_113), kwargs = {})
#   %unsqueeze_117 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_118 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %unsqueeze_95 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_8 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%iota_7, %unsqueeze_95), kwargs = {})
#   %clamp_max_3 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_8, 1.0), kwargs = {})
#   %mul_24 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_118, %clamp_max_3), kwargs = {})
#   %add_29 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_117, %mul_24), kwargs = {})
#   %unsqueeze_127 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_29, 2), kwargs = {})
#   %cos_4 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_127,), kwargs = {})
#   %mul_25 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_4, %getitem_24), kwargs = {})
#   %sin_3 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_127,), kwargs = {})
#   %mul_26 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_25), kwargs = {})
#   %sub_28 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_25, %mul_26), kwargs = {})
#   %unsqueeze_128 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_28, 3), kwargs = {})
#   %mul_27 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_3, %getitem_24), kwargs = {})
#   %mul_28 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_4, %getitem_25), kwargs = {})
#   %add_30 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %mul_28), kwargs = {})
#   %unsqueeze_129 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_30, 3), kwargs = {})
#   %cat_26 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_128, %unsqueeze_129], -1), kwargs = {})
#   %unsqueeze_114 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_115 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_116 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_3, 2), kwargs = {})
#   %mul_23 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_115, %unsqueeze_116), kwargs = {})
#   %add_28 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_114, %mul_23), kwargs = {})
#   %unsqueeze_130 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_28, 2), kwargs = {})
#   %add_31 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_26, %unsqueeze_130), kwargs = {})
#   %unbind_12 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_34 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_160 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_34, 0), kwargs = {})
#   %neg_35 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_161 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_35, 0), kwargs = {})
#   %unsqueeze_162 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %neg_36 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_163 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_36, 0), kwargs = {})
#   %unsqueeze_164 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %unsqueeze_165 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %neg_37 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_166 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_37, 0), kwargs = {})
#   %unsqueeze_167 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %cat_34 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_160, %unsqueeze_161, %unsqueeze_162, %unsqueeze_163, %unsqueeze_164, %unsqueeze_165, %unsqueeze_166, %unsqueeze_167],), kwargs = {})
#   %view_32 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_34, [4, 2]), kwargs = {})
#   %div_14 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_32, 2), kwargs = {})
#   %unbind_13 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_14, -1), kwargs = {})
#   %unbind_14 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_38 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_177 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_38, 0), kwargs = {})
#   %neg_39 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_178 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_39, 0), kwargs = {})
#   %unsqueeze_179 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %neg_40 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_180 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_40, 0), kwargs = {})
#   %unsqueeze_181 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %unsqueeze_182 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %neg_41 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_183 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_41, 0), kwargs = {})
#   %unsqueeze_184 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %cat_36 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_177, %unsqueeze_178, %unsqueeze_179, %unsqueeze_180, %unsqueeze_181, %unsqueeze_182, %unsqueeze_183, %unsqueeze_184],), kwargs = {})
#   %view_33 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_36, [4, 2]), kwargs = {})
#   %div_15 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_33, 2), kwargs = {})
#   %unbind_15 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_15, -1), kwargs = {})
#   %unsqueeze_158 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_159 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %iota_14 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 17, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %sub_41 : Tensor "i64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%iota_14, 1), kwargs = {})
#   %unsqueeze_154 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_13 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_41, %unsqueeze_154), kwargs = {})
#   %clamp_max_6 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_13, 1.0), kwargs = {})
#   %mul_30 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_159, %clamp_max_6), kwargs = {})
#   %add_38 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_158, %mul_30), kwargs = {})
#   %unsqueeze_168 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_38, 2), kwargs = {})
#   %cos_5 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_168,), kwargs = {})
#   %mul_31 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_30), kwargs = {})
#   %sin_4 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_168,), kwargs = {})
#   %mul_32 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_31), kwargs = {})
#   %sub_42 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_31, %mul_32), kwargs = {})
#   %unsqueeze_169 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_42, 3), kwargs = {})
#   %mul_33 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_4, %getitem_30), kwargs = {})
#   %mul_34 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_5, %getitem_31), kwargs = {})
#   %add_39 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %unsqueeze_170 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_39, 3), kwargs = {})
#   %cat_35 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_169, %unsqueeze_170], -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_156 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_157 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_6, 2), kwargs = {})
#   %mul_29 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_156, %unsqueeze_157), kwargs = {})
#   %add_37 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_155, %mul_29), kwargs = {})
#   %unsqueeze_171 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_37, 2), kwargs = {})
#   %add_40 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_35, %unsqueeze_171), kwargs = {})
#   %unsqueeze_175 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_176 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %unsqueeze_153 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_12 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%iota_14, %unsqueeze_153), kwargs = {})
#   %clamp_max_5 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_12, 1.0), kwargs = {})
#   %mul_36 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_176, %clamp_max_5), kwargs = {})
#   %add_42 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_175, %mul_36), kwargs = {})
#   %unsqueeze_185 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_42, 2), kwargs = {})
#   %cos_6 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_185,), kwargs = {})
#   %mul_37 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_34), kwargs = {})
#   %sin_5 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_185,), kwargs = {})
#   %mul_38 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_5, %getitem_35), kwargs = {})
#   %sub_43 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_37, %mul_38), kwargs = {})
#   %unsqueeze_186 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_43, 3), kwargs = {})
#   %mul_39 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_5, %getitem_34), kwargs = {})
#   %mul_40 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_6, %getitem_35), kwargs = {})
#   %add_43 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %mul_40), kwargs = {})
#   %unsqueeze_187 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_43, 3), kwargs = {})
#   %cat_37 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_186, %unsqueeze_187], -1), kwargs = {})
#   %unsqueeze_172 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_173 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_174 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_5, 2), kwargs = {})
#   %mul_35 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_173, %unsqueeze_174), kwargs = {})
#   %add_41 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_172, %mul_35), kwargs = {})
#   %unsqueeze_188 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_41, 2), kwargs = {})
#   %add_44 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_37, %unsqueeze_188), kwargs = {})
#   %unbind_16 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_46 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_38,), kwargs = {})
#   %unsqueeze_218 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_46, 0), kwargs = {})
#   %neg_47 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_39,), kwargs = {})
#   %unsqueeze_219 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_47, 0), kwargs = {})
#   %unsqueeze_220 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_38, 0), kwargs = {})
#   %neg_48 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_39,), kwargs = {})
#   %unsqueeze_221 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_48, 0), kwargs = {})
#   %unsqueeze_222 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_38, 0), kwargs = {})
#   %unsqueeze_223 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_39, 0), kwargs = {})
#   %neg_49 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_38,), kwargs = {})
#   %unsqueeze_224 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_49, 0), kwargs = {})
#   %unsqueeze_225 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_39, 0), kwargs = {})
#   %cat_45 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_218, %unsqueeze_219, %unsqueeze_220, %unsqueeze_221, %unsqueeze_222, %unsqueeze_223, %unsqueeze_224, %unsqueeze_225],), kwargs = {})
#   %view_46 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_45, [4, 2]), kwargs = {})
#   %div_18 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_46, 2), kwargs = {})
#   %unbind_17 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_18, -1), kwargs = {})
#   %unbind_18 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg6_1, -1), kwargs = {})
#   %neg_50 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_42,), kwargs = {})
#   %unsqueeze_235 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_50, 0), kwargs = {})
#   %neg_51 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_43,), kwargs = {})
#   %unsqueeze_236 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_51, 0), kwargs = {})
#   %unsqueeze_237 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_42, 0), kwargs = {})
#   %neg_52 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_43,), kwargs = {})
#   %unsqueeze_238 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_52, 0), kwargs = {})
#   %unsqueeze_239 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_42, 0), kwargs = {})
#   %unsqueeze_240 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_43, 0), kwargs = {})
#   %neg_53 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_42,), kwargs = {})
#   %unsqueeze_241 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_53, 0), kwargs = {})
#   %unsqueeze_242 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_43, 0), kwargs = {})
#   %cat_47 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_235, %unsqueeze_236, %unsqueeze_237, %unsqueeze_238, %unsqueeze_239, %unsqueeze_240, %unsqueeze_241, %unsqueeze_242],), kwargs = {})
#   %view_47 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_47, [4, 2]), kwargs = {})
#   %div_19 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_47, 2), kwargs = {})
#   %unbind_19 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%div_19, -1), kwargs = {})
#   %unsqueeze_216 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_217 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %iota_21 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 25, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %sub_56 : Tensor "i64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%iota_21, 1), kwargs = {})
#   %unsqueeze_212 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_17 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_56, %unsqueeze_212), kwargs = {})
#   %clamp_max_8 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_17, 1.0), kwargs = {})
#   %mul_42 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_217, %clamp_max_8), kwargs = {})
#   %add_51 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_216, %mul_42), kwargs = {})
#   %unsqueeze_226 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_51, 2), kwargs = {})
#   %cos_7 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_226,), kwargs = {})
#   %mul_43 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_40), kwargs = {})
#   %sin_6 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_226,), kwargs = {})
#   %mul_44 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_6, %getitem_41), kwargs = {})
#   %sub_57 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_43, %mul_44), kwargs = {})
#   %unsqueeze_227 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_57, 3), kwargs = {})
#   %mul_45 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_6, %getitem_40), kwargs = {})
#   %mul_46 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_7, %getitem_41), kwargs = {})
#   %add_52 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %mul_46), kwargs = {})
#   %unsqueeze_228 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_52, 3), kwargs = {})
#   %cat_46 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_227, %unsqueeze_228], -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_214 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_215 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_8, 2), kwargs = {})
#   %mul_41 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_214, %unsqueeze_215), kwargs = {})
#   %add_50 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_213, %mul_41), kwargs = {})
#   %unsqueeze_229 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_50, 2), kwargs = {})
#   %add_53 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_46, %unsqueeze_229), kwargs = {})
#   %unsqueeze_233 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_234 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %unsqueeze_211 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_16 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%iota_21, %unsqueeze_211), kwargs = {})
#   %clamp_max_7 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_16, 1.0), kwargs = {})
#   %mul_48 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_234, %clamp_max_7), kwargs = {})
#   %add_55 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_233, %mul_48), kwargs = {})
#   %unsqueeze_243 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_55, 2), kwargs = {})
#   %cos_8 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_243,), kwargs = {})
#   %mul_49 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_44), kwargs = {})
#   %sin_7 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_243,), kwargs = {})
#   %mul_50 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_45), kwargs = {})
#   %sub_58 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_49, %mul_50), kwargs = {})
#   %unsqueeze_244 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_58, 3), kwargs = {})
#   %mul_51 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_7, %getitem_44), kwargs = {})
#   %mul_52 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_8, %getitem_45), kwargs = {})
#   %add_56 : Tensor "f64[16, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %mul_52), kwargs = {})
#   %unsqueeze_245 : Tensor "f64[16, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_56, 3), kwargs = {})
#   %cat_48 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_244, %unsqueeze_245], -1), kwargs = {})
#   %unsqueeze_230 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_231 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_232 : Tensor "f64[16, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_7, 2), kwargs = {})
#   %mul_47 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_231, %unsqueeze_232), kwargs = {})
#   %add_54 : Tensor "f64[16, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_230, %mul_47), kwargs = {})
#   %unsqueeze_246 : Tensor "f64[16, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_54, 2), kwargs = {})
#   %add_57 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_48, %unsqueeze_246), kwargs = {})
#   return %cat_13,%add_14,%cat_15,%expand_2,%cat_24,%add_27,%cat_26,%expand_15,%cat_35,%add_40,%cat_37,%expand_28,%cat_46,%add_53,%cat_48,%expand_41
triton_poi_fused_add_arange_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3 = async_compile.triton('triton_poi_fused_add_arange_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'out_ptr1': '*fp64', 'out_ptr3': '*fp64', 'out_ptr5': '*fp64', 'out_ptr7': '*fp64', 'out_ptr9': '*fp64', 'out_ptr11': '*fp64', 'out_ptr13': '*fp64', 'out_ptr15': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 41, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 131968}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, out_ptr13, out_ptr15, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x3 = xindex // 64
    x2 = ((xindex // 8) % 8)
    x1 = ((xindex // 2) % 4)
    x5 = xindex
    x4 = xindex // 8
    x7 = (xindex % 8)
    tmp77 = tl.load(in_ptr4 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp78 = tl.load(in_ptr5 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr2 + (x3), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp8 - tmp7
    tmp10 = tl.full([1], 3.141592653589793, tl.float64)
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 6.283185307179586, tl.float64)
    tmp13 = (tmp11 % tmp12)
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tmp13 != tmp14
    tmp16 = (libdevice.signbit(tmp13) != 0) if (tmp13).dtype is tl.float32 or (tmp13).dtype is tl.float64 else tmp13 < 0
    tmp17 = (libdevice.signbit(tmp12) != 0) if (tmp12).dtype is tl.float32 or (tmp12).dtype is tl.float64 else tmp12 < 0
    tmp18 = tmp16 != tmp17
    tmp19 = tmp15 & tmp18
    tmp20 = tmp13 + tmp12
    tmp21 = tl.where(tmp19, tmp20, tmp13)
    tmp22 = tmp21 - tmp10
    tmp23 = tl.load(in_ptr2 + (x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = (x2).to(tl.float64)
    tmp25 = (tmp24).to(tl.float64)
    tmp26 = (tmp25 / tmp23)
    tmp27 = tl.full([1], 1.0, tl.float64)
    tmp28 = tl.minimum(tmp26, tmp27, tl.PropagateNan.ALL)
    tmp29 = tmp22 * tmp28
    tmp30 = tmp7 + tmp29
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tl.load(in_ptr3 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tmp31 * tmp32
    tmp34 = libdevice.sin(tmp30)
    tmp35 = tl.load(in_ptr3 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp33 - tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp6, tmp37, tmp38)
    tmp40 = tmp0 >= tmp5
    tmp41 = tl.full([1], 2, tl.int64)
    tmp42 = tmp0 < tmp41
    tmp43 = tl.load(in_ptr0 + (x3), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp44 = tl.load(in_ptr1 + (x3), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tmp44 - tmp43
    tmp46 = tl.full([1], 3.141592653589793, tl.float64)
    tmp47 = tmp45 + tmp46
    tmp48 = tl.full([1], 6.283185307179586, tl.float64)
    tmp49 = (tmp47 % tmp48)
    tmp50 = tl.full([1], 0, tl.int32)
    tmp51 = tmp49 != tmp50
    tmp52 = (libdevice.signbit(tmp49) != 0) if (tmp49).dtype is tl.float32 or (tmp49).dtype is tl.float64 else tmp49 < 0
    tmp53 = (libdevice.signbit(tmp48) != 0) if (tmp48).dtype is tl.float32 or (tmp48).dtype is tl.float64 else tmp48 < 0
    tmp54 = tmp52 != tmp53
    tmp55 = tmp51 & tmp54
    tmp56 = tmp49 + tmp48
    tmp57 = tl.where(tmp55, tmp56, tmp49)
    tmp58 = tmp57 - tmp46
    tmp59 = tl.load(in_ptr2 + (x3), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp60 = (x2).to(tl.float64)
    tmp61 = (tmp60).to(tl.float64)
    tmp62 = (tmp61 / tmp59)
    tmp63 = tl.full([1], 1.0, tl.float64)
    tmp64 = tl.minimum(tmp62, tmp63, tl.PropagateNan.ALL)
    tmp65 = tmp58 * tmp64
    tmp66 = tmp43 + tmp65
    tmp67 = libdevice.sin(tmp66)
    tmp68 = tl.load(in_ptr3 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp69 = tmp67 * tmp68
    tmp70 = libdevice.cos(tmp66)
    tmp71 = tl.load(in_ptr3 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = tmp70 * tmp71
    tmp73 = tmp69 + tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp40, tmp73, tmp74)
    tmp76 = tl.where(tmp6, tmp39, tmp75)
    tmp79 = tmp78 - tmp77
    tmp81 = (x2).to(tl.float64)
    tmp82 = (tmp81).to(tl.float64)
    tmp83 = (tmp82 / tmp80)
    tmp84 = tl.full([1], 1.0, tl.float64)
    tmp85 = tl.minimum(tmp83, tmp84, tl.PropagateNan.ALL)
    tmp86 = tmp79 * tmp85
    tmp87 = tmp77 + tmp86
    tmp88 = tmp76 + tmp87
    tmp89 = (1 + x2).to(tl.float64)
    tmp90 = (tmp89).to(tl.float64)
    tmp91 = (tmp90 / tmp23)
    tmp92 = tl.minimum(tmp91, tmp27, tl.PropagateNan.ALL)
    tmp93 = tmp22 * tmp92
    tmp94 = tmp7 + tmp93
    tmp95 = libdevice.cos(tmp94)
    tmp96 = tl.load(in_ptr6 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp97 = tmp95 * tmp96
    tmp98 = libdevice.sin(tmp94)
    tmp99 = tl.load(in_ptr6 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp98 * tmp99
    tmp101 = tmp97 - tmp100
    tmp102 = tl.full(tmp101.shape, 0.0, tmp101.dtype)
    tmp103 = tl.where(tmp6, tmp101, tmp102)
    tmp104 = (1 + x2).to(tl.float64)
    tmp105 = (tmp104).to(tl.float64)
    tmp106 = (tmp105 / tmp59)
    tmp107 = tl.minimum(tmp106, tmp63, tl.PropagateNan.ALL)
    tmp108 = tmp58 * tmp107
    tmp109 = tmp43 + tmp108
    tmp110 = libdevice.sin(tmp109)
    tmp111 = tl.load(in_ptr6 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp112 = tmp110 * tmp111
    tmp113 = libdevice.cos(tmp109)
    tmp114 = tl.load(in_ptr6 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp115 = tmp113 * tmp114
    tmp116 = tmp112 + tmp115
    tmp117 = tl.full(tmp116.shape, 0.0, tmp116.dtype)
    tmp118 = tl.where(tmp40, tmp116, tmp117)
    tmp119 = tl.where(tmp6, tmp103, tmp118)
    tmp120 = (1 + x2).to(tl.float64)
    tmp121 = (tmp120).to(tl.float64)
    tmp122 = (tmp121 / tmp80)
    tmp123 = tl.minimum(tmp122, tmp84, tl.PropagateNan.ALL)
    tmp124 = tmp79 * tmp123
    tmp125 = tmp77 + tmp124
    tmp126 = tmp119 + tmp125
    tmp127 = (8 + x2).to(tl.float64)
    tmp128 = (tmp127).to(tl.float64)
    tmp129 = (tmp128 / tmp23)
    tmp130 = tl.minimum(tmp129, tmp27, tl.PropagateNan.ALL)
    tmp131 = tmp22 * tmp130
    tmp132 = tmp7 + tmp131
    tmp133 = libdevice.cos(tmp132)
    tmp134 = tl.load(in_ptr7 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp135 = tmp133 * tmp134
    tmp136 = libdevice.sin(tmp132)
    tmp137 = tl.load(in_ptr7 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp138 = tmp136 * tmp137
    tmp139 = tmp135 - tmp138
    tmp140 = tl.full(tmp139.shape, 0.0, tmp139.dtype)
    tmp141 = tl.where(tmp6, tmp139, tmp140)
    tmp142 = (8 + x2).to(tl.float64)
    tmp143 = (tmp142).to(tl.float64)
    tmp144 = (tmp143 / tmp59)
    tmp145 = tl.minimum(tmp144, tmp63, tl.PropagateNan.ALL)
    tmp146 = tmp58 * tmp145
    tmp147 = tmp43 + tmp146
    tmp148 = libdevice.sin(tmp147)
    tmp149 = tl.load(in_ptr7 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp150 = tmp148 * tmp149
    tmp151 = libdevice.cos(tmp147)
    tmp152 = tl.load(in_ptr7 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp153 = tmp151 * tmp152
    tmp154 = tmp150 + tmp153
    tmp155 = tl.full(tmp154.shape, 0.0, tmp154.dtype)
    tmp156 = tl.where(tmp40, tmp154, tmp155)
    tmp157 = tl.where(tmp6, tmp141, tmp156)
    tmp158 = (8 + x2).to(tl.float64)
    tmp159 = (tmp158).to(tl.float64)
    tmp160 = (tmp159 / tmp80)
    tmp161 = tl.minimum(tmp160, tmp84, tl.PropagateNan.ALL)
    tmp162 = tmp79 * tmp161
    tmp163 = tmp77 + tmp162
    tmp164 = tmp157 + tmp163
    tmp165 = (9 + x2).to(tl.float64)
    tmp166 = (tmp165).to(tl.float64)
    tmp167 = (tmp166 / tmp23)
    tmp168 = tl.minimum(tmp167, tmp27, tl.PropagateNan.ALL)
    tmp169 = tmp22 * tmp168
    tmp170 = tmp7 + tmp169
    tmp171 = libdevice.cos(tmp170)
    tmp172 = tl.load(in_ptr8 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp173 = tmp171 * tmp172
    tmp174 = libdevice.sin(tmp170)
    tmp175 = tl.load(in_ptr8 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp176 = tmp174 * tmp175
    tmp177 = tmp173 - tmp176
    tmp178 = tl.full(tmp177.shape, 0.0, tmp177.dtype)
    tmp179 = tl.where(tmp6, tmp177, tmp178)
    tmp180 = (9 + x2).to(tl.float64)
    tmp181 = (tmp180).to(tl.float64)
    tmp182 = (tmp181 / tmp59)
    tmp183 = tl.minimum(tmp182, tmp63, tl.PropagateNan.ALL)
    tmp184 = tmp58 * tmp183
    tmp185 = tmp43 + tmp184
    tmp186 = libdevice.sin(tmp185)
    tmp187 = tl.load(in_ptr8 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp188 = tmp186 * tmp187
    tmp189 = libdevice.cos(tmp185)
    tmp190 = tl.load(in_ptr8 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp191 = tmp189 * tmp190
    tmp192 = tmp188 + tmp191
    tmp193 = tl.full(tmp192.shape, 0.0, tmp192.dtype)
    tmp194 = tl.where(tmp40, tmp192, tmp193)
    tmp195 = tl.where(tmp6, tmp179, tmp194)
    tmp196 = (9 + x2).to(tl.float64)
    tmp197 = (tmp196).to(tl.float64)
    tmp198 = (tmp197 / tmp80)
    tmp199 = tl.minimum(tmp198, tmp84, tl.PropagateNan.ALL)
    tmp200 = tmp79 * tmp199
    tmp201 = tmp77 + tmp200
    tmp202 = tmp195 + tmp201
    tmp203 = (16 + x2).to(tl.float64)
    tmp204 = (tmp203).to(tl.float64)
    tmp205 = (tmp204 / tmp23)
    tmp206 = tl.minimum(tmp205, tmp27, tl.PropagateNan.ALL)
    tmp207 = tmp22 * tmp206
    tmp208 = tmp7 + tmp207
    tmp209 = libdevice.cos(tmp208)
    tmp210 = tl.load(in_ptr9 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp211 = tmp209 * tmp210
    tmp212 = libdevice.sin(tmp208)
    tmp213 = tl.load(in_ptr9 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp214 = tmp212 * tmp213
    tmp215 = tmp211 - tmp214
    tmp216 = tl.full(tmp215.shape, 0.0, tmp215.dtype)
    tmp217 = tl.where(tmp6, tmp215, tmp216)
    tmp218 = (16 + x2).to(tl.float64)
    tmp219 = (tmp218).to(tl.float64)
    tmp220 = (tmp219 / tmp59)
    tmp221 = tl.minimum(tmp220, tmp63, tl.PropagateNan.ALL)
    tmp222 = tmp58 * tmp221
    tmp223 = tmp43 + tmp222
    tmp224 = libdevice.sin(tmp223)
    tmp225 = tl.load(in_ptr9 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp226 = tmp224 * tmp225
    tmp227 = libdevice.cos(tmp223)
    tmp228 = tl.load(in_ptr9 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp229 = tmp227 * tmp228
    tmp230 = tmp226 + tmp229
    tmp231 = tl.full(tmp230.shape, 0.0, tmp230.dtype)
    tmp232 = tl.where(tmp40, tmp230, tmp231)
    tmp233 = tl.where(tmp6, tmp217, tmp232)
    tmp234 = (16 + x2).to(tl.float64)
    tmp235 = (tmp234).to(tl.float64)
    tmp236 = (tmp235 / tmp80)
    tmp237 = tl.minimum(tmp236, tmp84, tl.PropagateNan.ALL)
    tmp238 = tmp79 * tmp237
    tmp239 = tmp77 + tmp238
    tmp240 = tmp233 + tmp239
    tmp241 = (17 + x2).to(tl.float64)
    tmp242 = (tmp241).to(tl.float64)
    tmp243 = (tmp242 / tmp23)
    tmp244 = tl.minimum(tmp243, tmp27, tl.PropagateNan.ALL)
    tmp245 = tmp22 * tmp244
    tmp246 = tmp7 + tmp245
    tmp247 = libdevice.cos(tmp246)
    tmp248 = tl.load(in_ptr10 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp249 = tmp247 * tmp248
    tmp250 = libdevice.sin(tmp246)
    tmp251 = tl.load(in_ptr10 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp252 = tmp250 * tmp251
    tmp253 = tmp249 - tmp252
    tmp254 = tl.full(tmp253.shape, 0.0, tmp253.dtype)
    tmp255 = tl.where(tmp6, tmp253, tmp254)
    tmp256 = (17 + x2).to(tl.float64)
    tmp257 = (tmp256).to(tl.float64)
    tmp258 = (tmp257 / tmp59)
    tmp259 = tl.minimum(tmp258, tmp63, tl.PropagateNan.ALL)
    tmp260 = tmp58 * tmp259
    tmp261 = tmp43 + tmp260
    tmp262 = libdevice.sin(tmp261)
    tmp263 = tl.load(in_ptr10 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp264 = tmp262 * tmp263
    tmp265 = libdevice.cos(tmp261)
    tmp266 = tl.load(in_ptr10 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp267 = tmp265 * tmp266
    tmp268 = tmp264 + tmp267
    tmp269 = tl.full(tmp268.shape, 0.0, tmp268.dtype)
    tmp270 = tl.where(tmp40, tmp268, tmp269)
    tmp271 = tl.where(tmp6, tmp255, tmp270)
    tmp272 = (17 + x2).to(tl.float64)
    tmp273 = (tmp272).to(tl.float64)
    tmp274 = (tmp273 / tmp80)
    tmp275 = tl.minimum(tmp274, tmp84, tl.PropagateNan.ALL)
    tmp276 = tmp79 * tmp275
    tmp277 = tmp77 + tmp276
    tmp278 = tmp271 + tmp277
    tmp279 = (24 + x2).to(tl.float64)
    tmp280 = (tmp279).to(tl.float64)
    tmp281 = (tmp280 / tmp23)
    tmp282 = tl.minimum(tmp281, tmp27, tl.PropagateNan.ALL)
    tmp283 = tmp22 * tmp282
    tmp284 = tmp7 + tmp283
    tmp285 = libdevice.cos(tmp284)
    tmp286 = tl.load(in_ptr11 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp287 = tmp285 * tmp286
    tmp288 = libdevice.sin(tmp284)
    tmp289 = tl.load(in_ptr11 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp290 = tmp288 * tmp289
    tmp291 = tmp287 - tmp290
    tmp292 = tl.full(tmp291.shape, 0.0, tmp291.dtype)
    tmp293 = tl.where(tmp6, tmp291, tmp292)
    tmp294 = (24 + x2).to(tl.float64)
    tmp295 = (tmp294).to(tl.float64)
    tmp296 = (tmp295 / tmp59)
    tmp297 = tl.minimum(tmp296, tmp63, tl.PropagateNan.ALL)
    tmp298 = tmp58 * tmp297
    tmp299 = tmp43 + tmp298
    tmp300 = libdevice.sin(tmp299)
    tmp301 = tl.load(in_ptr11 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp302 = tmp300 * tmp301
    tmp303 = libdevice.cos(tmp299)
    tmp304 = tl.load(in_ptr11 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp305 = tmp303 * tmp304
    tmp306 = tmp302 + tmp305
    tmp307 = tl.full(tmp306.shape, 0.0, tmp306.dtype)
    tmp308 = tl.where(tmp40, tmp306, tmp307)
    tmp309 = tl.where(tmp6, tmp293, tmp308)
    tmp310 = (24 + x2).to(tl.float64)
    tmp311 = (tmp310).to(tl.float64)
    tmp312 = (tmp311 / tmp80)
    tmp313 = tl.minimum(tmp312, tmp84, tl.PropagateNan.ALL)
    tmp314 = tmp79 * tmp313
    tmp315 = tmp77 + tmp314
    tmp316 = tmp309 + tmp315
    tmp317 = (25 + x2).to(tl.float64)
    tmp318 = (tmp317).to(tl.float64)
    tmp319 = (tmp318 / tmp23)
    tmp320 = tl.minimum(tmp319, tmp27, tl.PropagateNan.ALL)
    tmp321 = tmp22 * tmp320
    tmp322 = tmp7 + tmp321
    tmp323 = libdevice.cos(tmp322)
    tmp324 = tl.load(in_ptr12 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp325 = tmp323 * tmp324
    tmp326 = libdevice.sin(tmp322)
    tmp327 = tl.load(in_ptr12 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp328 = tmp326 * tmp327
    tmp329 = tmp325 - tmp328
    tmp330 = tl.full(tmp329.shape, 0.0, tmp329.dtype)
    tmp331 = tl.where(tmp6, tmp329, tmp330)
    tmp332 = (25 + x2).to(tl.float64)
    tmp333 = (tmp332).to(tl.float64)
    tmp334 = (tmp333 / tmp59)
    tmp335 = tl.minimum(tmp334, tmp63, tl.PropagateNan.ALL)
    tmp336 = tmp58 * tmp335
    tmp337 = tmp43 + tmp336
    tmp338 = libdevice.sin(tmp337)
    tmp339 = tl.load(in_ptr12 + (2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp340 = tmp338 * tmp339
    tmp341 = libdevice.cos(tmp337)
    tmp342 = tl.load(in_ptr12 + (1 + 2*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp343 = tmp341 * tmp342
    tmp344 = tmp340 + tmp343
    tmp345 = tl.full(tmp344.shape, 0.0, tmp344.dtype)
    tmp346 = tl.where(tmp40, tmp344, tmp345)
    tmp347 = tl.where(tmp6, tmp331, tmp346)
    tmp348 = (25 + x2).to(tl.float64)
    tmp349 = (tmp348).to(tl.float64)
    tmp350 = (tmp349 / tmp80)
    tmp351 = tl.minimum(tmp350, tmp84, tl.PropagateNan.ALL)
    tmp352 = tmp79 * tmp351
    tmp353 = tmp77 + tmp352
    tmp354 = tmp347 + tmp353
    tl.store(out_ptr1 + (x7 + 16*x4), tmp88, xmask)
    tl.store(out_ptr3 + (x7 + 16*x4), tmp126, xmask)
    tl.store(out_ptr5 + (x7 + 16*x4), tmp164, xmask)
    tl.store(out_ptr7 + (x7 + 16*x4), tmp202, xmask)
    tl.store(out_ptr9 + (x7 + 16*x4), tmp240, xmask)
    tl.store(out_ptr11 + (x7 + 16*x4), tmp278, xmask)
    tl.store(out_ptr13 + (x7 + 16*x4), tmp316, xmask)
    tl.store(out_ptr15 + (x7 + 16*x4), tmp354, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yf/cyfq472h3qgao63atrz3sebhsjmqkt2quwl4n67qr3qebr6umdkw.py
# Topologically Sorted Source Nodes: [getitem_48, getitem_49, edge, getitem_50, neg_20, axes_1, getitem_51, eye, basis, axes_2, getitem_177, getitem_178, edge_1, getitem_179, neg_32, axes_5, getitem_180, eye_1, basis_1, axes_6, getitem_306, getitem_307, edge_2, getitem_308, neg_44, axes_9, getitem_309, eye_2, basis_2, axes_10, getitem_435, getitem_436, edge_3, getitem_437, neg_56, axes_13, getitem_438, eye_3, basis_3, axes_14], Original ATen: [aten.index, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat]
# Source node to ATen node mapping:
#   axes_1 => cat_19, unsqueeze_82, unsqueeze_83
#   axes_10 => cat_42
#   axes_13 => cat_52, unsqueeze_256, unsqueeze_257
#   axes_14 => cat_53
#   axes_2 => cat_20
#   axes_5 => cat_30, unsqueeze_140, unsqueeze_141
#   axes_6 => cat_31
#   axes_9 => cat_41, unsqueeze_198, unsqueeze_199
#   basis => expand_6
#   basis_1 => expand_19
#   basis_2 => expand_32
#   basis_3 => expand_45
#   edge => sub_21
#   edge_1 => sub_36
#   edge_2 => sub_51
#   edge_3 => sub_66
#   eye => convert_element_type, eq, iota_3, iota_4, unsqueeze_84
#   eye_1 => convert_element_type_1, eq_1, iota_10, iota_11, unsqueeze_142
#   eye_2 => convert_element_type_2, eq_2, iota_17, iota_18, unsqueeze_200
#   eye_3 => convert_element_type_3, eq_3, iota_24, iota_25, unsqueeze_258
#   getitem_177 => index_8
#   getitem_178 => index_9
#   getitem_179 => select_132
#   getitem_180 => select_133
#   getitem_306 => index_14
#   getitem_307 => index_15
#   getitem_308 => select_256
#   getitem_309 => select_257
#   getitem_435 => index_20
#   getitem_436 => index_21
#   getitem_437 => select_380
#   getitem_438 => select_381
#   getitem_48 => index_2
#   getitem_49 => index_3
#   getitem_50 => select_8
#   getitem_51 => select_9
#   neg_20 => neg_20
#   neg_32 => neg_32
#   neg_44 => neg_44
#   neg_56 => neg_56
# Graph fragment:
#   %arg7_1 : Tensor "i64[28][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %cat_18 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=cat_18]
#   %arg8_1 : Tensor "i64[28][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_29 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=cat_29]
#   %cat_40 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=cat_40]
#   %cat_51 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=cat_51]
#   %index_2 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %arg7_1]), kwargs = {})
#   %index_3 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %arg8_1]), kwargs = {})
#   %sub_21 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %select_8 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_21, 3, 1), kwargs = {})
#   %neg_20 : Tensor "f64[16, 8, 28][224, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_82 : Tensor "f64[16, 8, 28, 1][224, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_20, 3), kwargs = {})
#   %select_9 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_21, 3, 0), kwargs = {})
#   %unsqueeze_83 : Tensor "f64[16, 8, 28, 1][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_9, 3), kwargs = {})
#   %cat_19 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_82, %unsqueeze_83], -1), kwargs = {})
#   %iota_3 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_84 : Tensor "u8[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_3, -1), kwargs = {})
#   %iota_4 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_84, %iota_4), kwargs = {})
#   %convert_element_type : Tensor "f64[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %expand_6 : Tensor "f64[16, 8, 2, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%convert_element_type, [16, 8, 2, 2]), kwargs = {})
#   %cat_20 : Tensor "f64[16, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %expand_6], -2), kwargs = {})
#   %index_8 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_29, [None, None, %arg7_1]), kwargs = {})
#   %index_9 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_29, [None, None, %arg8_1]), kwargs = {})
#   %sub_36 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_8, %index_9), kwargs = {})
#   %select_132 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_36, 3, 1), kwargs = {})
#   %neg_32 : Tensor "f64[16, 8, 28][224, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_132,), kwargs = {})
#   %unsqueeze_140 : Tensor "f64[16, 8, 28, 1][224, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_32, 3), kwargs = {})
#   %select_133 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_36, 3, 0), kwargs = {})
#   %unsqueeze_141 : Tensor "f64[16, 8, 28, 1][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_133, 3), kwargs = {})
#   %cat_30 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_140, %unsqueeze_141], -1), kwargs = {})
#   %iota_10 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_142 : Tensor "u8[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_10, -1), kwargs = {})
#   %iota_11 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_1 : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_142, %iota_11), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_1, torch.float64), kwargs = {})
#   %expand_19 : Tensor "f64[16, 8, 2, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%convert_element_type_1, [16, 8, 2, 2]), kwargs = {})
#   %cat_31 : Tensor "f64[16, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_30, %expand_19], -2), kwargs = {})
#   %index_14 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_40, [None, None, %arg7_1]), kwargs = {})
#   %index_15 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_40, [None, None, %arg8_1]), kwargs = {})
#   %sub_51 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_14, %index_15), kwargs = {})
#   %select_256 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_51, 3, 1), kwargs = {})
#   %neg_44 : Tensor "f64[16, 8, 28][224, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_256,), kwargs = {})
#   %unsqueeze_198 : Tensor "f64[16, 8, 28, 1][224, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_44, 3), kwargs = {})
#   %select_257 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_51, 3, 0), kwargs = {})
#   %unsqueeze_199 : Tensor "f64[16, 8, 28, 1][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_257, 3), kwargs = {})
#   %cat_41 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_198, %unsqueeze_199], -1), kwargs = {})
#   %iota_17 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_200 : Tensor "u8[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_17, -1), kwargs = {})
#   %iota_18 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_2 : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_200, %iota_18), kwargs = {})
#   %convert_element_type_2 : Tensor "f64[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_2, torch.float64), kwargs = {})
#   %expand_32 : Tensor "f64[16, 8, 2, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%convert_element_type_2, [16, 8, 2, 2]), kwargs = {})
#   %cat_42 : Tensor "f64[16, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_41, %expand_32], -2), kwargs = {})
#   %index_20 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_51, [None, None, %arg7_1]), kwargs = {})
#   %index_21 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_51, [None, None, %arg8_1]), kwargs = {})
#   %sub_66 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_20, %index_21), kwargs = {})
#   %select_380 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_66, 3, 1), kwargs = {})
#   %neg_56 : Tensor "f64[16, 8, 28][224, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_380,), kwargs = {})
#   %unsqueeze_256 : Tensor "f64[16, 8, 28, 1][224, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_56, 3), kwargs = {})
#   %select_381 : Tensor "f64[16, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_66, 3, 0), kwargs = {})
#   %unsqueeze_257 : Tensor "f64[16, 8, 28, 1][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_381, 3), kwargs = {})
#   %cat_52 : Tensor "f64[16, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_256, %unsqueeze_257], -1), kwargs = {})
#   %iota_24 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_258 : Tensor "u8[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_24, -1), kwargs = {})
#   %iota_25 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_3 : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_258, %iota_25), kwargs = {})
#   %convert_element_type_3 : Tensor "f64[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_3, torch.float64), kwargs = {})
#   %expand_45 : Tensor "f64[16, 8, 2, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%convert_element_type_3, [16, 8, 2, 2]), kwargs = {})
#   %cat_53 : Tensor "f64[16, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_52, %expand_45], -2), kwargs = {})
#   return %cat_20,%cat_31,%cat_42,%cat_53
triton_poi_fused_cat_expand_eye_index_neg_select_stack_sub_4 = async_compile.triton('triton_poi_fused_cat_expand_eye_index_neg_select_stack_sub_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_eye_index_neg_select_stack_sub_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 491968}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_eye_index_neg_select_stack_sub_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 2) % 30)
    x0 = (xindex % 2)
    x2 = xindex // 60
    x4 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 28, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x1), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp15 < 0
    tmp19 = tl.where(tmp18, tmp17, tmp15)
    tl.device_assert(((0 <= tl.broadcast_to(tmp19, [XBLOCK])) & (tl.broadcast_to(tmp19, [XBLOCK]) < 8)) | ~(tmp14 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp19, [XBLOCK]) < 8")
    tmp21 = tl.load(in_ptr1 + (1 + 2*tmp19 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.load(in_ptr2 + (x1), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 + tmp16
    tmp24 = tmp22 < 0
    tmp25 = tl.where(tmp24, tmp23, tmp22)
    tl.device_assert(((0 <= tl.broadcast_to(tmp25, [XBLOCK])) & (tl.broadcast_to(tmp25, [XBLOCK]) < 8)) | ~(tmp14 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp25, [XBLOCK]) < 8")
    tmp27 = tl.load(in_ptr1 + (1 + 2*tmp25 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp21 - tmp27
    tmp29 = -tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp14, tmp29, tmp30)
    tmp32 = tmp7 >= tmp12
    tmp33 = tl.full([1], 2, tl.int64)
    tmp34 = tmp7 < tmp33
    tmp35 = tmp32 & tmp6
    tmp36 = tl.load(in_ptr0 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp38 = tmp36 + tmp37
    tmp39 = tmp36 < 0
    tmp40 = tl.where(tmp39, tmp38, tmp36)
    tl.device_assert(((0 <= tl.broadcast_to(tmp40, [XBLOCK])) & (tl.broadcast_to(tmp40, [XBLOCK]) < 8)) | ~(tmp35 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp40, [XBLOCK]) < 8")
    tmp42 = tl.load(in_ptr1 + (2*tmp40 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr2 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp44 = tmp43 + tmp37
    tmp45 = tmp43 < 0
    tmp46 = tl.where(tmp45, tmp44, tmp43)
    tl.device_assert(((0 <= tl.broadcast_to(tmp46, [XBLOCK])) & (tl.broadcast_to(tmp46, [XBLOCK]) < 8)) | ~(tmp35 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp46, [XBLOCK]) < 8")
    tmp48 = tl.load(in_ptr1 + (2*tmp46 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp49 = tmp42 - tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp35, tmp49, tmp50)
    tmp52 = tl.where(tmp13, tmp31, tmp51)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp6, tmp52, tmp53)
    tmp55 = tmp0 >= tmp5
    tmp56 = tl.full([1], 30, tl.int64)
    tmp57 = tmp0 < tmp56
    tmp58 = ((-28) + x1).to(tl.int16).to(tl.uint8)
    tmp59 = (tmp58).to(tl.uint8)
    tmp60 = (x0).to(tl.int16).to(tl.uint8)
    tmp61 = (tmp60).to(tl.uint8)
    tmp62 = tmp59 == tmp61
    tmp63 = tmp62.to(tl.float64)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp55, tmp63, tmp64)
    tmp66 = tl.where(tmp6, tmp54, tmp65)
    tmp67 = tl.load(in_ptr3 + (1 + 2*tmp19 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp68 = tl.load(in_ptr3 + (1 + 2*tmp25 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp69 = tmp67 - tmp68
    tmp70 = -tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp14, tmp70, tmp71)
    tmp73 = tl.load(in_ptr3 + (2*tmp40 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp74 = tl.load(in_ptr3 + (2*tmp46 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp75 = tmp73 - tmp74
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp35, tmp75, tmp76)
    tmp78 = tl.where(tmp13, tmp72, tmp77)
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp6, tmp78, tmp79)
    tmp81 = tl.where(tmp6, tmp80, tmp65)
    tmp82 = tl.load(in_ptr4 + (1 + 2*tmp19 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp83 = tl.load(in_ptr4 + (1 + 2*tmp25 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp84 = tmp82 - tmp83
    tmp85 = -tmp84
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp14, tmp85, tmp86)
    tmp88 = tl.load(in_ptr4 + (2*tmp40 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp89 = tl.load(in_ptr4 + (2*tmp46 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp90 = tmp88 - tmp89
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp35, tmp90, tmp91)
    tmp93 = tl.where(tmp13, tmp87, tmp92)
    tmp94 = tl.full(tmp93.shape, 0.0, tmp93.dtype)
    tmp95 = tl.where(tmp6, tmp93, tmp94)
    tmp96 = tl.where(tmp6, tmp95, tmp65)
    tmp97 = tl.load(in_ptr5 + (1 + 2*tmp19 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp98 = tl.load(in_ptr5 + (1 + 2*tmp25 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tmp97 - tmp98
    tmp100 = -tmp99
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp14, tmp100, tmp101)
    tmp103 = tl.load(in_ptr5 + (2*tmp40 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp104 = tl.load(in_ptr5 + (2*tmp46 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp105 = tmp103 - tmp104
    tmp106 = tl.full(tmp105.shape, 0.0, tmp105.dtype)
    tmp107 = tl.where(tmp35, tmp105, tmp106)
    tmp108 = tl.where(tmp13, tmp102, tmp107)
    tmp109 = tl.full(tmp108.shape, 0.0, tmp108.dtype)
    tmp110 = tl.where(tmp6, tmp108, tmp109)
    tmp111 = tl.where(tmp6, tmp110, tmp65)
    tl.store(out_ptr0 + (x4), tmp66, xmask)
    tl.store(out_ptr1 + (x4), tmp81, xmask)
    tl.store(out_ptr2 + (x4), tmp96, xmask)
    tl.store(out_ptr3 + (x4), tmp111, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6p/c6pl5foyllaz7f2egfsoxe6dx5j747ovwrt6fj4f5tyuk5y3ymam.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add]
# Source node to ATen node mapping:
#   add_7 => add_7
#   cavity_half => clamp_min_3
#   half => div_2
#   neg_9 => neg_9
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %arg4_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   return %cat_10
triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5 = async_compile.triton('triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2176}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 8)
    x1 = xindex // 8
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 0, tl.int64)
    tmp8 = tmp7 >= tmp7
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp7 < tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.full([1], -0.035, tl.float64)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = tmp7 >= tmp9
    tmp16 = tl.full([1], 2, tl.int64)
    tmp17 = tmp7 < tmp16
    tmp18 = tmp15 & tmp6
    tmp19 = tl.load(in_ptr0 + (x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.full([1], 0.5, tl.float64)
    tmp21 = tmp19 * tmp20
    tmp22 = tl.full([1], 1e-09, tl.float64)
    tmp23 = tl.maximum(tmp21, tmp22, tl.PropagateNan.ALL)
    tmp24 = -tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp18, tmp24, tmp25)
    tmp27 = tl.where(tmp10, tmp14, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp6, tmp27, tmp28)
    tmp30 = tmp4 >= tmp5
    tmp31 = tl.full([1], 2, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = tl.full([1], 1, tl.int64)
    tmp35 = tl.full([1], 0, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = tmp34 < tmp34
    tmp38 = tmp37 & tmp33
    tmp39 = tl.full([1], -0.035, tl.float64)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp38, tmp39, tmp40)
    tmp42 = tmp34 >= tmp34
    tmp43 = tl.full([1], 2, tl.int64)
    tmp44 = tmp34 < tmp43
    tmp45 = tmp42 & tmp33
    tmp46 = tl.load(in_ptr0 + (x1), tmp45 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.full([1], 0.5, tl.float64)
    tmp48 = tmp46 * tmp47
    tmp49 = tl.full([1], 1e-09, tl.float64)
    tmp50 = tl.maximum(tmp48, tmp49, tl.PropagateNan.ALL)
    tmp51 = -tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp45, tmp51, tmp52)
    tmp54 = tl.where(tmp37, tmp41, tmp53)
    tmp55 = tl.full(tmp54.shape, 0.0, tmp54.dtype)
    tmp56 = tl.where(tmp33, tmp54, tmp55)
    tmp57 = tmp4 >= tmp31
    tmp58 = tl.full([1], 3, tl.int64)
    tmp59 = tmp4 < tmp58
    tmp60 = tmp57 & tmp59
    tmp61 = tl.full([1], 0, tl.int64)
    tmp62 = tmp61 >= tmp61
    tmp63 = tl.full([1], 1, tl.int64)
    tmp64 = tmp61 < tmp63
    tmp65 = tmp64 & tmp60
    tmp66 = tl.full([1], -0.035, tl.float64)
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp65, tmp66, tmp67)
    tmp69 = tmp61 >= tmp63
    tmp70 = tl.full([1], 2, tl.int64)
    tmp71 = tmp61 < tmp70
    tmp72 = tmp69 & tmp60
    tmp73 = tl.load(in_ptr0 + (x1), tmp72 & xmask, eviction_policy='evict_last', other=0.0)
    tmp74 = tl.full([1], 0.5, tl.float64)
    tmp75 = tmp73 * tmp74
    tmp76 = tl.full([1], 1e-09, tl.float64)
    tmp77 = tl.maximum(tmp75, tmp76, tl.PropagateNan.ALL)
    tmp78 = -tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp72, tmp78, tmp79)
    tmp81 = tl.where(tmp64, tmp68, tmp80)
    tmp82 = tl.full([1], 0.035, tl.float64)
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp65, tmp82, tmp83)
    tmp85 = tl.full(tmp77.shape, 0.0, tmp77.dtype)
    tmp86 = tl.where(tmp72, tmp77, tmp85)
    tmp87 = tl.where(tmp64, tmp84, tmp86)
    tmp88 = tmp87 - tmp81
    tmp89 = tmp81 + tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp60, tmp89, tmp90)
    tmp92 = tmp4 >= tmp58
    tmp93 = tl.full([1], 4, tl.int64)
    tmp94 = tmp4 < tmp93
    tmp95 = tmp92 & tmp94
    tmp96 = tl.full([1], 1, tl.int64)
    tmp97 = tl.full([1], 0, tl.int64)
    tmp98 = tmp96 >= tmp97
    tmp99 = tmp96 < tmp96
    tmp100 = tmp99 & tmp95
    tmp101 = tl.full([1], -0.035, tl.float64)
    tmp102 = tl.full(tmp101.shape, 0.0, tmp101.dtype)
    tmp103 = tl.where(tmp100, tmp101, tmp102)
    tmp104 = tmp96 >= tmp96
    tmp105 = tl.full([1], 2, tl.int64)
    tmp106 = tmp96 < tmp105
    tmp107 = tmp104 & tmp95
    tmp108 = tl.load(in_ptr0 + (x1), tmp107 & xmask, eviction_policy='evict_last', other=0.0)
    tmp109 = tl.full([1], 0.5, tl.float64)
    tmp110 = tmp108 * tmp109
    tmp111 = tl.full([1], 1e-09, tl.float64)
    tmp112 = tl.maximum(tmp110, tmp111, tl.PropagateNan.ALL)
    tmp113 = -tmp112
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp107, tmp113, tmp114)
    tmp116 = tl.where(tmp99, tmp103, tmp115)
    tmp117 = tl.full(tmp116.shape, 0.0, tmp116.dtype)
    tmp118 = tl.where(tmp95, tmp116, tmp117)
    tmp119 = tmp4 >= tmp93
    tmp120 = tl.full([1], 5, tl.int64)
    tmp121 = tmp4 < tmp120
    tmp122 = tmp119 & tmp121
    tmp123 = tl.full([1], 0, tl.int64)
    tmp124 = tmp123 >= tmp123
    tmp125 = tl.full([1], 1, tl.int64)
    tmp126 = tmp123 < tmp125
    tmp127 = tmp126 & tmp122
    tmp128 = tl.full([1], -0.035, tl.float64)
    tmp129 = tl.full(tmp128.shape, 0.0, tmp128.dtype)
    tmp130 = tl.where(tmp127, tmp128, tmp129)
    tmp131 = tmp123 >= tmp125
    tmp132 = tl.full([1], 2, tl.int64)
    tmp133 = tmp123 < tmp132
    tmp134 = tmp131 & tmp122
    tmp135 = tl.load(in_ptr0 + (x1), tmp134 & xmask, eviction_policy='evict_last', other=0.0)
    tmp136 = tl.full([1], 0.5, tl.float64)
    tmp137 = tmp135 * tmp136
    tmp138 = tl.full([1], 1e-09, tl.float64)
    tmp139 = tl.maximum(tmp137, tmp138, tl.PropagateNan.ALL)
    tmp140 = -tmp139
    tmp141 = tl.full(tmp140.shape, 0.0, tmp140.dtype)
    tmp142 = tl.where(tmp134, tmp140, tmp141)
    tmp143 = tl.where(tmp126, tmp130, tmp142)
    tmp144 = tl.full([1], 0.035, tl.float64)
    tmp145 = tl.full(tmp144.shape, 0.0, tmp144.dtype)
    tmp146 = tl.where(tmp127, tmp144, tmp145)
    tmp147 = tl.full(tmp139.shape, 0.0, tmp139.dtype)
    tmp148 = tl.where(tmp134, tmp139, tmp147)
    tmp149 = tl.where(tmp126, tmp146, tmp148)
    tmp150 = tmp149 - tmp143
    tmp151 = tmp143 + tmp150
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp122, tmp151, tmp152)
    tmp154 = tmp4 >= tmp120
    tmp155 = tl.full([1], 6, tl.int64)
    tmp156 = tmp4 < tmp155
    tmp157 = tmp154 & tmp156
    tmp158 = tl.full([1], 1, tl.int64)
    tmp159 = tl.full([1], 0, tl.int64)
    tmp160 = tmp158 >= tmp159
    tmp161 = tmp158 < tmp158
    tmp162 = tmp161 & tmp157
    tmp163 = tl.full([1], -0.035, tl.float64)
    tmp164 = tl.full(tmp163.shape, 0.0, tmp163.dtype)
    tmp165 = tl.where(tmp162, tmp163, tmp164)
    tmp166 = tmp158 >= tmp158
    tmp167 = tl.full([1], 2, tl.int64)
    tmp168 = tmp158 < tmp167
    tmp169 = tmp166 & tmp157
    tmp170 = tl.load(in_ptr0 + (x1), tmp169 & xmask, eviction_policy='evict_last', other=0.0)
    tmp171 = tl.full([1], 0.5, tl.float64)
    tmp172 = tmp170 * tmp171
    tmp173 = tl.full([1], 1e-09, tl.float64)
    tmp174 = tl.maximum(tmp172, tmp173, tl.PropagateNan.ALL)
    tmp175 = -tmp174
    tmp176 = tl.full(tmp175.shape, 0.0, tmp175.dtype)
    tmp177 = tl.where(tmp169, tmp175, tmp176)
    tmp178 = tl.where(tmp161, tmp165, tmp177)
    tmp179 = tl.full([1], 0.035, tl.float64)
    tmp180 = tl.full(tmp179.shape, 0.0, tmp179.dtype)
    tmp181 = tl.where(tmp162, tmp179, tmp180)
    tmp182 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp183 = tl.where(tmp169, tmp174, tmp182)
    tmp184 = tl.where(tmp161, tmp181, tmp183)
    tmp185 = tmp184 - tmp178
    tmp186 = tmp178 + tmp185
    tmp187 = tl.full(tmp186.shape, 0.0, tmp186.dtype)
    tmp188 = tl.where(tmp157, tmp186, tmp187)
    tmp189 = tmp4 >= tmp155
    tmp190 = tl.full([1], 7, tl.int64)
    tmp191 = tmp4 < tmp190
    tmp192 = tmp189 & tmp191
    tmp193 = tl.full([1], 0, tl.int64)
    tmp194 = tmp193 >= tmp193
    tmp195 = tl.full([1], 1, tl.int64)
    tmp196 = tmp193 < tmp195
    tmp197 = tmp196 & tmp192
    tmp198 = tl.full([1], -0.035, tl.float64)
    tmp199 = tl.full(tmp198.shape, 0.0, tmp198.dtype)
    tmp200 = tl.where(tmp197, tmp198, tmp199)
    tmp201 = tmp193 >= tmp195
    tmp202 = tl.full([1], 2, tl.int64)
    tmp203 = tmp193 < tmp202
    tmp204 = tmp201 & tmp192
    tmp205 = tl.load(in_ptr0 + (x1), tmp204 & xmask, eviction_policy='evict_last', other=0.0)
    tmp206 = tl.full([1], 0.5, tl.float64)
    tmp207 = tmp205 * tmp206
    tmp208 = tl.full([1], 1e-09, tl.float64)
    tmp209 = tl.maximum(tmp207, tmp208, tl.PropagateNan.ALL)
    tmp210 = -tmp209
    tmp211 = tl.full(tmp210.shape, 0.0, tmp210.dtype)
    tmp212 = tl.where(tmp204, tmp210, tmp211)
    tmp213 = tl.where(tmp196, tmp200, tmp212)
    tmp214 = tl.full(tmp213.shape, 0.0, tmp213.dtype)
    tmp215 = tl.where(tmp192, tmp213, tmp214)
    tmp216 = tmp0 >= tmp190
    tmp217 = tl.full([1], 8, tl.int64)
    tmp218 = tmp0 < tmp217
    tmp219 = tl.full([1], 1, tl.int64)
    tmp220 = tl.full([1], 0, tl.int64)
    tmp221 = tmp219 >= tmp220
    tmp222 = tmp219 < tmp219
    tmp223 = tmp222 & tmp216
    tmp224 = tl.full([1], -0.035, tl.float64)
    tmp225 = tl.full(tmp224.shape, 0.0, tmp224.dtype)
    tmp226 = tl.where(tmp223, tmp224, tmp225)
    tmp227 = tmp219 >= tmp219
    tmp228 = tl.full([1], 2, tl.int64)
    tmp229 = tmp219 < tmp228
    tmp230 = tmp227 & tmp216
    tmp231 = tl.load(in_ptr0 + (x1), tmp230 & xmask, eviction_policy='evict_last', other=0.0)
    tmp232 = tl.full([1], 0.5, tl.float64)
    tmp233 = tmp231 * tmp232
    tmp234 = tl.full([1], 1e-09, tl.float64)
    tmp235 = tl.maximum(tmp233, tmp234, tl.PropagateNan.ALL)
    tmp236 = -tmp235
    tmp237 = tl.full(tmp236.shape, 0.0, tmp236.dtype)
    tmp238 = tl.where(tmp230, tmp236, tmp237)
    tmp239 = tl.where(tmp222, tmp226, tmp238)
    tmp240 = tl.full([1], 0.035, tl.float64)
    tmp241 = tl.full(tmp240.shape, 0.0, tmp240.dtype)
    tmp242 = tl.where(tmp223, tmp240, tmp241)
    tmp243 = tl.full(tmp235.shape, 0.0, tmp235.dtype)
    tmp244 = tl.where(tmp230, tmp235, tmp243)
    tmp245 = tl.where(tmp222, tmp242, tmp244)
    tmp246 = tmp245 - tmp239
    tmp247 = tmp239 + tmp246
    tmp248 = tl.full(tmp247.shape, 0.0, tmp247.dtype)
    tmp249 = tl.where(tmp216, tmp247, tmp248)
    tmp250 = tl.where(tmp192, tmp215, tmp249)
    tmp251 = tl.where(tmp157, tmp188, tmp250)
    tmp252 = tl.where(tmp122, tmp153, tmp251)
    tmp253 = tl.where(tmp95, tmp118, tmp252)
    tmp254 = tl.where(tmp60, tmp91, tmp253)
    tmp255 = tl.where(tmp33, tmp56, tmp254)
    tmp256 = tl.where(tmp6, tmp29, tmp255)
    tl.store(out_ptr0 + (x2), tmp256, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/2u/c2usnz4xnvfadx6wp5xeea54ta26g2rg5qxktnkfkufgrjyg57br.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_52, amax_3, getitem_53, and__4, invert_1, and__5, triton_kernel_wrapper_mutation, amin_13, getitem_181, amax_9, getitem_182, and__186, invert_117, and__187, triton_kernel_wrapper_mutation_2, amin_21, getitem_310, amax_15, getitem_311, and__368, invert_233, and__369, triton_kernel_wrapper_mutation_4, amin_29, getitem_439, amax_21, getitem_440, and__550, invert_349, and__551, triton_kernel_wrapper_mutation_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
# Source node to ATen node mapping:
#   add_7 => add_7
#   amax_15 => amax_15
#   amax_21 => amax_21
#   amax_3 => amax_3
#   amax_9 => amax_9
#   amin_13 => amin_13
#   amin_21 => amin_21
#   amin_29 => amin_29
#   amin_5 => amin_5
#   and__186 => bitwise_and_190
#   and__187 => bitwise_and_191
#   and__368 => bitwise_and_374
#   and__369 => bitwise_and_375
#   and__4 => bitwise_and_6
#   and__5 => bitwise_and_7
#   and__550 => bitwise_and_558
#   and__551 => bitwise_and_559
#   cavity_half => clamp_min_3
#   gap => view_2
#   getitem_181 => unsqueeze_143, unsqueeze_144
#   getitem_182 => unsqueeze_145, unsqueeze_146
#   getitem_310 => unsqueeze_201, unsqueeze_202
#   getitem_311 => unsqueeze_203, unsqueeze_204
#   getitem_439 => unsqueeze_259, unsqueeze_260
#   getitem_440 => unsqueeze_261, unsqueeze_262
#   getitem_52 => unsqueeze_85, unsqueeze_86
#   getitem_53 => unsqueeze_87, unsqueeze_88
#   half => div_2
#   invert_1 => bitwise_not_1
#   invert_117 => bitwise_not_117
#   invert_233 => bitwise_not_233
#   invert_349 => bitwise_not_349
#   neg_9 => neg_9
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   triton_kernel_wrapper_mutation => triton_kernel_wrapper_mutation_7
#   triton_kernel_wrapper_mutation_2 => triton_kernel_wrapper_mutation_5
#   triton_kernel_wrapper_mutation_4 => triton_kernel_wrapper_mutation_3
#   triton_kernel_wrapper_mutation_6 => triton_kernel_wrapper_mutation_1
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %amin_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_5, 1), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 2), kwargs = {})
#   %amax_3 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_3, 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_87, 2), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %bitwise_not_1), kwargs = {})
#   %triton_kernel_wrapper_mutation_7 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 2, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_18, AXES: %cat_20, LOW: %unsqueeze_86, HIGH: %unsqueeze_88, ACTIVE: %bitwise_and_7, OUT: %empty}, launch_kwargs: (enable_fp_fusion,)})
#   %amin_13 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_143 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_13, 1), kwargs = {})
#   %unsqueeze_144 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_143, 2), kwargs = {})
#   %amax_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_145 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_9, 1), kwargs = {})
#   %unsqueeze_146 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_145, 2), kwargs = {})
#   %bitwise_and_190 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_117 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_191 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_190, %bitwise_not_117), kwargs = {})
#   %triton_kernel_wrapper_mutation_5 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 4, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_29, AXES: %cat_31, LOW: %unsqueeze_144, HIGH: %unsqueeze_146, ACTIVE: %bitwise_and_191, OUT: %empty_2}, launch_kwargs: (enable_fp_fusion,)})
#   %amin_21 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_201 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_21, 1), kwargs = {})
#   %unsqueeze_202 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 2), kwargs = {})
#   %amax_15 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_203 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_15, 1), kwargs = {})
#   %unsqueeze_204 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_203, 2), kwargs = {})
#   %bitwise_and_374 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_233 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_375 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_374, %bitwise_not_233), kwargs = {})
#   %triton_kernel_wrapper_mutation_3 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 6, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_40, AXES: %cat_42, LOW: %unsqueeze_202, HIGH: %unsqueeze_204, ACTIVE: %bitwise_and_375, OUT: %empty_4}, launch_kwargs: (enable_fp_fusion,)})
#   %amin_29 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_259 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_29, 1), kwargs = {})
#   %unsqueeze_260 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_259, 2), kwargs = {})
#   %amax_21 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_261 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_21, 1), kwargs = {})
#   %unsqueeze_262 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_261, 2), kwargs = {})
#   %bitwise_and_558 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_349 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_559 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_558, %bitwise_not_349), kwargs = {})
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 8, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_51, AXES: %cat_53, LOW: %unsqueeze_260, HIGH: %unsqueeze_262, ACTIVE: %bitwise_and_559, OUT: %empty_6}, launch_kwargs: (enable_fp_fusion,)})
#   return %buf15,%buf16,%buf33,%buf34,%buf51,%buf52,%buf69,%buf70
triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6 = async_compile.triton('triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5120}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x1), xmask)
    tmp1 = tl.load(in_ptr0 + (2 + x0 + 8*x1), xmask)
    tmp3 = tl.load(in_ptr0 + (4 + x0 + 8*x1), xmask)
    tmp5 = tl.load(in_ptr0 + (6 + x0 + 8*x1), xmask)
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp8 = tl.maximum(tmp7, tmp3, tl.PropagateNan.ALL)
    tmp9 = tl.maximum(tmp8, tmp5, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp6, xmask)
    tl.store(out_ptr1 + (x2), tmp9, xmask)
    tl.store(out_ptr2 + (x2), tmp6, xmask)
    tl.store(out_ptr3 + (x2), tmp9, xmask)
    tl.store(out_ptr4 + (x2), tmp6, xmask)
    tl.store(out_ptr5 + (x2), tmp9, xmask)
    tl.store(out_ptr6 + (x2), tmp6, xmask)
    tl.store(out_ptr7 + (x2), tmp9, xmask)
''', device_str='cuda')


# Original path: /tmp/ipykernel_633242/1647008759.py:764
swept_sat_kernel_0 = async_compile.triton('swept_sat_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['ticks', 'boxes', 'axes', 'width'], 'kernel_name': 'swept_sat_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'HULL': '*fp64', 'AXES': '*fp64', 'LOW': '*fp64', 'HIGH': '*fp64', 'ACTIVE': '*i1', 'OUT': '*i1', 'ticks': 'constexpr', 'boxes': 'constexpr', 'axes': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'ticks': 8, 'boxes': 1, 'axes': 30, 'width': 32}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def swept_sat_kernel(HULL, AXES, LOW, HIGH, ACTIVE, OUT,
                     ticks: tl.constexpr, boxes: tl.constexpr,
                     axes: tl.constexpr, width: tl.constexpr):
    pair=tl.program_id(0)
    lane=pair//(ticks*boxes)
    hit=False
    if tl.load(ACTIVE+lane):
        hull=pair//boxes*16
        axis=tl.arange(0,width)
        offset=pair//boxes*axes*2+axis*2
        x=tl.load(AXES+offset,axis<axes,0.)
        y=tl.load(AXES+offset+1,axis<axes,0.)
        lo=lane*boxes*2+(pair%boxes)*2
        lx=tl.load(LOW+lo)
        ly=tl.load(LOW+lo+1)
        hx=tl.load(HIGH+lo)
        hy=tl.load(HIGH+lo+1)
        xp=tl.maximum(x,0.)
        xn=tl.minimum(x,0.)
        yp=tl.maximum(y,0.)
        yn=tl.minimum(y,0.)
        a=(lx*xp+ly*yp)+(hx*xn+hy*yn)
        b=(hx*xp+hy*yp)+(lx*xn+ly*yn)
        minimum=tl.full((width,),float('inf'),tl.float64)
        maximum=-minimum
        for k in tl.static_range(8):
            p=tl.load(HULL+hull+2*k)*x+tl.load(HULL+hull+2*k+1)*y
            minimum=tl.minimum(minimum,p)
            maximum=tl.maximum(maximum,p)
        sep=((maximum<a-1.e-12)|(b<minimum-1.e-12))&(axis<axes)
        hit=tl.max(sep.to(tl.int32),0)==0
    tl.store(OUT+pair,hit)
''', device_str='cuda')


# Original path: /tmp/ipykernel_633242/1647008759.py:764
swept_sat_kernel_1 = async_compile.triton('swept_sat_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['ticks', 'boxes', 'axes', 'width'], 'kernel_name': 'swept_sat_kernel_1', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'HULL': '*fp64', 'AXES': '*fp64', 'LOW': '*fp64', 'HIGH': '*fp64', 'ACTIVE': '*i1', 'OUT': '*i1', 'ticks': 'constexpr', 'boxes': 'constexpr', 'axes': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'ticks': 8, 'boxes': 3, 'axes': 30, 'width': 32}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def swept_sat_kernel(HULL, AXES, LOW, HIGH, ACTIVE, OUT,
                     ticks: tl.constexpr, boxes: tl.constexpr,
                     axes: tl.constexpr, width: tl.constexpr):
    pair=tl.program_id(0)
    lane=pair//(ticks*boxes)
    hit=False
    if tl.load(ACTIVE+lane):
        hull=pair//boxes*16
        axis=tl.arange(0,width)
        offset=pair//boxes*axes*2+axis*2
        x=tl.load(AXES+offset,axis<axes,0.)
        y=tl.load(AXES+offset+1,axis<axes,0.)
        lo=lane*boxes*2+(pair%boxes)*2
        lx=tl.load(LOW+lo)
        ly=tl.load(LOW+lo+1)
        hx=tl.load(HIGH+lo)
        hy=tl.load(HIGH+lo+1)
        xp=tl.maximum(x,0.)
        xn=tl.minimum(x,0.)
        yp=tl.maximum(y,0.)
        yn=tl.minimum(y,0.)
        a=(lx*xp+ly*yp)+(hx*xn+hy*yn)
        b=(hx*xp+hy*yp)+(lx*xn+ly*yn)
        minimum=tl.full((width,),float('inf'),tl.float64)
        maximum=-minimum
        for k in tl.static_range(8):
            p=tl.load(HULL+hull+2*k)*x+tl.load(HULL+hull+2*k+1)*y
            minimum=tl.minimum(minimum,p)
            maximum=tl.maximum(maximum,p)
        sep=((maximum<a-1.e-12)|(b<minimum-1.e-12))&(axis<axes)
        hit=tl.max(sep.to(tl.int32),0)==0
    tl.store(OUT+pair,hit)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/j7/cj7llqj23mbwhirb3kpzvmaog3frxv6jnyyeqqt5bs7ngezx4j25.py
# Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
# Source node to ATen node mapping:
#   add_5 => add_5
#   add_6 => add_6
#   add_8 => add_8
#   half => div_2
#   high => cat_7, view_1
#   low => cat_3, view
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_11 => cat_11, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31, unsqueeze_32
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_7 => sub_7
#   tip => full_2
#   unbind_2 => unbind_2
#   unbind_3 => unbind_3
# Graph fragment:
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16, 3, 2]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16, 3, 2]), kwargs = {})
#   %sub_7 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %view), kwargs = {})
#   %add_8 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %sub_7), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %cat_11 : Tensor "f64[16, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30, %unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   return %buf92,%buf94,%buf96,%buf98
triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_7 = async_compile.triton('triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_7(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 - tmp0
    tmp3 = tmp0 + tmp2
    tl.store(out_ptr0 + (8*x0), tmp0, xmask)
    tl.store(out_ptr1 + (8*x0), tmp3, xmask)
    tl.store(out_ptr2 + (8*x0), tmp3, xmask)
    tl.store(out_ptr3 + (8*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ra/crag2vf4k3jipqppframnq5n7kuzjjxc6cmbvc6owcjlex3jjkgs.py
# Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
# Source node to ATen node mapping:
#   add_5 => add_5
#   add_6 => add_6
#   add_8 => add_8
#   half => div_2
#   high => cat_7, view_1
#   low => cat_3, view
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_11 => cat_11, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31, unsqueeze_32
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_7 => sub_7
#   tip => full_2
#   unbind_2 => unbind_2
#   unbind_3 => unbind_3
# Graph fragment:
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16, 3, 2]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16, 3, 2]), kwargs = {})
#   %sub_7 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %view), kwargs = {})
#   %add_8 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %sub_7), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[16, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %cat_11 : Tensor "f64[16, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30, %unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   return %buf93,%buf95,%buf97,%buf99
triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_8 = async_compile.triton('triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_8(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 - tmp0
    tmp3 = tmp0 + tmp2
    tl.store(out_ptr0 + (8*x0), tmp0, xmask)
    tl.store(out_ptr1 + (8*x0), tmp0, xmask)
    tl.store(out_ptr2 + (8*x0), tmp3, xmask)
    tl.store(out_ptr3 + (8*x0), tmp3, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qa/cqa4bybnn2u5cwjajlw2faj45z6ny2l66qtulr7l6sgtuuphqst5.py
# Topologically Sorted Source Nodes: [getitem_56, roll_2, p_edge_1, expand_3, obstacles, getitem_57, roll_3, q_edge_1, expand_4, edges_1, getitem_58, neg_21, axes_3, getitem_59, getitem_185, roll_6, p_edge_3, expand_8, getitem_186, roll_7, q_edge_3, expand_9, edges_3, getitem_187, neg_33, axes_7, getitem_188], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.view, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes_3 => cat_22, unsqueeze_93, unsqueeze_94
#   axes_7 => cat_33, unsqueeze_151, unsqueeze_152
#   edges_1 => cat_21
#   edges_3 => cat_32
#   expand_3 => expand_7
#   expand_4 => expand_8
#   expand_8 => expand_20
#   expand_9 => expand_21
#   getitem_185 => unsqueeze_149
#   getitem_186 => unsqueeze_150
#   getitem_187 => select_134
#   getitem_188 => select_135
#   getitem_56 => unsqueeze_91
#   getitem_57 => unsqueeze_92
#   getitem_58 => select_10
#   getitem_59 => select_11
#   neg_21 => neg_21
#   neg_33 => neg_33
#   obstacles => view_3
#   p_edge_1 => sub_22
#   p_edge_3 => sub_37
#   q_edge_1 => sub_23
#   q_edge_3 => sub_38
#   roll_2 => add_22, fmod_2, index_4, iota_5
#   roll_3 => add_23, fmod_3, index_5, iota_6
#   roll_6 => add_35, fmod_6, index_10, iota_12
#   roll_7 => add_36, fmod_7, index_11, iota_13
# Graph fragment:
#   %expand_2 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %cat_11 : Tensor "f64[16, 3, 8][24, 8, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %expand_15 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_15]
#   %unsqueeze_91 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %iota_5 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_22 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_5, 1), kwargs = {})
#   %fmod_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_22, 4), kwargs = {})
#   %index_4 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_91, [None, None, None, %fmod_2]), kwargs = {})
#   %sub_22 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_4, %unsqueeze_91), kwargs = {})
#   %expand_7 : Tensor "f64[16, 8, 3, 4, 2][64, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_22, [16, 8, 3, 4, 2]), kwargs = {})
#   %view_3 : Tensor "f64[16, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [16, 3, 4, 2]), kwargs = {})
#   %unsqueeze_92 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %iota_6 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_23 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_6, 1), kwargs = {})
#   %fmod_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_23, 4), kwargs = {})
#   %index_5 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_92, [None, None, None, %fmod_3]), kwargs = {})
#   %sub_23 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_5, %unsqueeze_92), kwargs = {})
#   %expand_8 : Tensor "f64[16, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_23, [16, 8, 3, 4, 2]), kwargs = {})
#   %cat_21 : Tensor "f64[16, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_7, %expand_8], -2), kwargs = {})
#   %select_10 : Tensor "f64[16, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 4, 1), kwargs = {})
#   %neg_21 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_10,), kwargs = {})
#   %unsqueeze_93 : Tensor "f64[16, 8, 3, 8, 1][192, 24, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_21, 4), kwargs = {})
#   %select_11 : Tensor "f64[16, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 4, 0), kwargs = {})
#   %unsqueeze_94 : Tensor "f64[16, 8, 3, 8, 1][384, 48, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_11, 4), kwargs = {})
#   %cat_22 : Tensor "f64[16, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_93, %unsqueeze_94], -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_31, 2), kwargs = {})
#   %iota_12 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_35 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_12, 1), kwargs = {})
#   %fmod_6 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_35, 4), kwargs = {})
#   %index_10 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_149, [None, None, None, %fmod_6]), kwargs = {})
#   %sub_37 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_10, %unsqueeze_149), kwargs = {})
#   %expand_20 : Tensor "f64[16, 8, 3, 4, 2][64, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_37, [16, 8, 3, 4, 2]), kwargs = {})
#   %unsqueeze_150 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %iota_13 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_36 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_13, 1), kwargs = {})
#   %fmod_7 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_36, 4), kwargs = {})
#   %index_11 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_150, [None, None, None, %fmod_7]), kwargs = {})
#   %sub_38 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_11, %unsqueeze_150), kwargs = {})
#   %expand_21 : Tensor "f64[16, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_38, [16, 8, 3, 4, 2]), kwargs = {})
#   %cat_32 : Tensor "f64[16, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_20, %expand_21], -2), kwargs = {})
#   %select_134 : Tensor "f64[16, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_32, 4, 1), kwargs = {})
#   %neg_33 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_134,), kwargs = {})
#   %unsqueeze_151 : Tensor "f64[16, 8, 3, 8, 1][192, 24, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_33, 4), kwargs = {})
#   %select_135 : Tensor "f64[16, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_32, 4, 0), kwargs = {})
#   %unsqueeze_152 : Tensor "f64[16, 8, 3, 8, 1][384, 48, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_135, 4), kwargs = {})
#   %cat_33 : Tensor "f64[16, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_151, %unsqueeze_152], -1), kwargs = {})
#   return %cat_22,%cat_33
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 196608}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x5 = xindex // 48
    x2 = ((xindex // 16) % 3)
    x4 = xindex // 384
    x6 = xindex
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 16*x5), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 16*x5), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2 + 24*x4), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x2 + 24*x4), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 16*x5), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 16*x5), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2 + 24*x4), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x2 + 24*x4), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tmp62 = tl.load(in_ptr2 + (1 + 2*(((1 + (x1)) % 4)) + 16*x5), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp63 = tl.load(in_ptr2 + (1 + 2*(x1) + 16*x5), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tmp62 - tmp63
    tmp65 = tl.full(tmp64.shape, 0.0, tmp64.dtype)
    tmp66 = tl.where(tmp14, tmp64, tmp65)
    tmp67 = tl.where(tmp13, tmp66, tmp28)
    tmp68 = -tmp67
    tmp69 = tl.full(tmp68.shape, 0.0, tmp68.dtype)
    tmp70 = tl.where(tmp6, tmp68, tmp69)
    tmp71 = tl.load(in_ptr2 + (2*(((1 + (x1)) % 4)) + 16*x5), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = tl.load(in_ptr2 + (2*(x1) + 16*x5), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp73 = tmp71 - tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp43, tmp73, tmp74)
    tmp76 = tl.where(tmp42, tmp75, tmp57)
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp33, tmp76, tmp77)
    tmp79 = tl.where(tmp6, tmp70, tmp78)
    tl.store(out_ptr0 + (x6), tmp61, xmask)
    tl.store(out_ptr1 + (x6), tmp79, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/yw/cywurmp6isv6nkvqlllzneue3yijjfuz5jiqmnjrvphpgccrbhqe.py
# Topologically Sorted Source Nodes: [getitem_56, p_1], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   getitem_56 => unsqueeze_91
#   p_1 => clone_1, expand_9
# Graph fragment:
#   %expand_2 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %unsqueeze_91 : Tensor "f64[16, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %expand_9 : Tensor "f64[16, 8, 3, 4, 2][64, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_91, [16, 8, 3, 4, 2]), kwargs = {})
#   %clone_1 : Tensor "f64[16, 8, 3, 4, 2][192, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_9,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_expand_unsqueeze_10 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 57344}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 8)
    x2 = xindex // 24
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 16*x2), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fo/cfotl3pjcimhgu6snc6yklxt2jd6ukyptjjrubtnx6nspjhkiwsm.py
# Topologically Sorted Source Nodes: [obstacles, getitem_57, q_1, getitem_186, q_3], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   getitem_186 => unsqueeze_150
#   getitem_57 => unsqueeze_92
#   obstacles => view_3
#   q_1 => clone_2, expand_11
#   q_3 => clone_5, expand_24
# Graph fragment:
#   %cat_11 : Tensor "f64[16, 3, 8][24, 8, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %view_3 : Tensor "f64[16, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [16, 3, 4, 2]), kwargs = {})
#   %unsqueeze_92 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %expand_11 : Tensor "f64[16, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_92, [16, 8, 3, 4, 2]), kwargs = {})
#   %clone_2 : Tensor "f64[16, 8, 3, 4, 2][192, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_11,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_150 : Tensor "f64[16, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %expand_24 : Tensor "f64[16, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_150, [16, 8, 3, 4, 2]), kwargs = {})
#   %clone_5 : Tensor "f64[16, 8, 3, 4, 2][192, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_24,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2,%clone_5
triton_poi_fused_clone_expand_unsqueeze_view_11 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 101376}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_view_11(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 24)
    x2 = xindex // 192
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 24*x2), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, xmask)
    tl.store(out_ptr1 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/pm/cpmj6s7kupqvsdmiwkmfzdnuafjnvldwdwg5trk5twg5z6bu47ge.py
# Topologically Sorted Source Nodes: [p_1, amax_4, q_1, amin_6, sub_24, lt_3, amax_5, amin_7, sub_25, lt_4, gap_2, any_3], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   amax_4 => amax_4
#   amax_5 => amax_5
#   amin_6 => amin_6
#   amin_7 => amin_7
#   any_3 => any_3
#   gap_2 => bitwise_or_2
#   lt_3 => lt_3
#   lt_4 => lt_4
#   p_1 => view_14
#   q_1 => view_17
#   sub_24 => sub_24
#   sub_25 => sub_25
# Graph fragment:
#   %bmm_2 : Tensor "f64[384, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %bmm_3 : Tensor "f64[384, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %view_14 : Tensor "f64[16, 8, 3, 4, 8][768, 96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [16, 8, 3, 4, 8]), kwargs = {})
#   %amax_4 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_14, [-2]), kwargs = {})
#   %view_17 : Tensor "f64[16, 8, 3, 4, 8][768, 96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [16, 8, 3, 4, 8]), kwargs = {})
#   %amin_6 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_17, [-2]), kwargs = {})
#   %sub_24 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_6, 1e-12), kwargs = {})
#   %lt_3 : Tensor "b8[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_4, %sub_24), kwargs = {})
#   %amax_5 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_17, [-2]), kwargs = {})
#   %amin_7 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_14, [-2]), kwargs = {})
#   %sub_25 : Tensor "f64[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_7, 1e-12), kwargs = {})
#   %lt_4 : Tensor "b8[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_5, %sub_25), kwargs = {})
#   %bitwise_or_2 : Tensor "b8[16, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_3, %lt_4), kwargs = {})
#   %any_3 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_2, -1), kwargs = {})
#   return %any_3
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 768, 'r0_': 196608}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ok/cokcoxu3ia4tnt5tkaq3onzx4fwbr7tm7leo7vwsgky2gkseowhw.py
# Topologically Sorted Source Nodes: [tip, half, getitem_38, amin_2, sub_18, gt_1, getitem_40, amin_3, getitem_41, le_1, front, getitem_42, getitem_43, sub_19, lt_2, front_1, getitem_44, amin_4, getitem_45, neg_19, sub_20, ge, getitem_46, amax_2, getitem_47, add_19, le_2, and__3, front_2], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
# Source node to ATen node mapping:
#   add_19 => add_21
#   amax_2 => amax_2
#   amin_2 => amin_2
#   amin_3 => amin_3
#   amin_4 => amin_4
#   and__3 => bitwise_and_4
#   front => bitwise_and_2
#   front_1 => bitwise_and_3
#   front_2 => bitwise_and_5
#   ge => ge
#   getitem_38 => select_2
#   getitem_40 => select_3
#   getitem_41 => unsqueeze_77
#   getitem_42 => select_4, unsqueeze_78
#   getitem_43 => select_5, unsqueeze_79
#   getitem_44 => select_6
#   getitem_45 => unsqueeze_80
#   getitem_46 => select_7
#   getitem_47 => unsqueeze_81
#   gt_1 => gt_1
#   half => div_2
#   le_1 => le_1
#   le_2 => le_2
#   lt_2 => lt_2
#   neg_19 => neg_19
#   sub_18 => full_default_7
#   sub_19 => sub_19
#   sub_20 => sub_20
#   tip => full_2
# Graph fragment:
#   %add_14 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=add_14]
#   %expand_2 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %arg2_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %bitwise_and_3 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_3]
#   %arg4_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %select_2 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_14, 3, 0), kwargs = {})
#   %amin_2 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_2, [-1]), kwargs = {})
#   %full_default_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], 0.034999999000000004), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %gt_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Tensor](args = (%amin_2, %full_default_7), kwargs = {})
#   %select_3 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 0), kwargs = {})
#   %amin_3 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_3, [-1]), kwargs = {})
#   %unsqueeze_77 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %le_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amin_3, %unsqueeze_77), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt_1, %le_1), kwargs = {})
#   %unsqueeze_78 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 1), kwargs = {})
#   %select_4 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_78, 2, 0), kwargs = {})
#   %unsqueeze_79 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select_5 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_79, 2, 0), kwargs = {})
#   %sub_19 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_5, 1e-10), kwargs = {})
#   %lt_2 : Tensor "b8[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%select_4, %sub_19), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %lt_2), kwargs = {})
#   %select_6 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 1), kwargs = {})
#   %amin_4 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_6, [-1]), kwargs = {})
#   %unsqueeze_80 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %neg_19 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_80,), kwargs = {})
#   %sub_20 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_19, 1e-09), kwargs = {})
#   %ge : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%amin_4, %sub_20), kwargs = {})
#   %select_7 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 1), kwargs = {})
#   %amax_2 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%select_7, [-1]), kwargs = {})
#   %unsqueeze_81 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %add_21 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_81, 1e-09), kwargs = {})
#   %le_2 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amax_2, %add_21), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %le_2), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=32] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %bitwise_and_4), kwargs = {})
#   return %bitwise_and_3,%bitwise_and_5
triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13 = async_compile.triton('triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 384}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 8
    tmp0 = tl.load(in_ptr0 + (16*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (16*x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (1 + 16*x2), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + 16*x2), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (5 + 16*x2), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr1 + (7 + 16*x2), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp8 = tmp6 > tmp7
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp13, tmp14, tl.PropagateNan.ALL)
    tmp16 = tl.full([1], 0.035, tl.float64)
    tmp17 = tmp15 <= tmp16
    tmp18 = tmp8 & tmp17
    tmp21 = tl.full([1], 1e-10, tl.float64)
    tmp22 = tmp20 - tmp21
    tmp23 = tmp19 < tmp22
    tmp24 = tmp18 & tmp23
    tmp27 = tl.minimum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp29 = tl.minimum(tmp27, tmp28, tl.PropagateNan.ALL)
    tmp31 = tl.minimum(tmp29, tmp30, tl.PropagateNan.ALL)
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = -tmp34
    tmp36 = tl.full([1], 1e-09, tl.float64)
    tmp37 = tmp35 - tmp36
    tmp38 = tmp31 >= tmp37
    tmp39 = tl.maximum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp40 = tl.maximum(tmp39, tmp28, tl.PropagateNan.ALL)
    tmp41 = tl.maximum(tmp40, tmp30, tl.PropagateNan.ALL)
    tmp42 = tmp34 + tmp36
    tmp43 = tmp41 <= tmp42
    tmp44 = tmp38 & tmp43
    tmp45 = tmp24 & tmp44
    tl.store(in_out_ptr0 + (x2), tmp45, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/nl/cnle5mezaggkkbil6ctc4bue6d2vnbej2yjolazl5hf6pb72nmaq.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll, p_edge, getitem_35, roll_1, q_edge, expand_1, edges, getitem_36, neg_18, axes, getitem_37], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
# Source node to ATen node mapping:
#   add_7 => add_7
#   axes => cat_17, unsqueeze_74, unsqueeze_75
#   cavity_half => clamp_min_3
#   edges => cat_16
#   expand_1 => expand_1
#   gap => view_2
#   getitem_35 => unsqueeze_73
#   getitem_36 => select
#   getitem_37 => select_1
#   half => div_2
#   neg_18 => neg_18
#   neg_9 => neg_9
#   p_edge => sub_14
#   q_edge => sub_15
#   roll => add_19, fmod, index, iota_1
#   roll_1 => add_20, fmod_1, index_1, iota_2
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %expand_2 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %iota_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_19 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_19, 4), kwargs = {})
#   %index : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_18, [None, None, %fmod]), kwargs = {})
#   %sub_14 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %add_18), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %iota_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_20 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_20, 4), kwargs = {})
#   %index_1 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_73, [None, None, %fmod_1]), kwargs = {})
#   %sub_15 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %unsqueeze_73), kwargs = {})
#   %expand_1 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_15, [16, 8, 4, 2]), kwargs = {})
#   %cat_16 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %expand_1], -2), kwargs = {})
#   %select : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_16, 3, 1), kwargs = {})
#   %neg_18 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select,), kwargs = {})
#   %unsqueeze_74 : Tensor "f64[16, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_18, 3), kwargs = {})
#   %select_1 : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_16, 3, 0), kwargs = {})
#   %unsqueeze_75 : Tensor "f64[16, 8, 8, 1][128, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, 3), kwargs = {})
#   %cat_17 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_74, %unsqueeze_75], -1), kwargs = {})
#   return %cat_17
triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14 = async_compile.triton('triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x4 = xindex // 16
    x3 = xindex // 128
    x5 = xindex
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tl.store(out_ptr0 + (x5), tmp61, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/mp/cmp2ifxirk5laicy4sk5yecidhkic4alhlaympc5d6mu7vbdbvlc.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_35, q], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   add_7 => add_7
#   cavity_half => clamp_min_3
#   gap => view_2
#   getitem_35 => unsqueeze_73
#   half => div_2
#   neg_9 => neg_9
#   q => clone, expand_4
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %expand_4 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_73, [16, 8, 4, 2]), kwargs = {})
#   %clone : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15 = async_compile.triton('triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17408}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 8)
    x2 = xindex // 64
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ce/ccerqa5hkscv6y3c6qiayj5hysrupuksg4dk6btrholokddkavpv.py
# Topologically Sorted Source Nodes: [p, amax, q, amin, sub_16, lt, amax_1, amin_1, sub_17, lt_1, gap_1, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   amax => amax
#   amax_1 => amax_1
#   amin => amin
#   amin_1 => amin_1
#   any_1 => any_1
#   gap_1 => bitwise_or
#   lt => lt
#   lt_1 => lt_1
#   p => view_8
#   q => view_11
#   sub_16 => sub_16
#   sub_17 => sub_17
# Graph fragment:
#   %bmm : Tensor "f64[128, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm]
#   %bmm_1 : Tensor "f64[128, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_8 : Tensor "f64[16, 8, 4, 8][256, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [16, 8, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_8, [-2]), kwargs = {})
#   %view_11 : Tensor "f64[16, 8, 4, 8][256, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [16, 8, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_11, [-2]), kwargs = {})
#   %sub_16 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_16), kwargs = {})
#   %amax_1 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_11, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_8, [-2]), kwargs = {})
#   %sub_17 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_17), kwargs = {})
#   %bitwise_or : Tensor "b8[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_1
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 65536}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/3f/c3fv62onkmqpztnfnphfg457m5m6oyr3evd2k5oyupilwljy3oj3.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, ticks, stack_10, gap, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, ticks_1, amin_29, getitem_439, amax_21, getitem_440, and__550, invert_349, and__551, triton_kernel_wrapper_mutation_6, getitem_441, getitem_442, and__552, invert_350, and__553, triton_kernel_wrapper_mutation_7, and__190, invert_120, and__191, and__162, invert_102, and__163, and__140, invert_88, and__141, and__118, invert_74, and__119, and__96, invert_60, and__97, and__74, invert_46, and__75, and__52, invert_32, and__53, and__30, invert_18, and__31, failed, and__8, invert_4, and__9, invert_5, and__10, getitem_60, le_3, live, invert_6, and__12, and__13, invert_7, and__14, inside, reentry, getitem_62, invalid, invert_11, and__20, invert_12, or__3, working, crossing, getitem_66, hit, or__4, failed_1, invert_19, and__32, getitem_70, le_4, live_1, and__23, getitem_67, invert_13, leaving, invert_16, and__27, and__28, invert_17, and__29, entry, invert_20, and__34, invert_8, and__16, and__17, invert_9, and__18, getitem_64, invert_10, departing_update, invert_3, touching, getitem_68, invert_14, and__25, or__5, invert_15, and__26, departing, and__35, invert_21, and__36, getitem_72, invalid_1, invert_25, and__42, invert_26, or__8, working_1, getitem_76, hit_1, or__9, failed_2, invert_33, and__54, getitem_80, le_5, live_2, and__45, getitem_77, invert_27, leaving_1, invert_30, and__49, and__50, invert_31, and__51, entry_1, invert_34, and__56, invert_22, and__38, and__39, invert_23, and__40, getitem_74, invert_24, departing_update_1, getitem_78, invert_28, and__47, or__10, invert_29, and__48, departing_1, and__57, invert_35, and__58, getitem_82, invalid_2, invert_39, and__64, invert_40, or__13, working_2, getitem_86, hit_2, or__14, failed_3, invert_47, and__76, getitem_90, le_6, live_3, and__67, getitem_87, invert_41, leaving_2, invert_44, and__71, and__72, invert_45, and__73, entry_2, invert_48, and__78, invert_36, and__60, and__61, invert_37, and__62, getitem_84, invert_38, departing_update_2, getitem_88, invert_42, and__69, or__15, invert_43, and__70, departing_2, and__79, invert_49, and__80, getitem_92, invalid_3, invert_53, and__86, invert_54, or__18, working_3, getitem_96, hit_3, or__19, failed_4, invert_61, and__98, getitem_100, le_7, live_4, and__89, getitem_97, invert_55, leaving_3, invert_58, and__93, and__94, invert_59, and__95, entry_3, invert_62, and__100, invert_50, and__82, and__83, invert_51, and__84, getitem_94, invert_52, departing_update_3, getitem_98, invert_56, and__91, or__20, invert_57, and__92, departing_3, and__101, invert_63, and__102, getitem_102, invalid_4, invert_67, and__108, invert_68, or__23, working_4, getitem_106, hit_4, or__24, failed_5, invert_75, and__120, getitem_110, le_8, live_5, and__111, getitem_107, invert_69, leaving_4, invert_72, and__115, and__116, invert_73, and__117, entry_4, invert_76, and__122, invert_64, and__104, and__105, invert_65, and__106, getitem_104, invert_66, departing_update_4, getitem_108, invert_70, and__113, or__25, invert_71, and__114, departing_4, and__123, invert_77, and__124, getitem_112, invalid_5, invert_81, and__130, invert_82, or__28, working_5, getitem_116, hit_5, or__29, failed_6, invert_89, and__142, getitem_120, le_9, live_6, and__133, getitem_117, invert_83, leaving_5, invert_86, and__137, and__138, invert_87, and__139, entry_5, invert_90, and__144, invert_78, and__126, and__127, invert_79, and__128, getitem_114, invert_80, departing_update_5, getitem_118, invert_84, and__135, or__30, invert_85, and__136, departing_5, and__145, invert_91, and__146, getitem_122, invalid_6, invert_95, and__152, invert_96, or__33, working_6, getitem_126, hit_6, or__34, failed_7, invert_103, and__164, getitem_130, le_10, live_7, and__155, getitem_127, invert_97, leaving_6, invert_100, and__159, and__160, invert_101, and__161, entry_6, invert_104, and__166, invert_92, and__148, and__149, invert_93, and__150, getitem_124, invert_94, departing_update_6, getitem_128, invert_98, and__157, or__35, invert_99, and__158, departing_6, and__167, invert_105, and__168, getitem_132, invalid_7, invert_109, and__174, invert_110, or__38, working_7, getitem_136, hit_7, or__39, failed_8, invert_121, and__192, getitem_189, le_13, live_8, and__177, getitem_137, invert_111, leaving_7, invert_114, and__181, and__182, invert_115, and__183, entry_7, invert_106, and__170, and__171, invert_107, and__172, getitem_134, invert_108, departing_update_7, getitem_138, invert_112, and__179, or__40, invert_113, and__180, departing_7], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.remainder, aten.arange, aten.view, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.amin, aten.amax, aten.bitwise_and, aten.bitwise_not, aten.zeros_like, aten.select, aten.le, aten.squeeze, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   abs_2 => abs_2
#   add => add
#   add_10 => add_10
#   add_5 => add_5
#   add_6 => add_6
#   add_7 => add_7
#   amax_21 => amax_21
#   amin_29 => amin_29
#   and__10 => bitwise_and_12
#   and__100 => bitwise_and_102
#   and__101 => bitwise_and_103
#   and__102 => bitwise_and_104
#   and__104 => bitwise_and_106
#   and__105 => bitwise_and_107
#   and__106 => bitwise_and_108
#   and__108 => bitwise_and_110
#   and__111 => bitwise_and_113
#   and__113 => bitwise_and_115
#   and__114 => bitwise_and_116
#   and__115 => bitwise_and_117
#   and__116 => bitwise_and_118, select_81
#   and__117 => bitwise_and_119
#   and__118 => bitwise_and_120
#   and__119 => bitwise_and_121
#   and__12 => bitwise_and_14
#   and__120 => bitwise_and_122
#   and__122 => bitwise_and_124
#   and__123 => bitwise_and_125
#   and__124 => bitwise_and_126
#   and__126 => bitwise_and_128
#   and__127 => bitwise_and_129
#   and__128 => bitwise_and_130
#   and__13 => bitwise_and_15
#   and__130 => bitwise_and_132
#   and__133 => bitwise_and_135
#   and__135 => bitwise_and_137
#   and__136 => bitwise_and_138
#   and__137 => bitwise_and_139
#   and__138 => bitwise_and_140, select_95
#   and__139 => bitwise_and_141
#   and__14 => bitwise_and_16
#   and__140 => bitwise_and_142
#   and__141 => bitwise_and_143
#   and__142 => bitwise_and_144
#   and__144 => bitwise_and_146
#   and__145 => bitwise_and_147
#   and__146 => bitwise_and_148
#   and__148 => bitwise_and_150
#   and__149 => bitwise_and_151
#   and__150 => bitwise_and_152
#   and__152 => bitwise_and_154
#   and__155 => bitwise_and_157
#   and__157 => bitwise_and_159
#   and__158 => bitwise_and_160
#   and__159 => bitwise_and_161
#   and__16 => bitwise_and_18
#   and__160 => bitwise_and_162, select_109
#   and__161 => bitwise_and_163
#   and__162 => bitwise_and_164
#   and__163 => bitwise_and_165
#   and__164 => bitwise_and_166
#   and__166 => bitwise_and_168
#   and__167 => bitwise_and_169
#   and__168 => bitwise_and_170
#   and__17 => bitwise_and_19
#   and__170 => bitwise_and_172
#   and__171 => bitwise_and_173
#   and__172 => bitwise_and_174
#   and__174 => bitwise_and_176
#   and__177 => bitwise_and_179
#   and__179 => bitwise_and_181
#   and__18 => bitwise_and_20
#   and__180 => bitwise_and_182
#   and__181 => bitwise_and_183
#   and__182 => bitwise_and_184, select_123
#   and__183 => bitwise_and_185
#   and__190 => bitwise_and_194
#   and__191 => bitwise_and_195
#   and__192 => bitwise_and_196
#   and__20 => bitwise_and_22
#   and__23 => bitwise_and_25
#   and__25 => bitwise_and_27
#   and__26 => bitwise_and_28
#   and__27 => bitwise_and_29
#   and__28 => bitwise_and_30, select_25
#   and__29 => bitwise_and_31
#   and__30 => bitwise_and_32
#   and__31 => bitwise_and_33
#   and__32 => bitwise_and_34
#   and__34 => bitwise_and_36
#   and__35 => bitwise_and_37
#   and__36 => bitwise_and_38
#   and__38 => bitwise_and_40
#   and__39 => bitwise_and_41
#   and__40 => bitwise_and_42
#   and__42 => bitwise_and_44
#   and__45 => bitwise_and_47
#   and__47 => bitwise_and_49
#   and__48 => bitwise_and_50
#   and__49 => bitwise_and_51
#   and__50 => bitwise_and_52, select_39
#   and__51 => bitwise_and_53
#   and__52 => bitwise_and_54
#   and__53 => bitwise_and_55
#   and__54 => bitwise_and_56
#   and__550 => bitwise_and_558
#   and__551 => bitwise_and_559
#   and__552 => bitwise_and_560
#   and__553 => bitwise_and_561
#   and__56 => bitwise_and_58
#   and__57 => bitwise_and_59
#   and__58 => bitwise_and_60
#   and__60 => bitwise_and_62
#   and__61 => bitwise_and_63
#   and__62 => bitwise_and_64
#   and__64 => bitwise_and_66
#   and__67 => bitwise_and_69
#   and__69 => bitwise_and_71
#   and__70 => bitwise_and_72
#   and__71 => bitwise_and_73
#   and__72 => bitwise_and_74, select_53
#   and__73 => bitwise_and_75
#   and__74 => bitwise_and_76
#   and__75 => bitwise_and_77
#   and__76 => bitwise_and_78
#   and__78 => bitwise_and_80
#   and__79 => bitwise_and_81
#   and__8 => bitwise_and_10
#   and__80 => bitwise_and_82
#   and__82 => bitwise_and_84
#   and__83 => bitwise_and_85
#   and__84 => bitwise_and_86
#   and__86 => bitwise_and_88
#   and__89 => bitwise_and_91
#   and__9 => bitwise_and_11
#   and__91 => bitwise_and_93
#   and__92 => bitwise_and_94
#   and__93 => bitwise_and_95
#   and__94 => bitwise_and_96, select_67
#   and__95 => bitwise_and_97
#   and__96 => bitwise_and_98
#   and__97 => bitwise_and_99
#   and__98 => bitwise_and_100
#   cavity_half => clamp_min_3
#   cos => cos
#   crossing => any_2
#   departing => bitwise_or_7
#   departing_1 => bitwise_or_13
#   departing_2 => bitwise_or_19
#   departing_3 => bitwise_or_25
#   departing_4 => bitwise_or_31
#   departing_5 => bitwise_or_37
#   departing_6 => bitwise_or_43
#   departing_7 => bitwise_or_49
#   departing_update => bitwise_and_21
#   departing_update_1 => bitwise_and_43
#   departing_update_2 => bitwise_and_65
#   departing_update_3 => bitwise_and_87
#   departing_update_4 => bitwise_and_109
#   departing_update_5 => bitwise_and_131
#   departing_update_6 => bitwise_and_153
#   departing_update_7 => bitwise_and_175
#   dy => sub_1
#   entry => bitwise_or_8
#   entry_1 => bitwise_or_14
#   entry_2 => bitwise_or_20
#   entry_3 => bitwise_or_26
#   entry_4 => bitwise_or_32
#   entry_5 => bitwise_or_38
#   entry_6 => bitwise_or_44
#   entry_7 => bitwise_or_50
#   failed => full_default_1
#   failed_1 => bitwise_or_5
#   failed_2 => bitwise_or_11
#   failed_3 => bitwise_or_17
#   failed_4 => bitwise_or_23
#   failed_5 => bitwise_or_29
#   failed_6 => bitwise_or_35
#   failed_7 => bitwise_or_41
#   failed_8 => bitwise_or_47
#   gap => view_2
#   getitem_10 => unsqueeze_35, unsqueeze_36
#   getitem_100 => select_68
#   getitem_102 => select_71
#   getitem_104 => select_74
#   getitem_106 => select_77
#   getitem_107 => select_78
#   getitem_108 => select_79
#   getitem_110 => select_82
#   getitem_112 => select_85
#   getitem_114 => select_88
#   getitem_116 => select_91
#   getitem_117 => select_92
#   getitem_118 => select_93
#   getitem_120 => select_96
#   getitem_122 => select_99
#   getitem_124 => select_102
#   getitem_126 => select_105
#   getitem_127 => select_106
#   getitem_128 => select_107
#   getitem_130 => select_110
#   getitem_132 => select_113
#   getitem_134 => select_116
#   getitem_136 => select_119
#   getitem_137 => select_120
#   getitem_138 => select_121
#   getitem_189 => select_136
#   getitem_439 => unsqueeze_259, unsqueeze_260
#   getitem_440 => unsqueeze_261, unsqueeze_262
#   getitem_441 => unsqueeze_263
#   getitem_442 => unsqueeze_264
#   getitem_60 => select_12
#   getitem_62 => select_15
#   getitem_64 => select_18
#   getitem_66 => select_21
#   getitem_67 => select_22
#   getitem_68 => select_23
#   getitem_70 => select_26
#   getitem_72 => select_29
#   getitem_74 => select_32
#   getitem_76 => select_35
#   getitem_77 => select_36
#   getitem_78 => select_37
#   getitem_80 => select_40
#   getitem_82 => select_43
#   getitem_84 => select_46
#   getitem_86 => select_49
#   getitem_87 => select_50
#   getitem_88 => select_51
#   getitem_9 => unsqueeze_33, unsqueeze_34
#   getitem_90 => select_54
#   getitem_92 => select_57
#   getitem_94 => select_60
#   getitem_96 => select_63
#   getitem_97 => select_64
#   getitem_98 => select_65
#   half => div_2
#   high => cat_7, view_1
#   hit => bitwise_and_24
#   hit_1 => bitwise_and_46
#   hit_2 => bitwise_and_68
#   hit_3 => bitwise_and_90
#   hit_4 => bitwise_and_112
#   hit_5 => bitwise_and_134
#   hit_6 => bitwise_and_156
#   hit_7 => bitwise_and_178
#   inside => bitwise_not
#   invalid => bitwise_and_17
#   invalid_1 => bitwise_and_39
#   invalid_2 => bitwise_and_61
#   invalid_3 => bitwise_and_83
#   invalid_4 => bitwise_and_105
#   invalid_5 => bitwise_and_127
#   invalid_6 => bitwise_and_149
#   invalid_7 => bitwise_and_171
#   invert_10 => bitwise_not_10
#   invert_100 => bitwise_not_100
#   invert_101 => bitwise_not_101
#   invert_102 => bitwise_not_102
#   invert_103 => bitwise_not_103
#   invert_104 => bitwise_not_104
#   invert_105 => bitwise_not_105, select_112
#   invert_106 => bitwise_not_106
#   invert_107 => bitwise_not_107, select_115
#   invert_108 => bitwise_not_108
#   invert_109 => bitwise_not_109
#   invert_11 => bitwise_not_11
#   invert_110 => bitwise_not_110
#   invert_111 => bitwise_not_111
#   invert_112 => bitwise_not_112
#   invert_113 => bitwise_not_113
#   invert_114 => bitwise_not_114
#   invert_115 => bitwise_not_115
#   invert_12 => bitwise_not_12
#   invert_120 => bitwise_not_120
#   invert_121 => bitwise_not_121
#   invert_13 => bitwise_not_13
#   invert_14 => bitwise_not_14
#   invert_15 => bitwise_not_15
#   invert_16 => bitwise_not_16
#   invert_17 => bitwise_not_17
#   invert_18 => bitwise_not_18
#   invert_19 => bitwise_not_19
#   invert_20 => bitwise_not_20
#   invert_21 => bitwise_not_21, select_28
#   invert_22 => bitwise_not_22
#   invert_23 => bitwise_not_23, select_31
#   invert_24 => bitwise_not_24
#   invert_25 => bitwise_not_25
#   invert_26 => bitwise_not_26
#   invert_27 => bitwise_not_27
#   invert_28 => bitwise_not_28
#   invert_29 => bitwise_not_29
#   invert_3 => bitwise_not_3
#   invert_30 => bitwise_not_30
#   invert_31 => bitwise_not_31
#   invert_32 => bitwise_not_32
#   invert_33 => bitwise_not_33
#   invert_34 => bitwise_not_34
#   invert_349 => bitwise_not_349
#   invert_35 => bitwise_not_35, select_42
#   invert_350 => bitwise_not_350
#   invert_36 => bitwise_not_36
#   invert_37 => bitwise_not_37, select_45
#   invert_38 => bitwise_not_38
#   invert_39 => bitwise_not_39
#   invert_4 => bitwise_not_4
#   invert_40 => bitwise_not_40
#   invert_41 => bitwise_not_41
#   invert_42 => bitwise_not_42
#   invert_43 => bitwise_not_43
#   invert_44 => bitwise_not_44
#   invert_45 => bitwise_not_45
#   invert_46 => bitwise_not_46
#   invert_47 => bitwise_not_47
#   invert_48 => bitwise_not_48
#   invert_49 => bitwise_not_49, select_56
#   invert_5 => full_default_8
#   invert_50 => bitwise_not_50
#   invert_51 => bitwise_not_51, select_59
#   invert_52 => bitwise_not_52
#   invert_53 => bitwise_not_53
#   invert_54 => bitwise_not_54
#   invert_55 => bitwise_not_55
#   invert_56 => bitwise_not_56
#   invert_57 => bitwise_not_57
#   invert_58 => bitwise_not_58
#   invert_59 => bitwise_not_59
#   invert_6 => bitwise_not_6
#   invert_60 => bitwise_not_60
#   invert_61 => bitwise_not_61
#   invert_62 => bitwise_not_62
#   invert_63 => bitwise_not_63, select_70
#   invert_64 => bitwise_not_64
#   invert_65 => bitwise_not_65, select_73
#   invert_66 => bitwise_not_66
#   invert_67 => bitwise_not_67
#   invert_68 => bitwise_not_68
#   invert_69 => bitwise_not_69
#   invert_7 => bitwise_not_7, select_14
#   invert_70 => bitwise_not_70
#   invert_71 => bitwise_not_71
#   invert_72 => bitwise_not_72
#   invert_73 => bitwise_not_73
#   invert_74 => bitwise_not_74
#   invert_75 => bitwise_not_75
#   invert_76 => bitwise_not_76
#   invert_77 => bitwise_not_77, select_84
#   invert_78 => bitwise_not_78
#   invert_79 => bitwise_not_79, select_87
#   invert_8 => bitwise_not_8
#   invert_80 => bitwise_not_80
#   invert_81 => bitwise_not_81
#   invert_82 => bitwise_not_82
#   invert_83 => bitwise_not_83
#   invert_84 => bitwise_not_84
#   invert_85 => bitwise_not_85
#   invert_86 => bitwise_not_86
#   invert_87 => bitwise_not_87
#   invert_88 => bitwise_not_88
#   invert_89 => bitwise_not_89
#   invert_9 => bitwise_not_9, select_17
#   invert_90 => bitwise_not_90
#   invert_91 => bitwise_not_91, select_98
#   invert_92 => bitwise_not_92
#   invert_93 => bitwise_not_93, select_101
#   invert_94 => bitwise_not_94
#   invert_95 => bitwise_not_95
#   invert_96 => bitwise_not_96
#   invert_97 => bitwise_not_97
#   invert_98 => bitwise_not_98
#   invert_99 => bitwise_not_99
#   le_10 => le_10
#   le_13 => le_13
#   le_3 => le_3
#   le_4 => le_4
#   le_5 => le_5
#   le_6 => le_6
#   le_7 => le_7
#   le_8 => le_8
#   le_9 => le_9
#   leaving => bitwise_and_26
#   leaving_1 => bitwise_and_48
#   leaving_2 => bitwise_and_70
#   leaving_3 => bitwise_and_92
#   leaving_4 => bitwise_and_114
#   leaving_5 => bitwise_and_136
#   leaving_6 => bitwise_and_158
#   leaving_7 => bitwise_and_180
#   live => bitwise_and_13
#   live_1 => bitwise_and_35
#   live_2 => bitwise_and_57
#   live_3 => bitwise_and_79
#   live_4 => bitwise_and_101
#   live_5 => bitwise_and_123
#   live_6 => bitwise_and_145
#   live_7 => bitwise_and_167
#   live_8 => bitwise_and_197
#   low => cat_3, view
#   mul_3 => mul_3
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   neg_9 => neg_9
#   or__10 => bitwise_or_12
#   or__13 => bitwise_or_15, select_48
#   or__14 => bitwise_or_16
#   or__15 => bitwise_or_18
#   or__18 => bitwise_or_21, select_62
#   or__19 => bitwise_or_22
#   or__20 => bitwise_or_24
#   or__23 => bitwise_or_27, select_76
#   or__24 => bitwise_or_28
#   or__25 => bitwise_or_30
#   or__28 => bitwise_or_33, select_90
#   or__29 => bitwise_or_34
#   or__3 => bitwise_or_3, select_20
#   or__30 => bitwise_or_36
#   or__33 => bitwise_or_39, select_104
#   or__34 => bitwise_or_40
#   or__35 => bitwise_or_42
#   or__38 => bitwise_or_45, select_118
#   or__39 => bitwise_or_46
#   or__4 => bitwise_or_4
#   or__40 => bitwise_or_48
#   or__5 => bitwise_or_6
#   or__8 => bitwise_or_9, select_34
#   or__9 => bitwise_or_10
#   padded_high => sub_10
#   padded_low => add_9
#   reentry => bitwise_or_1, squeeze_1
#   remainder => remainder
#   sag => mul_4
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub => sub
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sub_8 => sub_8
#   sub_9 => sub_9
#   ticks => iota
#   ticks_1 => iota_7
#   tip => full_2
#   touching => any_4
#   triton_kernel_wrapper_mutation_6 => triton_kernel_wrapper_mutation_1
#   triton_kernel_wrapper_mutation_7 => triton_kernel_wrapper_mutation
#   truediv_3 => div_3
#   unbind => unbind
#   unbind_1 => unbind_1
#   working => bitwise_and_23
#   working_1 => bitwise_and_45
#   working_2 => bitwise_and_67
#   working_3 => bitwise_and_89
#   working_4 => bitwise_and_111
#   working_5 => bitwise_and_133
#   working_6 => bitwise_and_155
#   working_7 => bitwise_and_177
# Graph fragment:
#   %arg5_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %arg9_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %any_1 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=any_1]
#   %arg10_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bitwise_and_5 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_5]
#   %buf18 : Tensor  = PlaceHolder[target=buf18]
#   %bitwise_and_17 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_17]
#   %bitwise_and_23 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_23]
#   %buf23 : Tensor  = PlaceHolder[target=buf23]
#   %bitwise_and_26 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_26]
#   %bitwise_or_5 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_5]
#   %bitwise_and_21 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_21]
#   %any_3 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_3]
#   %bitwise_and_35 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_35]
#   %bitwise_or_8 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_8]
#   %bitwise_or_7 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_7]
#   %bitwise_and_46 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_46]
#   %bitwise_and_49 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_49]
#   %bitwise_or_11 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_11]
#   %bitwise_and_57 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_57]
#   %bitwise_or_14 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_14]
#   %bitwise_or_13 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_13]
#   %bitwise_and_68 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_68]
#   %bitwise_and_71 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_71]
#   %bitwise_or_17 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_17]
#   %bitwise_and_79 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_79]
#   %bitwise_or_20 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_20]
#   %bitwise_or_19 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_19]
#   %bitwise_and_90 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_90]
#   %bitwise_and_93 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_93]
#   %bitwise_or_23 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_23]
#   %bitwise_and_101 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_101]
#   %bitwise_or_26 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_26]
#   %bitwise_or_25 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_25]
#   %bitwise_and_112 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_112]
#   %bitwise_and_115 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_115]
#   %bitwise_or_29 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_29]
#   %bitwise_and_123 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_123]
#   %bitwise_or_32 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_32]
#   %bitwise_or_31 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_31]
#   %bitwise_and_134 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_134]
#   %bitwise_and_137 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_137]
#   %bitwise_or_35 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_35]
#   %bitwise_and_145 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_145]
#   %bitwise_or_38 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_38]
#   %bitwise_or_37 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_37]
#   %bitwise_and_156 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_156]
#   %bitwise_and_159 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_159]
#   %bitwise_or_41 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_41]
#   %bitwise_and_167 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_167]
#   %bitwise_or_44 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_44]
#   %bitwise_or_43 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_43]
#   %bitwise_and_178 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_178]
#   %bitwise_and_181 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_181]
#   %bitwise_or_47 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_47]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %full_default_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [16, 3, 2]), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[16, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [16, 3, 2]), kwargs = {})
#   %sub : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[16][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %iota : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 1, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %abs_2 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min, 2), kwargs = {})
#   %div_3 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_2, %mul_3), kwargs = {})
#   %cos : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%div_3,), kwargs = {})
#   %sub_8 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos), kwargs = {})
#   %mul_4 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.0282842712474619), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_33, 2), kwargs = {})
#   %sub_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %unsqueeze_34), kwargs = {})
#   %add_9 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_9, 1e-09), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_35, 2), kwargs = {})
#   %add_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %unsqueeze_36), kwargs = {})
#   %sub_10 : Tensor "f64[16, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, 1e-09), kwargs = {})
#   %iota_7 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 9, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %amin_29 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_259 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_29, 1), kwargs = {})
#   %unsqueeze_260 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_259, 2), kwargs = {})
#   %amax_21 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_261 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_21, 1), kwargs = {})
#   %unsqueeze_262 : Tensor "f64[16, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_261, 2), kwargs = {})
#   %bitwise_and_558 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_349 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_559 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_558, %bitwise_not_349), kwargs = {})
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 8, grid: [(128, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_51, AXES: %cat_53, LOW: %unsqueeze_260, HIGH: %unsqueeze_262, ACTIVE: %bitwise_and_559, OUT: %empty_6}, launch_kwargs: (enable_fp_fusion,)})
#   %unsqueeze_263 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %unsqueeze_264 : Tensor "f64[16, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %bitwise_and_560 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_350 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_561 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_560, %bitwise_not_350), kwargs = {})
#   %triton_kernel_wrapper_mutation : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 2, constant_args_idx: 9, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {HULL: %cat_51, AXES: %cat_53, LOW: %unsqueeze_263, HIGH: %unsqueeze_264, ACTIVE: %bitwise_and_561, OUT: %empty_7}, launch_kwargs: (enable_fp_fusion,)})
#   %bitwise_and_194 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_120 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_195 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_194, %bitwise_not_120), kwargs = {})
#   %bitwise_and_164 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_102 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_165 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_164, %bitwise_not_102), kwargs = {})
#   %bitwise_and_142 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_88 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_143 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_142, %bitwise_not_88), kwargs = {})
#   %bitwise_and_120 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_74 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_121 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_120, %bitwise_not_74), kwargs = {})
#   %bitwise_and_98 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_60 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_99 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_98, %bitwise_not_60), kwargs = {})
#   %bitwise_and_76 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_46 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_77 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_76, %bitwise_not_46), kwargs = {})
#   %bitwise_and_54 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_32 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_55 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_54, %bitwise_not_32), kwargs = {})
#   %bitwise_and_32 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_18 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_33 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_32, %bitwise_not_18), kwargs = {})
#   %full_default_1 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16], False), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %bitwise_and_10 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_4 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_11 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_10, %bitwise_not_4), kwargs = {})
#   %full_default_8 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %bitwise_and_12 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_11, %full_default_8), kwargs = {})
#   %select_12 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 0), kwargs = {})
#   %le_3 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_12, %clamp_min), kwargs = {})
#   %bitwise_and_13 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_12, %le_3), kwargs = {})
#   %bitwise_not_6 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg9_1,), kwargs = {})
#   %bitwise_and_14 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %bitwise_not_6), kwargs = {})
#   %bitwise_and_15 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_14, %arg10_1), kwargs = {})
#   %select_14 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_not_7 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_14,), kwargs = {})
#   %bitwise_and_16 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_15, %bitwise_not_7), kwargs = {})
#   %bitwise_not : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_1,), kwargs = {})
#   %squeeze_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%empty, -1), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not, %squeeze_1), kwargs = {})
#   %select_15 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 0), kwargs = {})
#   %bitwise_and_17 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_16, %select_15), kwargs = {})
#   %bitwise_not_11 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg9_1,), kwargs = {})
#   %bitwise_and_22 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %bitwise_not_11), kwargs = {})
#   %bitwise_not_12 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg10_1,), kwargs = {})
#   %select_20 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_or_3 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_12, %select_20), kwargs = {})
#   %bitwise_and_23 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_22, %bitwise_or_3), kwargs = {})
#   %any_2 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%empty_1, -1), kwargs = {})
#   %select_21 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 0), kwargs = {})
#   %bitwise_and_24 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_23, %select_21), kwargs = {})
#   %bitwise_or_4 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_17, %bitwise_and_24), kwargs = {})
#   %bitwise_or_5 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%full_default_1, %bitwise_or_4), kwargs = {})
#   %bitwise_not_19 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_5,), kwargs = {})
#   %bitwise_and_34 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_33, %bitwise_not_19), kwargs = {})
#   %select_26 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 1), kwargs = {})
#   %le_4 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_26, %clamp_min), kwargs = {})
#   %bitwise_and_35 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_34, %le_4), kwargs = {})
#   %bitwise_and_25 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %arg9_1), kwargs = {})
#   %select_22 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 0), kwargs = {})
#   %bitwise_not_13 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_22,), kwargs = {})
#   %bitwise_and_26 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_25, %bitwise_not_13), kwargs = {})
#   %bitwise_not_16 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_26,), kwargs = {})
#   %bitwise_and_29 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg9_1, %bitwise_not_16), kwargs = {})
#   %select_25 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_and_30 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_23, %select_25), kwargs = {})
#   %bitwise_not_17 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_24,), kwargs = {})
#   %bitwise_and_31 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_30, %bitwise_not_17), kwargs = {})
#   %bitwise_or_8 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_29, %bitwise_and_31), kwargs = {})
#   %bitwise_not_20 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_8,), kwargs = {})
#   %bitwise_and_36 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_35, %bitwise_not_20), kwargs = {})
#   %bitwise_not_8 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg9_1,), kwargs = {})
#   %bitwise_and_18 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %bitwise_not_8), kwargs = {})
#   %bitwise_and_19 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_18, %arg10_1), kwargs = {})
#   %select_17 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_not_9 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_17,), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_19, %bitwise_not_9), kwargs = {})
#   %select_18 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 0), kwargs = {})
#   %bitwise_not_10 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_18,), kwargs = {})
#   %bitwise_and_21 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_20, %bitwise_not_10), kwargs = {})
#   %bitwise_not_3 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_3,), kwargs = {})
#   %any_4 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_3, -1), kwargs = {})
#   %select_23 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 0), kwargs = {})
#   %bitwise_not_14 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_23,), kwargs = {})
#   %bitwise_and_27 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_21, %bitwise_not_14), kwargs = {})
#   %bitwise_or_6 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_23, %bitwise_and_27), kwargs = {})
#   %bitwise_not_15 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_6,), kwargs = {})
#   %bitwise_and_28 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %bitwise_not_15), kwargs = {})
#   %bitwise_or_7 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_28, %bitwise_and_26), kwargs = {})
#   %bitwise_and_37 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_36, %bitwise_or_7), kwargs = {})
#   %select_28 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_not_21 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_28,), kwargs = {})
#   %bitwise_and_38 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_37, %bitwise_not_21), kwargs = {})
#   %select_29 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 1), kwargs = {})
#   %bitwise_and_39 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_38, %select_29), kwargs = {})
#   %bitwise_not_25 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_8,), kwargs = {})
#   %bitwise_and_44 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_35, %bitwise_not_25), kwargs = {})
#   %bitwise_not_26 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_7,), kwargs = {})
#   %select_34 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_or_9 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_26, %select_34), kwargs = {})
#   %bitwise_and_45 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_44, %bitwise_or_9), kwargs = {})
#   %select_35 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 1), kwargs = {})
#   %bitwise_and_46 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_45, %select_35), kwargs = {})
#   %bitwise_or_10 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_39, %bitwise_and_46), kwargs = {})
#   %bitwise_or_11 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_5, %bitwise_or_10), kwargs = {})
#   %bitwise_not_33 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_11,), kwargs = {})
#   %bitwise_and_56 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_55, %bitwise_not_33), kwargs = {})
#   %select_40 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 2), kwargs = {})
#   %le_5 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_40, %clamp_min), kwargs = {})
#   %bitwise_and_57 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_56, %le_5), kwargs = {})
#   %bitwise_and_47 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_35, %bitwise_or_8), kwargs = {})
#   %select_36 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 1), kwargs = {})
#   %bitwise_not_27 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_36,), kwargs = {})
#   %bitwise_and_48 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_47, %bitwise_not_27), kwargs = {})
#   %bitwise_not_30 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_48,), kwargs = {})
#   %bitwise_and_51 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_8, %bitwise_not_30), kwargs = {})
#   %select_39 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_and_52 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_45, %select_39), kwargs = {})
#   %bitwise_not_31 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_46,), kwargs = {})
#   %bitwise_and_53 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_52, %bitwise_not_31), kwargs = {})
#   %bitwise_or_14 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_51, %bitwise_and_53), kwargs = {})
#   %bitwise_not_34 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_14,), kwargs = {})
#   %bitwise_and_58 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_57, %bitwise_not_34), kwargs = {})
#   %bitwise_not_22 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_8,), kwargs = {})
#   %bitwise_and_40 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_35, %bitwise_not_22), kwargs = {})
#   %bitwise_and_41 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_40, %bitwise_or_7), kwargs = {})
#   %select_31 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_not_23 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_31,), kwargs = {})
#   %bitwise_and_42 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_41, %bitwise_not_23), kwargs = {})
#   %select_32 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 1), kwargs = {})
#   %bitwise_not_24 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_32,), kwargs = {})
#   %bitwise_and_43 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_42, %bitwise_not_24), kwargs = {})
#   %select_37 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 1), kwargs = {})
#   %bitwise_not_28 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_37,), kwargs = {})
#   %bitwise_and_49 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_43, %bitwise_not_28), kwargs = {})
#   %bitwise_or_12 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_45, %bitwise_and_49), kwargs = {})
#   %bitwise_not_29 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_12,), kwargs = {})
#   %bitwise_and_50 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_7, %bitwise_not_29), kwargs = {})
#   %bitwise_or_13 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_50, %bitwise_and_48), kwargs = {})
#   %bitwise_and_59 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_58, %bitwise_or_13), kwargs = {})
#   %select_42 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_not_35 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_42,), kwargs = {})
#   %bitwise_and_60 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_59, %bitwise_not_35), kwargs = {})
#   %select_43 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 2), kwargs = {})
#   %bitwise_and_61 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_60, %select_43), kwargs = {})
#   %bitwise_not_39 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_14,), kwargs = {})
#   %bitwise_and_66 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_57, %bitwise_not_39), kwargs = {})
#   %bitwise_not_40 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_13,), kwargs = {})
#   %select_48 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_or_15 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_40, %select_48), kwargs = {})
#   %bitwise_and_67 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_66, %bitwise_or_15), kwargs = {})
#   %select_49 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 2), kwargs = {})
#   %bitwise_and_68 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_67, %select_49), kwargs = {})
#   %bitwise_or_16 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_61, %bitwise_and_68), kwargs = {})
#   %bitwise_or_17 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_11, %bitwise_or_16), kwargs = {})
#   %bitwise_not_47 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_17,), kwargs = {})
#   %bitwise_and_78 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_77, %bitwise_not_47), kwargs = {})
#   %select_54 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 3), kwargs = {})
#   %le_6 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_54, %clamp_min), kwargs = {})
#   %bitwise_and_79 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_78, %le_6), kwargs = {})
#   %bitwise_and_69 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_57, %bitwise_or_14), kwargs = {})
#   %select_50 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 2), kwargs = {})
#   %bitwise_not_41 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_50,), kwargs = {})
#   %bitwise_and_70 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_69, %bitwise_not_41), kwargs = {})
#   %bitwise_not_44 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_70,), kwargs = {})
#   %bitwise_and_73 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_14, %bitwise_not_44), kwargs = {})
#   %select_53 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_and_74 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_67, %select_53), kwargs = {})
#   %bitwise_not_45 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_68,), kwargs = {})
#   %bitwise_and_75 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_74, %bitwise_not_45), kwargs = {})
#   %bitwise_or_20 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_73, %bitwise_and_75), kwargs = {})
#   %bitwise_not_48 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_20,), kwargs = {})
#   %bitwise_and_80 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_79, %bitwise_not_48), kwargs = {})
#   %bitwise_not_36 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_14,), kwargs = {})
#   %bitwise_and_62 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_57, %bitwise_not_36), kwargs = {})
#   %bitwise_and_63 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_62, %bitwise_or_13), kwargs = {})
#   %select_45 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_not_37 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_45,), kwargs = {})
#   %bitwise_and_64 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_63, %bitwise_not_37), kwargs = {})
#   %select_46 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 2), kwargs = {})
#   %bitwise_not_38 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_46,), kwargs = {})
#   %bitwise_and_65 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_64, %bitwise_not_38), kwargs = {})
#   %select_51 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 2), kwargs = {})
#   %bitwise_not_42 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_51,), kwargs = {})
#   %bitwise_and_71 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_65, %bitwise_not_42), kwargs = {})
#   %bitwise_or_18 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_67, %bitwise_and_71), kwargs = {})
#   %bitwise_not_43 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_18,), kwargs = {})
#   %bitwise_and_72 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_13, %bitwise_not_43), kwargs = {})
#   %bitwise_or_19 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_72, %bitwise_and_70), kwargs = {})
#   %bitwise_and_81 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_80, %bitwise_or_19), kwargs = {})
#   %select_56 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_not_49 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_56,), kwargs = {})
#   %bitwise_and_82 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_81, %bitwise_not_49), kwargs = {})
#   %select_57 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 3), kwargs = {})
#   %bitwise_and_83 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %select_57), kwargs = {})
#   %bitwise_not_53 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_20,), kwargs = {})
#   %bitwise_and_88 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_79, %bitwise_not_53), kwargs = {})
#   %bitwise_not_54 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_19,), kwargs = {})
#   %select_62 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_or_21 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_54, %select_62), kwargs = {})
#   %bitwise_and_89 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_88, %bitwise_or_21), kwargs = {})
#   %select_63 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 3), kwargs = {})
#   %bitwise_and_90 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_89, %select_63), kwargs = {})
#   %bitwise_or_22 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_83, %bitwise_and_90), kwargs = {})
#   %bitwise_or_23 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_17, %bitwise_or_22), kwargs = {})
#   %bitwise_not_61 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_23,), kwargs = {})
#   %bitwise_and_100 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_99, %bitwise_not_61), kwargs = {})
#   %select_68 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 4), kwargs = {})
#   %le_7 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_68, %clamp_min), kwargs = {})
#   %bitwise_and_101 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_100, %le_7), kwargs = {})
#   %bitwise_and_91 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_79, %bitwise_or_20), kwargs = {})
#   %select_64 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 3), kwargs = {})
#   %bitwise_not_55 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_64,), kwargs = {})
#   %bitwise_and_92 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_91, %bitwise_not_55), kwargs = {})
#   %bitwise_not_58 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_92,), kwargs = {})
#   %bitwise_and_95 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_20, %bitwise_not_58), kwargs = {})
#   %select_67 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_and_96 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_89, %select_67), kwargs = {})
#   %bitwise_not_59 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_90,), kwargs = {})
#   %bitwise_and_97 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_96, %bitwise_not_59), kwargs = {})
#   %bitwise_or_26 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_95, %bitwise_and_97), kwargs = {})
#   %bitwise_not_62 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_26,), kwargs = {})
#   %bitwise_and_102 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_101, %bitwise_not_62), kwargs = {})
#   %bitwise_not_50 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_20,), kwargs = {})
#   %bitwise_and_84 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_79, %bitwise_not_50), kwargs = {})
#   %bitwise_and_85 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_84, %bitwise_or_19), kwargs = {})
#   %select_59 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_not_51 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_59,), kwargs = {})
#   %bitwise_and_86 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_85, %bitwise_not_51), kwargs = {})
#   %select_60 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 3), kwargs = {})
#   %bitwise_not_52 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_60,), kwargs = {})
#   %bitwise_and_87 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_86, %bitwise_not_52), kwargs = {})
#   %select_65 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 3), kwargs = {})
#   %bitwise_not_56 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_65,), kwargs = {})
#   %bitwise_and_93 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_87, %bitwise_not_56), kwargs = {})
#   %bitwise_or_24 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_89, %bitwise_and_93), kwargs = {})
#   %bitwise_not_57 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_24,), kwargs = {})
#   %bitwise_and_94 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_19, %bitwise_not_57), kwargs = {})
#   %bitwise_or_25 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_94, %bitwise_and_92), kwargs = {})
#   %bitwise_and_103 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_102, %bitwise_or_25), kwargs = {})
#   %select_70 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_not_63 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_70,), kwargs = {})
#   %bitwise_and_104 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_103, %bitwise_not_63), kwargs = {})
#   %select_71 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 4), kwargs = {})
#   %bitwise_and_105 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_104, %select_71), kwargs = {})
#   %bitwise_not_67 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_26,), kwargs = {})
#   %bitwise_and_110 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_101, %bitwise_not_67), kwargs = {})
#   %bitwise_not_68 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_25,), kwargs = {})
#   %select_76 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_or_27 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_68, %select_76), kwargs = {})
#   %bitwise_and_111 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_110, %bitwise_or_27), kwargs = {})
#   %select_77 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 4), kwargs = {})
#   %bitwise_and_112 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_111, %select_77), kwargs = {})
#   %bitwise_or_28 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_105, %bitwise_and_112), kwargs = {})
#   %bitwise_or_29 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_23, %bitwise_or_28), kwargs = {})
#   %bitwise_not_75 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_29,), kwargs = {})
#   %bitwise_and_122 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_121, %bitwise_not_75), kwargs = {})
#   %select_82 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 5), kwargs = {})
#   %le_8 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_82, %clamp_min), kwargs = {})
#   %bitwise_and_123 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_122, %le_8), kwargs = {})
#   %bitwise_and_113 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_101, %bitwise_or_26), kwargs = {})
#   %select_78 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 4), kwargs = {})
#   %bitwise_not_69 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_78,), kwargs = {})
#   %bitwise_and_114 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_113, %bitwise_not_69), kwargs = {})
#   %bitwise_not_72 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_114,), kwargs = {})
#   %bitwise_and_117 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_26, %bitwise_not_72), kwargs = {})
#   %select_81 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_and_118 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_111, %select_81), kwargs = {})
#   %bitwise_not_73 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_112,), kwargs = {})
#   %bitwise_and_119 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_118, %bitwise_not_73), kwargs = {})
#   %bitwise_or_32 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_117, %bitwise_and_119), kwargs = {})
#   %bitwise_not_76 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_32,), kwargs = {})
#   %bitwise_and_124 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_123, %bitwise_not_76), kwargs = {})
#   %bitwise_not_64 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_26,), kwargs = {})
#   %bitwise_and_106 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_101, %bitwise_not_64), kwargs = {})
#   %bitwise_and_107 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_106, %bitwise_or_25), kwargs = {})
#   %select_73 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_not_65 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_73,), kwargs = {})
#   %bitwise_and_108 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_107, %bitwise_not_65), kwargs = {})
#   %select_74 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 4), kwargs = {})
#   %bitwise_not_66 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_74,), kwargs = {})
#   %bitwise_and_109 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_108, %bitwise_not_66), kwargs = {})
#   %select_79 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 4), kwargs = {})
#   %bitwise_not_70 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_79,), kwargs = {})
#   %bitwise_and_115 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_109, %bitwise_not_70), kwargs = {})
#   %bitwise_or_30 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_111, %bitwise_and_115), kwargs = {})
#   %bitwise_not_71 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_30,), kwargs = {})
#   %bitwise_and_116 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_25, %bitwise_not_71), kwargs = {})
#   %bitwise_or_31 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_116, %bitwise_and_114), kwargs = {})
#   %bitwise_and_125 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_124, %bitwise_or_31), kwargs = {})
#   %select_84 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_not_77 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_84,), kwargs = {})
#   %bitwise_and_126 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_125, %bitwise_not_77), kwargs = {})
#   %select_85 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 5), kwargs = {})
#   %bitwise_and_127 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_126, %select_85), kwargs = {})
#   %bitwise_not_81 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_32,), kwargs = {})
#   %bitwise_and_132 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_123, %bitwise_not_81), kwargs = {})
#   %bitwise_not_82 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_31,), kwargs = {})
#   %select_90 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_or_33 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_82, %select_90), kwargs = {})
#   %bitwise_and_133 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_132, %bitwise_or_33), kwargs = {})
#   %select_91 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 5), kwargs = {})
#   %bitwise_and_134 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_133, %select_91), kwargs = {})
#   %bitwise_or_34 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_127, %bitwise_and_134), kwargs = {})
#   %bitwise_or_35 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_29, %bitwise_or_34), kwargs = {})
#   %bitwise_not_89 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_35,), kwargs = {})
#   %bitwise_and_144 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_143, %bitwise_not_89), kwargs = {})
#   %select_96 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 6), kwargs = {})
#   %le_9 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_96, %clamp_min), kwargs = {})
#   %bitwise_and_145 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_144, %le_9), kwargs = {})
#   %bitwise_and_135 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_123, %bitwise_or_32), kwargs = {})
#   %select_92 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 5), kwargs = {})
#   %bitwise_not_83 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_92,), kwargs = {})
#   %bitwise_and_136 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_135, %bitwise_not_83), kwargs = {})
#   %bitwise_not_86 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_136,), kwargs = {})
#   %bitwise_and_139 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_32, %bitwise_not_86), kwargs = {})
#   %select_95 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_and_140 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_133, %select_95), kwargs = {})
#   %bitwise_not_87 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_134,), kwargs = {})
#   %bitwise_and_141 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_140, %bitwise_not_87), kwargs = {})
#   %bitwise_or_38 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_139, %bitwise_and_141), kwargs = {})
#   %bitwise_not_90 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_38,), kwargs = {})
#   %bitwise_and_146 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_145, %bitwise_not_90), kwargs = {})
#   %bitwise_not_78 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_32,), kwargs = {})
#   %bitwise_and_128 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_123, %bitwise_not_78), kwargs = {})
#   %bitwise_and_129 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_128, %bitwise_or_31), kwargs = {})
#   %select_87 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_not_79 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_87,), kwargs = {})
#   %bitwise_and_130 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_129, %bitwise_not_79), kwargs = {})
#   %select_88 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 5), kwargs = {})
#   %bitwise_not_80 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_88,), kwargs = {})
#   %bitwise_and_131 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_130, %bitwise_not_80), kwargs = {})
#   %select_93 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 5), kwargs = {})
#   %bitwise_not_84 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_93,), kwargs = {})
#   %bitwise_and_137 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_131, %bitwise_not_84), kwargs = {})
#   %bitwise_or_36 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_133, %bitwise_and_137), kwargs = {})
#   %bitwise_not_85 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_36,), kwargs = {})
#   %bitwise_and_138 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_31, %bitwise_not_85), kwargs = {})
#   %bitwise_or_37 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_138, %bitwise_and_136), kwargs = {})
#   %bitwise_and_147 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_146, %bitwise_or_37), kwargs = {})
#   %select_98 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_not_91 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_98,), kwargs = {})
#   %bitwise_and_148 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_147, %bitwise_not_91), kwargs = {})
#   %select_99 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 6), kwargs = {})
#   %bitwise_and_149 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_148, %select_99), kwargs = {})
#   %bitwise_not_95 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_38,), kwargs = {})
#   %bitwise_and_154 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_145, %bitwise_not_95), kwargs = {})
#   %bitwise_not_96 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_37,), kwargs = {})
#   %select_104 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_or_39 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_96, %select_104), kwargs = {})
#   %bitwise_and_155 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_154, %bitwise_or_39), kwargs = {})
#   %select_105 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 6), kwargs = {})
#   %bitwise_and_156 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_155, %select_105), kwargs = {})
#   %bitwise_or_40 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_149, %bitwise_and_156), kwargs = {})
#   %bitwise_or_41 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_35, %bitwise_or_40), kwargs = {})
#   %bitwise_not_103 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_41,), kwargs = {})
#   %bitwise_and_166 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_165, %bitwise_not_103), kwargs = {})
#   %select_110 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota, 0, 7), kwargs = {})
#   %le_10 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_110, %clamp_min), kwargs = {})
#   %bitwise_and_167 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_166, %le_10), kwargs = {})
#   %bitwise_and_157 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_145, %bitwise_or_38), kwargs = {})
#   %select_106 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 6), kwargs = {})
#   %bitwise_not_97 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_106,), kwargs = {})
#   %bitwise_and_158 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_157, %bitwise_not_97), kwargs = {})
#   %bitwise_not_100 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_158,), kwargs = {})
#   %bitwise_and_161 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_38, %bitwise_not_100), kwargs = {})
#   %select_109 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_and_162 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_155, %select_109), kwargs = {})
#   %bitwise_not_101 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_156,), kwargs = {})
#   %bitwise_and_163 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_162, %bitwise_not_101), kwargs = {})
#   %bitwise_or_44 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_161, %bitwise_and_163), kwargs = {})
#   %bitwise_not_104 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_44,), kwargs = {})
#   %bitwise_and_168 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_167, %bitwise_not_104), kwargs = {})
#   %bitwise_not_92 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_38,), kwargs = {})
#   %bitwise_and_150 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_145, %bitwise_not_92), kwargs = {})
#   %bitwise_and_151 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_150, %bitwise_or_37), kwargs = {})
#   %select_101 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_not_93 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_101,), kwargs = {})
#   %bitwise_and_152 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_151, %bitwise_not_93), kwargs = {})
#   %select_102 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 6), kwargs = {})
#   %bitwise_not_94 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_102,), kwargs = {})
#   %bitwise_and_153 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_152, %bitwise_not_94), kwargs = {})
#   %select_107 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 6), kwargs = {})
#   %bitwise_not_98 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_107,), kwargs = {})
#   %bitwise_and_159 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_153, %bitwise_not_98), kwargs = {})
#   %bitwise_or_42 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_155, %bitwise_and_159), kwargs = {})
#   %bitwise_not_99 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_42,), kwargs = {})
#   %bitwise_and_160 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_37, %bitwise_not_99), kwargs = {})
#   %bitwise_or_43 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_160, %bitwise_and_158), kwargs = {})
#   %bitwise_and_169 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_168, %bitwise_or_43), kwargs = {})
#   %select_112 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_not_105 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_112,), kwargs = {})
#   %bitwise_and_170 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_169, %bitwise_not_105), kwargs = {})
#   %select_113 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 7), kwargs = {})
#   %bitwise_and_171 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_170, %select_113), kwargs = {})
#   %bitwise_not_109 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_44,), kwargs = {})
#   %bitwise_and_176 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_167, %bitwise_not_109), kwargs = {})
#   %bitwise_not_110 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_43,), kwargs = {})
#   %select_118 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_or_45 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_110, %select_118), kwargs = {})
#   %bitwise_and_177 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_176, %bitwise_or_45), kwargs = {})
#   %select_119 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_2, 1, 7), kwargs = {})
#   %bitwise_and_178 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_177, %select_119), kwargs = {})
#   %bitwise_or_46 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_171, %bitwise_and_178), kwargs = {})
#   %bitwise_or_47 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_41, %bitwise_or_46), kwargs = {})
#   %bitwise_not_121 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_47,), kwargs = {})
#   %bitwise_and_196 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_195, %bitwise_not_121), kwargs = {})
#   %select_136 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 0), kwargs = {})
#   %le_13 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_136, %clamp_min), kwargs = {})
#   %bitwise_and_197 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_196, %le_13), kwargs = {})
#   %bitwise_and_179 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_167, %bitwise_or_44), kwargs = {})
#   %select_120 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 7), kwargs = {})
#   %bitwise_not_111 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_120,), kwargs = {})
#   %bitwise_and_180 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_179, %bitwise_not_111), kwargs = {})
#   %bitwise_not_114 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_180,), kwargs = {})
#   %bitwise_and_183 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_44, %bitwise_not_114), kwargs = {})
#   %select_123 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_and_184 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_177, %select_123), kwargs = {})
#   %bitwise_not_115 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_178,), kwargs = {})
#   %bitwise_and_185 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_184, %bitwise_not_115), kwargs = {})
#   %bitwise_or_50 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_183, %bitwise_and_185), kwargs = {})
#   %bitwise_not_106 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_44,), kwargs = {})
#   %bitwise_and_172 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_167, %bitwise_not_106), kwargs = {})
#   %bitwise_and_173 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_172, %bitwise_or_43), kwargs = {})
#   %select_115 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_not_107 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_115,), kwargs = {})
#   %bitwise_and_174 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_173, %bitwise_not_107), kwargs = {})
#   %select_116 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_1, 1, 7), kwargs = {})
#   %bitwise_not_108 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_116,), kwargs = {})
#   %bitwise_and_175 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_174, %bitwise_not_108), kwargs = {})
#   %select_121 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 7), kwargs = {})
#   %bitwise_not_112 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_121,), kwargs = {})
#   %bitwise_and_181 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_175, %bitwise_not_112), kwargs = {})
#   %bitwise_or_48 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_177, %bitwise_and_181), kwargs = {})
#   %bitwise_not_113 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_48,), kwargs = {})
#   %bitwise_and_182 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_43, %bitwise_not_113), kwargs = {})
#   %bitwise_or_49 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_182, %bitwise_and_180), kwargs = {})
#   return %buf71,%buf76,%bitwise_and_26,%bitwise_and_17,%bitwise_and_21,%bitwise_and_23,%bitwise_or_5,%bitwise_or_8,%bitwise_and_35,%bitwise_or_7,%bitwise_and_46,%bitwise_or_11,%bitwise_or_14,%bitwise_and_49,%bitwise_or_13,%bitwise_and_57,%bitwise_and_68,%bitwise_or_17,%bitwise_or_20,%bitwise_and_71,%bitwise_or_19,%bitwise_and_79,%bitwise_and_90,%bitwise_or_23,%bitwise_or_26,%bitwise_and_93,%bitwise_or_25,%bitwise_and_101,%bitwise_and_112,%bitwise_or_29,%bitwise_or_32,%bitwise_and_115,%bitwise_or_31,%bitwise_and_123,%bitwise_and_134,%bitwise_or_35,%bitwise_or_38,%bitwise_and_137,%bitwise_or_37,%bitwise_and_145,%bitwise_and_156,%bitwise_or_41,%bitwise_or_44,%bitwise_and_159,%bitwise_or_43,%bitwise_and_167,%bitwise_and_178,%bitwise_or_47,%bitwise_or_50,%bitwise_and_181,%bitwise_or_49,%bitwise_and_197
triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17 = async_compile.triton('triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'out_ptr25': '*i1', 'out_ptr26': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 78, 'num_store': 6, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 400}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr0, out_ptr1, out_ptr25, out_ptr26, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp8 = tl.load(in_ptr3 + (x0), xmask)
    tmp12 = tl.load(in_ptr4 + (x0), xmask).to(tl.int1)
    tmp14 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr6 + (x0), xmask).to(tl.int1)
    tmp22 = tl.load(in_ptr7 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr8 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp33 = tl.load(in_ptr9 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp36 = tl.load(in_ptr9 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp40 = tl.load(in_ptr9 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp59 = tl.load(in_ptr10 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr10 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp68 = tl.load(in_ptr10 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp82 = tl.load(in_ptr7 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp85 = tl.load(in_ptr9 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr9 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp92 = tl.load(in_ptr9 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp100 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp102 = tl.load(in_ptr8 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr10 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp122 = tl.load(in_ptr10 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp127 = tl.load(in_ptr10 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr7 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp149 = tl.load(in_ptr9 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr9 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp156 = tl.load(in_ptr9 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp164 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr8 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr10 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp186 = tl.load(in_ptr10 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp191 = tl.load(in_ptr10 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp210 = tl.load(in_ptr7 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp213 = tl.load(in_ptr9 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr9 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp220 = tl.load(in_ptr9 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp228 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp230 = tl.load(in_ptr8 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr10 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp250 = tl.load(in_ptr10 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp255 = tl.load(in_ptr10 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp274 = tl.load(in_ptr7 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp277 = tl.load(in_ptr9 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr9 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp284 = tl.load(in_ptr9 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp292 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp294 = tl.load(in_ptr8 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr10 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp314 = tl.load(in_ptr10 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp319 = tl.load(in_ptr10 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp338 = tl.load(in_ptr7 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp341 = tl.load(in_ptr9 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr9 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp348 = tl.load(in_ptr9 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp356 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp358 = tl.load(in_ptr8 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr10 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp378 = tl.load(in_ptr10 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp383 = tl.load(in_ptr10 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp402 = tl.load(in_ptr7 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp405 = tl.load(in_ptr9 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr9 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp412 = tl.load(in_ptr9 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp420 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp422 = tl.load(in_ptr8 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr10 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp442 = tl.load(in_ptr10 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp447 = tl.load(in_ptr10 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp466 = tl.load(in_ptr7 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp469 = tl.load(in_ptr9 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr9 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp476 = tl.load(in_ptr9 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp484 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp486 = tl.load(in_ptr8 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp502 = tl.load(in_ptr10 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp506 = tl.load(in_ptr10 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp511 = tl.load(in_ptr10 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp0 & tmp1
    tmp4 = tmp3 == 0
    tmp5 = tmp2 & tmp4
    tmp6 = tl.full([1], True, tl.int1)
    tmp7 = tmp5 & tmp6
    tmp9 = tl.full([1], 1.0, tl.float64)
    tmp10 = tmp9 <= tmp8
    tmp11 = tmp7 & tmp10
    tmp13 = tmp11 & tmp12
    tmp15 = tmp14 == 0
    tmp16 = tmp15 == 0
    tmp17 = tmp13 & tmp16
    tmp18 = tmp12 == 0
    tmp19 = tmp11 & tmp18
    tmp21 = tmp19 & tmp20
    tmp23 = tmp22 == 0
    tmp24 = tmp21 & tmp23
    tmp26 = tmp15 | tmp25
    tmp27 = tmp24 & tmp26
    tmp28 = tmp26 == 0
    tmp29 = tmp24 & tmp28
    tmp30 = tmp20 == 0
    tmp31 = tmp30 | tmp22
    tmp32 = tmp19 & tmp31
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp37 = tmp36.to(tl.int64)
    tmp38 = (tmp37 != 0)
    tmp39 = tmp35 | tmp38
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp39 | tmp42
    tmp44 = tmp32 & tmp43
    tmp45 = tmp27 | tmp44
    tmp46 = tl.full([1], False, tl.int1)
    tmp47 = tmp46 | tmp45
    tmp48 = tmp17 == 0
    tmp49 = tmp12 & tmp48
    tmp50 = tmp32 & tmp22
    tmp51 = tmp44 == 0
    tmp52 = tmp50 & tmp51
    tmp53 = tmp49 | tmp52
    tmp54 = tmp47 == 0
    tmp55 = tmp5 & tmp54
    tmp56 = tl.full([1], 2.0, tl.float64)
    tmp57 = tmp56 <= tmp8
    tmp58 = tmp55 & tmp57
    tmp60 = tmp59 == 0
    tmp61 = tmp60.to(tl.int64)
    tmp62 = (tmp61 != 0)
    tmp64 = tmp63 == 0
    tmp65 = tmp64.to(tl.int64)
    tmp66 = (tmp65 != 0)
    tmp67 = tmp62 | tmp66
    tmp69 = tmp68 == 0
    tmp70 = tmp69.to(tl.int64)
    tmp71 = (tmp70 != 0)
    tmp72 = tmp67 | tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp29 & tmp73
    tmp75 = tmp32 | tmp74
    tmp76 = tmp75 == 0
    tmp77 = tmp20 & tmp76
    tmp78 = tmp77 | tmp17
    tmp79 = tmp53 == 0
    tmp80 = tmp58 & tmp79
    tmp81 = tmp78 == 0
    tmp83 = tmp81 | tmp82
    tmp84 = tmp80 & tmp83
    tmp86 = tmp85.to(tl.int64)
    tmp87 = (tmp86 != 0)
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp91 | tmp94
    tmp96 = tmp84 & tmp95
    tmp97 = tmp80 & tmp78
    tmp98 = tmp82 == 0
    tmp99 = tmp97 & tmp98
    tmp101 = tmp100 == 0
    tmp103 = tmp101 | tmp102
    tmp104 = tmp99 & tmp103
    tmp105 = tmp104 | tmp96
    tmp106 = tmp47 | tmp105
    tmp107 = tmp58 & tmp53
    tmp108 = tmp101 == 0
    tmp109 = tmp107 & tmp108
    tmp110 = tmp109 == 0
    tmp111 = tmp53 & tmp110
    tmp112 = tmp84 & tmp82
    tmp113 = tmp96 == 0
    tmp114 = tmp112 & tmp113
    tmp115 = tmp111 | tmp114
    tmp116 = tmp103 == 0
    tmp117 = tmp99 & tmp116
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp123 = tmp122 == 0
    tmp124 = tmp123.to(tl.int64)
    tmp125 = (tmp124 != 0)
    tmp126 = tmp121 | tmp125
    tmp128 = tmp127 == 0
    tmp129 = tmp128.to(tl.int64)
    tmp130 = (tmp129 != 0)
    tmp131 = tmp126 | tmp130
    tmp132 = tmp131 == 0
    tmp133 = tmp117 & tmp132
    tmp134 = tmp84 | tmp133
    tmp135 = tmp134 == 0
    tmp136 = tmp78 & tmp135
    tmp137 = tmp136 | tmp109
    tmp138 = tmp106 == 0
    tmp139 = tmp5 & tmp138
    tmp140 = tl.full([1], 3.0, tl.float64)
    tmp141 = tmp140 <= tmp8
    tmp142 = tmp139 & tmp141
    tmp143 = tmp115 == 0
    tmp144 = tmp142 & tmp143
    tmp145 = tmp137 == 0
    tmp147 = tmp145 | tmp146
    tmp148 = tmp144 & tmp147
    tmp150 = tmp149.to(tl.int64)
    tmp151 = (tmp150 != 0)
    tmp153 = tmp152.to(tl.int64)
    tmp154 = (tmp153 != 0)
    tmp155 = tmp151 | tmp154
    tmp157 = tmp156.to(tl.int64)
    tmp158 = (tmp157 != 0)
    tmp159 = tmp155 | tmp158
    tmp160 = tmp148 & tmp159
    tmp161 = tmp144 & tmp137
    tmp162 = tmp146 == 0
    tmp163 = tmp161 & tmp162
    tmp165 = tmp164 == 0
    tmp167 = tmp165 | tmp166
    tmp168 = tmp163 & tmp167
    tmp169 = tmp168 | tmp160
    tmp170 = tmp106 | tmp169
    tmp171 = tmp142 & tmp115
    tmp172 = tmp165 == 0
    tmp173 = tmp171 & tmp172
    tmp174 = tmp173 == 0
    tmp175 = tmp115 & tmp174
    tmp176 = tmp148 & tmp146
    tmp177 = tmp160 == 0
    tmp178 = tmp176 & tmp177
    tmp179 = tmp175 | tmp178
    tmp180 = tmp167 == 0
    tmp181 = tmp163 & tmp180
    tmp183 = tmp182 == 0
    tmp184 = tmp183.to(tl.int64)
    tmp185 = (tmp184 != 0)
    tmp187 = tmp186 == 0
    tmp188 = tmp187.to(tl.int64)
    tmp189 = (tmp188 != 0)
    tmp190 = tmp185 | tmp189
    tmp192 = tmp191 == 0
    tmp193 = tmp192.to(tl.int64)
    tmp194 = (tmp193 != 0)
    tmp195 = tmp190 | tmp194
    tmp196 = tmp195 == 0
    tmp197 = tmp181 & tmp196
    tmp198 = tmp148 | tmp197
    tmp199 = tmp198 == 0
    tmp200 = tmp137 & tmp199
    tmp201 = tmp200 | tmp173
    tmp202 = tmp170 == 0
    tmp203 = tmp5 & tmp202
    tmp204 = tl.full([1], 4.0, tl.float64)
    tmp205 = tmp204 <= tmp8
    tmp206 = tmp203 & tmp205
    tmp207 = tmp179 == 0
    tmp208 = tmp206 & tmp207
    tmp209 = tmp201 == 0
    tmp211 = tmp209 | tmp210
    tmp212 = tmp208 & tmp211
    tmp214 = tmp213.to(tl.int64)
    tmp215 = (tmp214 != 0)
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp221 = tmp220.to(tl.int64)
    tmp222 = (tmp221 != 0)
    tmp223 = tmp219 | tmp222
    tmp224 = tmp212 & tmp223
    tmp225 = tmp208 & tmp201
    tmp226 = tmp210 == 0
    tmp227 = tmp225 & tmp226
    tmp229 = tmp228 == 0
    tmp231 = tmp229 | tmp230
    tmp232 = tmp227 & tmp231
    tmp233 = tmp232 | tmp224
    tmp234 = tmp170 | tmp233
    tmp235 = tmp206 & tmp179
    tmp236 = tmp229 == 0
    tmp237 = tmp235 & tmp236
    tmp238 = tmp237 == 0
    tmp239 = tmp179 & tmp238
    tmp240 = tmp212 & tmp210
    tmp241 = tmp224 == 0
    tmp242 = tmp240 & tmp241
    tmp243 = tmp239 | tmp242
    tmp244 = tmp231 == 0
    tmp245 = tmp227 & tmp244
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp251 = tmp250 == 0
    tmp252 = tmp251.to(tl.int64)
    tmp253 = (tmp252 != 0)
    tmp254 = tmp249 | tmp253
    tmp256 = tmp255 == 0
    tmp257 = tmp256.to(tl.int64)
    tmp258 = (tmp257 != 0)
    tmp259 = tmp254 | tmp258
    tmp260 = tmp259 == 0
    tmp261 = tmp245 & tmp260
    tmp262 = tmp212 | tmp261
    tmp263 = tmp262 == 0
    tmp264 = tmp201 & tmp263
    tmp265 = tmp264 | tmp237
    tmp266 = tmp234 == 0
    tmp267 = tmp5 & tmp266
    tmp268 = tl.full([1], 5.0, tl.float64)
    tmp269 = tmp268 <= tmp8
    tmp270 = tmp267 & tmp269
    tmp271 = tmp243 == 0
    tmp272 = tmp270 & tmp271
    tmp273 = tmp265 == 0
    tmp275 = tmp273 | tmp274
    tmp276 = tmp272 & tmp275
    tmp278 = tmp277.to(tl.int64)
    tmp279 = (tmp278 != 0)
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp285 = tmp284.to(tl.int64)
    tmp286 = (tmp285 != 0)
    tmp287 = tmp283 | tmp286
    tmp288 = tmp276 & tmp287
    tmp289 = tmp272 & tmp265
    tmp290 = tmp274 == 0
    tmp291 = tmp289 & tmp290
    tmp293 = tmp292 == 0
    tmp295 = tmp293 | tmp294
    tmp296 = tmp291 & tmp295
    tmp297 = tmp296 | tmp288
    tmp298 = tmp234 | tmp297
    tmp299 = tmp270 & tmp243
    tmp300 = tmp293 == 0
    tmp301 = tmp299 & tmp300
    tmp302 = tmp301 == 0
    tmp303 = tmp243 & tmp302
    tmp304 = tmp276 & tmp274
    tmp305 = tmp288 == 0
    tmp306 = tmp304 & tmp305
    tmp307 = tmp303 | tmp306
    tmp308 = tmp295 == 0
    tmp309 = tmp291 & tmp308
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp315 = tmp314 == 0
    tmp316 = tmp315.to(tl.int64)
    tmp317 = (tmp316 != 0)
    tmp318 = tmp313 | tmp317
    tmp320 = tmp319 == 0
    tmp321 = tmp320.to(tl.int64)
    tmp322 = (tmp321 != 0)
    tmp323 = tmp318 | tmp322
    tmp324 = tmp323 == 0
    tmp325 = tmp309 & tmp324
    tmp326 = tmp276 | tmp325
    tmp327 = tmp326 == 0
    tmp328 = tmp265 & tmp327
    tmp329 = tmp328 | tmp301
    tmp330 = tmp298 == 0
    tmp331 = tmp5 & tmp330
    tmp332 = tl.full([1], 6.0, tl.float64)
    tmp333 = tmp332 <= tmp8
    tmp334 = tmp331 & tmp333
    tmp335 = tmp307 == 0
    tmp336 = tmp334 & tmp335
    tmp337 = tmp329 == 0
    tmp339 = tmp337 | tmp338
    tmp340 = tmp336 & tmp339
    tmp342 = tmp341.to(tl.int64)
    tmp343 = (tmp342 != 0)
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp349 = tmp348.to(tl.int64)
    tmp350 = (tmp349 != 0)
    tmp351 = tmp347 | tmp350
    tmp352 = tmp340 & tmp351
    tmp353 = tmp336 & tmp329
    tmp354 = tmp338 == 0
    tmp355 = tmp353 & tmp354
    tmp357 = tmp356 == 0
    tmp359 = tmp357 | tmp358
    tmp360 = tmp355 & tmp359
    tmp361 = tmp360 | tmp352
    tmp362 = tmp298 | tmp361
    tmp363 = tmp334 & tmp307
    tmp364 = tmp357 == 0
    tmp365 = tmp363 & tmp364
    tmp366 = tmp365 == 0
    tmp367 = tmp307 & tmp366
    tmp368 = tmp340 & tmp338
    tmp369 = tmp352 == 0
    tmp370 = tmp368 & tmp369
    tmp371 = tmp367 | tmp370
    tmp372 = tmp359 == 0
    tmp373 = tmp355 & tmp372
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp379 = tmp378 == 0
    tmp380 = tmp379.to(tl.int64)
    tmp381 = (tmp380 != 0)
    tmp382 = tmp377 | tmp381
    tmp384 = tmp383 == 0
    tmp385 = tmp384.to(tl.int64)
    tmp386 = (tmp385 != 0)
    tmp387 = tmp382 | tmp386
    tmp388 = tmp387 == 0
    tmp389 = tmp373 & tmp388
    tmp390 = tmp340 | tmp389
    tmp391 = tmp390 == 0
    tmp392 = tmp329 & tmp391
    tmp393 = tmp392 | tmp365
    tmp394 = tmp362 == 0
    tmp395 = tmp5 & tmp394
    tmp396 = tl.full([1], 7.0, tl.float64)
    tmp397 = tmp396 <= tmp8
    tmp398 = tmp395 & tmp397
    tmp399 = tmp371 == 0
    tmp400 = tmp398 & tmp399
    tmp401 = tmp393 == 0
    tmp403 = tmp401 | tmp402
    tmp404 = tmp400 & tmp403
    tmp406 = tmp405.to(tl.int64)
    tmp407 = (tmp406 != 0)
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp413 = tmp412.to(tl.int64)
    tmp414 = (tmp413 != 0)
    tmp415 = tmp411 | tmp414
    tmp416 = tmp404 & tmp415
    tmp417 = tmp400 & tmp393
    tmp418 = tmp402 == 0
    tmp419 = tmp417 & tmp418
    tmp421 = tmp420 == 0
    tmp423 = tmp421 | tmp422
    tmp424 = tmp419 & tmp423
    tmp425 = tmp424 | tmp416
    tmp426 = tmp362 | tmp425
    tmp427 = tmp398 & tmp371
    tmp428 = tmp421 == 0
    tmp429 = tmp427 & tmp428
    tmp430 = tmp429 == 0
    tmp431 = tmp371 & tmp430
    tmp432 = tmp404 & tmp402
    tmp433 = tmp416 == 0
    tmp434 = tmp432 & tmp433
    tmp435 = tmp431 | tmp434
    tmp436 = tmp423 == 0
    tmp437 = tmp419 & tmp436
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp443 = tmp442 == 0
    tmp444 = tmp443.to(tl.int64)
    tmp445 = (tmp444 != 0)
    tmp446 = tmp441 | tmp445
    tmp448 = tmp447 == 0
    tmp449 = tmp448.to(tl.int64)
    tmp450 = (tmp449 != 0)
    tmp451 = tmp446 | tmp450
    tmp452 = tmp451 == 0
    tmp453 = tmp437 & tmp452
    tmp454 = tmp404 | tmp453
    tmp455 = tmp454 == 0
    tmp456 = tmp393 & tmp455
    tmp457 = tmp456 | tmp429
    tmp458 = tmp426 == 0
    tmp459 = tmp5 & tmp458
    tmp460 = tl.full([1], 8.0, tl.float64)
    tmp461 = tmp460 <= tmp8
    tmp462 = tmp459 & tmp461
    tmp463 = tmp435 == 0
    tmp464 = tmp462 & tmp463
    tmp465 = tmp457 == 0
    tmp467 = tmp465 | tmp466
    tmp468 = tmp464 & tmp467
    tmp470 = tmp469.to(tl.int64)
    tmp471 = (tmp470 != 0)
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp477 = tmp476.to(tl.int64)
    tmp478 = (tmp477 != 0)
    tmp479 = tmp475 | tmp478
    tmp480 = tmp468 & tmp479
    tmp481 = tmp464 & tmp457
    tmp482 = tmp466 == 0
    tmp483 = tmp481 & tmp482
    tmp485 = tmp484 == 0
    tmp487 = tmp485 | tmp486
    tmp488 = tmp483 & tmp487
    tmp489 = tmp488 | tmp480
    tmp490 = tmp426 | tmp489
    tmp491 = tmp462 & tmp435
    tmp492 = tmp485 == 0
    tmp493 = tmp491 & tmp492
    tmp494 = tmp493 == 0
    tmp495 = tmp435 & tmp494
    tmp496 = tmp468 & tmp466
    tmp497 = tmp480 == 0
    tmp498 = tmp496 & tmp497
    tmp499 = tmp495 | tmp498
    tmp500 = tmp487 == 0
    tmp501 = tmp483 & tmp500
    tmp503 = tmp502 == 0
    tmp504 = tmp503.to(tl.int64)
    tmp505 = (tmp504 != 0)
    tmp507 = tmp506 == 0
    tmp508 = tmp507.to(tl.int64)
    tmp509 = (tmp508 != 0)
    tmp510 = tmp505 | tmp509
    tmp512 = tmp511 == 0
    tmp513 = tmp512.to(tl.int64)
    tmp514 = (tmp513 != 0)
    tmp515 = tmp510 | tmp514
    tmp516 = tmp515 == 0
    tmp517 = tmp501 & tmp516
    tmp518 = tmp468 | tmp517
    tmp519 = tmp518 == 0
    tmp520 = tmp457 & tmp519
    tmp521 = tmp520 | tmp493
    tmp522 = tmp490 == 0
    tmp523 = tmp5 & tmp522
    tmp524 = tl.full([1], 9.0, tl.float64)
    tmp525 = tmp524 <= tmp8
    tmp526 = tmp523 & tmp525
    tl.store(out_ptr0 + (x0), tmp5, xmask)
    tl.store(out_ptr1 + (x0), tmp5, xmask)
    tl.store(in_out_ptr0 + (x0), tmp490, xmask)
    tl.store(out_ptr25 + (x0), tmp499, xmask)
    tl.store(in_out_ptr8 + (x0), tmp521, xmask)
    tl.store(out_ptr26 + (x0), tmp526, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ny/cnyjmzvq3ajocujdsfa6hdk2xovf2tb2zgb4ishtrl6ngw5gqgdp.py
# Topologically Sorted Source Nodes: [tip, half, getitem_167, amin_10, sub_33, gt_2, getitem_169, amin_11, getitem_170, le_11, front_3, getitem_171, getitem_172, sub_34, lt_7, front_4, getitem_173, amin_12, getitem_174, neg_31, sub_35, ge_1, getitem_175, amax_8, getitem_176, add_28, le_12, and__185, front_5, getitem_296, amin_18, sub_48, gt_3, getitem_298, amin_19, getitem_299, le_21, front_6, getitem_300, getitem_301, sub_49, lt_12, front_7, getitem_302, amin_20, getitem_303, neg_43, sub_50, ge_2, getitem_304, amax_14, getitem_305, add_37, le_22, and__367, front_8], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
# Source node to ATen node mapping:
#   add_28 => add_34
#   add_37 => add_47
#   amax_14 => amax_14
#   amax_8 => amax_8
#   amin_10 => amin_10
#   amin_11 => amin_11
#   amin_12 => amin_12
#   amin_18 => amin_18
#   amin_19 => amin_19
#   amin_20 => amin_20
#   and__185 => bitwise_and_188
#   and__367 => bitwise_and_372
#   front_3 => bitwise_and_186
#   front_4 => bitwise_and_187
#   front_5 => bitwise_and_189
#   front_6 => bitwise_and_370
#   front_7 => bitwise_and_371
#   front_8 => bitwise_and_373
#   ge_1 => ge_1
#   ge_2 => ge_2
#   getitem_167 => select_126
#   getitem_169 => select_127
#   getitem_170 => unsqueeze_135
#   getitem_171 => select_128, unsqueeze_136
#   getitem_172 => select_129, unsqueeze_137
#   getitem_173 => select_130
#   getitem_174 => unsqueeze_138
#   getitem_175 => select_131
#   getitem_176 => unsqueeze_139
#   getitem_296 => select_250
#   getitem_298 => select_251
#   getitem_299 => unsqueeze_193
#   getitem_300 => select_252, unsqueeze_194
#   getitem_301 => select_253, unsqueeze_195
#   getitem_302 => select_254
#   getitem_303 => unsqueeze_196
#   getitem_304 => select_255
#   getitem_305 => unsqueeze_197
#   gt_2 => gt_2
#   gt_3 => gt_3
#   half => div_2
#   le_11 => le_11
#   le_12 => le_12
#   le_21 => le_21
#   le_22 => le_22
#   lt_12 => lt_12
#   lt_7 => lt_7
#   neg_31 => neg_31
#   neg_43 => neg_43
#   sub_33 => full_default_9
#   sub_34 => sub_34
#   sub_35 => sub_35
#   sub_48 => full_default_10
#   sub_49 => sub_49
#   sub_50 => sub_50
#   tip => full_2
# Graph fragment:
#   %add_27 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=add_27]
#   %expand_15 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_15]
#   %arg2_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[16, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %add_40 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=add_40]
#   %expand_28 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_28]
#   %bitwise_and_187 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_187]
#   %arg4_1 : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %bitwise_and_371 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_371]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %select_126 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_27, 3, 0), kwargs = {})
#   %amin_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_126, [-1]), kwargs = {})
#   %full_default_9 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], 0.034999999000000004), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %gt_2 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Tensor](args = (%amin_10, %full_default_9), kwargs = {})
#   %select_127 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_31, 3, 0), kwargs = {})
#   %amin_11 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_127, [-1]), kwargs = {})
#   %unsqueeze_135 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %le_11 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amin_11, %unsqueeze_135), kwargs = {})
#   %bitwise_and_186 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt_2, %le_11), kwargs = {})
#   %unsqueeze_136 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 1), kwargs = {})
#   %select_128 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_136, 2, 0), kwargs = {})
#   %unsqueeze_137 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select_129 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_137, 2, 0), kwargs = {})
#   %sub_34 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_129, 1e-10), kwargs = {})
#   %lt_7 : Tensor "b8[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%select_128, %sub_34), kwargs = {})
#   %bitwise_and_187 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_186, %lt_7), kwargs = {})
#   %select_130 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_31, 3, 1), kwargs = {})
#   %amin_12 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_130, [-1]), kwargs = {})
#   %unsqueeze_138 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %neg_31 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_138,), kwargs = {})
#   %sub_35 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_31, 1e-09), kwargs = {})
#   %ge_1 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%amin_12, %sub_35), kwargs = {})
#   %select_131 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_31, 3, 1), kwargs = {})
#   %amax_8 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%select_131, [-1]), kwargs = {})
#   %unsqueeze_139 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %add_34 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_139, 1e-09), kwargs = {})
#   %le_12 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amax_8, %add_34), kwargs = {})
#   %bitwise_and_188 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_1, %le_12), kwargs = {})
#   %bitwise_and_189 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=32] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_187, %bitwise_and_188), kwargs = {})
#   %select_250 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_40, 3, 0), kwargs = {})
#   %amin_18 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_250, [-1]), kwargs = {})
#   %full_default_10 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], 0.034999999000000004), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %gt_3 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Tensor](args = (%amin_18, %full_default_10), kwargs = {})
#   %select_251 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_44, 3, 0), kwargs = {})
#   %amin_19 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_251, [-1]), kwargs = {})
#   %unsqueeze_193 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %le_21 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amin_19, %unsqueeze_193), kwargs = {})
#   %bitwise_and_370 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt_3, %le_21), kwargs = {})
#   %unsqueeze_194 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 1), kwargs = {})
#   %select_252 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_194, 2, 0), kwargs = {})
#   %unsqueeze_195 : Tensor "f64[16, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select_253 : Tensor "f64[16, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_195, 2, 0), kwargs = {})
#   %sub_49 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_253, 1e-10), kwargs = {})
#   %lt_12 : Tensor "b8[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%select_252, %sub_49), kwargs = {})
#   %bitwise_and_371 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_370, %lt_12), kwargs = {})
#   %select_254 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_44, 3, 1), kwargs = {})
#   %amin_20 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_254, [-1]), kwargs = {})
#   %unsqueeze_196 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %neg_43 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_196,), kwargs = {})
#   %sub_50 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_43, 1e-09), kwargs = {})
#   %ge_2 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%amin_20, %sub_50), kwargs = {})
#   %select_255 : Tensor "f64[16, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_44, 3, 1), kwargs = {})
#   %amax_14 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%select_255, [-1]), kwargs = {})
#   %unsqueeze_197 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %add_47 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_197, 1e-09), kwargs = {})
#   %le_22 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amax_14, %add_47), kwargs = {})
#   %bitwise_and_372 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_2, %le_22), kwargs = {})
#   %bitwise_and_373 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=32] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_371, %bitwise_and_372), kwargs = {})
#   return %bitwise_and_187,%bitwise_and_371,%bitwise_and_189,%bitwise_and_373
triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_18 = async_compile.triton('triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_18', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 27, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 640}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_18(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 8
    tmp0 = tl.load(in_ptr0 + (16*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (16*x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr4 + (16*x2), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr4 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr4 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (16*x2), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr5 + (2 + 16*x2), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr5 + (4 + 16*x2), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr5 + (6 + 16*x2), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr1 + (1 + 16*x2), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr1 + (3 + 16*x2), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr1 + (5 + 16*x2), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr1 + (7 + 16*x2), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp64 = tl.load(in_ptr5 + (1 + 16*x2), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr5 + (3 + 16*x2), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr5 + (5 + 16*x2), xmask, eviction_policy='evict_last')
    tmp69 = tl.load(in_ptr5 + (7 + 16*x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp8 = tmp6 > tmp7
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp13, tmp14, tl.PropagateNan.ALL)
    tmp16 = tl.full([1], 0.035, tl.float64)
    tmp17 = tmp15 <= tmp16
    tmp18 = tmp8 & tmp17
    tmp21 = tl.full([1], 1e-10, tl.float64)
    tmp22 = tmp20 - tmp21
    tmp23 = tmp19 < tmp22
    tmp24 = tmp18 & tmp23
    tmp27 = tl.minimum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp29 = tl.minimum(tmp27, tmp28, tl.PropagateNan.ALL)
    tmp31 = tl.minimum(tmp29, tmp30, tl.PropagateNan.ALL)
    tmp32 = tmp31 > tmp7
    tmp35 = tl.minimum(tmp33, tmp34, tl.PropagateNan.ALL)
    tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
    tmp39 = tl.minimum(tmp37, tmp38, tl.PropagateNan.ALL)
    tmp40 = tmp39 <= tmp16
    tmp41 = tmp32 & tmp40
    tmp42 = tmp41 & tmp23
    tmp45 = tl.minimum(tmp43, tmp44, tl.PropagateNan.ALL)
    tmp47 = tl.minimum(tmp45, tmp46, tl.PropagateNan.ALL)
    tmp49 = tl.minimum(tmp47, tmp48, tl.PropagateNan.ALL)
    tmp51 = tl.full([1], 0.5, tl.float64)
    tmp52 = tmp50 * tmp51
    tmp53 = -tmp52
    tmp54 = tl.full([1], 1e-09, tl.float64)
    tmp55 = tmp53 - tmp54
    tmp56 = tmp49 >= tmp55
    tmp57 = tl.maximum(tmp43, tmp44, tl.PropagateNan.ALL)
    tmp58 = tl.maximum(tmp57, tmp46, tl.PropagateNan.ALL)
    tmp59 = tl.maximum(tmp58, tmp48, tl.PropagateNan.ALL)
    tmp60 = tmp52 + tmp54
    tmp61 = tmp59 <= tmp60
    tmp62 = tmp56 & tmp61
    tmp63 = tmp24 & tmp62
    tmp66 = tl.minimum(tmp64, tmp65, tl.PropagateNan.ALL)
    tmp68 = tl.minimum(tmp66, tmp67, tl.PropagateNan.ALL)
    tmp70 = tl.minimum(tmp68, tmp69, tl.PropagateNan.ALL)
    tmp71 = tmp70 >= tmp55
    tmp72 = tl.maximum(tmp64, tmp65, tl.PropagateNan.ALL)
    tmp73 = tl.maximum(tmp72, tmp67, tl.PropagateNan.ALL)
    tmp74 = tl.maximum(tmp73, tmp69, tl.PropagateNan.ALL)
    tmp75 = tmp74 <= tmp60
    tmp76 = tmp71 & tmp75
    tmp77 = tmp42 & tmp76
    tl.store(in_out_ptr0 + (x2), tmp63, xmask)
    tl.store(in_out_ptr1 + (x2), tmp77, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ht/cht3kdop66u2erklsylocud4yehbn65r6g52anwtzjynmwsmqy2j.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_4, p_edge_2, getitem_164, roll_5, q_edge_2, expand_6, edges_2, getitem_165, neg_30, axes_4, getitem_166, roll_8, p_edge_4, getitem_293, roll_9, q_edge_4, expand_11, edges_4, getitem_294, neg_42, axes_8, getitem_295], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
# Source node to ATen node mapping:
#   add_7 => add_7
#   axes_4 => cat_28, unsqueeze_132, unsqueeze_133
#   axes_8 => cat_39, unsqueeze_190, unsqueeze_191
#   cavity_half => clamp_min_3
#   edges_2 => cat_27
#   edges_4 => cat_38
#   expand_11 => expand_27
#   expand_6 => expand_14
#   gap => view_2
#   getitem_164 => unsqueeze_131
#   getitem_165 => select_124
#   getitem_166 => select_125
#   getitem_293 => unsqueeze_189
#   getitem_294 => select_248
#   getitem_295 => select_249
#   half => div_2
#   neg_30 => neg_30
#   neg_42 => neg_42
#   neg_9 => neg_9
#   p_edge_2 => sub_29
#   p_edge_4 => sub_44
#   q_edge_2 => sub_30
#   q_edge_4 => sub_45
#   roll_4 => add_32, fmod_4, index_6, iota_8
#   roll_5 => add_33, fmod_5, index_7, iota_9
#   roll_8 => add_45, fmod_8, index_12, iota_15
#   roll_9 => add_46, fmod_9, index_13, iota_16
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %expand_15 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_15]
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %expand_28 : Tensor "f64[16, 8, 4, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_28]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %iota_8 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_32 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_8, 1), kwargs = {})
#   %fmod_4 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_32, 4), kwargs = {})
#   %index_6 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_31, [None, None, %fmod_4]), kwargs = {})
#   %sub_29 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_6, %add_31), kwargs = {})
#   %unsqueeze_131 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %iota_9 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_33 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_9, 1), kwargs = {})
#   %fmod_5 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_33, 4), kwargs = {})
#   %index_7 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_131, [None, None, %fmod_5]), kwargs = {})
#   %sub_30 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_7, %unsqueeze_131), kwargs = {})
#   %expand_14 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_30, [16, 8, 4, 2]), kwargs = {})
#   %cat_27 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_13, %expand_14], -2), kwargs = {})
#   %select_124 : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_27, 3, 1), kwargs = {})
#   %neg_30 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_124,), kwargs = {})
#   %unsqueeze_132 : Tensor "f64[16, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_30, 3), kwargs = {})
#   %select_125 : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_27, 3, 0), kwargs = {})
#   %unsqueeze_133 : Tensor "f64[16, 8, 8, 1][128, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_125, 3), kwargs = {})
#   %cat_28 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_132, %unsqueeze_133], -1), kwargs = {})
#   %iota_15 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_45 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_15, 1), kwargs = {})
#   %fmod_8 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_45, 4), kwargs = {})
#   %index_12 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_44, [None, None, %fmod_8]), kwargs = {})
#   %sub_44 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_12, %add_44), kwargs = {})
#   %unsqueeze_189 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %iota_16 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_46 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_16, 1), kwargs = {})
#   %fmod_9 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_46, 4), kwargs = {})
#   %index_13 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_189, [None, None, %fmod_9]), kwargs = {})
#   %sub_45 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_13, %unsqueeze_189), kwargs = {})
#   %expand_27 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_45, [16, 8, 4, 2]), kwargs = {})
#   %cat_38 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_26, %expand_27], -2), kwargs = {})
#   %select_248 : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_38, 3, 1), kwargs = {})
#   %neg_42 : Tensor "f64[16, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_248,), kwargs = {})
#   %unsqueeze_190 : Tensor "f64[16, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_42, 3), kwargs = {})
#   %select_249 : Tensor "f64[16, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_38, 3, 0), kwargs = {})
#   %unsqueeze_191 : Tensor "f64[16, 8, 8, 1][128, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_249, 3), kwargs = {})
#   %cat_39 : Tensor "f64[16, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_190, %unsqueeze_191], -1), kwargs = {})
#   return %cat_28,%cat_39
triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19 = async_compile.triton('triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 65536}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x4 = xindex // 16
    x3 = xindex // 128
    x5 = xindex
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tmp62 = tl.load(in_ptr2 + (1 + 2*(((1 + (x1)) % 4)) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp63 = tl.load(in_ptr2 + (1 + 2*(x1) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tmp62 - tmp63
    tmp65 = tl.full(tmp64.shape, 0.0, tmp64.dtype)
    tmp66 = tl.where(tmp14, tmp64, tmp65)
    tmp67 = tl.where(tmp13, tmp66, tmp28)
    tmp68 = -tmp67
    tmp69 = tl.full(tmp68.shape, 0.0, tmp68.dtype)
    tmp70 = tl.where(tmp6, tmp68, tmp69)
    tmp71 = tl.load(in_ptr2 + (2*(((1 + (x1)) % 4)) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = tl.load(in_ptr2 + (2*(x1) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp73 = tmp71 - tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp43, tmp73, tmp74)
    tmp76 = tl.where(tmp42, tmp75, tmp57)
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp33, tmp76, tmp77)
    tmp79 = tl.where(tmp6, tmp70, tmp78)
    tl.store(out_ptr0 + (x5), tmp61, xmask)
    tl.store(out_ptr1 + (x5), tmp79, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ke/ckeipq4znrz6rrlme73cgpdmhsc6acepyrksryawpe4qbkytnljw.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_164, q_2, getitem_293, q_4], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   add_7 => add_7
#   cavity_half => clamp_min_3
#   gap => view_2
#   getitem_164 => unsqueeze_131
#   getitem_293 => unsqueeze_189
#   half => div_2
#   neg_9 => neg_9
#   q_2 => clone_3, expand_17
#   q_4 => clone_6, expand_30
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([16], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[16][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[16, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[16, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[16, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [16, 4, 2]), kwargs = {})
#   %unsqueeze_131 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %expand_17 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_131, [16, 8, 4, 2]), kwargs = {})
#   %clone_3 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_17,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_189 : Tensor "f64[16, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %expand_30 : Tensor "f64[16, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_189, [16, 8, 4, 2]), kwargs = {})
#   %clone_6 : Tensor "f64[16, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_30,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_3,%clone_6
triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_20 = async_compile.triton('triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 33792}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_20(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 8)
    x2 = xindex // 64
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, xmask)
    tl.store(out_ptr1 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fp/cfp26ibwlxi3ftwepzwsnpt5tl5dfmybggqnqnkbowfa3icrhzfb.py
# Topologically Sorted Source Nodes: [ticks_1, ticks_2, and__372, invert_236, and__373, and__344, invert_218, and__345, and__322, invert_204, and__323, and__300, invert_190, and__301, and__278, invert_176, and__279, and__256, invert_162, and__257, and__234, invert_148, and__235, and__212, invert_134, and__213, invert_122, and__194, and__195, invert_123, and__196, inside_1, reentry_1, getitem_191, invalid_8, invert_127, and__202, invert_128, or__46, working_8, crossing_1, getitem_195, hit_8, or__47, failed_9, invert_135, and__214, getitem_199, le_14, live_9, and__205, getitem_196, invert_129, leaving_8, invert_132, and__209, and__210, invert_133, and__211, entry_8, invert_136, and__216, invert_124, and__198, and__199, invert_125, and__200, getitem_193, invert_126, departing_update_8, invert_119, touching_1, getitem_197, invert_130, and__207, or__48, invert_131, and__208, departing_8, and__217, invert_137, and__218, getitem_201, invalid_9, invert_141, and__224, invert_142, or__51, working_9, getitem_205, hit_9, or__52, failed_10, invert_149, and__236, getitem_209, le_15, live_10, and__227, getitem_206, invert_143, leaving_9, invert_146, and__231, and__232, invert_147, and__233, entry_9, invert_150, and__238, invert_138, and__220, and__221, invert_139, and__222, getitem_203, invert_140, departing_update_9, getitem_207, invert_144, and__229, or__53, invert_145, and__230, departing_9, and__239, invert_151, and__240, getitem_211, invalid_10, invert_155, and__246, invert_156, or__56, working_10, getitem_215, hit_10, or__57, failed_11, invert_163, and__258, getitem_219, le_16, live_11, and__249, getitem_216, invert_157, leaving_10, invert_160, and__253, and__254, invert_161, and__255, entry_10, invert_164, and__260, invert_152, and__242, and__243, invert_153, and__244, getitem_213, invert_154, departing_update_10, getitem_217, invert_158, and__251, or__58, invert_159, and__252, departing_10, and__261, invert_165, and__262, getitem_221, invalid_11, invert_169, and__268, invert_170, or__61, working_11, getitem_225, hit_11, or__62, failed_12, invert_177, and__280, getitem_229, le_17, live_12, and__271, getitem_226, invert_171, leaving_11, invert_174, and__275, and__276, invert_175, and__277, entry_11, invert_178, and__282, invert_166, and__264, and__265, invert_167, and__266, getitem_223, invert_168, departing_update_11, getitem_227, invert_172, and__273, or__63, invert_173, and__274, departing_11, and__283, invert_179, and__284, getitem_231, invalid_12, invert_183, and__290, invert_184, or__66, working_12, getitem_235, hit_12, or__67, failed_13, invert_191, and__302, getitem_239, le_18, live_13, and__293, getitem_236, invert_185, leaving_12, invert_188, and__297, and__298, invert_189, and__299, entry_12, invert_192, and__304, invert_180, and__286, and__287, invert_181, and__288, getitem_233, invert_182, departing_update_12, getitem_237, invert_186, and__295, or__68, invert_187, and__296, departing_12, and__305, invert_193, and__306, getitem_241, invalid_13, invert_197, and__312, invert_198, or__71, working_13, getitem_245, hit_13, or__72, failed_14, invert_205, and__324, getitem_249, le_19, live_14, and__315, getitem_246, invert_199, leaving_13, invert_202, and__319, and__320, invert_203, and__321, entry_13, invert_206, and__326, invert_194, and__308, and__309, invert_195, and__310, getitem_243, invert_196, departing_update_13, getitem_247, invert_200, and__317, or__73, invert_201, and__318, departing_13, and__327, invert_207, and__328, getitem_251, invalid_14, invert_211, and__334, invert_212, or__76, working_14, getitem_255, hit_14, or__77, failed_15, invert_219, and__346, getitem_259, le_20, live_15, and__337, getitem_256, invert_213, leaving_14, invert_216, and__341, and__342, invert_217, and__343, entry_14, invert_220, and__348, invert_208, and__330, and__331, invert_209, and__332, getitem_253, invert_210, departing_update_14, getitem_257, invert_214, and__339, or__78, invert_215, and__340, departing_14, and__349, invert_221, and__350, getitem_261, invalid_15, invert_225, and__356, invert_226, or__81, working_15, getitem_265, hit_15, or__82, failed_16, invert_237, and__374, getitem_318, le_23, live_16, and__359, getitem_266, invert_227, leaving_15, invert_230, and__363, and__364, invert_231, and__365, entry_15, invert_222, and__352, and__353, invert_223, and__354, getitem_263, invert_224, departing_update_15, getitem_267, invert_228, and__361, or__83, invert_229, and__362, departing_15], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__194 => bitwise_and_198
#   and__195 => bitwise_and_199
#   and__196 => bitwise_and_200
#   and__198 => bitwise_and_202
#   and__199 => bitwise_and_203
#   and__200 => bitwise_and_204
#   and__202 => bitwise_and_206
#   and__205 => bitwise_and_209
#   and__207 => bitwise_and_211
#   and__208 => bitwise_and_212
#   and__209 => bitwise_and_213
#   and__210 => bitwise_and_214, select_149
#   and__211 => bitwise_and_215
#   and__212 => bitwise_and_216
#   and__213 => bitwise_and_217
#   and__214 => bitwise_and_218
#   and__216 => bitwise_and_220
#   and__217 => bitwise_and_221
#   and__218 => bitwise_and_222
#   and__220 => bitwise_and_224
#   and__221 => bitwise_and_225
#   and__222 => bitwise_and_226
#   and__224 => bitwise_and_228
#   and__227 => bitwise_and_231
#   and__229 => bitwise_and_233
#   and__230 => bitwise_and_234
#   and__231 => bitwise_and_235
#   and__232 => bitwise_and_236, select_163
#   and__233 => bitwise_and_237
#   and__234 => bitwise_and_238
#   and__235 => bitwise_and_239
#   and__236 => bitwise_and_240
#   and__238 => bitwise_and_242
#   and__239 => bitwise_and_243
#   and__240 => bitwise_and_244
#   and__242 => bitwise_and_246
#   and__243 => bitwise_and_247
#   and__244 => bitwise_and_248
#   and__246 => bitwise_and_250
#   and__249 => bitwise_and_253
#   and__251 => bitwise_and_255
#   and__252 => bitwise_and_256
#   and__253 => bitwise_and_257
#   and__254 => bitwise_and_258, select_177
#   and__255 => bitwise_and_259
#   and__256 => bitwise_and_260
#   and__257 => bitwise_and_261
#   and__258 => bitwise_and_262
#   and__260 => bitwise_and_264
#   and__261 => bitwise_and_265
#   and__262 => bitwise_and_266
#   and__264 => bitwise_and_268
#   and__265 => bitwise_and_269
#   and__266 => bitwise_and_270
#   and__268 => bitwise_and_272
#   and__271 => bitwise_and_275
#   and__273 => bitwise_and_277
#   and__274 => bitwise_and_278
#   and__275 => bitwise_and_279
#   and__276 => bitwise_and_280, select_191
#   and__277 => bitwise_and_281
#   and__278 => bitwise_and_282
#   and__279 => bitwise_and_283
#   and__280 => bitwise_and_284
#   and__282 => bitwise_and_286
#   and__283 => bitwise_and_287
#   and__284 => bitwise_and_288
#   and__286 => bitwise_and_290
#   and__287 => bitwise_and_291
#   and__288 => bitwise_and_292
#   and__290 => bitwise_and_294
#   and__293 => bitwise_and_297
#   and__295 => bitwise_and_299
#   and__296 => bitwise_and_300
#   and__297 => bitwise_and_301
#   and__298 => bitwise_and_302, select_205
#   and__299 => bitwise_and_303
#   and__300 => bitwise_and_304
#   and__301 => bitwise_and_305
#   and__302 => bitwise_and_306
#   and__304 => bitwise_and_308
#   and__305 => bitwise_and_309
#   and__306 => bitwise_and_310
#   and__308 => bitwise_and_312
#   and__309 => bitwise_and_313
#   and__310 => bitwise_and_314
#   and__312 => bitwise_and_316
#   and__315 => bitwise_and_319
#   and__317 => bitwise_and_321
#   and__318 => bitwise_and_322
#   and__319 => bitwise_and_323
#   and__320 => bitwise_and_324, select_219
#   and__321 => bitwise_and_325
#   and__322 => bitwise_and_326
#   and__323 => bitwise_and_327
#   and__324 => bitwise_and_328
#   and__326 => bitwise_and_330
#   and__327 => bitwise_and_331
#   and__328 => bitwise_and_332
#   and__330 => bitwise_and_334
#   and__331 => bitwise_and_335
#   and__332 => bitwise_and_336
#   and__334 => bitwise_and_338
#   and__337 => bitwise_and_341
#   and__339 => bitwise_and_343
#   and__340 => bitwise_and_344
#   and__341 => bitwise_and_345
#   and__342 => bitwise_and_346, select_233
#   and__343 => bitwise_and_347
#   and__344 => bitwise_and_348
#   and__345 => bitwise_and_349
#   and__346 => bitwise_and_350
#   and__348 => bitwise_and_352
#   and__349 => bitwise_and_353
#   and__350 => bitwise_and_354
#   and__352 => bitwise_and_356
#   and__353 => bitwise_and_357
#   and__354 => bitwise_and_358
#   and__356 => bitwise_and_360
#   and__359 => bitwise_and_363
#   and__361 => bitwise_and_365
#   and__362 => bitwise_and_366
#   and__363 => bitwise_and_367
#   and__364 => bitwise_and_368, select_247
#   and__365 => bitwise_and_369
#   and__372 => bitwise_and_378
#   and__373 => bitwise_and_379
#   and__374 => bitwise_and_380
#   crossing_1 => any_6
#   departing_10 => bitwise_or_70
#   departing_11 => bitwise_or_76
#   departing_12 => bitwise_or_82
#   departing_13 => bitwise_or_88
#   departing_14 => bitwise_or_94
#   departing_15 => bitwise_or_100
#   departing_8 => bitwise_or_58
#   departing_9 => bitwise_or_64
#   departing_update_10 => bitwise_and_249
#   departing_update_11 => bitwise_and_271
#   departing_update_12 => bitwise_and_293
#   departing_update_13 => bitwise_and_315
#   departing_update_14 => bitwise_and_337
#   departing_update_15 => bitwise_and_359
#   departing_update_8 => bitwise_and_205
#   departing_update_9 => bitwise_and_227
#   entry_10 => bitwise_or_71
#   entry_11 => bitwise_or_77
#   entry_12 => bitwise_or_83
#   entry_13 => bitwise_or_89
#   entry_14 => bitwise_or_95
#   entry_15 => bitwise_or_101
#   entry_8 => bitwise_or_59
#   entry_9 => bitwise_or_65
#   failed_10 => bitwise_or_62
#   failed_11 => bitwise_or_68
#   failed_12 => bitwise_or_74
#   failed_13 => bitwise_or_80
#   failed_14 => bitwise_or_86
#   failed_15 => bitwise_or_92
#   failed_16 => bitwise_or_98
#   failed_9 => bitwise_or_56
#   getitem_191 => select_139
#   getitem_193 => select_142
#   getitem_195 => select_145
#   getitem_196 => select_146
#   getitem_197 => select_147
#   getitem_199 => select_150
#   getitem_201 => select_153
#   getitem_203 => select_156
#   getitem_205 => select_159
#   getitem_206 => select_160
#   getitem_207 => select_161
#   getitem_209 => select_164
#   getitem_211 => select_167
#   getitem_213 => select_170
#   getitem_215 => select_173
#   getitem_216 => select_174
#   getitem_217 => select_175
#   getitem_219 => select_178
#   getitem_221 => select_181
#   getitem_223 => select_184
#   getitem_225 => select_187
#   getitem_226 => select_188
#   getitem_227 => select_189
#   getitem_229 => select_192
#   getitem_231 => select_195
#   getitem_233 => select_198
#   getitem_235 => select_201
#   getitem_236 => select_202
#   getitem_237 => select_203
#   getitem_239 => select_206
#   getitem_241 => select_209
#   getitem_243 => select_212
#   getitem_245 => select_215
#   getitem_246 => select_216
#   getitem_247 => select_217
#   getitem_249 => select_220
#   getitem_251 => select_223
#   getitem_253 => select_226
#   getitem_255 => select_229
#   getitem_256 => select_230
#   getitem_257 => select_231
#   getitem_259 => select_234
#   getitem_261 => select_237
#   getitem_263 => select_240
#   getitem_265 => select_243
#   getitem_266 => select_244
#   getitem_267 => select_245
#   getitem_318 => select_260
#   hit_10 => bitwise_and_252
#   hit_11 => bitwise_and_274
#   hit_12 => bitwise_and_296
#   hit_13 => bitwise_and_318
#   hit_14 => bitwise_and_340
#   hit_15 => bitwise_and_362
#   hit_8 => bitwise_and_208
#   hit_9 => bitwise_and_230
#   inside_1 => bitwise_not_116
#   invalid_10 => bitwise_and_245
#   invalid_11 => bitwise_and_267
#   invalid_12 => bitwise_and_289
#   invalid_13 => bitwise_and_311
#   invalid_14 => bitwise_and_333
#   invalid_15 => bitwise_and_355
#   invalid_8 => bitwise_and_201
#   invalid_9 => bitwise_and_223
#   invert_119 => bitwise_not_119
#   invert_122 => bitwise_not_122
#   invert_123 => bitwise_not_123, select_138
#   invert_124 => bitwise_not_124
#   invert_125 => bitwise_not_125, select_141
#   invert_126 => bitwise_not_126
#   invert_127 => bitwise_not_127
#   invert_128 => bitwise_not_128
#   invert_129 => bitwise_not_129
#   invert_130 => bitwise_not_130
#   invert_131 => bitwise_not_131
#   invert_132 => bitwise_not_132
#   invert_133 => bitwise_not_133
#   invert_134 => bitwise_not_134
#   invert_135 => bitwise_not_135
#   invert_136 => bitwise_not_136
#   invert_137 => bitwise_not_137, select_152
#   invert_138 => bitwise_not_138
#   invert_139 => bitwise_not_139, select_155
#   invert_140 => bitwise_not_140
#   invert_141 => bitwise_not_141
#   invert_142 => bitwise_not_142
#   invert_143 => bitwise_not_143
#   invert_144 => bitwise_not_144
#   invert_145 => bitwise_not_145
#   invert_146 => bitwise_not_146
#   invert_147 => bitwise_not_147
#   invert_148 => bitwise_not_148
#   invert_149 => bitwise_not_149
#   invert_150 => bitwise_not_150
#   invert_151 => bitwise_not_151, select_166
#   invert_152 => bitwise_not_152
#   invert_153 => bitwise_not_153, select_169
#   invert_154 => bitwise_not_154
#   invert_155 => bitwise_not_155
#   invert_156 => bitwise_not_156
#   invert_157 => bitwise_not_157
#   invert_158 => bitwise_not_158
#   invert_159 => bitwise_not_159
#   invert_160 => bitwise_not_160
#   invert_161 => bitwise_not_161
#   invert_162 => bitwise_not_162
#   invert_163 => bitwise_not_163
#   invert_164 => bitwise_not_164
#   invert_165 => bitwise_not_165, select_180
#   invert_166 => bitwise_not_166
#   invert_167 => bitwise_not_167, select_183
#   invert_168 => bitwise_not_168
#   invert_169 => bitwise_not_169
#   invert_170 => bitwise_not_170
#   invert_171 => bitwise_not_171
#   invert_172 => bitwise_not_172
#   invert_173 => bitwise_not_173
#   invert_174 => bitwise_not_174
#   invert_175 => bitwise_not_175
#   invert_176 => bitwise_not_176
#   invert_177 => bitwise_not_177
#   invert_178 => bitwise_not_178
#   invert_179 => bitwise_not_179, select_194
#   invert_180 => bitwise_not_180
#   invert_181 => bitwise_not_181, select_197
#   invert_182 => bitwise_not_182
#   invert_183 => bitwise_not_183
#   invert_184 => bitwise_not_184
#   invert_185 => bitwise_not_185
#   invert_186 => bitwise_not_186
#   invert_187 => bitwise_not_187
#   invert_188 => bitwise_not_188
#   invert_189 => bitwise_not_189
#   invert_190 => bitwise_not_190
#   invert_191 => bitwise_not_191
#   invert_192 => bitwise_not_192
#   invert_193 => bitwise_not_193, select_208
#   invert_194 => bitwise_not_194
#   invert_195 => bitwise_not_195, select_211
#   invert_196 => bitwise_not_196
#   invert_197 => bitwise_not_197
#   invert_198 => bitwise_not_198
#   invert_199 => bitwise_not_199
#   invert_200 => bitwise_not_200
#   invert_201 => bitwise_not_201
#   invert_202 => bitwise_not_202
#   invert_203 => bitwise_not_203
#   invert_204 => bitwise_not_204
#   invert_205 => bitwise_not_205
#   invert_206 => bitwise_not_206
#   invert_207 => bitwise_not_207, select_222
#   invert_208 => bitwise_not_208
#   invert_209 => bitwise_not_209, select_225
#   invert_210 => bitwise_not_210
#   invert_211 => bitwise_not_211
#   invert_212 => bitwise_not_212
#   invert_213 => bitwise_not_213
#   invert_214 => bitwise_not_214
#   invert_215 => bitwise_not_215
#   invert_216 => bitwise_not_216
#   invert_217 => bitwise_not_217
#   invert_218 => bitwise_not_218
#   invert_219 => bitwise_not_219
#   invert_220 => bitwise_not_220
#   invert_221 => bitwise_not_221, select_236
#   invert_222 => bitwise_not_222
#   invert_223 => bitwise_not_223, select_239
#   invert_224 => bitwise_not_224
#   invert_225 => bitwise_not_225
#   invert_226 => bitwise_not_226
#   invert_227 => bitwise_not_227
#   invert_228 => bitwise_not_228
#   invert_229 => bitwise_not_229
#   invert_230 => bitwise_not_230
#   invert_231 => bitwise_not_231
#   invert_236 => bitwise_not_236
#   invert_237 => bitwise_not_237
#   le_14 => le_14
#   le_15 => le_15
#   le_16 => le_16
#   le_17 => le_17
#   le_18 => le_18
#   le_19 => le_19
#   le_20 => le_20
#   le_23 => le_23
#   leaving_10 => bitwise_and_254
#   leaving_11 => bitwise_and_276
#   leaving_12 => bitwise_and_298
#   leaving_13 => bitwise_and_320
#   leaving_14 => bitwise_and_342
#   leaving_15 => bitwise_and_364
#   leaving_8 => bitwise_and_210
#   leaving_9 => bitwise_and_232
#   live_10 => bitwise_and_241
#   live_11 => bitwise_and_263
#   live_12 => bitwise_and_285
#   live_13 => bitwise_and_307
#   live_14 => bitwise_and_329
#   live_15 => bitwise_and_351
#   live_16 => bitwise_and_381
#   live_9 => bitwise_and_219
#   or__46 => bitwise_or_54, select_144
#   or__47 => bitwise_or_55
#   or__48 => bitwise_or_57
#   or__51 => bitwise_or_60, select_158
#   or__52 => bitwise_or_61
#   or__53 => bitwise_or_63
#   or__56 => bitwise_or_66, select_172
#   or__57 => bitwise_or_67
#   or__58 => bitwise_or_69
#   or__61 => bitwise_or_72, select_186
#   or__62 => bitwise_or_73
#   or__63 => bitwise_or_75
#   or__66 => bitwise_or_78, select_200
#   or__67 => bitwise_or_79
#   or__68 => bitwise_or_81
#   or__71 => bitwise_or_84, select_214
#   or__72 => bitwise_or_85
#   or__73 => bitwise_or_87
#   or__76 => bitwise_or_90, select_228
#   or__77 => bitwise_or_91
#   or__78 => bitwise_or_93
#   or__81 => bitwise_or_96, select_242
#   or__82 => bitwise_or_97
#   or__83 => bitwise_or_99
#   reentry_1 => bitwise_or_52, squeeze_3
#   ticks_1 => iota_7
#   ticks_2 => iota_14
#   touching_1 => any_8
#   working_10 => bitwise_and_251
#   working_11 => bitwise_and_273
#   working_12 => bitwise_and_295
#   working_13 => bitwise_and_317
#   working_14 => bitwise_and_339
#   working_15 => bitwise_and_361
#   working_8 => bitwise_and_207
#   working_9 => bitwise_and_229
# Graph fragment:
#   %bitwise_and_197 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_197]
#   %bitwise_or_50 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_50]
#   %bitwise_or_49 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_49]
#   %bitwise_and_189 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_189]
#   %buf41 : Tensor  = PlaceHolder[target=buf41]
#   %bitwise_or_47 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_47]
#   %any_5 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=any_5]
#   %buf36 : Tensor  = PlaceHolder[target=buf36]
#   %bitwise_and_208 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_208]
#   %any_7 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_7]
#   %bitwise_and_211 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_211]
#   %arg5_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_56 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_56]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_219 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_219]
#   %bitwise_or_59 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_59]
#   %bitwise_or_58 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_58]
#   %bitwise_and_230 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_230]
#   %bitwise_and_233 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_233]
#   %bitwise_or_62 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_62]
#   %bitwise_and_241 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_241]
#   %bitwise_or_65 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_65]
#   %bitwise_or_64 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_64]
#   %bitwise_and_252 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_252]
#   %bitwise_and_255 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_255]
#   %bitwise_or_68 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_68]
#   %bitwise_and_263 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_263]
#   %bitwise_or_71 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_71]
#   %bitwise_or_70 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_70]
#   %bitwise_and_274 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_274]
#   %bitwise_and_277 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_277]
#   %bitwise_or_74 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_74]
#   %bitwise_and_285 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_285]
#   %bitwise_or_77 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_77]
#   %bitwise_or_76 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_76]
#   %bitwise_and_296 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_296]
#   %bitwise_and_299 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_299]
#   %bitwise_or_80 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_80]
#   %bitwise_and_307 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_307]
#   %bitwise_or_83 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_83]
#   %bitwise_or_82 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_82]
#   %bitwise_and_318 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_318]
#   %bitwise_and_321 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_321]
#   %bitwise_or_86 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_86]
#   %bitwise_and_329 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_329]
#   %bitwise_or_89 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_89]
#   %bitwise_or_88 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_88]
#   %bitwise_and_340 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_340]
#   %bitwise_and_343 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_343]
#   %bitwise_or_92 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_92]
#   %bitwise_and_351 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_351]
#   %bitwise_or_95 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_95]
#   %bitwise_or_94 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_94]
#   %bitwise_and_362 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_362]
#   %bitwise_and_365 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_365]
#   %bitwise_or_98 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_98]
#   %iota_7 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 9, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %iota_14 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 17, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %bitwise_and_378 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_236 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_379 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_378, %bitwise_not_236), kwargs = {})
#   %bitwise_and_348 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_218 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_349 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_348, %bitwise_not_218), kwargs = {})
#   %bitwise_and_326 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_204 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_327 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_326, %bitwise_not_204), kwargs = {})
#   %bitwise_and_304 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_190 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_305 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_304, %bitwise_not_190), kwargs = {})
#   %bitwise_and_282 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_176 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_283 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_282, %bitwise_not_176), kwargs = {})
#   %bitwise_and_260 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_162 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_261 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_260, %bitwise_not_162), kwargs = {})
#   %bitwise_and_238 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_148 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_239 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_238, %bitwise_not_148), kwargs = {})
#   %bitwise_and_216 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_134 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_217 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_216, %bitwise_not_134), kwargs = {})
#   %bitwise_not_122 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_50,), kwargs = {})
#   %bitwise_and_198 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_197, %bitwise_not_122), kwargs = {})
#   %bitwise_and_199 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_198, %bitwise_or_49), kwargs = {})
#   %select_138 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 0), kwargs = {})
#   %bitwise_not_123 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_138,), kwargs = {})
#   %bitwise_and_200 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_199, %bitwise_not_123), kwargs = {})
#   %bitwise_not_116 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_5,), kwargs = {})
#   %squeeze_3 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%empty_2, -1), kwargs = {})
#   %bitwise_or_52 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_116, %squeeze_3), kwargs = {})
#   %select_139 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 0), kwargs = {})
#   %bitwise_and_201 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_200, %select_139), kwargs = {})
#   %bitwise_not_127 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_50,), kwargs = {})
#   %bitwise_and_206 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_197, %bitwise_not_127), kwargs = {})
#   %bitwise_not_128 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_49,), kwargs = {})
#   %select_144 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 0), kwargs = {})
#   %bitwise_or_54 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_128, %select_144), kwargs = {})
#   %bitwise_and_207 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_206, %bitwise_or_54), kwargs = {})
#   %any_6 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%empty_3, -1), kwargs = {})
#   %select_145 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 0), kwargs = {})
#   %bitwise_and_208 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_207, %select_145), kwargs = {})
#   %bitwise_or_55 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_201, %bitwise_and_208), kwargs = {})
#   %bitwise_or_56 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_47, %bitwise_or_55), kwargs = {})
#   %bitwise_not_135 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_56,), kwargs = {})
#   %bitwise_and_218 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_217, %bitwise_not_135), kwargs = {})
#   %select_150 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 1), kwargs = {})
#   %le_14 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_150, %clamp_min), kwargs = {})
#   %bitwise_and_219 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_218, %le_14), kwargs = {})
#   %bitwise_and_209 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_197, %bitwise_or_50), kwargs = {})
#   %select_146 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 0), kwargs = {})
#   %bitwise_not_129 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_146,), kwargs = {})
#   %bitwise_and_210 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_209, %bitwise_not_129), kwargs = {})
#   %bitwise_not_132 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_210,), kwargs = {})
#   %bitwise_and_213 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_50, %bitwise_not_132), kwargs = {})
#   %select_149 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 0), kwargs = {})
#   %bitwise_and_214 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_207, %select_149), kwargs = {})
#   %bitwise_not_133 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_208,), kwargs = {})
#   %bitwise_and_215 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_214, %bitwise_not_133), kwargs = {})
#   %bitwise_or_59 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_213, %bitwise_and_215), kwargs = {})
#   %bitwise_not_136 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_59,), kwargs = {})
#   %bitwise_and_220 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_219, %bitwise_not_136), kwargs = {})
#   %bitwise_not_124 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_50,), kwargs = {})
#   %bitwise_and_202 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_197, %bitwise_not_124), kwargs = {})
#   %bitwise_and_203 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_202, %bitwise_or_49), kwargs = {})
#   %select_141 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 0), kwargs = {})
#   %bitwise_not_125 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_141,), kwargs = {})
#   %bitwise_and_204 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_203, %bitwise_not_125), kwargs = {})
#   %select_142 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 0), kwargs = {})
#   %bitwise_not_126 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_142,), kwargs = {})
#   %bitwise_and_205 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_204, %bitwise_not_126), kwargs = {})
#   %bitwise_not_119 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_7,), kwargs = {})
#   %any_8 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_119, -1), kwargs = {})
#   %select_147 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 0), kwargs = {})
#   %bitwise_not_130 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_147,), kwargs = {})
#   %bitwise_and_211 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_205, %bitwise_not_130), kwargs = {})
#   %bitwise_or_57 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_207, %bitwise_and_211), kwargs = {})
#   %bitwise_not_131 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_57,), kwargs = {})
#   %bitwise_and_212 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_49, %bitwise_not_131), kwargs = {})
#   %bitwise_or_58 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_212, %bitwise_and_210), kwargs = {})
#   %bitwise_and_221 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_220, %bitwise_or_58), kwargs = {})
#   %select_152 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 1), kwargs = {})
#   %bitwise_not_137 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_152,), kwargs = {})
#   %bitwise_and_222 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_221, %bitwise_not_137), kwargs = {})
#   %select_153 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 1), kwargs = {})
#   %bitwise_and_223 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_222, %select_153), kwargs = {})
#   %bitwise_not_141 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_59,), kwargs = {})
#   %bitwise_and_228 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_219, %bitwise_not_141), kwargs = {})
#   %bitwise_not_142 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_58,), kwargs = {})
#   %select_158 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 1), kwargs = {})
#   %bitwise_or_60 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_142, %select_158), kwargs = {})
#   %bitwise_and_229 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_228, %bitwise_or_60), kwargs = {})
#   %select_159 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 1), kwargs = {})
#   %bitwise_and_230 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_229, %select_159), kwargs = {})
#   %bitwise_or_61 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_223, %bitwise_and_230), kwargs = {})
#   %bitwise_or_62 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_56, %bitwise_or_61), kwargs = {})
#   %bitwise_not_149 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_62,), kwargs = {})
#   %bitwise_and_240 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_239, %bitwise_not_149), kwargs = {})
#   %select_164 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 2), kwargs = {})
#   %le_15 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_164, %clamp_min), kwargs = {})
#   %bitwise_and_241 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_240, %le_15), kwargs = {})
#   %bitwise_and_231 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_219, %bitwise_or_59), kwargs = {})
#   %select_160 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 1), kwargs = {})
#   %bitwise_not_143 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_160,), kwargs = {})
#   %bitwise_and_232 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_231, %bitwise_not_143), kwargs = {})
#   %bitwise_not_146 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_232,), kwargs = {})
#   %bitwise_and_235 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_59, %bitwise_not_146), kwargs = {})
#   %select_163 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 1), kwargs = {})
#   %bitwise_and_236 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_229, %select_163), kwargs = {})
#   %bitwise_not_147 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_230,), kwargs = {})
#   %bitwise_and_237 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_236, %bitwise_not_147), kwargs = {})
#   %bitwise_or_65 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_235, %bitwise_and_237), kwargs = {})
#   %bitwise_not_150 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_65,), kwargs = {})
#   %bitwise_and_242 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_241, %bitwise_not_150), kwargs = {})
#   %bitwise_not_138 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_59,), kwargs = {})
#   %bitwise_and_224 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_219, %bitwise_not_138), kwargs = {})
#   %bitwise_and_225 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_224, %bitwise_or_58), kwargs = {})
#   %select_155 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 1), kwargs = {})
#   %bitwise_not_139 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_155,), kwargs = {})
#   %bitwise_and_226 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_225, %bitwise_not_139), kwargs = {})
#   %select_156 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 1), kwargs = {})
#   %bitwise_not_140 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_156,), kwargs = {})
#   %bitwise_and_227 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_226, %bitwise_not_140), kwargs = {})
#   %select_161 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 1), kwargs = {})
#   %bitwise_not_144 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_161,), kwargs = {})
#   %bitwise_and_233 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_227, %bitwise_not_144), kwargs = {})
#   %bitwise_or_63 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_229, %bitwise_and_233), kwargs = {})
#   %bitwise_not_145 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_63,), kwargs = {})
#   %bitwise_and_234 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_58, %bitwise_not_145), kwargs = {})
#   %bitwise_or_64 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_234, %bitwise_and_232), kwargs = {})
#   %bitwise_and_243 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_242, %bitwise_or_64), kwargs = {})
#   %select_166 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 2), kwargs = {})
#   %bitwise_not_151 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_166,), kwargs = {})
#   %bitwise_and_244 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_243, %bitwise_not_151), kwargs = {})
#   %select_167 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 2), kwargs = {})
#   %bitwise_and_245 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_244, %select_167), kwargs = {})
#   %bitwise_not_155 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_65,), kwargs = {})
#   %bitwise_and_250 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_241, %bitwise_not_155), kwargs = {})
#   %bitwise_not_156 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_64,), kwargs = {})
#   %select_172 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 2), kwargs = {})
#   %bitwise_or_66 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_156, %select_172), kwargs = {})
#   %bitwise_and_251 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_250, %bitwise_or_66), kwargs = {})
#   %select_173 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 2), kwargs = {})
#   %bitwise_and_252 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_251, %select_173), kwargs = {})
#   %bitwise_or_67 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_245, %bitwise_and_252), kwargs = {})
#   %bitwise_or_68 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_62, %bitwise_or_67), kwargs = {})
#   %bitwise_not_163 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_68,), kwargs = {})
#   %bitwise_and_262 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_261, %bitwise_not_163), kwargs = {})
#   %select_178 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 3), kwargs = {})
#   %le_16 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_178, %clamp_min), kwargs = {})
#   %bitwise_and_263 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_262, %le_16), kwargs = {})
#   %bitwise_and_253 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_241, %bitwise_or_65), kwargs = {})
#   %select_174 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 2), kwargs = {})
#   %bitwise_not_157 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_174,), kwargs = {})
#   %bitwise_and_254 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_253, %bitwise_not_157), kwargs = {})
#   %bitwise_not_160 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_254,), kwargs = {})
#   %bitwise_and_257 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_65, %bitwise_not_160), kwargs = {})
#   %select_177 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 2), kwargs = {})
#   %bitwise_and_258 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_251, %select_177), kwargs = {})
#   %bitwise_not_161 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_252,), kwargs = {})
#   %bitwise_and_259 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_258, %bitwise_not_161), kwargs = {})
#   %bitwise_or_71 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_257, %bitwise_and_259), kwargs = {})
#   %bitwise_not_164 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_71,), kwargs = {})
#   %bitwise_and_264 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_263, %bitwise_not_164), kwargs = {})
#   %bitwise_not_152 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_65,), kwargs = {})
#   %bitwise_and_246 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_241, %bitwise_not_152), kwargs = {})
#   %bitwise_and_247 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_246, %bitwise_or_64), kwargs = {})
#   %select_169 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 2), kwargs = {})
#   %bitwise_not_153 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_169,), kwargs = {})
#   %bitwise_and_248 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_247, %bitwise_not_153), kwargs = {})
#   %select_170 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 2), kwargs = {})
#   %bitwise_not_154 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_170,), kwargs = {})
#   %bitwise_and_249 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_248, %bitwise_not_154), kwargs = {})
#   %select_175 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 2), kwargs = {})
#   %bitwise_not_158 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_175,), kwargs = {})
#   %bitwise_and_255 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_249, %bitwise_not_158), kwargs = {})
#   %bitwise_or_69 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_251, %bitwise_and_255), kwargs = {})
#   %bitwise_not_159 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_69,), kwargs = {})
#   %bitwise_and_256 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_64, %bitwise_not_159), kwargs = {})
#   %bitwise_or_70 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_256, %bitwise_and_254), kwargs = {})
#   %bitwise_and_265 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_264, %bitwise_or_70), kwargs = {})
#   %select_180 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 3), kwargs = {})
#   %bitwise_not_165 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_180,), kwargs = {})
#   %bitwise_and_266 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_265, %bitwise_not_165), kwargs = {})
#   %select_181 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 3), kwargs = {})
#   %bitwise_and_267 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_266, %select_181), kwargs = {})
#   %bitwise_not_169 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_71,), kwargs = {})
#   %bitwise_and_272 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_263, %bitwise_not_169), kwargs = {})
#   %bitwise_not_170 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_70,), kwargs = {})
#   %select_186 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 3), kwargs = {})
#   %bitwise_or_72 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_170, %select_186), kwargs = {})
#   %bitwise_and_273 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_272, %bitwise_or_72), kwargs = {})
#   %select_187 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 3), kwargs = {})
#   %bitwise_and_274 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_273, %select_187), kwargs = {})
#   %bitwise_or_73 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_267, %bitwise_and_274), kwargs = {})
#   %bitwise_or_74 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_68, %bitwise_or_73), kwargs = {})
#   %bitwise_not_177 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_74,), kwargs = {})
#   %bitwise_and_284 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_283, %bitwise_not_177), kwargs = {})
#   %select_192 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 4), kwargs = {})
#   %le_17 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_192, %clamp_min), kwargs = {})
#   %bitwise_and_285 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_284, %le_17), kwargs = {})
#   %bitwise_and_275 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_263, %bitwise_or_71), kwargs = {})
#   %select_188 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 3), kwargs = {})
#   %bitwise_not_171 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_188,), kwargs = {})
#   %bitwise_and_276 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_275, %bitwise_not_171), kwargs = {})
#   %bitwise_not_174 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_276,), kwargs = {})
#   %bitwise_and_279 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_71, %bitwise_not_174), kwargs = {})
#   %select_191 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 3), kwargs = {})
#   %bitwise_and_280 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_273, %select_191), kwargs = {})
#   %bitwise_not_175 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_274,), kwargs = {})
#   %bitwise_and_281 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_280, %bitwise_not_175), kwargs = {})
#   %bitwise_or_77 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_279, %bitwise_and_281), kwargs = {})
#   %bitwise_not_178 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_77,), kwargs = {})
#   %bitwise_and_286 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_285, %bitwise_not_178), kwargs = {})
#   %bitwise_not_166 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_71,), kwargs = {})
#   %bitwise_and_268 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_263, %bitwise_not_166), kwargs = {})
#   %bitwise_and_269 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_268, %bitwise_or_70), kwargs = {})
#   %select_183 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 3), kwargs = {})
#   %bitwise_not_167 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_183,), kwargs = {})
#   %bitwise_and_270 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_269, %bitwise_not_167), kwargs = {})
#   %select_184 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 3), kwargs = {})
#   %bitwise_not_168 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_184,), kwargs = {})
#   %bitwise_and_271 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_270, %bitwise_not_168), kwargs = {})
#   %select_189 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 3), kwargs = {})
#   %bitwise_not_172 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_189,), kwargs = {})
#   %bitwise_and_277 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_271, %bitwise_not_172), kwargs = {})
#   %bitwise_or_75 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_273, %bitwise_and_277), kwargs = {})
#   %bitwise_not_173 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_75,), kwargs = {})
#   %bitwise_and_278 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_70, %bitwise_not_173), kwargs = {})
#   %bitwise_or_76 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_278, %bitwise_and_276), kwargs = {})
#   %bitwise_and_287 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_286, %bitwise_or_76), kwargs = {})
#   %select_194 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 4), kwargs = {})
#   %bitwise_not_179 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_194,), kwargs = {})
#   %bitwise_and_288 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_287, %bitwise_not_179), kwargs = {})
#   %select_195 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 4), kwargs = {})
#   %bitwise_and_289 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_288, %select_195), kwargs = {})
#   %bitwise_not_183 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_77,), kwargs = {})
#   %bitwise_and_294 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_285, %bitwise_not_183), kwargs = {})
#   %bitwise_not_184 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_76,), kwargs = {})
#   %select_200 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 4), kwargs = {})
#   %bitwise_or_78 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_184, %select_200), kwargs = {})
#   %bitwise_and_295 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_294, %bitwise_or_78), kwargs = {})
#   %select_201 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 4), kwargs = {})
#   %bitwise_and_296 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_295, %select_201), kwargs = {})
#   %bitwise_or_79 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_289, %bitwise_and_296), kwargs = {})
#   %bitwise_or_80 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_74, %bitwise_or_79), kwargs = {})
#   %bitwise_not_191 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_80,), kwargs = {})
#   %bitwise_and_306 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_305, %bitwise_not_191), kwargs = {})
#   %select_206 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 5), kwargs = {})
#   %le_18 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_206, %clamp_min), kwargs = {})
#   %bitwise_and_307 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_306, %le_18), kwargs = {})
#   %bitwise_and_297 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_285, %bitwise_or_77), kwargs = {})
#   %select_202 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 4), kwargs = {})
#   %bitwise_not_185 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_202,), kwargs = {})
#   %bitwise_and_298 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_297, %bitwise_not_185), kwargs = {})
#   %bitwise_not_188 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_298,), kwargs = {})
#   %bitwise_and_301 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_77, %bitwise_not_188), kwargs = {})
#   %select_205 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 4), kwargs = {})
#   %bitwise_and_302 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_295, %select_205), kwargs = {})
#   %bitwise_not_189 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_296,), kwargs = {})
#   %bitwise_and_303 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_302, %bitwise_not_189), kwargs = {})
#   %bitwise_or_83 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_301, %bitwise_and_303), kwargs = {})
#   %bitwise_not_192 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_83,), kwargs = {})
#   %bitwise_and_308 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_307, %bitwise_not_192), kwargs = {})
#   %bitwise_not_180 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_77,), kwargs = {})
#   %bitwise_and_290 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_285, %bitwise_not_180), kwargs = {})
#   %bitwise_and_291 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_290, %bitwise_or_76), kwargs = {})
#   %select_197 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 4), kwargs = {})
#   %bitwise_not_181 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_197,), kwargs = {})
#   %bitwise_and_292 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_291, %bitwise_not_181), kwargs = {})
#   %select_198 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 4), kwargs = {})
#   %bitwise_not_182 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_198,), kwargs = {})
#   %bitwise_and_293 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_292, %bitwise_not_182), kwargs = {})
#   %select_203 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 4), kwargs = {})
#   %bitwise_not_186 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_203,), kwargs = {})
#   %bitwise_and_299 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_293, %bitwise_not_186), kwargs = {})
#   %bitwise_or_81 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_295, %bitwise_and_299), kwargs = {})
#   %bitwise_not_187 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_81,), kwargs = {})
#   %bitwise_and_300 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_76, %bitwise_not_187), kwargs = {})
#   %bitwise_or_82 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_300, %bitwise_and_298), kwargs = {})
#   %bitwise_and_309 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_308, %bitwise_or_82), kwargs = {})
#   %select_208 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 5), kwargs = {})
#   %bitwise_not_193 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_208,), kwargs = {})
#   %bitwise_and_310 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_309, %bitwise_not_193), kwargs = {})
#   %select_209 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 5), kwargs = {})
#   %bitwise_and_311 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_310, %select_209), kwargs = {})
#   %bitwise_not_197 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_83,), kwargs = {})
#   %bitwise_and_316 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_307, %bitwise_not_197), kwargs = {})
#   %bitwise_not_198 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_82,), kwargs = {})
#   %select_214 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 5), kwargs = {})
#   %bitwise_or_84 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_198, %select_214), kwargs = {})
#   %bitwise_and_317 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_316, %bitwise_or_84), kwargs = {})
#   %select_215 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 5), kwargs = {})
#   %bitwise_and_318 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_317, %select_215), kwargs = {})
#   %bitwise_or_85 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_311, %bitwise_and_318), kwargs = {})
#   %bitwise_or_86 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_80, %bitwise_or_85), kwargs = {})
#   %bitwise_not_205 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_86,), kwargs = {})
#   %bitwise_and_328 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_327, %bitwise_not_205), kwargs = {})
#   %select_220 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 6), kwargs = {})
#   %le_19 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_220, %clamp_min), kwargs = {})
#   %bitwise_and_329 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_328, %le_19), kwargs = {})
#   %bitwise_and_319 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_307, %bitwise_or_83), kwargs = {})
#   %select_216 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 5), kwargs = {})
#   %bitwise_not_199 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_216,), kwargs = {})
#   %bitwise_and_320 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_319, %bitwise_not_199), kwargs = {})
#   %bitwise_not_202 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_320,), kwargs = {})
#   %bitwise_and_323 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_83, %bitwise_not_202), kwargs = {})
#   %select_219 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 5), kwargs = {})
#   %bitwise_and_324 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_317, %select_219), kwargs = {})
#   %bitwise_not_203 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_318,), kwargs = {})
#   %bitwise_and_325 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_324, %bitwise_not_203), kwargs = {})
#   %bitwise_or_89 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_323, %bitwise_and_325), kwargs = {})
#   %bitwise_not_206 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_89,), kwargs = {})
#   %bitwise_and_330 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_329, %bitwise_not_206), kwargs = {})
#   %bitwise_not_194 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_83,), kwargs = {})
#   %bitwise_and_312 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_307, %bitwise_not_194), kwargs = {})
#   %bitwise_and_313 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_312, %bitwise_or_82), kwargs = {})
#   %select_211 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 5), kwargs = {})
#   %bitwise_not_195 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_211,), kwargs = {})
#   %bitwise_and_314 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_313, %bitwise_not_195), kwargs = {})
#   %select_212 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 5), kwargs = {})
#   %bitwise_not_196 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_212,), kwargs = {})
#   %bitwise_and_315 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_314, %bitwise_not_196), kwargs = {})
#   %select_217 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 5), kwargs = {})
#   %bitwise_not_200 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_217,), kwargs = {})
#   %bitwise_and_321 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_315, %bitwise_not_200), kwargs = {})
#   %bitwise_or_87 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_317, %bitwise_and_321), kwargs = {})
#   %bitwise_not_201 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_87,), kwargs = {})
#   %bitwise_and_322 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_82, %bitwise_not_201), kwargs = {})
#   %bitwise_or_88 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_322, %bitwise_and_320), kwargs = {})
#   %bitwise_and_331 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_330, %bitwise_or_88), kwargs = {})
#   %select_222 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 6), kwargs = {})
#   %bitwise_not_207 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_222,), kwargs = {})
#   %bitwise_and_332 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_331, %bitwise_not_207), kwargs = {})
#   %select_223 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 6), kwargs = {})
#   %bitwise_and_333 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_332, %select_223), kwargs = {})
#   %bitwise_not_211 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_89,), kwargs = {})
#   %bitwise_and_338 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_329, %bitwise_not_211), kwargs = {})
#   %bitwise_not_212 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_88,), kwargs = {})
#   %select_228 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 6), kwargs = {})
#   %bitwise_or_90 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_212, %select_228), kwargs = {})
#   %bitwise_and_339 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_338, %bitwise_or_90), kwargs = {})
#   %select_229 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 6), kwargs = {})
#   %bitwise_and_340 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_339, %select_229), kwargs = {})
#   %bitwise_or_91 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_333, %bitwise_and_340), kwargs = {})
#   %bitwise_or_92 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_86, %bitwise_or_91), kwargs = {})
#   %bitwise_not_219 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_92,), kwargs = {})
#   %bitwise_and_350 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_349, %bitwise_not_219), kwargs = {})
#   %select_234 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_7, 0, 7), kwargs = {})
#   %le_20 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_234, %clamp_min), kwargs = {})
#   %bitwise_and_351 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_350, %le_20), kwargs = {})
#   %bitwise_and_341 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_329, %bitwise_or_89), kwargs = {})
#   %select_230 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 6), kwargs = {})
#   %bitwise_not_213 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_230,), kwargs = {})
#   %bitwise_and_342 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_341, %bitwise_not_213), kwargs = {})
#   %bitwise_not_216 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_342,), kwargs = {})
#   %bitwise_and_345 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_89, %bitwise_not_216), kwargs = {})
#   %select_233 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 6), kwargs = {})
#   %bitwise_and_346 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_339, %select_233), kwargs = {})
#   %bitwise_not_217 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_340,), kwargs = {})
#   %bitwise_and_347 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_346, %bitwise_not_217), kwargs = {})
#   %bitwise_or_95 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_345, %bitwise_and_347), kwargs = {})
#   %bitwise_not_220 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_95,), kwargs = {})
#   %bitwise_and_352 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_351, %bitwise_not_220), kwargs = {})
#   %bitwise_not_208 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_89,), kwargs = {})
#   %bitwise_and_334 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_329, %bitwise_not_208), kwargs = {})
#   %bitwise_and_335 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_334, %bitwise_or_88), kwargs = {})
#   %select_225 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 6), kwargs = {})
#   %bitwise_not_209 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_225,), kwargs = {})
#   %bitwise_and_336 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_335, %bitwise_not_209), kwargs = {})
#   %select_226 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 6), kwargs = {})
#   %bitwise_not_210 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_226,), kwargs = {})
#   %bitwise_and_337 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_336, %bitwise_not_210), kwargs = {})
#   %select_231 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 6), kwargs = {})
#   %bitwise_not_214 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_231,), kwargs = {})
#   %bitwise_and_343 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_337, %bitwise_not_214), kwargs = {})
#   %bitwise_or_93 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_339, %bitwise_and_343), kwargs = {})
#   %bitwise_not_215 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_93,), kwargs = {})
#   %bitwise_and_344 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_88, %bitwise_not_215), kwargs = {})
#   %bitwise_or_94 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_344, %bitwise_and_342), kwargs = {})
#   %bitwise_and_353 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_352, %bitwise_or_94), kwargs = {})
#   %select_236 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 7), kwargs = {})
#   %bitwise_not_221 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_236,), kwargs = {})
#   %bitwise_and_354 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_353, %bitwise_not_221), kwargs = {})
#   %select_237 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 7), kwargs = {})
#   %bitwise_and_355 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_354, %select_237), kwargs = {})
#   %bitwise_not_225 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_95,), kwargs = {})
#   %bitwise_and_360 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_351, %bitwise_not_225), kwargs = {})
#   %bitwise_not_226 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_94,), kwargs = {})
#   %select_242 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 7), kwargs = {})
#   %bitwise_or_96 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_226, %select_242), kwargs = {})
#   %bitwise_and_361 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_360, %bitwise_or_96), kwargs = {})
#   %select_243 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 7), kwargs = {})
#   %bitwise_and_362 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_361, %select_243), kwargs = {})
#   %bitwise_or_97 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_355, %bitwise_and_362), kwargs = {})
#   %bitwise_or_98 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_92, %bitwise_or_97), kwargs = {})
#   %bitwise_not_237 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_98,), kwargs = {})
#   %bitwise_and_380 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_379, %bitwise_not_237), kwargs = {})
#   %select_260 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 0), kwargs = {})
#   %le_23 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_260, %clamp_min), kwargs = {})
#   %bitwise_and_381 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_380, %le_23), kwargs = {})
#   %bitwise_and_363 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_351, %bitwise_or_95), kwargs = {})
#   %select_244 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 7), kwargs = {})
#   %bitwise_not_227 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_244,), kwargs = {})
#   %bitwise_and_364 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_363, %bitwise_not_227), kwargs = {})
#   %bitwise_not_230 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_364,), kwargs = {})
#   %bitwise_and_367 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_95, %bitwise_not_230), kwargs = {})
#   %select_247 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 7), kwargs = {})
#   %bitwise_and_368 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_361, %select_247), kwargs = {})
#   %bitwise_not_231 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_362,), kwargs = {})
#   %bitwise_and_369 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_368, %bitwise_not_231), kwargs = {})
#   %bitwise_or_101 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_367, %bitwise_and_369), kwargs = {})
#   %bitwise_not_222 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_95,), kwargs = {})
#   %bitwise_and_356 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_351, %bitwise_not_222), kwargs = {})
#   %bitwise_and_357 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_356, %bitwise_or_94), kwargs = {})
#   %select_239 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_189, 1, 7), kwargs = {})
#   %bitwise_not_223 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_239,), kwargs = {})
#   %bitwise_and_358 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_357, %bitwise_not_223), kwargs = {})
#   %select_240 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_52, 1, 7), kwargs = {})
#   %bitwise_not_224 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_240,), kwargs = {})
#   %bitwise_and_359 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_358, %bitwise_not_224), kwargs = {})
#   %select_245 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_8, 1, 7), kwargs = {})
#   %bitwise_not_228 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_245,), kwargs = {})
#   %bitwise_and_365 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_359, %bitwise_not_228), kwargs = {})
#   %bitwise_or_99 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_361, %bitwise_and_365), kwargs = {})
#   %bitwise_not_229 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_99,), kwargs = {})
#   %bitwise_and_366 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_94, %bitwise_not_229), kwargs = {})
#   %bitwise_or_100 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_366, %bitwise_and_364), kwargs = {})
#   return %bitwise_and_208,%bitwise_or_56,%bitwise_or_59,%bitwise_and_211,%bitwise_or_58,%bitwise_and_219,%bitwise_and_230,%bitwise_or_62,%bitwise_or_65,%bitwise_and_233,%bitwise_or_64,%bitwise_and_241,%bitwise_and_252,%bitwise_or_68,%bitwise_or_71,%bitwise_and_255,%bitwise_or_70,%bitwise_and_263,%bitwise_and_274,%bitwise_or_74,%bitwise_or_77,%bitwise_and_277,%bitwise_or_76,%bitwise_and_285,%bitwise_and_296,%bitwise_or_80,%bitwise_or_83,%bitwise_and_299,%bitwise_or_82,%bitwise_and_307,%bitwise_and_318,%bitwise_or_86,%bitwise_or_89,%bitwise_and_321,%bitwise_or_88,%bitwise_and_329,%bitwise_and_340,%bitwise_or_92,%bitwise_or_95,%bitwise_and_343,%bitwise_or_94,%bitwise_and_351,%bitwise_and_362,%bitwise_or_98,%bitwise_or_101,%bitwise_and_365,%bitwise_or_100,%bitwise_and_381
triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_21 = async_compile.triton('triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*fp64', 'out_ptr22': '*i1', 'out_ptr23': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_21', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 80, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 368}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_21(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp12 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp16 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp21 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp27 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp64 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp66 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr11 + (x0), xmask)
    tmp78 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp81 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp114 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp123 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp142 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp145 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp148 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp160 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp162 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp178 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp187 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp206 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp209 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp212 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp224 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp226 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp242 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp251 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp290 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp337 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp340 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp352 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp370 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp379 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp398 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp401 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp416 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp418 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp434 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp443 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp462 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp465 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp480 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp482 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp498 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp502 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9.to(tl.int64)
    tmp11 = (tmp10 != 0)
    tmp13 = tmp12.to(tl.int64)
    tmp14 = (tmp13 != 0)
    tmp15 = tmp11 | tmp14
    tmp17 = tmp16.to(tl.int64)
    tmp18 = (tmp17 != 0)
    tmp19 = tmp15 | tmp18
    tmp20 = tmp8 & tmp19
    tmp22 = tmp3 & tmp4
    tmp23 = tmp6 == 0
    tmp24 = tmp22 & tmp23
    tmp26 = tmp25 == 0
    tmp28 = tmp26 | tmp27
    tmp29 = tmp24 & tmp28
    tmp30 = tmp29 | tmp20
    tmp31 = tmp21 | tmp30
    tmp32 = tmp0 & tmp1
    tmp33 = tmp26 == 0
    tmp34 = tmp32 & tmp33
    tmp35 = tmp34 == 0
    tmp36 = tmp1 & tmp35
    tmp37 = tmp8 & tmp6
    tmp38 = tmp20 == 0
    tmp39 = tmp37 & tmp38
    tmp40 = tmp36 | tmp39
    tmp41 = tmp28 == 0
    tmp42 = tmp24 & tmp41
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp46 | tmp50
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp51 | tmp55
    tmp57 = tmp56 == 0
    tmp58 = tmp42 & tmp57
    tmp59 = tmp8 | tmp58
    tmp60 = tmp59 == 0
    tmp61 = tmp4 & tmp60
    tmp62 = tmp61 | tmp34
    tmp65 = tmp63 & tmp64
    tmp67 = tmp66 == 0
    tmp68 = tmp65 & tmp67
    tmp69 = tmp31 == 0
    tmp70 = tmp68 & tmp69
    tmp72 = tl.full([1], 10.0, tl.float64)
    tmp73 = tmp72 <= tmp71
    tmp74 = tmp70 & tmp73
    tmp75 = tmp40 == 0
    tmp76 = tmp74 & tmp75
    tmp77 = tmp62 == 0
    tmp79 = tmp77 | tmp78
    tmp80 = tmp76 & tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp92 = tmp80 & tmp91
    tmp93 = tmp76 & tmp62
    tmp94 = tmp78 == 0
    tmp95 = tmp93 & tmp94
    tmp97 = tmp96 == 0
    tmp99 = tmp97 | tmp98
    tmp100 = tmp95 & tmp99
    tmp101 = tmp100 | tmp92
    tmp102 = tmp31 | tmp101
    tmp103 = tmp74 & tmp40
    tmp104 = tmp97 == 0
    tmp105 = tmp103 & tmp104
    tmp106 = tmp105 == 0
    tmp107 = tmp40 & tmp106
    tmp108 = tmp80 & tmp78
    tmp109 = tmp92 == 0
    tmp110 = tmp108 & tmp109
    tmp111 = tmp107 | tmp110
    tmp112 = tmp99 == 0
    tmp113 = tmp95 & tmp112
    tmp115 = tmp114 == 0
    tmp116 = tmp115.to(tl.int64)
    tmp117 = (tmp116 != 0)
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp122 = tmp117 | tmp121
    tmp124 = tmp123 == 0
    tmp125 = tmp124.to(tl.int64)
    tmp126 = (tmp125 != 0)
    tmp127 = tmp122 | tmp126
    tmp128 = tmp127 == 0
    tmp129 = tmp113 & tmp128
    tmp130 = tmp80 | tmp129
    tmp131 = tmp130 == 0
    tmp132 = tmp62 & tmp131
    tmp133 = tmp132 | tmp105
    tmp134 = tmp102 == 0
    tmp135 = tmp68 & tmp134
    tmp136 = tl.full([1], 11.0, tl.float64)
    tmp137 = tmp136 <= tmp71
    tmp138 = tmp135 & tmp137
    tmp139 = tmp111 == 0
    tmp140 = tmp138 & tmp139
    tmp141 = tmp133 == 0
    tmp143 = tmp141 | tmp142
    tmp144 = tmp140 & tmp143
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp147 | tmp150
    tmp153 = tmp152.to(tl.int64)
    tmp154 = (tmp153 != 0)
    tmp155 = tmp151 | tmp154
    tmp156 = tmp144 & tmp155
    tmp157 = tmp140 & tmp133
    tmp158 = tmp142 == 0
    tmp159 = tmp157 & tmp158
    tmp161 = tmp160 == 0
    tmp163 = tmp161 | tmp162
    tmp164 = tmp159 & tmp163
    tmp165 = tmp164 | tmp156
    tmp166 = tmp102 | tmp165
    tmp167 = tmp138 & tmp111
    tmp168 = tmp161 == 0
    tmp169 = tmp167 & tmp168
    tmp170 = tmp169 == 0
    tmp171 = tmp111 & tmp170
    tmp172 = tmp144 & tmp142
    tmp173 = tmp156 == 0
    tmp174 = tmp172 & tmp173
    tmp175 = tmp171 | tmp174
    tmp176 = tmp163 == 0
    tmp177 = tmp159 & tmp176
    tmp179 = tmp178 == 0
    tmp180 = tmp179.to(tl.int64)
    tmp181 = (tmp180 != 0)
    tmp183 = tmp182 == 0
    tmp184 = tmp183.to(tl.int64)
    tmp185 = (tmp184 != 0)
    tmp186 = tmp181 | tmp185
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp186 | tmp190
    tmp192 = tmp191 == 0
    tmp193 = tmp177 & tmp192
    tmp194 = tmp144 | tmp193
    tmp195 = tmp194 == 0
    tmp196 = tmp133 & tmp195
    tmp197 = tmp196 | tmp169
    tmp198 = tmp166 == 0
    tmp199 = tmp68 & tmp198
    tmp200 = tl.full([1], 12.0, tl.float64)
    tmp201 = tmp200 <= tmp71
    tmp202 = tmp199 & tmp201
    tmp203 = tmp175 == 0
    tmp204 = tmp202 & tmp203
    tmp205 = tmp197 == 0
    tmp207 = tmp205 | tmp206
    tmp208 = tmp204 & tmp207
    tmp210 = tmp209.to(tl.int64)
    tmp211 = (tmp210 != 0)
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tmp211 | tmp214
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp220 = tmp208 & tmp219
    tmp221 = tmp204 & tmp197
    tmp222 = tmp206 == 0
    tmp223 = tmp221 & tmp222
    tmp225 = tmp224 == 0
    tmp227 = tmp225 | tmp226
    tmp228 = tmp223 & tmp227
    tmp229 = tmp228 | tmp220
    tmp230 = tmp166 | tmp229
    tmp231 = tmp202 & tmp175
    tmp232 = tmp225 == 0
    tmp233 = tmp231 & tmp232
    tmp234 = tmp233 == 0
    tmp235 = tmp175 & tmp234
    tmp236 = tmp208 & tmp206
    tmp237 = tmp220 == 0
    tmp238 = tmp236 & tmp237
    tmp239 = tmp235 | tmp238
    tmp240 = tmp227 == 0
    tmp241 = tmp223 & tmp240
    tmp243 = tmp242 == 0
    tmp244 = tmp243.to(tl.int64)
    tmp245 = (tmp244 != 0)
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp250 = tmp245 | tmp249
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp250 | tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp241 & tmp256
    tmp258 = tmp208 | tmp257
    tmp259 = tmp258 == 0
    tmp260 = tmp197 & tmp259
    tmp261 = tmp260 | tmp233
    tmp262 = tmp230 == 0
    tmp263 = tmp68 & tmp262
    tmp264 = tl.full([1], 13.0, tl.float64)
    tmp265 = tmp264 <= tmp71
    tmp266 = tmp263 & tmp265
    tmp267 = tmp239 == 0
    tmp268 = tmp266 & tmp267
    tmp269 = tmp261 == 0
    tmp271 = tmp269 | tmp270
    tmp272 = tmp268 & tmp271
    tmp274 = tmp273.to(tl.int64)
    tmp275 = (tmp274 != 0)
    tmp277 = tmp276.to(tl.int64)
    tmp278 = (tmp277 != 0)
    tmp279 = tmp275 | tmp278
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp284 = tmp272 & tmp283
    tmp285 = tmp268 & tmp261
    tmp286 = tmp270 == 0
    tmp287 = tmp285 & tmp286
    tmp289 = tmp288 == 0
    tmp291 = tmp289 | tmp290
    tmp292 = tmp287 & tmp291
    tmp293 = tmp292 | tmp284
    tmp294 = tmp230 | tmp293
    tmp295 = tmp266 & tmp239
    tmp296 = tmp289 == 0
    tmp297 = tmp295 & tmp296
    tmp298 = tmp297 == 0
    tmp299 = tmp239 & tmp298
    tmp300 = tmp272 & tmp270
    tmp301 = tmp284 == 0
    tmp302 = tmp300 & tmp301
    tmp303 = tmp299 | tmp302
    tmp304 = tmp291 == 0
    tmp305 = tmp287 & tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp314 = tmp309 | tmp313
    tmp316 = tmp315 == 0
    tmp317 = tmp316.to(tl.int64)
    tmp318 = (tmp317 != 0)
    tmp319 = tmp314 | tmp318
    tmp320 = tmp319 == 0
    tmp321 = tmp305 & tmp320
    tmp322 = tmp272 | tmp321
    tmp323 = tmp322 == 0
    tmp324 = tmp261 & tmp323
    tmp325 = tmp324 | tmp297
    tmp326 = tmp294 == 0
    tmp327 = tmp68 & tmp326
    tmp328 = tl.full([1], 14.0, tl.float64)
    tmp329 = tmp328 <= tmp71
    tmp330 = tmp327 & tmp329
    tmp331 = tmp303 == 0
    tmp332 = tmp330 & tmp331
    tmp333 = tmp325 == 0
    tmp335 = tmp333 | tmp334
    tmp336 = tmp332 & tmp335
    tmp338 = tmp337.to(tl.int64)
    tmp339 = (tmp338 != 0)
    tmp341 = tmp340.to(tl.int64)
    tmp342 = (tmp341 != 0)
    tmp343 = tmp339 | tmp342
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp348 = tmp336 & tmp347
    tmp349 = tmp332 & tmp325
    tmp350 = tmp334 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = tmp352 == 0
    tmp355 = tmp353 | tmp354
    tmp356 = tmp351 & tmp355
    tmp357 = tmp356 | tmp348
    tmp358 = tmp294 | tmp357
    tmp359 = tmp330 & tmp303
    tmp360 = tmp353 == 0
    tmp361 = tmp359 & tmp360
    tmp362 = tmp361 == 0
    tmp363 = tmp303 & tmp362
    tmp364 = tmp336 & tmp334
    tmp365 = tmp348 == 0
    tmp366 = tmp364 & tmp365
    tmp367 = tmp363 | tmp366
    tmp368 = tmp355 == 0
    tmp369 = tmp351 & tmp368
    tmp371 = tmp370 == 0
    tmp372 = tmp371.to(tl.int64)
    tmp373 = (tmp372 != 0)
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp378 = tmp373 | tmp377
    tmp380 = tmp379 == 0
    tmp381 = tmp380.to(tl.int64)
    tmp382 = (tmp381 != 0)
    tmp383 = tmp378 | tmp382
    tmp384 = tmp383 == 0
    tmp385 = tmp369 & tmp384
    tmp386 = tmp336 | tmp385
    tmp387 = tmp386 == 0
    tmp388 = tmp325 & tmp387
    tmp389 = tmp388 | tmp361
    tmp390 = tmp358 == 0
    tmp391 = tmp68 & tmp390
    tmp392 = tl.full([1], 15.0, tl.float64)
    tmp393 = tmp392 <= tmp71
    tmp394 = tmp391 & tmp393
    tmp395 = tmp367 == 0
    tmp396 = tmp394 & tmp395
    tmp397 = tmp389 == 0
    tmp399 = tmp397 | tmp398
    tmp400 = tmp396 & tmp399
    tmp402 = tmp401.to(tl.int64)
    tmp403 = (tmp402 != 0)
    tmp405 = tmp404.to(tl.int64)
    tmp406 = (tmp405 != 0)
    tmp407 = tmp403 | tmp406
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp412 = tmp400 & tmp411
    tmp413 = tmp396 & tmp389
    tmp414 = tmp398 == 0
    tmp415 = tmp413 & tmp414
    tmp417 = tmp416 == 0
    tmp419 = tmp417 | tmp418
    tmp420 = tmp415 & tmp419
    tmp421 = tmp420 | tmp412
    tmp422 = tmp358 | tmp421
    tmp423 = tmp394 & tmp367
    tmp424 = tmp417 == 0
    tmp425 = tmp423 & tmp424
    tmp426 = tmp425 == 0
    tmp427 = tmp367 & tmp426
    tmp428 = tmp400 & tmp398
    tmp429 = tmp412 == 0
    tmp430 = tmp428 & tmp429
    tmp431 = tmp427 | tmp430
    tmp432 = tmp419 == 0
    tmp433 = tmp415 & tmp432
    tmp435 = tmp434 == 0
    tmp436 = tmp435.to(tl.int64)
    tmp437 = (tmp436 != 0)
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp442 = tmp437 | tmp441
    tmp444 = tmp443 == 0
    tmp445 = tmp444.to(tl.int64)
    tmp446 = (tmp445 != 0)
    tmp447 = tmp442 | tmp446
    tmp448 = tmp447 == 0
    tmp449 = tmp433 & tmp448
    tmp450 = tmp400 | tmp449
    tmp451 = tmp450 == 0
    tmp452 = tmp389 & tmp451
    tmp453 = tmp452 | tmp425
    tmp454 = tmp422 == 0
    tmp455 = tmp68 & tmp454
    tmp456 = tl.full([1], 16.0, tl.float64)
    tmp457 = tmp456 <= tmp71
    tmp458 = tmp455 & tmp457
    tmp459 = tmp431 == 0
    tmp460 = tmp458 & tmp459
    tmp461 = tmp453 == 0
    tmp463 = tmp461 | tmp462
    tmp464 = tmp460 & tmp463
    tmp466 = tmp465.to(tl.int64)
    tmp467 = (tmp466 != 0)
    tmp469 = tmp468.to(tl.int64)
    tmp470 = (tmp469 != 0)
    tmp471 = tmp467 | tmp470
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp476 = tmp464 & tmp475
    tmp477 = tmp460 & tmp453
    tmp478 = tmp462 == 0
    tmp479 = tmp477 & tmp478
    tmp481 = tmp480 == 0
    tmp483 = tmp481 | tmp482
    tmp484 = tmp479 & tmp483
    tmp485 = tmp484 | tmp476
    tmp486 = tmp422 | tmp485
    tmp487 = tmp458 & tmp431
    tmp488 = tmp481 == 0
    tmp489 = tmp487 & tmp488
    tmp490 = tmp489 == 0
    tmp491 = tmp431 & tmp490
    tmp492 = tmp464 & tmp462
    tmp493 = tmp476 == 0
    tmp494 = tmp492 & tmp493
    tmp495 = tmp491 | tmp494
    tmp496 = tmp483 == 0
    tmp497 = tmp479 & tmp496
    tmp499 = tmp498 == 0
    tmp500 = tmp499.to(tl.int64)
    tmp501 = (tmp500 != 0)
    tmp503 = tmp502 == 0
    tmp504 = tmp503.to(tl.int64)
    tmp505 = (tmp504 != 0)
    tmp506 = tmp501 | tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp511 = tmp506 | tmp510
    tmp512 = tmp511 == 0
    tmp513 = tmp497 & tmp512
    tmp514 = tmp464 | tmp513
    tmp515 = tmp514 == 0
    tmp516 = tmp453 & tmp515
    tmp517 = tmp516 | tmp489
    tmp518 = tmp486 == 0
    tmp519 = tmp68 & tmp518
    tmp520 = tl.full([1], 17.0, tl.float64)
    tmp521 = tmp520 <= tmp71
    tmp522 = tmp519 & tmp521
    tl.store(in_out_ptr0 + (x0), tmp486, xmask)
    tl.store(out_ptr22 + (x0), tmp495, xmask)
    tl.store(in_out_ptr8 + (x0), tmp517, xmask)
    tl.store(out_ptr23 + (x0), tmp522, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/sg/csgoylytwzr2v63xwpjqvsxvk2k7bsifc5thf5vbaqd4brnrw33o.py
# Topologically Sorted Source Nodes: [ticks_2, ticks_3, and__554, invert_352, and__555, and__526, invert_334, and__527, and__504, invert_320, and__505, and__482, invert_306, and__483, and__460, invert_292, and__461, and__438, invert_278, and__439, and__416, invert_264, and__417, and__394, invert_250, and__395, invert_238, and__376, and__377, invert_239, and__378, inside_2, reentry_2, getitem_320, invalid_16, invert_243, and__384, invert_244, or__89, working_16, crossing_2, getitem_324, hit_16, or__90, failed_17, invert_251, and__396, getitem_328, le_24, live_17, and__387, getitem_325, invert_245, leaving_16, invert_248, and__391, and__392, invert_249, and__393, entry_16, invert_252, and__398, invert_240, and__380, and__381, invert_241, and__382, getitem_322, invert_242, departing_update_16, invert_235, touching_2, getitem_326, invert_246, and__389, or__91, invert_247, and__390, departing_16, and__399, invert_253, and__400, getitem_330, invalid_17, invert_257, and__406, invert_258, or__94, working_17, getitem_334, hit_17, or__95, failed_18, invert_265, and__418, getitem_338, le_25, live_18, and__409, getitem_335, invert_259, leaving_17, invert_262, and__413, and__414, invert_263, and__415, entry_17, invert_266, and__420, invert_254, and__402, and__403, invert_255, and__404, getitem_332, invert_256, departing_update_17, getitem_336, invert_260, and__411, or__96, invert_261, and__412, departing_17, and__421, invert_267, and__422, getitem_340, invalid_18, invert_271, and__428, invert_272, or__99, working_18, getitem_344, hit_18, or__100, failed_19, invert_279, and__440, getitem_348, le_26, live_19, and__431, getitem_345, invert_273, leaving_18, invert_276, and__435, and__436, invert_277, and__437, entry_18, invert_280, and__442, invert_268, and__424, and__425, invert_269, and__426, getitem_342, invert_270, departing_update_18, getitem_346, invert_274, and__433, or__101, invert_275, and__434, departing_18, and__443, invert_281, and__444, getitem_350, invalid_19, invert_285, and__450, invert_286, or__104, working_19, getitem_354, hit_19, or__105, failed_20, invert_293, and__462, getitem_358, le_27, live_20, and__453, getitem_355, invert_287, leaving_19, invert_290, and__457, and__458, invert_291, and__459, entry_19, invert_294, and__464, invert_282, and__446, and__447, invert_283, and__448, getitem_352, invert_284, departing_update_19, getitem_356, invert_288, and__455, or__106, invert_289, and__456, departing_19, and__465, invert_295, and__466, getitem_360, invalid_20, invert_299, and__472, invert_300, or__109, working_20, getitem_364, hit_20, or__110, failed_21, invert_307, and__484, getitem_368, le_28, live_21, and__475, getitem_365, invert_301, leaving_20, invert_304, and__479, and__480, invert_305, and__481, entry_20, invert_308, and__486, invert_296, and__468, and__469, invert_297, and__470, getitem_362, invert_298, departing_update_20, getitem_366, invert_302, and__477, or__111, invert_303, and__478, departing_20, and__487, invert_309, and__488, getitem_370, invalid_21, invert_313, and__494, invert_314, or__114, working_21, getitem_374, hit_21, or__115, failed_22, invert_321, and__506, getitem_378, le_29, live_22, and__497, getitem_375, invert_315, leaving_21, invert_318, and__501, and__502, invert_319, and__503, entry_21, invert_322, and__508, invert_310, and__490, and__491, invert_311, and__492, getitem_372, invert_312, departing_update_21, getitem_376, invert_316, and__499, or__116, invert_317, and__500, departing_21, and__509, invert_323, and__510, getitem_380, invalid_22, invert_327, and__516, invert_328, or__119, working_22, getitem_384, hit_22, or__120, failed_23, invert_335, and__528, getitem_388, le_30, live_23, and__519, getitem_385, invert_329, leaving_22, invert_332, and__523, and__524, invert_333, and__525, entry_22, invert_336, and__530, invert_324, and__512, and__513, invert_325, and__514, getitem_382, invert_326, departing_update_22, getitem_386, invert_330, and__521, or__121, invert_331, and__522, departing_22, and__531, invert_337, and__532, getitem_390, invalid_23, invert_341, and__538, invert_342, or__124, working_23, getitem_394, hit_23, or__125, failed_24, invert_353, and__556, getitem_447, le_33, live_24, and__541, getitem_395, invert_343, leaving_23, invert_346, and__545, and__546, invert_347, and__547, entry_23, invert_338, and__534, and__535, invert_339, and__536, getitem_392, invert_340, departing_update_23, getitem_396, invert_344, and__543, or__126, invert_345, and__544, departing_23], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__376 => bitwise_and_382
#   and__377 => bitwise_and_383
#   and__378 => bitwise_and_384
#   and__380 => bitwise_and_386
#   and__381 => bitwise_and_387
#   and__382 => bitwise_and_388
#   and__384 => bitwise_and_390
#   and__387 => bitwise_and_393
#   and__389 => bitwise_and_395
#   and__390 => bitwise_and_396
#   and__391 => bitwise_and_397
#   and__392 => bitwise_and_398, select_273
#   and__393 => bitwise_and_399
#   and__394 => bitwise_and_400
#   and__395 => bitwise_and_401
#   and__396 => bitwise_and_402
#   and__398 => bitwise_and_404
#   and__399 => bitwise_and_405
#   and__400 => bitwise_and_406
#   and__402 => bitwise_and_408
#   and__403 => bitwise_and_409
#   and__404 => bitwise_and_410
#   and__406 => bitwise_and_412
#   and__409 => bitwise_and_415
#   and__411 => bitwise_and_417
#   and__412 => bitwise_and_418
#   and__413 => bitwise_and_419
#   and__414 => bitwise_and_420, select_287
#   and__415 => bitwise_and_421
#   and__416 => bitwise_and_422
#   and__417 => bitwise_and_423
#   and__418 => bitwise_and_424
#   and__420 => bitwise_and_426
#   and__421 => bitwise_and_427
#   and__422 => bitwise_and_428
#   and__424 => bitwise_and_430
#   and__425 => bitwise_and_431
#   and__426 => bitwise_and_432
#   and__428 => bitwise_and_434
#   and__431 => bitwise_and_437
#   and__433 => bitwise_and_439
#   and__434 => bitwise_and_440
#   and__435 => bitwise_and_441
#   and__436 => bitwise_and_442, select_301
#   and__437 => bitwise_and_443
#   and__438 => bitwise_and_444
#   and__439 => bitwise_and_445
#   and__440 => bitwise_and_446
#   and__442 => bitwise_and_448
#   and__443 => bitwise_and_449
#   and__444 => bitwise_and_450
#   and__446 => bitwise_and_452
#   and__447 => bitwise_and_453
#   and__448 => bitwise_and_454
#   and__450 => bitwise_and_456
#   and__453 => bitwise_and_459
#   and__455 => bitwise_and_461
#   and__456 => bitwise_and_462
#   and__457 => bitwise_and_463
#   and__458 => bitwise_and_464, select_315
#   and__459 => bitwise_and_465
#   and__460 => bitwise_and_466
#   and__461 => bitwise_and_467
#   and__462 => bitwise_and_468
#   and__464 => bitwise_and_470
#   and__465 => bitwise_and_471
#   and__466 => bitwise_and_472
#   and__468 => bitwise_and_474
#   and__469 => bitwise_and_475
#   and__470 => bitwise_and_476
#   and__472 => bitwise_and_478
#   and__475 => bitwise_and_481
#   and__477 => bitwise_and_483
#   and__478 => bitwise_and_484
#   and__479 => bitwise_and_485
#   and__480 => bitwise_and_486, select_329
#   and__481 => bitwise_and_487
#   and__482 => bitwise_and_488
#   and__483 => bitwise_and_489
#   and__484 => bitwise_and_490
#   and__486 => bitwise_and_492
#   and__487 => bitwise_and_493
#   and__488 => bitwise_and_494
#   and__490 => bitwise_and_496
#   and__491 => bitwise_and_497
#   and__492 => bitwise_and_498
#   and__494 => bitwise_and_500
#   and__497 => bitwise_and_503
#   and__499 => bitwise_and_505
#   and__500 => bitwise_and_506
#   and__501 => bitwise_and_507
#   and__502 => bitwise_and_508, select_343
#   and__503 => bitwise_and_509
#   and__504 => bitwise_and_510
#   and__505 => bitwise_and_511
#   and__506 => bitwise_and_512
#   and__508 => bitwise_and_514
#   and__509 => bitwise_and_515
#   and__510 => bitwise_and_516
#   and__512 => bitwise_and_518
#   and__513 => bitwise_and_519
#   and__514 => bitwise_and_520
#   and__516 => bitwise_and_522
#   and__519 => bitwise_and_525
#   and__521 => bitwise_and_527
#   and__522 => bitwise_and_528
#   and__523 => bitwise_and_529
#   and__524 => bitwise_and_530, select_357
#   and__525 => bitwise_and_531
#   and__526 => bitwise_and_532
#   and__527 => bitwise_and_533
#   and__528 => bitwise_and_534
#   and__530 => bitwise_and_536
#   and__531 => bitwise_and_537
#   and__532 => bitwise_and_538
#   and__534 => bitwise_and_540
#   and__535 => bitwise_and_541
#   and__536 => bitwise_and_542
#   and__538 => bitwise_and_544
#   and__541 => bitwise_and_547
#   and__543 => bitwise_and_549
#   and__544 => bitwise_and_550
#   and__545 => bitwise_and_551
#   and__546 => bitwise_and_552, select_371
#   and__547 => bitwise_and_553
#   and__554 => bitwise_and_562
#   and__555 => bitwise_and_563
#   and__556 => bitwise_and_564
#   crossing_2 => any_10
#   departing_16 => bitwise_or_109
#   departing_17 => bitwise_or_115
#   departing_18 => bitwise_or_121
#   departing_19 => bitwise_or_127
#   departing_20 => bitwise_or_133
#   departing_21 => bitwise_or_139
#   departing_22 => bitwise_or_145
#   departing_23 => bitwise_or_151
#   departing_update_16 => bitwise_and_389
#   departing_update_17 => bitwise_and_411
#   departing_update_18 => bitwise_and_433
#   departing_update_19 => bitwise_and_455
#   departing_update_20 => bitwise_and_477
#   departing_update_21 => bitwise_and_499
#   departing_update_22 => bitwise_and_521
#   departing_update_23 => bitwise_and_543
#   entry_16 => bitwise_or_110
#   entry_17 => bitwise_or_116
#   entry_18 => bitwise_or_122
#   entry_19 => bitwise_or_128
#   entry_20 => bitwise_or_134
#   entry_21 => bitwise_or_140
#   entry_22 => bitwise_or_146
#   entry_23 => bitwise_or_152
#   failed_17 => bitwise_or_107
#   failed_18 => bitwise_or_113
#   failed_19 => bitwise_or_119
#   failed_20 => bitwise_or_125
#   failed_21 => bitwise_or_131
#   failed_22 => bitwise_or_137
#   failed_23 => bitwise_or_143
#   failed_24 => bitwise_or_149
#   getitem_320 => select_263
#   getitem_322 => select_266
#   getitem_324 => select_269
#   getitem_325 => select_270
#   getitem_326 => select_271
#   getitem_328 => select_274
#   getitem_330 => select_277
#   getitem_332 => select_280
#   getitem_334 => select_283
#   getitem_335 => select_284
#   getitem_336 => select_285
#   getitem_338 => select_288
#   getitem_340 => select_291
#   getitem_342 => select_294
#   getitem_344 => select_297
#   getitem_345 => select_298
#   getitem_346 => select_299
#   getitem_348 => select_302
#   getitem_350 => select_305
#   getitem_352 => select_308
#   getitem_354 => select_311
#   getitem_355 => select_312
#   getitem_356 => select_313
#   getitem_358 => select_316
#   getitem_360 => select_319
#   getitem_362 => select_322
#   getitem_364 => select_325
#   getitem_365 => select_326
#   getitem_366 => select_327
#   getitem_368 => select_330
#   getitem_370 => select_333
#   getitem_372 => select_336
#   getitem_374 => select_339
#   getitem_375 => select_340
#   getitem_376 => select_341
#   getitem_378 => select_344
#   getitem_380 => select_347
#   getitem_382 => select_350
#   getitem_384 => select_353
#   getitem_385 => select_354
#   getitem_386 => select_355
#   getitem_388 => select_358
#   getitem_390 => select_361
#   getitem_392 => select_364
#   getitem_394 => select_367
#   getitem_395 => select_368
#   getitem_396 => select_369
#   getitem_447 => select_384
#   hit_16 => bitwise_and_392
#   hit_17 => bitwise_and_414
#   hit_18 => bitwise_and_436
#   hit_19 => bitwise_and_458
#   hit_20 => bitwise_and_480
#   hit_21 => bitwise_and_502
#   hit_22 => bitwise_and_524
#   hit_23 => bitwise_and_546
#   inside_2 => bitwise_not_232
#   invalid_16 => bitwise_and_385
#   invalid_17 => bitwise_and_407
#   invalid_18 => bitwise_and_429
#   invalid_19 => bitwise_and_451
#   invalid_20 => bitwise_and_473
#   invalid_21 => bitwise_and_495
#   invalid_22 => bitwise_and_517
#   invalid_23 => bitwise_and_539
#   invert_235 => bitwise_not_235
#   invert_238 => bitwise_not_238
#   invert_239 => bitwise_not_239, select_262
#   invert_240 => bitwise_not_240
#   invert_241 => bitwise_not_241, select_265
#   invert_242 => bitwise_not_242
#   invert_243 => bitwise_not_243
#   invert_244 => bitwise_not_244
#   invert_245 => bitwise_not_245
#   invert_246 => bitwise_not_246
#   invert_247 => bitwise_not_247
#   invert_248 => bitwise_not_248
#   invert_249 => bitwise_not_249
#   invert_250 => bitwise_not_250
#   invert_251 => bitwise_not_251
#   invert_252 => bitwise_not_252
#   invert_253 => bitwise_not_253, select_276
#   invert_254 => bitwise_not_254
#   invert_255 => bitwise_not_255, select_279
#   invert_256 => bitwise_not_256
#   invert_257 => bitwise_not_257
#   invert_258 => bitwise_not_258
#   invert_259 => bitwise_not_259
#   invert_260 => bitwise_not_260
#   invert_261 => bitwise_not_261
#   invert_262 => bitwise_not_262
#   invert_263 => bitwise_not_263
#   invert_264 => bitwise_not_264
#   invert_265 => bitwise_not_265
#   invert_266 => bitwise_not_266
#   invert_267 => bitwise_not_267, select_290
#   invert_268 => bitwise_not_268
#   invert_269 => bitwise_not_269, select_293
#   invert_270 => bitwise_not_270
#   invert_271 => bitwise_not_271
#   invert_272 => bitwise_not_272
#   invert_273 => bitwise_not_273
#   invert_274 => bitwise_not_274
#   invert_275 => bitwise_not_275
#   invert_276 => bitwise_not_276
#   invert_277 => bitwise_not_277
#   invert_278 => bitwise_not_278
#   invert_279 => bitwise_not_279
#   invert_280 => bitwise_not_280
#   invert_281 => bitwise_not_281, select_304
#   invert_282 => bitwise_not_282
#   invert_283 => bitwise_not_283, select_307
#   invert_284 => bitwise_not_284
#   invert_285 => bitwise_not_285
#   invert_286 => bitwise_not_286
#   invert_287 => bitwise_not_287
#   invert_288 => bitwise_not_288
#   invert_289 => bitwise_not_289
#   invert_290 => bitwise_not_290
#   invert_291 => bitwise_not_291
#   invert_292 => bitwise_not_292
#   invert_293 => bitwise_not_293
#   invert_294 => bitwise_not_294
#   invert_295 => bitwise_not_295, select_318
#   invert_296 => bitwise_not_296
#   invert_297 => bitwise_not_297, select_321
#   invert_298 => bitwise_not_298
#   invert_299 => bitwise_not_299
#   invert_300 => bitwise_not_300
#   invert_301 => bitwise_not_301
#   invert_302 => bitwise_not_302
#   invert_303 => bitwise_not_303
#   invert_304 => bitwise_not_304
#   invert_305 => bitwise_not_305
#   invert_306 => bitwise_not_306
#   invert_307 => bitwise_not_307
#   invert_308 => bitwise_not_308
#   invert_309 => bitwise_not_309, select_332
#   invert_310 => bitwise_not_310
#   invert_311 => bitwise_not_311, select_335
#   invert_312 => bitwise_not_312
#   invert_313 => bitwise_not_313
#   invert_314 => bitwise_not_314
#   invert_315 => bitwise_not_315
#   invert_316 => bitwise_not_316
#   invert_317 => bitwise_not_317
#   invert_318 => bitwise_not_318
#   invert_319 => bitwise_not_319
#   invert_320 => bitwise_not_320
#   invert_321 => bitwise_not_321
#   invert_322 => bitwise_not_322
#   invert_323 => bitwise_not_323, select_346
#   invert_324 => bitwise_not_324
#   invert_325 => bitwise_not_325, select_349
#   invert_326 => bitwise_not_326
#   invert_327 => bitwise_not_327
#   invert_328 => bitwise_not_328
#   invert_329 => bitwise_not_329
#   invert_330 => bitwise_not_330
#   invert_331 => bitwise_not_331
#   invert_332 => bitwise_not_332
#   invert_333 => bitwise_not_333
#   invert_334 => bitwise_not_334
#   invert_335 => bitwise_not_335
#   invert_336 => bitwise_not_336
#   invert_337 => bitwise_not_337, select_360
#   invert_338 => bitwise_not_338
#   invert_339 => bitwise_not_339, select_363
#   invert_340 => bitwise_not_340
#   invert_341 => bitwise_not_341
#   invert_342 => bitwise_not_342
#   invert_343 => bitwise_not_343
#   invert_344 => bitwise_not_344
#   invert_345 => bitwise_not_345
#   invert_346 => bitwise_not_346
#   invert_347 => bitwise_not_347
#   invert_352 => bitwise_not_352
#   invert_353 => bitwise_not_353
#   le_24 => le_24
#   le_25 => le_25
#   le_26 => le_26
#   le_27 => le_27
#   le_28 => le_28
#   le_29 => le_29
#   le_30 => le_30
#   le_33 => le_33
#   leaving_16 => bitwise_and_394
#   leaving_17 => bitwise_and_416
#   leaving_18 => bitwise_and_438
#   leaving_19 => bitwise_and_460
#   leaving_20 => bitwise_and_482
#   leaving_21 => bitwise_and_504
#   leaving_22 => bitwise_and_526
#   leaving_23 => bitwise_and_548
#   live_17 => bitwise_and_403
#   live_18 => bitwise_and_425
#   live_19 => bitwise_and_447
#   live_20 => bitwise_and_469
#   live_21 => bitwise_and_491
#   live_22 => bitwise_and_513
#   live_23 => bitwise_and_535
#   live_24 => bitwise_and_565
#   or__100 => bitwise_or_118
#   or__101 => bitwise_or_120
#   or__104 => bitwise_or_123, select_310
#   or__105 => bitwise_or_124
#   or__106 => bitwise_or_126
#   or__109 => bitwise_or_129, select_324
#   or__110 => bitwise_or_130
#   or__111 => bitwise_or_132
#   or__114 => bitwise_or_135, select_338
#   or__115 => bitwise_or_136
#   or__116 => bitwise_or_138
#   or__119 => bitwise_or_141, select_352
#   or__120 => bitwise_or_142
#   or__121 => bitwise_or_144
#   or__124 => bitwise_or_147, select_366
#   or__125 => bitwise_or_148
#   or__126 => bitwise_or_150
#   or__89 => bitwise_or_105, select_268
#   or__90 => bitwise_or_106
#   or__91 => bitwise_or_108
#   or__94 => bitwise_or_111, select_282
#   or__95 => bitwise_or_112
#   or__96 => bitwise_or_114
#   or__99 => bitwise_or_117, select_296
#   reentry_2 => bitwise_or_103, squeeze_5
#   ticks_2 => iota_14
#   ticks_3 => iota_21
#   touching_2 => any_12
#   working_16 => bitwise_and_391
#   working_17 => bitwise_and_413
#   working_18 => bitwise_and_435
#   working_19 => bitwise_and_457
#   working_20 => bitwise_and_479
#   working_21 => bitwise_and_501
#   working_22 => bitwise_and_523
#   working_23 => bitwise_and_545
# Graph fragment:
#   %bitwise_and_381 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_381]
#   %bitwise_or_101 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_101]
#   %bitwise_or_100 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_100]
#   %bitwise_and_373 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_373]
#   %buf59 : Tensor  = PlaceHolder[target=buf59]
#   %bitwise_or_98 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_98]
#   %any_9 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=any_9]
#   %buf54 : Tensor  = PlaceHolder[target=buf54]
#   %bitwise_and_392 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_392]
#   %any_11 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_11]
#   %bitwise_and_395 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_395]
#   %arg5_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_107 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_107]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_403 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_403]
#   %bitwise_or_110 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_110]
#   %bitwise_or_109 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_109]
#   %bitwise_and_414 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_414]
#   %bitwise_and_417 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_417]
#   %bitwise_or_113 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_113]
#   %bitwise_and_425 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_425]
#   %bitwise_or_116 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_116]
#   %bitwise_or_115 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_115]
#   %bitwise_and_436 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_436]
#   %bitwise_and_439 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_439]
#   %bitwise_or_119 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_119]
#   %bitwise_and_447 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_447]
#   %bitwise_or_122 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_122]
#   %bitwise_or_121 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_121]
#   %bitwise_and_458 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_458]
#   %bitwise_and_461 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_461]
#   %bitwise_or_125 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_125]
#   %bitwise_and_469 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_469]
#   %bitwise_or_128 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_128]
#   %bitwise_or_127 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_127]
#   %bitwise_and_480 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_480]
#   %bitwise_and_483 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_483]
#   %bitwise_or_131 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_131]
#   %bitwise_and_491 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_491]
#   %bitwise_or_134 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_134]
#   %bitwise_or_133 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_133]
#   %bitwise_and_502 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_502]
#   %bitwise_and_505 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_505]
#   %bitwise_or_137 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_137]
#   %bitwise_and_513 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_513]
#   %bitwise_or_140 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_140]
#   %bitwise_or_139 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_139]
#   %bitwise_and_524 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_524]
#   %bitwise_and_527 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_527]
#   %bitwise_or_143 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_143]
#   %bitwise_and_535 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_535]
#   %bitwise_or_146 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_146]
#   %bitwise_or_145 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_145]
#   %bitwise_and_546 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_546]
#   %bitwise_and_549 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_549]
#   %bitwise_or_149 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_149]
#   %iota_14 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 17, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %iota_21 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 25, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %bitwise_and_562 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_352 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_563 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_562, %bitwise_not_352), kwargs = {})
#   %bitwise_and_532 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_334 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_533 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_532, %bitwise_not_334), kwargs = {})
#   %bitwise_and_510 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_320 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_511 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_510, %bitwise_not_320), kwargs = {})
#   %bitwise_and_488 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_306 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_489 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_488, %bitwise_not_306), kwargs = {})
#   %bitwise_and_466 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_292 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_467 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_466, %bitwise_not_292), kwargs = {})
#   %bitwise_and_444 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_278 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_445 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_444, %bitwise_not_278), kwargs = {})
#   %bitwise_and_422 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_264 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_423 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_422, %bitwise_not_264), kwargs = {})
#   %bitwise_and_400 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_250 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_401 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_400, %bitwise_not_250), kwargs = {})
#   %bitwise_not_238 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_101,), kwargs = {})
#   %bitwise_and_382 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_381, %bitwise_not_238), kwargs = {})
#   %bitwise_and_383 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_382, %bitwise_or_100), kwargs = {})
#   %select_262 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 0), kwargs = {})
#   %bitwise_not_239 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_262,), kwargs = {})
#   %bitwise_and_384 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_383, %bitwise_not_239), kwargs = {})
#   %bitwise_not_232 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_9,), kwargs = {})
#   %squeeze_5 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%empty_4, -1), kwargs = {})
#   %bitwise_or_103 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_232, %squeeze_5), kwargs = {})
#   %select_263 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 0), kwargs = {})
#   %bitwise_and_385 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_384, %select_263), kwargs = {})
#   %bitwise_not_243 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_101,), kwargs = {})
#   %bitwise_and_390 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_381, %bitwise_not_243), kwargs = {})
#   %bitwise_not_244 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_100,), kwargs = {})
#   %select_268 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 0), kwargs = {})
#   %bitwise_or_105 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_244, %select_268), kwargs = {})
#   %bitwise_and_391 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_390, %bitwise_or_105), kwargs = {})
#   %any_10 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%empty_5, -1), kwargs = {})
#   %select_269 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 0), kwargs = {})
#   %bitwise_and_392 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_391, %select_269), kwargs = {})
#   %bitwise_or_106 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_385, %bitwise_and_392), kwargs = {})
#   %bitwise_or_107 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_98, %bitwise_or_106), kwargs = {})
#   %bitwise_not_251 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_107,), kwargs = {})
#   %bitwise_and_402 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_401, %bitwise_not_251), kwargs = {})
#   %select_274 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 1), kwargs = {})
#   %le_24 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_274, %clamp_min), kwargs = {})
#   %bitwise_and_403 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_402, %le_24), kwargs = {})
#   %bitwise_and_393 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_381, %bitwise_or_101), kwargs = {})
#   %select_270 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 0), kwargs = {})
#   %bitwise_not_245 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_270,), kwargs = {})
#   %bitwise_and_394 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_393, %bitwise_not_245), kwargs = {})
#   %bitwise_not_248 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_394,), kwargs = {})
#   %bitwise_and_397 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_101, %bitwise_not_248), kwargs = {})
#   %select_273 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 0), kwargs = {})
#   %bitwise_and_398 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_391, %select_273), kwargs = {})
#   %bitwise_not_249 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_392,), kwargs = {})
#   %bitwise_and_399 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_398, %bitwise_not_249), kwargs = {})
#   %bitwise_or_110 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_397, %bitwise_and_399), kwargs = {})
#   %bitwise_not_252 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_110,), kwargs = {})
#   %bitwise_and_404 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_403, %bitwise_not_252), kwargs = {})
#   %bitwise_not_240 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_101,), kwargs = {})
#   %bitwise_and_386 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_381, %bitwise_not_240), kwargs = {})
#   %bitwise_and_387 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_386, %bitwise_or_100), kwargs = {})
#   %select_265 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 0), kwargs = {})
#   %bitwise_not_241 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_265,), kwargs = {})
#   %bitwise_and_388 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_387, %bitwise_not_241), kwargs = {})
#   %select_266 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 0), kwargs = {})
#   %bitwise_not_242 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_266,), kwargs = {})
#   %bitwise_and_389 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_388, %bitwise_not_242), kwargs = {})
#   %bitwise_not_235 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_11,), kwargs = {})
#   %any_12 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_235, -1), kwargs = {})
#   %select_271 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 0), kwargs = {})
#   %bitwise_not_246 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_271,), kwargs = {})
#   %bitwise_and_395 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_389, %bitwise_not_246), kwargs = {})
#   %bitwise_or_108 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_391, %bitwise_and_395), kwargs = {})
#   %bitwise_not_247 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_108,), kwargs = {})
#   %bitwise_and_396 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_100, %bitwise_not_247), kwargs = {})
#   %bitwise_or_109 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_396, %bitwise_and_394), kwargs = {})
#   %bitwise_and_405 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_404, %bitwise_or_109), kwargs = {})
#   %select_276 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 1), kwargs = {})
#   %bitwise_not_253 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_276,), kwargs = {})
#   %bitwise_and_406 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_405, %bitwise_not_253), kwargs = {})
#   %select_277 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 1), kwargs = {})
#   %bitwise_and_407 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_406, %select_277), kwargs = {})
#   %bitwise_not_257 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_110,), kwargs = {})
#   %bitwise_and_412 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_403, %bitwise_not_257), kwargs = {})
#   %bitwise_not_258 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_109,), kwargs = {})
#   %select_282 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 1), kwargs = {})
#   %bitwise_or_111 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_258, %select_282), kwargs = {})
#   %bitwise_and_413 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_412, %bitwise_or_111), kwargs = {})
#   %select_283 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 1), kwargs = {})
#   %bitwise_and_414 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_413, %select_283), kwargs = {})
#   %bitwise_or_112 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_407, %bitwise_and_414), kwargs = {})
#   %bitwise_or_113 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_107, %bitwise_or_112), kwargs = {})
#   %bitwise_not_265 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_113,), kwargs = {})
#   %bitwise_and_424 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_423, %bitwise_not_265), kwargs = {})
#   %select_288 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 2), kwargs = {})
#   %le_25 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_288, %clamp_min), kwargs = {})
#   %bitwise_and_425 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_424, %le_25), kwargs = {})
#   %bitwise_and_415 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_403, %bitwise_or_110), kwargs = {})
#   %select_284 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 1), kwargs = {})
#   %bitwise_not_259 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_284,), kwargs = {})
#   %bitwise_and_416 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_415, %bitwise_not_259), kwargs = {})
#   %bitwise_not_262 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_416,), kwargs = {})
#   %bitwise_and_419 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_110, %bitwise_not_262), kwargs = {})
#   %select_287 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 1), kwargs = {})
#   %bitwise_and_420 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_413, %select_287), kwargs = {})
#   %bitwise_not_263 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_414,), kwargs = {})
#   %bitwise_and_421 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_420, %bitwise_not_263), kwargs = {})
#   %bitwise_or_116 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_419, %bitwise_and_421), kwargs = {})
#   %bitwise_not_266 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_116,), kwargs = {})
#   %bitwise_and_426 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_425, %bitwise_not_266), kwargs = {})
#   %bitwise_not_254 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_110,), kwargs = {})
#   %bitwise_and_408 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_403, %bitwise_not_254), kwargs = {})
#   %bitwise_and_409 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_408, %bitwise_or_109), kwargs = {})
#   %select_279 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 1), kwargs = {})
#   %bitwise_not_255 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_279,), kwargs = {})
#   %bitwise_and_410 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_409, %bitwise_not_255), kwargs = {})
#   %select_280 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 1), kwargs = {})
#   %bitwise_not_256 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_280,), kwargs = {})
#   %bitwise_and_411 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_410, %bitwise_not_256), kwargs = {})
#   %select_285 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 1), kwargs = {})
#   %bitwise_not_260 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_285,), kwargs = {})
#   %bitwise_and_417 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_411, %bitwise_not_260), kwargs = {})
#   %bitwise_or_114 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_413, %bitwise_and_417), kwargs = {})
#   %bitwise_not_261 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_114,), kwargs = {})
#   %bitwise_and_418 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_109, %bitwise_not_261), kwargs = {})
#   %bitwise_or_115 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_418, %bitwise_and_416), kwargs = {})
#   %bitwise_and_427 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_426, %bitwise_or_115), kwargs = {})
#   %select_290 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 2), kwargs = {})
#   %bitwise_not_267 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_290,), kwargs = {})
#   %bitwise_and_428 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_427, %bitwise_not_267), kwargs = {})
#   %select_291 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 2), kwargs = {})
#   %bitwise_and_429 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_428, %select_291), kwargs = {})
#   %bitwise_not_271 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_116,), kwargs = {})
#   %bitwise_and_434 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_425, %bitwise_not_271), kwargs = {})
#   %bitwise_not_272 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_115,), kwargs = {})
#   %select_296 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 2), kwargs = {})
#   %bitwise_or_117 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_272, %select_296), kwargs = {})
#   %bitwise_and_435 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_434, %bitwise_or_117), kwargs = {})
#   %select_297 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 2), kwargs = {})
#   %bitwise_and_436 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_435, %select_297), kwargs = {})
#   %bitwise_or_118 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_429, %bitwise_and_436), kwargs = {})
#   %bitwise_or_119 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_113, %bitwise_or_118), kwargs = {})
#   %bitwise_not_279 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_119,), kwargs = {})
#   %bitwise_and_446 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_445, %bitwise_not_279), kwargs = {})
#   %select_302 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 3), kwargs = {})
#   %le_26 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_302, %clamp_min), kwargs = {})
#   %bitwise_and_447 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_446, %le_26), kwargs = {})
#   %bitwise_and_437 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_425, %bitwise_or_116), kwargs = {})
#   %select_298 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 2), kwargs = {})
#   %bitwise_not_273 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_298,), kwargs = {})
#   %bitwise_and_438 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_437, %bitwise_not_273), kwargs = {})
#   %bitwise_not_276 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_438,), kwargs = {})
#   %bitwise_and_441 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_116, %bitwise_not_276), kwargs = {})
#   %select_301 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 2), kwargs = {})
#   %bitwise_and_442 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_435, %select_301), kwargs = {})
#   %bitwise_not_277 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_436,), kwargs = {})
#   %bitwise_and_443 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_442, %bitwise_not_277), kwargs = {})
#   %bitwise_or_122 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_441, %bitwise_and_443), kwargs = {})
#   %bitwise_not_280 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_122,), kwargs = {})
#   %bitwise_and_448 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_447, %bitwise_not_280), kwargs = {})
#   %bitwise_not_268 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_116,), kwargs = {})
#   %bitwise_and_430 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_425, %bitwise_not_268), kwargs = {})
#   %bitwise_and_431 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_430, %bitwise_or_115), kwargs = {})
#   %select_293 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 2), kwargs = {})
#   %bitwise_not_269 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_293,), kwargs = {})
#   %bitwise_and_432 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_431, %bitwise_not_269), kwargs = {})
#   %select_294 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 2), kwargs = {})
#   %bitwise_not_270 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_294,), kwargs = {})
#   %bitwise_and_433 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_432, %bitwise_not_270), kwargs = {})
#   %select_299 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 2), kwargs = {})
#   %bitwise_not_274 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_299,), kwargs = {})
#   %bitwise_and_439 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_433, %bitwise_not_274), kwargs = {})
#   %bitwise_or_120 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_435, %bitwise_and_439), kwargs = {})
#   %bitwise_not_275 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_120,), kwargs = {})
#   %bitwise_and_440 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_115, %bitwise_not_275), kwargs = {})
#   %bitwise_or_121 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_440, %bitwise_and_438), kwargs = {})
#   %bitwise_and_449 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_448, %bitwise_or_121), kwargs = {})
#   %select_304 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 3), kwargs = {})
#   %bitwise_not_281 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_304,), kwargs = {})
#   %bitwise_and_450 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_449, %bitwise_not_281), kwargs = {})
#   %select_305 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 3), kwargs = {})
#   %bitwise_and_451 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_450, %select_305), kwargs = {})
#   %bitwise_not_285 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_122,), kwargs = {})
#   %bitwise_and_456 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_447, %bitwise_not_285), kwargs = {})
#   %bitwise_not_286 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_121,), kwargs = {})
#   %select_310 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 3), kwargs = {})
#   %bitwise_or_123 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_286, %select_310), kwargs = {})
#   %bitwise_and_457 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_456, %bitwise_or_123), kwargs = {})
#   %select_311 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 3), kwargs = {})
#   %bitwise_and_458 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_457, %select_311), kwargs = {})
#   %bitwise_or_124 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_451, %bitwise_and_458), kwargs = {})
#   %bitwise_or_125 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_119, %bitwise_or_124), kwargs = {})
#   %bitwise_not_293 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_125,), kwargs = {})
#   %bitwise_and_468 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_467, %bitwise_not_293), kwargs = {})
#   %select_316 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 4), kwargs = {})
#   %le_27 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_316, %clamp_min), kwargs = {})
#   %bitwise_and_469 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_468, %le_27), kwargs = {})
#   %bitwise_and_459 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_447, %bitwise_or_122), kwargs = {})
#   %select_312 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 3), kwargs = {})
#   %bitwise_not_287 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_312,), kwargs = {})
#   %bitwise_and_460 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_459, %bitwise_not_287), kwargs = {})
#   %bitwise_not_290 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_460,), kwargs = {})
#   %bitwise_and_463 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_122, %bitwise_not_290), kwargs = {})
#   %select_315 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 3), kwargs = {})
#   %bitwise_and_464 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_457, %select_315), kwargs = {})
#   %bitwise_not_291 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_458,), kwargs = {})
#   %bitwise_and_465 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_464, %bitwise_not_291), kwargs = {})
#   %bitwise_or_128 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_463, %bitwise_and_465), kwargs = {})
#   %bitwise_not_294 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_128,), kwargs = {})
#   %bitwise_and_470 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_469, %bitwise_not_294), kwargs = {})
#   %bitwise_not_282 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_122,), kwargs = {})
#   %bitwise_and_452 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_447, %bitwise_not_282), kwargs = {})
#   %bitwise_and_453 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_452, %bitwise_or_121), kwargs = {})
#   %select_307 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 3), kwargs = {})
#   %bitwise_not_283 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_307,), kwargs = {})
#   %bitwise_and_454 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_453, %bitwise_not_283), kwargs = {})
#   %select_308 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 3), kwargs = {})
#   %bitwise_not_284 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_308,), kwargs = {})
#   %bitwise_and_455 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_454, %bitwise_not_284), kwargs = {})
#   %select_313 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 3), kwargs = {})
#   %bitwise_not_288 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_313,), kwargs = {})
#   %bitwise_and_461 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_455, %bitwise_not_288), kwargs = {})
#   %bitwise_or_126 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_457, %bitwise_and_461), kwargs = {})
#   %bitwise_not_289 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_126,), kwargs = {})
#   %bitwise_and_462 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_121, %bitwise_not_289), kwargs = {})
#   %bitwise_or_127 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_462, %bitwise_and_460), kwargs = {})
#   %bitwise_and_471 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_470, %bitwise_or_127), kwargs = {})
#   %select_318 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 4), kwargs = {})
#   %bitwise_not_295 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_318,), kwargs = {})
#   %bitwise_and_472 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_471, %bitwise_not_295), kwargs = {})
#   %select_319 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 4), kwargs = {})
#   %bitwise_and_473 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_472, %select_319), kwargs = {})
#   %bitwise_not_299 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_128,), kwargs = {})
#   %bitwise_and_478 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_469, %bitwise_not_299), kwargs = {})
#   %bitwise_not_300 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_127,), kwargs = {})
#   %select_324 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 4), kwargs = {})
#   %bitwise_or_129 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_300, %select_324), kwargs = {})
#   %bitwise_and_479 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_478, %bitwise_or_129), kwargs = {})
#   %select_325 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 4), kwargs = {})
#   %bitwise_and_480 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_479, %select_325), kwargs = {})
#   %bitwise_or_130 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_473, %bitwise_and_480), kwargs = {})
#   %bitwise_or_131 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_125, %bitwise_or_130), kwargs = {})
#   %bitwise_not_307 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_131,), kwargs = {})
#   %bitwise_and_490 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_489, %bitwise_not_307), kwargs = {})
#   %select_330 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 5), kwargs = {})
#   %le_28 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_330, %clamp_min), kwargs = {})
#   %bitwise_and_491 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_490, %le_28), kwargs = {})
#   %bitwise_and_481 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_469, %bitwise_or_128), kwargs = {})
#   %select_326 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 4), kwargs = {})
#   %bitwise_not_301 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_326,), kwargs = {})
#   %bitwise_and_482 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_481, %bitwise_not_301), kwargs = {})
#   %bitwise_not_304 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_482,), kwargs = {})
#   %bitwise_and_485 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_128, %bitwise_not_304), kwargs = {})
#   %select_329 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 4), kwargs = {})
#   %bitwise_and_486 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_479, %select_329), kwargs = {})
#   %bitwise_not_305 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_480,), kwargs = {})
#   %bitwise_and_487 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_486, %bitwise_not_305), kwargs = {})
#   %bitwise_or_134 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_485, %bitwise_and_487), kwargs = {})
#   %bitwise_not_308 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_134,), kwargs = {})
#   %bitwise_and_492 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_491, %bitwise_not_308), kwargs = {})
#   %bitwise_not_296 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_128,), kwargs = {})
#   %bitwise_and_474 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_469, %bitwise_not_296), kwargs = {})
#   %bitwise_and_475 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_474, %bitwise_or_127), kwargs = {})
#   %select_321 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 4), kwargs = {})
#   %bitwise_not_297 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_321,), kwargs = {})
#   %bitwise_and_476 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_475, %bitwise_not_297), kwargs = {})
#   %select_322 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 4), kwargs = {})
#   %bitwise_not_298 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_322,), kwargs = {})
#   %bitwise_and_477 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_476, %bitwise_not_298), kwargs = {})
#   %select_327 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 4), kwargs = {})
#   %bitwise_not_302 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_327,), kwargs = {})
#   %bitwise_and_483 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_477, %bitwise_not_302), kwargs = {})
#   %bitwise_or_132 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_479, %bitwise_and_483), kwargs = {})
#   %bitwise_not_303 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_132,), kwargs = {})
#   %bitwise_and_484 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_127, %bitwise_not_303), kwargs = {})
#   %bitwise_or_133 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_484, %bitwise_and_482), kwargs = {})
#   %bitwise_and_493 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_492, %bitwise_or_133), kwargs = {})
#   %select_332 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 5), kwargs = {})
#   %bitwise_not_309 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_332,), kwargs = {})
#   %bitwise_and_494 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_493, %bitwise_not_309), kwargs = {})
#   %select_333 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 5), kwargs = {})
#   %bitwise_and_495 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_494, %select_333), kwargs = {})
#   %bitwise_not_313 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_134,), kwargs = {})
#   %bitwise_and_500 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_491, %bitwise_not_313), kwargs = {})
#   %bitwise_not_314 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_133,), kwargs = {})
#   %select_338 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 5), kwargs = {})
#   %bitwise_or_135 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_314, %select_338), kwargs = {})
#   %bitwise_and_501 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_500, %bitwise_or_135), kwargs = {})
#   %select_339 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 5), kwargs = {})
#   %bitwise_and_502 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_501, %select_339), kwargs = {})
#   %bitwise_or_136 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_495, %bitwise_and_502), kwargs = {})
#   %bitwise_or_137 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_131, %bitwise_or_136), kwargs = {})
#   %bitwise_not_321 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_137,), kwargs = {})
#   %bitwise_and_512 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_511, %bitwise_not_321), kwargs = {})
#   %select_344 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 6), kwargs = {})
#   %le_29 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_344, %clamp_min), kwargs = {})
#   %bitwise_and_513 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_512, %le_29), kwargs = {})
#   %bitwise_and_503 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_491, %bitwise_or_134), kwargs = {})
#   %select_340 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 5), kwargs = {})
#   %bitwise_not_315 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_340,), kwargs = {})
#   %bitwise_and_504 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_503, %bitwise_not_315), kwargs = {})
#   %bitwise_not_318 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_504,), kwargs = {})
#   %bitwise_and_507 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_134, %bitwise_not_318), kwargs = {})
#   %select_343 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 5), kwargs = {})
#   %bitwise_and_508 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_501, %select_343), kwargs = {})
#   %bitwise_not_319 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_502,), kwargs = {})
#   %bitwise_and_509 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_508, %bitwise_not_319), kwargs = {})
#   %bitwise_or_140 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_507, %bitwise_and_509), kwargs = {})
#   %bitwise_not_322 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_140,), kwargs = {})
#   %bitwise_and_514 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_513, %bitwise_not_322), kwargs = {})
#   %bitwise_not_310 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_134,), kwargs = {})
#   %bitwise_and_496 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_491, %bitwise_not_310), kwargs = {})
#   %bitwise_and_497 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_496, %bitwise_or_133), kwargs = {})
#   %select_335 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 5), kwargs = {})
#   %bitwise_not_311 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_335,), kwargs = {})
#   %bitwise_and_498 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_497, %bitwise_not_311), kwargs = {})
#   %select_336 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 5), kwargs = {})
#   %bitwise_not_312 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_336,), kwargs = {})
#   %bitwise_and_499 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_498, %bitwise_not_312), kwargs = {})
#   %select_341 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 5), kwargs = {})
#   %bitwise_not_316 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_341,), kwargs = {})
#   %bitwise_and_505 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_499, %bitwise_not_316), kwargs = {})
#   %bitwise_or_138 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_501, %bitwise_and_505), kwargs = {})
#   %bitwise_not_317 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_138,), kwargs = {})
#   %bitwise_and_506 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_133, %bitwise_not_317), kwargs = {})
#   %bitwise_or_139 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_506, %bitwise_and_504), kwargs = {})
#   %bitwise_and_515 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_514, %bitwise_or_139), kwargs = {})
#   %select_346 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 6), kwargs = {})
#   %bitwise_not_323 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_346,), kwargs = {})
#   %bitwise_and_516 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_515, %bitwise_not_323), kwargs = {})
#   %select_347 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 6), kwargs = {})
#   %bitwise_and_517 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_516, %select_347), kwargs = {})
#   %bitwise_not_327 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_140,), kwargs = {})
#   %bitwise_and_522 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_513, %bitwise_not_327), kwargs = {})
#   %bitwise_not_328 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_139,), kwargs = {})
#   %select_352 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 6), kwargs = {})
#   %bitwise_or_141 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_328, %select_352), kwargs = {})
#   %bitwise_and_523 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_522, %bitwise_or_141), kwargs = {})
#   %select_353 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 6), kwargs = {})
#   %bitwise_and_524 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_523, %select_353), kwargs = {})
#   %bitwise_or_142 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_517, %bitwise_and_524), kwargs = {})
#   %bitwise_or_143 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_137, %bitwise_or_142), kwargs = {})
#   %bitwise_not_335 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_143,), kwargs = {})
#   %bitwise_and_534 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_533, %bitwise_not_335), kwargs = {})
#   %select_358 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_14, 0, 7), kwargs = {})
#   %le_30 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_358, %clamp_min), kwargs = {})
#   %bitwise_and_535 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_534, %le_30), kwargs = {})
#   %bitwise_and_525 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_513, %bitwise_or_140), kwargs = {})
#   %select_354 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 6), kwargs = {})
#   %bitwise_not_329 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_354,), kwargs = {})
#   %bitwise_and_526 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_525, %bitwise_not_329), kwargs = {})
#   %bitwise_not_332 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_526,), kwargs = {})
#   %bitwise_and_529 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_140, %bitwise_not_332), kwargs = {})
#   %select_357 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 6), kwargs = {})
#   %bitwise_and_530 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_523, %select_357), kwargs = {})
#   %bitwise_not_333 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_524,), kwargs = {})
#   %bitwise_and_531 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_530, %bitwise_not_333), kwargs = {})
#   %bitwise_or_146 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_529, %bitwise_and_531), kwargs = {})
#   %bitwise_not_336 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_146,), kwargs = {})
#   %bitwise_and_536 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_535, %bitwise_not_336), kwargs = {})
#   %bitwise_not_324 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_140,), kwargs = {})
#   %bitwise_and_518 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_513, %bitwise_not_324), kwargs = {})
#   %bitwise_and_519 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_518, %bitwise_or_139), kwargs = {})
#   %select_349 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 6), kwargs = {})
#   %bitwise_not_325 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_349,), kwargs = {})
#   %bitwise_and_520 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_519, %bitwise_not_325), kwargs = {})
#   %select_350 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 6), kwargs = {})
#   %bitwise_not_326 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_350,), kwargs = {})
#   %bitwise_and_521 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_520, %bitwise_not_326), kwargs = {})
#   %select_355 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 6), kwargs = {})
#   %bitwise_not_330 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_355,), kwargs = {})
#   %bitwise_and_527 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_521, %bitwise_not_330), kwargs = {})
#   %bitwise_or_144 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_523, %bitwise_and_527), kwargs = {})
#   %bitwise_not_331 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_144,), kwargs = {})
#   %bitwise_and_528 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_139, %bitwise_not_331), kwargs = {})
#   %bitwise_or_145 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_528, %bitwise_and_526), kwargs = {})
#   %bitwise_and_537 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_536, %bitwise_or_145), kwargs = {})
#   %select_360 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 7), kwargs = {})
#   %bitwise_not_337 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_360,), kwargs = {})
#   %bitwise_and_538 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_537, %bitwise_not_337), kwargs = {})
#   %select_361 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 7), kwargs = {})
#   %bitwise_and_539 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_538, %select_361), kwargs = {})
#   %bitwise_not_341 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_146,), kwargs = {})
#   %bitwise_and_544 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_535, %bitwise_not_341), kwargs = {})
#   %bitwise_not_342 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_145,), kwargs = {})
#   %select_366 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 7), kwargs = {})
#   %bitwise_or_147 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_342, %select_366), kwargs = {})
#   %bitwise_and_545 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_544, %bitwise_or_147), kwargs = {})
#   %select_367 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 7), kwargs = {})
#   %bitwise_and_546 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_545, %select_367), kwargs = {})
#   %bitwise_or_148 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_539, %bitwise_and_546), kwargs = {})
#   %bitwise_or_149 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_143, %bitwise_or_148), kwargs = {})
#   %bitwise_not_353 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_149,), kwargs = {})
#   %bitwise_and_564 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_563, %bitwise_not_353), kwargs = {})
#   %select_384 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 0), kwargs = {})
#   %le_33 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_384, %clamp_min), kwargs = {})
#   %bitwise_and_565 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_564, %le_33), kwargs = {})
#   %bitwise_and_547 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_535, %bitwise_or_146), kwargs = {})
#   %select_368 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_232, 1, 7), kwargs = {})
#   %bitwise_not_343 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_368,), kwargs = {})
#   %bitwise_and_548 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_547, %bitwise_not_343), kwargs = {})
#   %bitwise_not_346 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_548,), kwargs = {})
#   %bitwise_and_551 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_146, %bitwise_not_346), kwargs = {})
#   %select_371 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 7), kwargs = {})
#   %bitwise_and_552 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_545, %select_371), kwargs = {})
#   %bitwise_not_347 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_546,), kwargs = {})
#   %bitwise_and_553 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_552, %bitwise_not_347), kwargs = {})
#   %bitwise_or_152 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_551, %bitwise_and_553), kwargs = {})
#   %bitwise_not_338 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_146,), kwargs = {})
#   %bitwise_and_540 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_535, %bitwise_not_338), kwargs = {})
#   %bitwise_and_541 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_540, %bitwise_or_145), kwargs = {})
#   %select_363 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_373, 1, 7), kwargs = {})
#   %bitwise_not_339 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_363,), kwargs = {})
#   %bitwise_and_542 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_541, %bitwise_not_339), kwargs = {})
#   %select_364 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_103, 1, 7), kwargs = {})
#   %bitwise_not_340 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_364,), kwargs = {})
#   %bitwise_and_543 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_542, %bitwise_not_340), kwargs = {})
#   %select_369 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 7), kwargs = {})
#   %bitwise_not_344 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_369,), kwargs = {})
#   %bitwise_and_549 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_543, %bitwise_not_344), kwargs = {})
#   %bitwise_or_150 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_545, %bitwise_and_549), kwargs = {})
#   %bitwise_not_345 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_150,), kwargs = {})
#   %bitwise_and_550 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_145, %bitwise_not_345), kwargs = {})
#   %bitwise_or_151 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_550, %bitwise_and_548), kwargs = {})
#   return %bitwise_and_392,%bitwise_or_107,%bitwise_or_110,%bitwise_and_395,%bitwise_or_109,%bitwise_and_403,%bitwise_and_414,%bitwise_or_113,%bitwise_or_116,%bitwise_and_417,%bitwise_or_115,%bitwise_and_425,%bitwise_and_436,%bitwise_or_119,%bitwise_or_122,%bitwise_and_439,%bitwise_or_121,%bitwise_and_447,%bitwise_and_458,%bitwise_or_125,%bitwise_or_128,%bitwise_and_461,%bitwise_or_127,%bitwise_and_469,%bitwise_and_480,%bitwise_or_131,%bitwise_or_134,%bitwise_and_483,%bitwise_or_133,%bitwise_and_491,%bitwise_and_502,%bitwise_or_137,%bitwise_or_140,%bitwise_and_505,%bitwise_or_139,%bitwise_and_513,%bitwise_and_524,%bitwise_or_143,%bitwise_or_146,%bitwise_and_527,%bitwise_or_145,%bitwise_and_535,%bitwise_and_546,%bitwise_or_149,%bitwise_or_152,%bitwise_and_549,%bitwise_or_151,%bitwise_and_565
triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22 = async_compile.triton('triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*fp64', 'out_ptr22': '*i1', 'out_ptr23': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 80, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 368}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp12 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp16 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp21 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp27 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp64 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp66 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr11 + (x0), xmask)
    tmp78 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp81 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp114 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp123 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp142 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp145 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp148 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp160 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp162 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp178 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp187 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp206 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp209 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp212 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp224 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp226 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp242 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp251 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp290 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp337 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp340 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp352 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp370 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp379 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp398 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp401 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp416 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp418 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp434 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp443 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp462 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp465 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp480 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp482 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp498 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp502 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9.to(tl.int64)
    tmp11 = (tmp10 != 0)
    tmp13 = tmp12.to(tl.int64)
    tmp14 = (tmp13 != 0)
    tmp15 = tmp11 | tmp14
    tmp17 = tmp16.to(tl.int64)
    tmp18 = (tmp17 != 0)
    tmp19 = tmp15 | tmp18
    tmp20 = tmp8 & tmp19
    tmp22 = tmp3 & tmp4
    tmp23 = tmp6 == 0
    tmp24 = tmp22 & tmp23
    tmp26 = tmp25 == 0
    tmp28 = tmp26 | tmp27
    tmp29 = tmp24 & tmp28
    tmp30 = tmp29 | tmp20
    tmp31 = tmp21 | tmp30
    tmp32 = tmp0 & tmp1
    tmp33 = tmp26 == 0
    tmp34 = tmp32 & tmp33
    tmp35 = tmp34 == 0
    tmp36 = tmp1 & tmp35
    tmp37 = tmp8 & tmp6
    tmp38 = tmp20 == 0
    tmp39 = tmp37 & tmp38
    tmp40 = tmp36 | tmp39
    tmp41 = tmp28 == 0
    tmp42 = tmp24 & tmp41
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp46 | tmp50
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp51 | tmp55
    tmp57 = tmp56 == 0
    tmp58 = tmp42 & tmp57
    tmp59 = tmp8 | tmp58
    tmp60 = tmp59 == 0
    tmp61 = tmp4 & tmp60
    tmp62 = tmp61 | tmp34
    tmp65 = tmp63 & tmp64
    tmp67 = tmp66 == 0
    tmp68 = tmp65 & tmp67
    tmp69 = tmp31 == 0
    tmp70 = tmp68 & tmp69
    tmp72 = tl.full([1], 18.0, tl.float64)
    tmp73 = tmp72 <= tmp71
    tmp74 = tmp70 & tmp73
    tmp75 = tmp40 == 0
    tmp76 = tmp74 & tmp75
    tmp77 = tmp62 == 0
    tmp79 = tmp77 | tmp78
    tmp80 = tmp76 & tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp92 = tmp80 & tmp91
    tmp93 = tmp76 & tmp62
    tmp94 = tmp78 == 0
    tmp95 = tmp93 & tmp94
    tmp97 = tmp96 == 0
    tmp99 = tmp97 | tmp98
    tmp100 = tmp95 & tmp99
    tmp101 = tmp100 | tmp92
    tmp102 = tmp31 | tmp101
    tmp103 = tmp74 & tmp40
    tmp104 = tmp97 == 0
    tmp105 = tmp103 & tmp104
    tmp106 = tmp105 == 0
    tmp107 = tmp40 & tmp106
    tmp108 = tmp80 & tmp78
    tmp109 = tmp92 == 0
    tmp110 = tmp108 & tmp109
    tmp111 = tmp107 | tmp110
    tmp112 = tmp99 == 0
    tmp113 = tmp95 & tmp112
    tmp115 = tmp114 == 0
    tmp116 = tmp115.to(tl.int64)
    tmp117 = (tmp116 != 0)
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp122 = tmp117 | tmp121
    tmp124 = tmp123 == 0
    tmp125 = tmp124.to(tl.int64)
    tmp126 = (tmp125 != 0)
    tmp127 = tmp122 | tmp126
    tmp128 = tmp127 == 0
    tmp129 = tmp113 & tmp128
    tmp130 = tmp80 | tmp129
    tmp131 = tmp130 == 0
    tmp132 = tmp62 & tmp131
    tmp133 = tmp132 | tmp105
    tmp134 = tmp102 == 0
    tmp135 = tmp68 & tmp134
    tmp136 = tl.full([1], 19.0, tl.float64)
    tmp137 = tmp136 <= tmp71
    tmp138 = tmp135 & tmp137
    tmp139 = tmp111 == 0
    tmp140 = tmp138 & tmp139
    tmp141 = tmp133 == 0
    tmp143 = tmp141 | tmp142
    tmp144 = tmp140 & tmp143
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp147 | tmp150
    tmp153 = tmp152.to(tl.int64)
    tmp154 = (tmp153 != 0)
    tmp155 = tmp151 | tmp154
    tmp156 = tmp144 & tmp155
    tmp157 = tmp140 & tmp133
    tmp158 = tmp142 == 0
    tmp159 = tmp157 & tmp158
    tmp161 = tmp160 == 0
    tmp163 = tmp161 | tmp162
    tmp164 = tmp159 & tmp163
    tmp165 = tmp164 | tmp156
    tmp166 = tmp102 | tmp165
    tmp167 = tmp138 & tmp111
    tmp168 = tmp161 == 0
    tmp169 = tmp167 & tmp168
    tmp170 = tmp169 == 0
    tmp171 = tmp111 & tmp170
    tmp172 = tmp144 & tmp142
    tmp173 = tmp156 == 0
    tmp174 = tmp172 & tmp173
    tmp175 = tmp171 | tmp174
    tmp176 = tmp163 == 0
    tmp177 = tmp159 & tmp176
    tmp179 = tmp178 == 0
    tmp180 = tmp179.to(tl.int64)
    tmp181 = (tmp180 != 0)
    tmp183 = tmp182 == 0
    tmp184 = tmp183.to(tl.int64)
    tmp185 = (tmp184 != 0)
    tmp186 = tmp181 | tmp185
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp186 | tmp190
    tmp192 = tmp191 == 0
    tmp193 = tmp177 & tmp192
    tmp194 = tmp144 | tmp193
    tmp195 = tmp194 == 0
    tmp196 = tmp133 & tmp195
    tmp197 = tmp196 | tmp169
    tmp198 = tmp166 == 0
    tmp199 = tmp68 & tmp198
    tmp200 = tl.full([1], 20.0, tl.float64)
    tmp201 = tmp200 <= tmp71
    tmp202 = tmp199 & tmp201
    tmp203 = tmp175 == 0
    tmp204 = tmp202 & tmp203
    tmp205 = tmp197 == 0
    tmp207 = tmp205 | tmp206
    tmp208 = tmp204 & tmp207
    tmp210 = tmp209.to(tl.int64)
    tmp211 = (tmp210 != 0)
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tmp211 | tmp214
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp220 = tmp208 & tmp219
    tmp221 = tmp204 & tmp197
    tmp222 = tmp206 == 0
    tmp223 = tmp221 & tmp222
    tmp225 = tmp224 == 0
    tmp227 = tmp225 | tmp226
    tmp228 = tmp223 & tmp227
    tmp229 = tmp228 | tmp220
    tmp230 = tmp166 | tmp229
    tmp231 = tmp202 & tmp175
    tmp232 = tmp225 == 0
    tmp233 = tmp231 & tmp232
    tmp234 = tmp233 == 0
    tmp235 = tmp175 & tmp234
    tmp236 = tmp208 & tmp206
    tmp237 = tmp220 == 0
    tmp238 = tmp236 & tmp237
    tmp239 = tmp235 | tmp238
    tmp240 = tmp227 == 0
    tmp241 = tmp223 & tmp240
    tmp243 = tmp242 == 0
    tmp244 = tmp243.to(tl.int64)
    tmp245 = (tmp244 != 0)
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp250 = tmp245 | tmp249
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp250 | tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp241 & tmp256
    tmp258 = tmp208 | tmp257
    tmp259 = tmp258 == 0
    tmp260 = tmp197 & tmp259
    tmp261 = tmp260 | tmp233
    tmp262 = tmp230 == 0
    tmp263 = tmp68 & tmp262
    tmp264 = tl.full([1], 21.0, tl.float64)
    tmp265 = tmp264 <= tmp71
    tmp266 = tmp263 & tmp265
    tmp267 = tmp239 == 0
    tmp268 = tmp266 & tmp267
    tmp269 = tmp261 == 0
    tmp271 = tmp269 | tmp270
    tmp272 = tmp268 & tmp271
    tmp274 = tmp273.to(tl.int64)
    tmp275 = (tmp274 != 0)
    tmp277 = tmp276.to(tl.int64)
    tmp278 = (tmp277 != 0)
    tmp279 = tmp275 | tmp278
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp284 = tmp272 & tmp283
    tmp285 = tmp268 & tmp261
    tmp286 = tmp270 == 0
    tmp287 = tmp285 & tmp286
    tmp289 = tmp288 == 0
    tmp291 = tmp289 | tmp290
    tmp292 = tmp287 & tmp291
    tmp293 = tmp292 | tmp284
    tmp294 = tmp230 | tmp293
    tmp295 = tmp266 & tmp239
    tmp296 = tmp289 == 0
    tmp297 = tmp295 & tmp296
    tmp298 = tmp297 == 0
    tmp299 = tmp239 & tmp298
    tmp300 = tmp272 & tmp270
    tmp301 = tmp284 == 0
    tmp302 = tmp300 & tmp301
    tmp303 = tmp299 | tmp302
    tmp304 = tmp291 == 0
    tmp305 = tmp287 & tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp314 = tmp309 | tmp313
    tmp316 = tmp315 == 0
    tmp317 = tmp316.to(tl.int64)
    tmp318 = (tmp317 != 0)
    tmp319 = tmp314 | tmp318
    tmp320 = tmp319 == 0
    tmp321 = tmp305 & tmp320
    tmp322 = tmp272 | tmp321
    tmp323 = tmp322 == 0
    tmp324 = tmp261 & tmp323
    tmp325 = tmp324 | tmp297
    tmp326 = tmp294 == 0
    tmp327 = tmp68 & tmp326
    tmp328 = tl.full([1], 22.0, tl.float64)
    tmp329 = tmp328 <= tmp71
    tmp330 = tmp327 & tmp329
    tmp331 = tmp303 == 0
    tmp332 = tmp330 & tmp331
    tmp333 = tmp325 == 0
    tmp335 = tmp333 | tmp334
    tmp336 = tmp332 & tmp335
    tmp338 = tmp337.to(tl.int64)
    tmp339 = (tmp338 != 0)
    tmp341 = tmp340.to(tl.int64)
    tmp342 = (tmp341 != 0)
    tmp343 = tmp339 | tmp342
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp348 = tmp336 & tmp347
    tmp349 = tmp332 & tmp325
    tmp350 = tmp334 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = tmp352 == 0
    tmp355 = tmp353 | tmp354
    tmp356 = tmp351 & tmp355
    tmp357 = tmp356 | tmp348
    tmp358 = tmp294 | tmp357
    tmp359 = tmp330 & tmp303
    tmp360 = tmp353 == 0
    tmp361 = tmp359 & tmp360
    tmp362 = tmp361 == 0
    tmp363 = tmp303 & tmp362
    tmp364 = tmp336 & tmp334
    tmp365 = tmp348 == 0
    tmp366 = tmp364 & tmp365
    tmp367 = tmp363 | tmp366
    tmp368 = tmp355 == 0
    tmp369 = tmp351 & tmp368
    tmp371 = tmp370 == 0
    tmp372 = tmp371.to(tl.int64)
    tmp373 = (tmp372 != 0)
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp378 = tmp373 | tmp377
    tmp380 = tmp379 == 0
    tmp381 = tmp380.to(tl.int64)
    tmp382 = (tmp381 != 0)
    tmp383 = tmp378 | tmp382
    tmp384 = tmp383 == 0
    tmp385 = tmp369 & tmp384
    tmp386 = tmp336 | tmp385
    tmp387 = tmp386 == 0
    tmp388 = tmp325 & tmp387
    tmp389 = tmp388 | tmp361
    tmp390 = tmp358 == 0
    tmp391 = tmp68 & tmp390
    tmp392 = tl.full([1], 23.0, tl.float64)
    tmp393 = tmp392 <= tmp71
    tmp394 = tmp391 & tmp393
    tmp395 = tmp367 == 0
    tmp396 = tmp394 & tmp395
    tmp397 = tmp389 == 0
    tmp399 = tmp397 | tmp398
    tmp400 = tmp396 & tmp399
    tmp402 = tmp401.to(tl.int64)
    tmp403 = (tmp402 != 0)
    tmp405 = tmp404.to(tl.int64)
    tmp406 = (tmp405 != 0)
    tmp407 = tmp403 | tmp406
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp412 = tmp400 & tmp411
    tmp413 = tmp396 & tmp389
    tmp414 = tmp398 == 0
    tmp415 = tmp413 & tmp414
    tmp417 = tmp416 == 0
    tmp419 = tmp417 | tmp418
    tmp420 = tmp415 & tmp419
    tmp421 = tmp420 | tmp412
    tmp422 = tmp358 | tmp421
    tmp423 = tmp394 & tmp367
    tmp424 = tmp417 == 0
    tmp425 = tmp423 & tmp424
    tmp426 = tmp425 == 0
    tmp427 = tmp367 & tmp426
    tmp428 = tmp400 & tmp398
    tmp429 = tmp412 == 0
    tmp430 = tmp428 & tmp429
    tmp431 = tmp427 | tmp430
    tmp432 = tmp419 == 0
    tmp433 = tmp415 & tmp432
    tmp435 = tmp434 == 0
    tmp436 = tmp435.to(tl.int64)
    tmp437 = (tmp436 != 0)
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp442 = tmp437 | tmp441
    tmp444 = tmp443 == 0
    tmp445 = tmp444.to(tl.int64)
    tmp446 = (tmp445 != 0)
    tmp447 = tmp442 | tmp446
    tmp448 = tmp447 == 0
    tmp449 = tmp433 & tmp448
    tmp450 = tmp400 | tmp449
    tmp451 = tmp450 == 0
    tmp452 = tmp389 & tmp451
    tmp453 = tmp452 | tmp425
    tmp454 = tmp422 == 0
    tmp455 = tmp68 & tmp454
    tmp456 = tl.full([1], 24.0, tl.float64)
    tmp457 = tmp456 <= tmp71
    tmp458 = tmp455 & tmp457
    tmp459 = tmp431 == 0
    tmp460 = tmp458 & tmp459
    tmp461 = tmp453 == 0
    tmp463 = tmp461 | tmp462
    tmp464 = tmp460 & tmp463
    tmp466 = tmp465.to(tl.int64)
    tmp467 = (tmp466 != 0)
    tmp469 = tmp468.to(tl.int64)
    tmp470 = (tmp469 != 0)
    tmp471 = tmp467 | tmp470
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp476 = tmp464 & tmp475
    tmp477 = tmp460 & tmp453
    tmp478 = tmp462 == 0
    tmp479 = tmp477 & tmp478
    tmp481 = tmp480 == 0
    tmp483 = tmp481 | tmp482
    tmp484 = tmp479 & tmp483
    tmp485 = tmp484 | tmp476
    tmp486 = tmp422 | tmp485
    tmp487 = tmp458 & tmp431
    tmp488 = tmp481 == 0
    tmp489 = tmp487 & tmp488
    tmp490 = tmp489 == 0
    tmp491 = tmp431 & tmp490
    tmp492 = tmp464 & tmp462
    tmp493 = tmp476 == 0
    tmp494 = tmp492 & tmp493
    tmp495 = tmp491 | tmp494
    tmp496 = tmp483 == 0
    tmp497 = tmp479 & tmp496
    tmp499 = tmp498 == 0
    tmp500 = tmp499.to(tl.int64)
    tmp501 = (tmp500 != 0)
    tmp503 = tmp502 == 0
    tmp504 = tmp503.to(tl.int64)
    tmp505 = (tmp504 != 0)
    tmp506 = tmp501 | tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp511 = tmp506 | tmp510
    tmp512 = tmp511 == 0
    tmp513 = tmp497 & tmp512
    tmp514 = tmp464 | tmp513
    tmp515 = tmp514 == 0
    tmp516 = tmp453 & tmp515
    tmp517 = tmp516 | tmp489
    tmp518 = tmp486 == 0
    tmp519 = tmp68 & tmp518
    tmp520 = tl.full([1], 25.0, tl.float64)
    tmp521 = tmp520 <= tmp71
    tmp522 = tmp519 & tmp521
    tl.store(in_out_ptr0 + (x0), tmp486, xmask)
    tl.store(out_ptr22 + (x0), tmp495, xmask)
    tl.store(in_out_ptr8 + (x0), tmp517, xmask)
    tl.store(out_ptr23 + (x0), tmp522, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/7z/c7z2zn27wy6jgcwxmpdx6cb4ynkgfrdrrbx63y6uyftlm5vfl4cy.py
# Topologically Sorted Source Nodes: [ticks_3, and__708, invert_450, and__709, and__686, invert_436, and__687, and__664, invert_422, and__665, and__642, invert_408, and__643, and__620, invert_394, and__621, and__598, invert_380, and__599, and__576, invert_366, and__577, invert_354, and__558, and__559, invert_355, and__560, inside_3, reentry_3, getitem_449, invalid_24, invert_359, and__566, invert_360, or__132, working_24, crossing_3, getitem_453, hit_24, or__133, failed_25, invert_367, and__578, getitem_457, le_34, live_25, and__569, getitem_454, invert_361, leaving_24, invert_364, and__573, and__574, invert_365, and__575, entry_24, invert_368, and__580, invert_356, and__562, and__563, invert_357, and__564, getitem_451, invert_358, departing_update_24, invert_351, touching_3, getitem_455, invert_362, and__571, or__134, invert_363, and__572, departing_24, and__581, invert_369, and__582, getitem_459, invalid_25, invert_373, and__588, invert_374, or__137, working_25, getitem_463, hit_25, or__138, failed_26, invert_381, and__600, getitem_467, le_35, live_26, and__591, getitem_464, invert_375, leaving_25, invert_378, and__595, and__596, invert_379, and__597, entry_25, invert_382, and__602, invert_370, and__584, and__585, invert_371, and__586, getitem_461, invert_372, departing_update_25, getitem_465, invert_376, and__593, or__139, invert_377, and__594, departing_25, and__603, invert_383, and__604, getitem_469, invalid_26, invert_387, and__610, invert_388, or__142, working_26, getitem_473, hit_26, or__143, failed_27, invert_395, and__622, getitem_477, le_36, live_27, and__613, getitem_474, invert_389, leaving_26, invert_392, and__617, and__618, invert_393, and__619, entry_26, invert_396, and__624, invert_384, and__606, and__607, invert_385, and__608, getitem_471, invert_386, departing_update_26, getitem_475, invert_390, and__615, or__144, invert_391, and__616, departing_26, and__625, invert_397, and__626, getitem_479, invalid_27, invert_401, and__632, invert_402, or__147, working_27, getitem_483, hit_27, or__148, failed_28, invert_409, and__644, getitem_487, le_37, live_28, and__635, getitem_484, invert_403, leaving_27, invert_406, and__639, and__640, invert_407, and__641, entry_27, invert_410, and__646, invert_398, and__628, and__629, invert_399, and__630, getitem_481, invert_400, departing_update_27, getitem_485, invert_404, and__637, or__149, invert_405, and__638, departing_27, and__647, invert_411, and__648, getitem_489, invalid_28, invert_415, and__654, invert_416, or__152, working_28, getitem_493, hit_28, or__153, failed_29, invert_423, and__666, getitem_497, le_38, live_29, and__657, getitem_494, invert_417, leaving_28, invert_420, and__661, and__662, invert_421, and__663, entry_28, invert_424, and__668, invert_412, and__650, and__651, invert_413, and__652, getitem_491, invert_414, departing_update_28, getitem_495, invert_418, and__659, or__154, invert_419, and__660, departing_28, and__669, invert_425, and__670, getitem_499, invalid_29, invert_429, and__676, invert_430, or__157, working_29, getitem_503, hit_29, or__158, failed_30, invert_437, and__688, getitem_507, le_39, live_30, and__679, getitem_504, invert_431, leaving_29, invert_434, and__683, and__684, invert_435, and__685, entry_29, invert_438, and__690, invert_426, and__672, and__673, invert_427, and__674, getitem_501, invert_428, departing_update_29, getitem_505, invert_432, and__681, or__159, invert_433, and__682, departing_29, and__691, invert_439, and__692, getitem_509, invalid_30, invert_443, and__698, invert_444, or__162, working_30, getitem_513, hit_30, or__163, failed_31, invert_451, and__710, getitem_517, le_40, live_31, and__701, getitem_514, invert_445, leaving_30, invert_448, and__705, and__706, invert_449, and__707, entry_30, and__723, getitem_524, invert_459, leaving_31, invert_462, and__727, invert_457, and__720, invert_440, and__694, and__695, invert_441, and__696, getitem_511, invert_442, departing_update_30, getitem_515, invert_446, and__703, or__164, invert_447, and__704, departing_30, invert_458, or__167, working_31, and__728, getitem_523, hit_31, invert_463, and__729, entry_31, invert_465, or__173, entry_32, invert_454, and__716, and__717, invert_455, and__718, getitem_521, invert_456, departing_update_31, getitem_525, invert_460, and__725, or__169, invert_461, and__726, departing_31, invert_464, or__172, departing_32, invert_452, and__712, and__713, invert_453, and__714, getitem_519, invalid_31, or__168, failed_32], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__558 => bitwise_and_566
#   and__559 => bitwise_and_567
#   and__560 => bitwise_and_568
#   and__562 => bitwise_and_570
#   and__563 => bitwise_and_571
#   and__564 => bitwise_and_572
#   and__566 => bitwise_and_574
#   and__569 => bitwise_and_577
#   and__571 => bitwise_and_579
#   and__572 => bitwise_and_580
#   and__573 => bitwise_and_581
#   and__574 => bitwise_and_582, select_397
#   and__575 => bitwise_and_583
#   and__576 => bitwise_and_584
#   and__577 => bitwise_and_585
#   and__578 => bitwise_and_586
#   and__580 => bitwise_and_588
#   and__581 => bitwise_and_589
#   and__582 => bitwise_and_590
#   and__584 => bitwise_and_592
#   and__585 => bitwise_and_593
#   and__586 => bitwise_and_594
#   and__588 => bitwise_and_596
#   and__591 => bitwise_and_599
#   and__593 => bitwise_and_601
#   and__594 => bitwise_and_602
#   and__595 => bitwise_and_603
#   and__596 => bitwise_and_604, select_411
#   and__597 => bitwise_and_605
#   and__598 => bitwise_and_606
#   and__599 => bitwise_and_607
#   and__600 => bitwise_and_608
#   and__602 => bitwise_and_610
#   and__603 => bitwise_and_611
#   and__604 => bitwise_and_612
#   and__606 => bitwise_and_614
#   and__607 => bitwise_and_615
#   and__608 => bitwise_and_616
#   and__610 => bitwise_and_618
#   and__613 => bitwise_and_621
#   and__615 => bitwise_and_623
#   and__616 => bitwise_and_624
#   and__617 => bitwise_and_625
#   and__618 => bitwise_and_626, select_425
#   and__619 => bitwise_and_627
#   and__620 => bitwise_and_628
#   and__621 => bitwise_and_629
#   and__622 => bitwise_and_630
#   and__624 => bitwise_and_632
#   and__625 => bitwise_and_633
#   and__626 => bitwise_and_634
#   and__628 => bitwise_and_636
#   and__629 => bitwise_and_637
#   and__630 => bitwise_and_638
#   and__632 => bitwise_and_640
#   and__635 => bitwise_and_643
#   and__637 => bitwise_and_645
#   and__638 => bitwise_and_646
#   and__639 => bitwise_and_647
#   and__640 => bitwise_and_648, select_439
#   and__641 => bitwise_and_649
#   and__642 => bitwise_and_650
#   and__643 => bitwise_and_651
#   and__644 => bitwise_and_652
#   and__646 => bitwise_and_654
#   and__647 => bitwise_and_655
#   and__648 => bitwise_and_656
#   and__650 => bitwise_and_658
#   and__651 => bitwise_and_659
#   and__652 => bitwise_and_660
#   and__654 => bitwise_and_662
#   and__657 => bitwise_and_665
#   and__659 => bitwise_and_667
#   and__660 => bitwise_and_668
#   and__661 => bitwise_and_669
#   and__662 => bitwise_and_670, select_453
#   and__663 => bitwise_and_671
#   and__664 => bitwise_and_672
#   and__665 => bitwise_and_673
#   and__666 => bitwise_and_674
#   and__668 => bitwise_and_676
#   and__669 => bitwise_and_677
#   and__670 => bitwise_and_678
#   and__672 => bitwise_and_680
#   and__673 => bitwise_and_681
#   and__674 => bitwise_and_682
#   and__676 => bitwise_and_684
#   and__679 => bitwise_and_687
#   and__681 => bitwise_and_689
#   and__682 => bitwise_and_690
#   and__683 => bitwise_and_691
#   and__684 => bitwise_and_692, select_467
#   and__685 => bitwise_and_693
#   and__686 => bitwise_and_694
#   and__687 => bitwise_and_695
#   and__688 => bitwise_and_696
#   and__690 => bitwise_and_698
#   and__691 => bitwise_and_699
#   and__692 => bitwise_and_700
#   and__694 => bitwise_and_702
#   and__695 => bitwise_and_703
#   and__696 => bitwise_and_704
#   and__698 => bitwise_and_706
#   and__701 => bitwise_and_709
#   and__703 => bitwise_and_711
#   and__704 => bitwise_and_712
#   and__705 => bitwise_and_713
#   and__706 => bitwise_and_714, select_481
#   and__707 => bitwise_and_715
#   and__708 => bitwise_and_716
#   and__709 => bitwise_and_717
#   and__710 => bitwise_and_718
#   and__712 => bitwise_and_720
#   and__713 => bitwise_and_721
#   and__714 => bitwise_and_722
#   and__716 => bitwise_and_724
#   and__717 => bitwise_and_725
#   and__718 => bitwise_and_726
#   and__720 => bitwise_and_728
#   and__723 => bitwise_and_731
#   and__725 => bitwise_and_733
#   and__726 => bitwise_and_734
#   and__727 => bitwise_and_735
#   and__728 => bitwise_and_736, select_495
#   and__729 => bitwise_and_737
#   crossing_3 => any_14
#   departing_24 => bitwise_or_160
#   departing_25 => bitwise_or_166
#   departing_26 => bitwise_or_172
#   departing_27 => bitwise_or_178
#   departing_28 => bitwise_or_184
#   departing_29 => bitwise_or_190
#   departing_30 => bitwise_or_196
#   departing_31 => bitwise_or_202
#   departing_32 => bitwise_and_738
#   departing_update_24 => bitwise_and_573
#   departing_update_25 => bitwise_and_595
#   departing_update_26 => bitwise_and_617
#   departing_update_27 => bitwise_and_639
#   departing_update_28 => bitwise_and_661
#   departing_update_29 => bitwise_and_683
#   departing_update_30 => bitwise_and_705
#   departing_update_31 => bitwise_and_727
#   entry_24 => bitwise_or_161
#   entry_25 => bitwise_or_167
#   entry_26 => bitwise_or_173
#   entry_27 => bitwise_or_179
#   entry_28 => bitwise_or_185
#   entry_29 => bitwise_or_191
#   entry_30 => bitwise_or_197
#   entry_31 => bitwise_or_203
#   entry_32 => bitwise_and_739
#   failed_25 => bitwise_or_158
#   failed_26 => bitwise_or_164
#   failed_27 => bitwise_or_170
#   failed_28 => bitwise_or_176
#   failed_29 => bitwise_or_182
#   failed_30 => bitwise_or_188
#   failed_31 => bitwise_or_194
#   failed_32 => bitwise_or_200
#   getitem_449 => select_387
#   getitem_451 => select_390
#   getitem_453 => select_393
#   getitem_454 => select_394
#   getitem_455 => select_395
#   getitem_457 => select_398
#   getitem_459 => select_401
#   getitem_461 => select_404
#   getitem_463 => select_407
#   getitem_464 => select_408
#   getitem_465 => select_409
#   getitem_467 => select_412
#   getitem_469 => select_415
#   getitem_471 => select_418
#   getitem_473 => select_421
#   getitem_474 => select_422
#   getitem_475 => select_423
#   getitem_477 => select_426
#   getitem_479 => select_429
#   getitem_481 => select_432
#   getitem_483 => select_435
#   getitem_484 => select_436
#   getitem_485 => select_437
#   getitem_487 => select_440
#   getitem_489 => select_443
#   getitem_491 => select_446
#   getitem_493 => select_449
#   getitem_494 => select_450
#   getitem_495 => select_451
#   getitem_497 => select_454
#   getitem_499 => select_457
#   getitem_501 => select_460
#   getitem_503 => select_463
#   getitem_504 => select_464
#   getitem_505 => select_465
#   getitem_507 => select_468
#   getitem_509 => select_471
#   getitem_511 => select_474
#   getitem_513 => select_477
#   getitem_514 => select_478
#   getitem_515 => select_479
#   getitem_517 => select_482
#   getitem_519 => select_485
#   getitem_521 => select_488
#   getitem_523 => select_491
#   getitem_524 => select_492
#   getitem_525 => select_493
#   hit_24 => bitwise_and_576
#   hit_25 => bitwise_and_598
#   hit_26 => bitwise_and_620
#   hit_27 => bitwise_and_642
#   hit_28 => bitwise_and_664
#   hit_29 => bitwise_and_686
#   hit_30 => bitwise_and_708
#   hit_31 => bitwise_and_730
#   inside_3 => bitwise_not_348
#   invalid_24 => bitwise_and_569
#   invalid_25 => bitwise_and_591
#   invalid_26 => bitwise_and_613
#   invalid_27 => bitwise_and_635
#   invalid_28 => bitwise_and_657
#   invalid_29 => bitwise_and_679
#   invalid_30 => bitwise_and_701
#   invalid_31 => bitwise_and_723
#   invert_351 => bitwise_not_351
#   invert_354 => bitwise_not_354
#   invert_355 => bitwise_not_355, select_386
#   invert_356 => bitwise_not_356
#   invert_357 => bitwise_not_357, select_389
#   invert_358 => bitwise_not_358
#   invert_359 => bitwise_not_359
#   invert_360 => bitwise_not_360
#   invert_361 => bitwise_not_361
#   invert_362 => bitwise_not_362
#   invert_363 => bitwise_not_363
#   invert_364 => bitwise_not_364
#   invert_365 => bitwise_not_365
#   invert_366 => bitwise_not_366
#   invert_367 => bitwise_not_367
#   invert_368 => bitwise_not_368
#   invert_369 => bitwise_not_369, select_400
#   invert_370 => bitwise_not_370
#   invert_371 => bitwise_not_371, select_403
#   invert_372 => bitwise_not_372
#   invert_373 => bitwise_not_373
#   invert_374 => bitwise_not_374
#   invert_375 => bitwise_not_375
#   invert_376 => bitwise_not_376
#   invert_377 => bitwise_not_377
#   invert_378 => bitwise_not_378
#   invert_379 => bitwise_not_379
#   invert_380 => bitwise_not_380
#   invert_381 => bitwise_not_381
#   invert_382 => bitwise_not_382
#   invert_383 => bitwise_not_383, select_414
#   invert_384 => bitwise_not_384
#   invert_385 => bitwise_not_385, select_417
#   invert_386 => bitwise_not_386
#   invert_387 => bitwise_not_387
#   invert_388 => bitwise_not_388
#   invert_389 => bitwise_not_389
#   invert_390 => bitwise_not_390
#   invert_391 => bitwise_not_391
#   invert_392 => bitwise_not_392
#   invert_393 => bitwise_not_393
#   invert_394 => bitwise_not_394
#   invert_395 => bitwise_not_395
#   invert_396 => bitwise_not_396
#   invert_397 => bitwise_not_397, select_428
#   invert_398 => bitwise_not_398
#   invert_399 => bitwise_not_399, select_431
#   invert_400 => bitwise_not_400
#   invert_401 => bitwise_not_401
#   invert_402 => bitwise_not_402
#   invert_403 => bitwise_not_403
#   invert_404 => bitwise_not_404
#   invert_405 => bitwise_not_405
#   invert_406 => bitwise_not_406
#   invert_407 => bitwise_not_407
#   invert_408 => bitwise_not_408
#   invert_409 => bitwise_not_409
#   invert_410 => bitwise_not_410
#   invert_411 => bitwise_not_411, select_442
#   invert_412 => bitwise_not_412
#   invert_413 => bitwise_not_413, select_445
#   invert_414 => bitwise_not_414
#   invert_415 => bitwise_not_415
#   invert_416 => bitwise_not_416
#   invert_417 => bitwise_not_417
#   invert_418 => bitwise_not_418
#   invert_419 => bitwise_not_419
#   invert_420 => bitwise_not_420
#   invert_421 => bitwise_not_421
#   invert_422 => bitwise_not_422
#   invert_423 => bitwise_not_423
#   invert_424 => bitwise_not_424
#   invert_425 => bitwise_not_425, select_456
#   invert_426 => bitwise_not_426
#   invert_427 => bitwise_not_427, select_459
#   invert_428 => bitwise_not_428
#   invert_429 => bitwise_not_429
#   invert_430 => bitwise_not_430
#   invert_431 => bitwise_not_431
#   invert_432 => bitwise_not_432
#   invert_433 => bitwise_not_433
#   invert_434 => bitwise_not_434
#   invert_435 => bitwise_not_435
#   invert_436 => bitwise_not_436
#   invert_437 => bitwise_not_437
#   invert_438 => bitwise_not_438
#   invert_439 => bitwise_not_439, select_470
#   invert_440 => bitwise_not_440
#   invert_441 => bitwise_not_441, select_473
#   invert_442 => bitwise_not_442
#   invert_443 => bitwise_not_443
#   invert_444 => bitwise_not_444
#   invert_445 => bitwise_not_445
#   invert_446 => bitwise_not_446
#   invert_447 => bitwise_not_447
#   invert_448 => bitwise_not_448
#   invert_449 => bitwise_not_449
#   invert_450 => bitwise_not_450
#   invert_451 => bitwise_not_451
#   invert_452 => bitwise_not_452
#   invert_453 => bitwise_not_453, select_484
#   invert_454 => bitwise_not_454
#   invert_455 => bitwise_not_455, select_487
#   invert_456 => bitwise_not_456
#   invert_457 => bitwise_not_457
#   invert_458 => bitwise_not_458
#   invert_459 => bitwise_not_459
#   invert_460 => bitwise_not_460
#   invert_461 => bitwise_not_461
#   invert_462 => bitwise_not_462
#   invert_463 => bitwise_not_463
#   invert_464 => bitwise_not_464
#   invert_465 => bitwise_not_465
#   le_34 => le_34
#   le_35 => le_35
#   le_36 => le_36
#   le_37 => le_37
#   le_38 => le_38
#   le_39 => le_39
#   le_40 => le_40
#   leaving_24 => bitwise_and_578
#   leaving_25 => bitwise_and_600
#   leaving_26 => bitwise_and_622
#   leaving_27 => bitwise_and_644
#   leaving_28 => bitwise_and_666
#   leaving_29 => bitwise_and_688
#   leaving_30 => bitwise_and_710
#   leaving_31 => bitwise_and_732
#   live_25 => bitwise_and_587
#   live_26 => bitwise_and_609
#   live_27 => bitwise_and_631
#   live_28 => bitwise_and_653
#   live_29 => bitwise_and_675
#   live_30 => bitwise_and_697
#   live_31 => bitwise_and_719
#   or__132 => bitwise_or_156, select_392
#   or__133 => bitwise_or_157
#   or__134 => bitwise_or_159
#   or__137 => bitwise_or_162, select_406
#   or__138 => bitwise_or_163
#   or__139 => bitwise_or_165
#   or__142 => bitwise_or_168, select_420
#   or__143 => bitwise_or_169
#   or__144 => bitwise_or_171
#   or__147 => bitwise_or_174, select_434
#   or__148 => bitwise_or_175
#   or__149 => bitwise_or_177
#   or__152 => bitwise_or_180, select_448
#   or__153 => bitwise_or_181
#   or__154 => bitwise_or_183
#   or__157 => bitwise_or_186, select_462
#   or__158 => bitwise_or_187
#   or__159 => bitwise_or_189
#   or__162 => bitwise_or_192, select_476
#   or__163 => bitwise_or_193
#   or__164 => bitwise_or_195
#   or__167 => bitwise_or_198, select_490
#   or__168 => bitwise_or_199
#   or__169 => bitwise_or_201
#   or__172 => bitwise_or_204
#   or__173 => bitwise_or_205
#   reentry_3 => bitwise_or_154, squeeze_7
#   ticks_3 => iota_21
#   touching_3 => any_16
#   working_24 => bitwise_and_575
#   working_25 => bitwise_and_597
#   working_26 => bitwise_and_619
#   working_27 => bitwise_and_641
#   working_28 => bitwise_and_663
#   working_29 => bitwise_and_685
#   working_30 => bitwise_and_707
#   working_31 => bitwise_and_729
# Graph fragment:
#   %bitwise_and_565 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_565]
#   %bitwise_or_152 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_152]
#   %bitwise_or_151 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_151]
#   %bitwise_and_557 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_557]
#   %buf77 : Tensor  = PlaceHolder[target=buf77]
#   %bitwise_or_149 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_149]
#   %any_13 : Tensor "b8[16, 8][8, 1]cuda:0" = PlaceHolder[target=any_13]
#   %buf72 : Tensor  = PlaceHolder[target=buf72]
#   %bitwise_and_576 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_576]
#   %any_15 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_15]
#   %bitwise_and_579 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_579]
#   %arg5_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_158 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_158]
#   %clamp_min : Tensor "f64[16][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_587 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_587]
#   %bitwise_or_161 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_161]
#   %bitwise_or_160 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_160]
#   %bitwise_and_598 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_598]
#   %bitwise_and_601 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_601]
#   %bitwise_or_164 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_164]
#   %bitwise_and_609 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_609]
#   %bitwise_or_167 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_167]
#   %bitwise_or_166 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_166]
#   %bitwise_and_620 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_620]
#   %bitwise_and_623 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_623]
#   %bitwise_or_170 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_170]
#   %bitwise_and_631 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_631]
#   %bitwise_or_173 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_173]
#   %bitwise_or_172 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_172]
#   %bitwise_and_642 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_642]
#   %bitwise_and_645 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_645]
#   %bitwise_or_176 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_176]
#   %bitwise_and_653 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_653]
#   %bitwise_or_179 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_179]
#   %bitwise_or_178 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_178]
#   %bitwise_and_664 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_664]
#   %bitwise_and_667 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_667]
#   %bitwise_or_182 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_182]
#   %bitwise_and_675 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_675]
#   %bitwise_or_185 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_185]
#   %bitwise_or_184 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_184]
#   %bitwise_and_686 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_686]
#   %bitwise_and_689 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_689]
#   %bitwise_or_188 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_188]
#   %bitwise_and_697 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_697]
#   %bitwise_or_191 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_191]
#   %bitwise_or_190 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_190]
#   %bitwise_and_708 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_708]
#   %bitwise_and_711 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_711]
#   %bitwise_or_194 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_194]
#   %bitwise_and_719 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_719]
#   %bitwise_or_197 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_197]
#   %bitwise_or_196 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_or_196]
#   %bitwise_and_730 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_730]
#   %bitwise_and_733 : Tensor "b8[16][1]cuda:0" = PlaceHolder[target=bitwise_and_733]
#   %iota_21 : Tensor "i64[8][1]cuda:0"[num_users=10] = call_function[target=torch.ops.prims.iota.default](args = (8,), kwargs = {start: 25, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %bitwise_and_716 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_450 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_717 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_716, %bitwise_not_450), kwargs = {})
#   %bitwise_and_694 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_436 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_695 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_694, %bitwise_not_436), kwargs = {})
#   %bitwise_and_672 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_422 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_673 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_672, %bitwise_not_422), kwargs = {})
#   %bitwise_and_650 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_408 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_651 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_650, %bitwise_not_408), kwargs = {})
#   %bitwise_and_628 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_394 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_629 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_628, %bitwise_not_394), kwargs = {})
#   %bitwise_and_606 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_380 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_607 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_606, %bitwise_not_380), kwargs = {})
#   %bitwise_and_584 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_366 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_585 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_584, %bitwise_not_366), kwargs = {})
#   %bitwise_not_354 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_152,), kwargs = {})
#   %bitwise_and_566 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_565, %bitwise_not_354), kwargs = {})
#   %bitwise_and_567 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_566, %bitwise_or_151), kwargs = {})
#   %select_386 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 0), kwargs = {})
#   %bitwise_not_355 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_386,), kwargs = {})
#   %bitwise_and_568 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_567, %bitwise_not_355), kwargs = {})
#   %bitwise_not_348 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_13,), kwargs = {})
#   %squeeze_7 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%empty_6, -1), kwargs = {})
#   %bitwise_or_154 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_348, %squeeze_7), kwargs = {})
#   %select_387 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 0), kwargs = {})
#   %bitwise_and_569 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_568, %select_387), kwargs = {})
#   %bitwise_not_359 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_152,), kwargs = {})
#   %bitwise_and_574 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_565, %bitwise_not_359), kwargs = {})
#   %bitwise_not_360 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_151,), kwargs = {})
#   %select_392 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 0), kwargs = {})
#   %bitwise_or_156 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_360, %select_392), kwargs = {})
#   %bitwise_and_575 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_574, %bitwise_or_156), kwargs = {})
#   %any_14 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%empty_7, -1), kwargs = {})
#   %select_393 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 0), kwargs = {})
#   %bitwise_and_576 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_575, %select_393), kwargs = {})
#   %bitwise_or_157 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_569, %bitwise_and_576), kwargs = {})
#   %bitwise_or_158 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_149, %bitwise_or_157), kwargs = {})
#   %bitwise_not_367 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_158,), kwargs = {})
#   %bitwise_and_586 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_585, %bitwise_not_367), kwargs = {})
#   %select_398 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 1), kwargs = {})
#   %le_34 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_398, %clamp_min), kwargs = {})
#   %bitwise_and_587 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_586, %le_34), kwargs = {})
#   %bitwise_and_577 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_565, %bitwise_or_152), kwargs = {})
#   %select_394 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 0), kwargs = {})
#   %bitwise_not_361 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_394,), kwargs = {})
#   %bitwise_and_578 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_577, %bitwise_not_361), kwargs = {})
#   %bitwise_not_364 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_578,), kwargs = {})
#   %bitwise_and_581 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_152, %bitwise_not_364), kwargs = {})
#   %select_397 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 0), kwargs = {})
#   %bitwise_and_582 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_575, %select_397), kwargs = {})
#   %bitwise_not_365 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_576,), kwargs = {})
#   %bitwise_and_583 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_582, %bitwise_not_365), kwargs = {})
#   %bitwise_or_161 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_581, %bitwise_and_583), kwargs = {})
#   %bitwise_not_368 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_161,), kwargs = {})
#   %bitwise_and_588 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_587, %bitwise_not_368), kwargs = {})
#   %bitwise_not_356 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_152,), kwargs = {})
#   %bitwise_and_570 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_565, %bitwise_not_356), kwargs = {})
#   %bitwise_and_571 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_570, %bitwise_or_151), kwargs = {})
#   %select_389 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 0), kwargs = {})
#   %bitwise_not_357 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_389,), kwargs = {})
#   %bitwise_and_572 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_571, %bitwise_not_357), kwargs = {})
#   %select_390 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 0), kwargs = {})
#   %bitwise_not_358 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_390,), kwargs = {})
#   %bitwise_and_573 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_572, %bitwise_not_358), kwargs = {})
#   %bitwise_not_351 : Tensor "b8[16, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_15,), kwargs = {})
#   %any_16 : Tensor "b8[16, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_351, -1), kwargs = {})
#   %select_395 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 0), kwargs = {})
#   %bitwise_not_362 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_395,), kwargs = {})
#   %bitwise_and_579 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_573, %bitwise_not_362), kwargs = {})
#   %bitwise_or_159 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_575, %bitwise_and_579), kwargs = {})
#   %bitwise_not_363 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_159,), kwargs = {})
#   %bitwise_and_580 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_151, %bitwise_not_363), kwargs = {})
#   %bitwise_or_160 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_580, %bitwise_and_578), kwargs = {})
#   %bitwise_and_589 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_588, %bitwise_or_160), kwargs = {})
#   %select_400 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 1), kwargs = {})
#   %bitwise_not_369 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_400,), kwargs = {})
#   %bitwise_and_590 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_589, %bitwise_not_369), kwargs = {})
#   %select_401 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 1), kwargs = {})
#   %bitwise_and_591 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_590, %select_401), kwargs = {})
#   %bitwise_not_373 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_161,), kwargs = {})
#   %bitwise_and_596 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_587, %bitwise_not_373), kwargs = {})
#   %bitwise_not_374 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_160,), kwargs = {})
#   %select_406 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 1), kwargs = {})
#   %bitwise_or_162 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_374, %select_406), kwargs = {})
#   %bitwise_and_597 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_596, %bitwise_or_162), kwargs = {})
#   %select_407 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 1), kwargs = {})
#   %bitwise_and_598 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_597, %select_407), kwargs = {})
#   %bitwise_or_163 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_591, %bitwise_and_598), kwargs = {})
#   %bitwise_or_164 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_158, %bitwise_or_163), kwargs = {})
#   %bitwise_not_381 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_164,), kwargs = {})
#   %bitwise_and_608 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_607, %bitwise_not_381), kwargs = {})
#   %select_412 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 2), kwargs = {})
#   %le_35 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_412, %clamp_min), kwargs = {})
#   %bitwise_and_609 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_608, %le_35), kwargs = {})
#   %bitwise_and_599 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_587, %bitwise_or_161), kwargs = {})
#   %select_408 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 1), kwargs = {})
#   %bitwise_not_375 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_408,), kwargs = {})
#   %bitwise_and_600 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_599, %bitwise_not_375), kwargs = {})
#   %bitwise_not_378 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_600,), kwargs = {})
#   %bitwise_and_603 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_161, %bitwise_not_378), kwargs = {})
#   %select_411 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 1), kwargs = {})
#   %bitwise_and_604 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_597, %select_411), kwargs = {})
#   %bitwise_not_379 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_598,), kwargs = {})
#   %bitwise_and_605 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_604, %bitwise_not_379), kwargs = {})
#   %bitwise_or_167 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_603, %bitwise_and_605), kwargs = {})
#   %bitwise_not_382 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_167,), kwargs = {})
#   %bitwise_and_610 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_609, %bitwise_not_382), kwargs = {})
#   %bitwise_not_370 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_161,), kwargs = {})
#   %bitwise_and_592 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_587, %bitwise_not_370), kwargs = {})
#   %bitwise_and_593 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_592, %bitwise_or_160), kwargs = {})
#   %select_403 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 1), kwargs = {})
#   %bitwise_not_371 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_403,), kwargs = {})
#   %bitwise_and_594 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_593, %bitwise_not_371), kwargs = {})
#   %select_404 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 1), kwargs = {})
#   %bitwise_not_372 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_404,), kwargs = {})
#   %bitwise_and_595 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_594, %bitwise_not_372), kwargs = {})
#   %select_409 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 1), kwargs = {})
#   %bitwise_not_376 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_409,), kwargs = {})
#   %bitwise_and_601 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_595, %bitwise_not_376), kwargs = {})
#   %bitwise_or_165 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_597, %bitwise_and_601), kwargs = {})
#   %bitwise_not_377 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_165,), kwargs = {})
#   %bitwise_and_602 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_160, %bitwise_not_377), kwargs = {})
#   %bitwise_or_166 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_602, %bitwise_and_600), kwargs = {})
#   %bitwise_and_611 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_610, %bitwise_or_166), kwargs = {})
#   %select_414 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 2), kwargs = {})
#   %bitwise_not_383 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_414,), kwargs = {})
#   %bitwise_and_612 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_611, %bitwise_not_383), kwargs = {})
#   %select_415 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 2), kwargs = {})
#   %bitwise_and_613 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_612, %select_415), kwargs = {})
#   %bitwise_not_387 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_167,), kwargs = {})
#   %bitwise_and_618 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_609, %bitwise_not_387), kwargs = {})
#   %bitwise_not_388 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_166,), kwargs = {})
#   %select_420 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 2), kwargs = {})
#   %bitwise_or_168 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_388, %select_420), kwargs = {})
#   %bitwise_and_619 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_618, %bitwise_or_168), kwargs = {})
#   %select_421 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 2), kwargs = {})
#   %bitwise_and_620 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_619, %select_421), kwargs = {})
#   %bitwise_or_169 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_613, %bitwise_and_620), kwargs = {})
#   %bitwise_or_170 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_164, %bitwise_or_169), kwargs = {})
#   %bitwise_not_395 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_170,), kwargs = {})
#   %bitwise_and_630 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_629, %bitwise_not_395), kwargs = {})
#   %select_426 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 3), kwargs = {})
#   %le_36 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_426, %clamp_min), kwargs = {})
#   %bitwise_and_631 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_630, %le_36), kwargs = {})
#   %bitwise_and_621 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_609, %bitwise_or_167), kwargs = {})
#   %select_422 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 2), kwargs = {})
#   %bitwise_not_389 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_422,), kwargs = {})
#   %bitwise_and_622 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_621, %bitwise_not_389), kwargs = {})
#   %bitwise_not_392 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_622,), kwargs = {})
#   %bitwise_and_625 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_167, %bitwise_not_392), kwargs = {})
#   %select_425 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 2), kwargs = {})
#   %bitwise_and_626 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_619, %select_425), kwargs = {})
#   %bitwise_not_393 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_620,), kwargs = {})
#   %bitwise_and_627 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_626, %bitwise_not_393), kwargs = {})
#   %bitwise_or_173 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_625, %bitwise_and_627), kwargs = {})
#   %bitwise_not_396 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_173,), kwargs = {})
#   %bitwise_and_632 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_631, %bitwise_not_396), kwargs = {})
#   %bitwise_not_384 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_167,), kwargs = {})
#   %bitwise_and_614 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_609, %bitwise_not_384), kwargs = {})
#   %bitwise_and_615 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_614, %bitwise_or_166), kwargs = {})
#   %select_417 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 2), kwargs = {})
#   %bitwise_not_385 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_417,), kwargs = {})
#   %bitwise_and_616 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_615, %bitwise_not_385), kwargs = {})
#   %select_418 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 2), kwargs = {})
#   %bitwise_not_386 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_418,), kwargs = {})
#   %bitwise_and_617 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_616, %bitwise_not_386), kwargs = {})
#   %select_423 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 2), kwargs = {})
#   %bitwise_not_390 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_423,), kwargs = {})
#   %bitwise_and_623 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_617, %bitwise_not_390), kwargs = {})
#   %bitwise_or_171 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_619, %bitwise_and_623), kwargs = {})
#   %bitwise_not_391 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_171,), kwargs = {})
#   %bitwise_and_624 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_166, %bitwise_not_391), kwargs = {})
#   %bitwise_or_172 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_624, %bitwise_and_622), kwargs = {})
#   %bitwise_and_633 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_632, %bitwise_or_172), kwargs = {})
#   %select_428 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 3), kwargs = {})
#   %bitwise_not_397 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_428,), kwargs = {})
#   %bitwise_and_634 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_633, %bitwise_not_397), kwargs = {})
#   %select_429 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 3), kwargs = {})
#   %bitwise_and_635 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_634, %select_429), kwargs = {})
#   %bitwise_not_401 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_173,), kwargs = {})
#   %bitwise_and_640 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_631, %bitwise_not_401), kwargs = {})
#   %bitwise_not_402 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_172,), kwargs = {})
#   %select_434 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 3), kwargs = {})
#   %bitwise_or_174 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_402, %select_434), kwargs = {})
#   %bitwise_and_641 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_640, %bitwise_or_174), kwargs = {})
#   %select_435 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 3), kwargs = {})
#   %bitwise_and_642 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_641, %select_435), kwargs = {})
#   %bitwise_or_175 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_635, %bitwise_and_642), kwargs = {})
#   %bitwise_or_176 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_170, %bitwise_or_175), kwargs = {})
#   %bitwise_not_409 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_176,), kwargs = {})
#   %bitwise_and_652 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_651, %bitwise_not_409), kwargs = {})
#   %select_440 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 4), kwargs = {})
#   %le_37 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_440, %clamp_min), kwargs = {})
#   %bitwise_and_653 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_652, %le_37), kwargs = {})
#   %bitwise_and_643 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_631, %bitwise_or_173), kwargs = {})
#   %select_436 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 3), kwargs = {})
#   %bitwise_not_403 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_436,), kwargs = {})
#   %bitwise_and_644 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_643, %bitwise_not_403), kwargs = {})
#   %bitwise_not_406 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_644,), kwargs = {})
#   %bitwise_and_647 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_173, %bitwise_not_406), kwargs = {})
#   %select_439 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 3), kwargs = {})
#   %bitwise_and_648 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_641, %select_439), kwargs = {})
#   %bitwise_not_407 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_642,), kwargs = {})
#   %bitwise_and_649 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_648, %bitwise_not_407), kwargs = {})
#   %bitwise_or_179 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_647, %bitwise_and_649), kwargs = {})
#   %bitwise_not_410 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_179,), kwargs = {})
#   %bitwise_and_654 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_653, %bitwise_not_410), kwargs = {})
#   %bitwise_not_398 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_173,), kwargs = {})
#   %bitwise_and_636 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_631, %bitwise_not_398), kwargs = {})
#   %bitwise_and_637 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_636, %bitwise_or_172), kwargs = {})
#   %select_431 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 3), kwargs = {})
#   %bitwise_not_399 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_431,), kwargs = {})
#   %bitwise_and_638 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_637, %bitwise_not_399), kwargs = {})
#   %select_432 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 3), kwargs = {})
#   %bitwise_not_400 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_432,), kwargs = {})
#   %bitwise_and_639 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_638, %bitwise_not_400), kwargs = {})
#   %select_437 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 3), kwargs = {})
#   %bitwise_not_404 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_437,), kwargs = {})
#   %bitwise_and_645 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_639, %bitwise_not_404), kwargs = {})
#   %bitwise_or_177 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_641, %bitwise_and_645), kwargs = {})
#   %bitwise_not_405 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_177,), kwargs = {})
#   %bitwise_and_646 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_172, %bitwise_not_405), kwargs = {})
#   %bitwise_or_178 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_646, %bitwise_and_644), kwargs = {})
#   %bitwise_and_655 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_654, %bitwise_or_178), kwargs = {})
#   %select_442 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 4), kwargs = {})
#   %bitwise_not_411 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_442,), kwargs = {})
#   %bitwise_and_656 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_655, %bitwise_not_411), kwargs = {})
#   %select_443 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 4), kwargs = {})
#   %bitwise_and_657 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_656, %select_443), kwargs = {})
#   %bitwise_not_415 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_179,), kwargs = {})
#   %bitwise_and_662 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_653, %bitwise_not_415), kwargs = {})
#   %bitwise_not_416 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_178,), kwargs = {})
#   %select_448 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 4), kwargs = {})
#   %bitwise_or_180 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_416, %select_448), kwargs = {})
#   %bitwise_and_663 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_662, %bitwise_or_180), kwargs = {})
#   %select_449 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 4), kwargs = {})
#   %bitwise_and_664 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_663, %select_449), kwargs = {})
#   %bitwise_or_181 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_657, %bitwise_and_664), kwargs = {})
#   %bitwise_or_182 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_176, %bitwise_or_181), kwargs = {})
#   %bitwise_not_423 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_182,), kwargs = {})
#   %bitwise_and_674 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_673, %bitwise_not_423), kwargs = {})
#   %select_454 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 5), kwargs = {})
#   %le_38 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_454, %clamp_min), kwargs = {})
#   %bitwise_and_675 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_674, %le_38), kwargs = {})
#   %bitwise_and_665 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_653, %bitwise_or_179), kwargs = {})
#   %select_450 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 4), kwargs = {})
#   %bitwise_not_417 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_450,), kwargs = {})
#   %bitwise_and_666 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_665, %bitwise_not_417), kwargs = {})
#   %bitwise_not_420 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_666,), kwargs = {})
#   %bitwise_and_669 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_179, %bitwise_not_420), kwargs = {})
#   %select_453 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 4), kwargs = {})
#   %bitwise_and_670 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_663, %select_453), kwargs = {})
#   %bitwise_not_421 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_664,), kwargs = {})
#   %bitwise_and_671 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_670, %bitwise_not_421), kwargs = {})
#   %bitwise_or_185 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_669, %bitwise_and_671), kwargs = {})
#   %bitwise_not_424 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_185,), kwargs = {})
#   %bitwise_and_676 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_675, %bitwise_not_424), kwargs = {})
#   %bitwise_not_412 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_179,), kwargs = {})
#   %bitwise_and_658 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_653, %bitwise_not_412), kwargs = {})
#   %bitwise_and_659 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_658, %bitwise_or_178), kwargs = {})
#   %select_445 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 4), kwargs = {})
#   %bitwise_not_413 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_445,), kwargs = {})
#   %bitwise_and_660 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_659, %bitwise_not_413), kwargs = {})
#   %select_446 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 4), kwargs = {})
#   %bitwise_not_414 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_446,), kwargs = {})
#   %bitwise_and_661 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_660, %bitwise_not_414), kwargs = {})
#   %select_451 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 4), kwargs = {})
#   %bitwise_not_418 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_451,), kwargs = {})
#   %bitwise_and_667 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_661, %bitwise_not_418), kwargs = {})
#   %bitwise_or_183 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_663, %bitwise_and_667), kwargs = {})
#   %bitwise_not_419 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_183,), kwargs = {})
#   %bitwise_and_668 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_178, %bitwise_not_419), kwargs = {})
#   %bitwise_or_184 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_668, %bitwise_and_666), kwargs = {})
#   %bitwise_and_677 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_676, %bitwise_or_184), kwargs = {})
#   %select_456 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 5), kwargs = {})
#   %bitwise_not_425 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_456,), kwargs = {})
#   %bitwise_and_678 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_677, %bitwise_not_425), kwargs = {})
#   %select_457 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 5), kwargs = {})
#   %bitwise_and_679 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_678, %select_457), kwargs = {})
#   %bitwise_not_429 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_185,), kwargs = {})
#   %bitwise_and_684 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_675, %bitwise_not_429), kwargs = {})
#   %bitwise_not_430 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_184,), kwargs = {})
#   %select_462 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 5), kwargs = {})
#   %bitwise_or_186 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_430, %select_462), kwargs = {})
#   %bitwise_and_685 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_684, %bitwise_or_186), kwargs = {})
#   %select_463 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 5), kwargs = {})
#   %bitwise_and_686 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_685, %select_463), kwargs = {})
#   %bitwise_or_187 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_679, %bitwise_and_686), kwargs = {})
#   %bitwise_or_188 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_182, %bitwise_or_187), kwargs = {})
#   %bitwise_not_437 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_188,), kwargs = {})
#   %bitwise_and_696 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_695, %bitwise_not_437), kwargs = {})
#   %select_468 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 6), kwargs = {})
#   %le_39 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_468, %clamp_min), kwargs = {})
#   %bitwise_and_697 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_696, %le_39), kwargs = {})
#   %bitwise_and_687 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_675, %bitwise_or_185), kwargs = {})
#   %select_464 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 5), kwargs = {})
#   %bitwise_not_431 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_464,), kwargs = {})
#   %bitwise_and_688 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_687, %bitwise_not_431), kwargs = {})
#   %bitwise_not_434 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_688,), kwargs = {})
#   %bitwise_and_691 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_185, %bitwise_not_434), kwargs = {})
#   %select_467 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 5), kwargs = {})
#   %bitwise_and_692 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_685, %select_467), kwargs = {})
#   %bitwise_not_435 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_686,), kwargs = {})
#   %bitwise_and_693 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_692, %bitwise_not_435), kwargs = {})
#   %bitwise_or_191 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_691, %bitwise_and_693), kwargs = {})
#   %bitwise_not_438 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_191,), kwargs = {})
#   %bitwise_and_698 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_697, %bitwise_not_438), kwargs = {})
#   %bitwise_not_426 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_185,), kwargs = {})
#   %bitwise_and_680 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_675, %bitwise_not_426), kwargs = {})
#   %bitwise_and_681 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_680, %bitwise_or_184), kwargs = {})
#   %select_459 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 5), kwargs = {})
#   %bitwise_not_427 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_459,), kwargs = {})
#   %bitwise_and_682 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_681, %bitwise_not_427), kwargs = {})
#   %select_460 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 5), kwargs = {})
#   %bitwise_not_428 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_460,), kwargs = {})
#   %bitwise_and_683 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_682, %bitwise_not_428), kwargs = {})
#   %select_465 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 5), kwargs = {})
#   %bitwise_not_432 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_465,), kwargs = {})
#   %bitwise_and_689 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_683, %bitwise_not_432), kwargs = {})
#   %bitwise_or_189 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_685, %bitwise_and_689), kwargs = {})
#   %bitwise_not_433 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_189,), kwargs = {})
#   %bitwise_and_690 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_184, %bitwise_not_433), kwargs = {})
#   %bitwise_or_190 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_690, %bitwise_and_688), kwargs = {})
#   %bitwise_and_699 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_698, %bitwise_or_190), kwargs = {})
#   %select_470 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 6), kwargs = {})
#   %bitwise_not_439 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_470,), kwargs = {})
#   %bitwise_and_700 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_699, %bitwise_not_439), kwargs = {})
#   %select_471 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 6), kwargs = {})
#   %bitwise_and_701 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_700, %select_471), kwargs = {})
#   %bitwise_not_443 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_191,), kwargs = {})
#   %bitwise_and_706 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_697, %bitwise_not_443), kwargs = {})
#   %bitwise_not_444 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_190,), kwargs = {})
#   %select_476 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 6), kwargs = {})
#   %bitwise_or_192 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_444, %select_476), kwargs = {})
#   %bitwise_and_707 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_706, %bitwise_or_192), kwargs = {})
#   %select_477 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 6), kwargs = {})
#   %bitwise_and_708 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_707, %select_477), kwargs = {})
#   %bitwise_or_193 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_701, %bitwise_and_708), kwargs = {})
#   %bitwise_or_194 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_188, %bitwise_or_193), kwargs = {})
#   %bitwise_not_451 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_194,), kwargs = {})
#   %bitwise_and_718 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_717, %bitwise_not_451), kwargs = {})
#   %select_482 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%iota_21, 0, 7), kwargs = {})
#   %le_40 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_482, %clamp_min), kwargs = {})
#   %bitwise_and_719 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_718, %le_40), kwargs = {})
#   %bitwise_and_709 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_697, %bitwise_or_191), kwargs = {})
#   %select_478 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 6), kwargs = {})
#   %bitwise_not_445 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_478,), kwargs = {})
#   %bitwise_and_710 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_709, %bitwise_not_445), kwargs = {})
#   %bitwise_not_448 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_710,), kwargs = {})
#   %bitwise_and_713 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_191, %bitwise_not_448), kwargs = {})
#   %select_481 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 6), kwargs = {})
#   %bitwise_and_714 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_707, %select_481), kwargs = {})
#   %bitwise_not_449 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_708,), kwargs = {})
#   %bitwise_and_715 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_714, %bitwise_not_449), kwargs = {})
#   %bitwise_or_197 : Tensor "b8[16][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_713, %bitwise_and_715), kwargs = {})
#   %bitwise_and_731 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_719, %bitwise_or_197), kwargs = {})
#   %select_492 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 7), kwargs = {})
#   %bitwise_not_459 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_492,), kwargs = {})
#   %bitwise_and_732 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_731, %bitwise_not_459), kwargs = {})
#   %bitwise_not_462 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_732,), kwargs = {})
#   %bitwise_and_735 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_197, %bitwise_not_462), kwargs = {})
#   %bitwise_not_457 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_197,), kwargs = {})
#   %bitwise_and_728 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_719, %bitwise_not_457), kwargs = {})
#   %bitwise_not_440 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_191,), kwargs = {})
#   %bitwise_and_702 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_697, %bitwise_not_440), kwargs = {})
#   %bitwise_and_703 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_702, %bitwise_or_190), kwargs = {})
#   %select_473 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 6), kwargs = {})
#   %bitwise_not_441 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_473,), kwargs = {})
#   %bitwise_and_704 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_703, %bitwise_not_441), kwargs = {})
#   %select_474 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 6), kwargs = {})
#   %bitwise_not_442 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_474,), kwargs = {})
#   %bitwise_and_705 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_704, %bitwise_not_442), kwargs = {})
#   %select_479 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 6), kwargs = {})
#   %bitwise_not_446 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_479,), kwargs = {})
#   %bitwise_and_711 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_705, %bitwise_not_446), kwargs = {})
#   %bitwise_or_195 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_707, %bitwise_and_711), kwargs = {})
#   %bitwise_not_447 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_195,), kwargs = {})
#   %bitwise_and_712 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_190, %bitwise_not_447), kwargs = {})
#   %bitwise_or_196 : Tensor "b8[16][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_712, %bitwise_and_710), kwargs = {})
#   %bitwise_not_458 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_196,), kwargs = {})
#   %select_490 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 7), kwargs = {})
#   %bitwise_or_198 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_458, %select_490), kwargs = {})
#   %bitwise_and_729 : Tensor "b8[16][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_728, %bitwise_or_198), kwargs = {})
#   %select_495 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 7), kwargs = {})
#   %bitwise_and_736 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_729, %select_495), kwargs = {})
#   %select_491 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_14, 1, 7), kwargs = {})
#   %bitwise_and_730 : Tensor "b8[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_729, %select_491), kwargs = {})
#   %bitwise_not_463 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_730,), kwargs = {})
#   %bitwise_and_737 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_736, %bitwise_not_463), kwargs = {})
#   %bitwise_or_203 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_735, %bitwise_and_737), kwargs = {})
#   %bitwise_not_465 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg5_1,), kwargs = {})
#   %bitwise_or_205 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_465, %le), kwargs = {})
#   %bitwise_and_739 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_203, %bitwise_or_205), kwargs = {})
#   %bitwise_not_454 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_197,), kwargs = {})
#   %bitwise_and_724 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_719, %bitwise_not_454), kwargs = {})
#   %bitwise_and_725 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_724, %bitwise_or_196), kwargs = {})
#   %select_487 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 7), kwargs = {})
#   %bitwise_not_455 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_487,), kwargs = {})
#   %bitwise_and_726 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_725, %bitwise_not_455), kwargs = {})
#   %select_488 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 7), kwargs = {})
#   %bitwise_not_456 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_488,), kwargs = {})
#   %bitwise_and_727 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_726, %bitwise_not_456), kwargs = {})
#   %select_493 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_16, 1, 7), kwargs = {})
#   %bitwise_not_460 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_493,), kwargs = {})
#   %bitwise_and_733 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_727, %bitwise_not_460), kwargs = {})
#   %bitwise_or_201 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_729, %bitwise_and_733), kwargs = {})
#   %bitwise_not_461 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_201,), kwargs = {})
#   %bitwise_and_734 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_196, %bitwise_not_461), kwargs = {})
#   %bitwise_or_202 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_734, %bitwise_and_732), kwargs = {})
#   %bitwise_not_464 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg5_1,), kwargs = {})
#   %bitwise_or_204 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_464, %le), kwargs = {})
#   %bitwise_and_738 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_202, %bitwise_or_204), kwargs = {})
#   %bitwise_not_452 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_197,), kwargs = {})
#   %bitwise_and_720 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_719, %bitwise_not_452), kwargs = {})
#   %bitwise_and_721 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_720, %bitwise_or_196), kwargs = {})
#   %select_484 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_557, 1, 7), kwargs = {})
#   %bitwise_not_453 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_484,), kwargs = {})
#   %bitwise_and_722 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_721, %bitwise_not_453), kwargs = {})
#   %select_485 : Tensor "b8[16][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_154, 1, 7), kwargs = {})
#   %bitwise_and_723 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_722, %select_485), kwargs = {})
#   %bitwise_or_199 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_723, %bitwise_and_730), kwargs = {})
#   %bitwise_or_200 : Tensor "b8[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_194, %bitwise_or_199), kwargs = {})
#   return %bitwise_and_576,%bitwise_or_158,%bitwise_or_161,%bitwise_and_579,%bitwise_or_160,%bitwise_and_587,%bitwise_and_598,%bitwise_or_164,%bitwise_or_167,%bitwise_and_601,%bitwise_or_166,%bitwise_and_609,%bitwise_and_620,%bitwise_or_170,%bitwise_or_173,%bitwise_and_623,%bitwise_or_172,%bitwise_and_631,%bitwise_and_642,%bitwise_or_176,%bitwise_or_179,%bitwise_and_645,%bitwise_or_178,%bitwise_and_653,%bitwise_and_664,%bitwise_or_182,%bitwise_or_185,%bitwise_and_667,%bitwise_or_184,%bitwise_and_675,%bitwise_and_686,%bitwise_or_188,%bitwise_or_191,%bitwise_and_689,%bitwise_or_190,%bitwise_and_697,%bitwise_and_708,%bitwise_or_194,%bitwise_or_197,%bitwise_and_711,%bitwise_or_196,%bitwise_and_719,%bitwise_and_730,%bitwise_and_733,%bitwise_and_739,%bitwise_and_738,%bitwise_or_200
triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23 = async_compile.triton('triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*fp64', 'out_ptr22': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 80, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 336}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr22, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp12 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp16 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp21 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp27 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp64 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp66 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr11 + (x0), xmask)
    tmp78 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp81 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp114 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp123 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp142 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp145 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp148 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp160 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp162 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp178 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp187 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp206 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp209 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp212 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp224 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp226 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp242 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp251 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp290 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp337 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp340 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp352 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp370 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp379 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp398 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp401 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp416 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp418 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp434 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp443 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp462 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp465 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp480 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp482 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp486 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp490 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp495 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9.to(tl.int64)
    tmp11 = (tmp10 != 0)
    tmp13 = tmp12.to(tl.int64)
    tmp14 = (tmp13 != 0)
    tmp15 = tmp11 | tmp14
    tmp17 = tmp16.to(tl.int64)
    tmp18 = (tmp17 != 0)
    tmp19 = tmp15 | tmp18
    tmp20 = tmp8 & tmp19
    tmp22 = tmp3 & tmp4
    tmp23 = tmp6 == 0
    tmp24 = tmp22 & tmp23
    tmp26 = tmp25 == 0
    tmp28 = tmp26 | tmp27
    tmp29 = tmp24 & tmp28
    tmp30 = tmp29 | tmp20
    tmp31 = tmp21 | tmp30
    tmp32 = tmp0 & tmp1
    tmp33 = tmp26 == 0
    tmp34 = tmp32 & tmp33
    tmp35 = tmp34 == 0
    tmp36 = tmp1 & tmp35
    tmp37 = tmp8 & tmp6
    tmp38 = tmp20 == 0
    tmp39 = tmp37 & tmp38
    tmp40 = tmp36 | tmp39
    tmp41 = tmp28 == 0
    tmp42 = tmp24 & tmp41
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp46 | tmp50
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp51 | tmp55
    tmp57 = tmp56 == 0
    tmp58 = tmp42 & tmp57
    tmp59 = tmp8 | tmp58
    tmp60 = tmp59 == 0
    tmp61 = tmp4 & tmp60
    tmp62 = tmp61 | tmp34
    tmp65 = tmp63 & tmp64
    tmp67 = tmp66 == 0
    tmp68 = tmp65 & tmp67
    tmp69 = tmp31 == 0
    tmp70 = tmp68 & tmp69
    tmp72 = tl.full([1], 26.0, tl.float64)
    tmp73 = tmp72 <= tmp71
    tmp74 = tmp70 & tmp73
    tmp75 = tmp40 == 0
    tmp76 = tmp74 & tmp75
    tmp77 = tmp62 == 0
    tmp79 = tmp77 | tmp78
    tmp80 = tmp76 & tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp92 = tmp80 & tmp91
    tmp93 = tmp76 & tmp62
    tmp94 = tmp78 == 0
    tmp95 = tmp93 & tmp94
    tmp97 = tmp96 == 0
    tmp99 = tmp97 | tmp98
    tmp100 = tmp95 & tmp99
    tmp101 = tmp100 | tmp92
    tmp102 = tmp31 | tmp101
    tmp103 = tmp74 & tmp40
    tmp104 = tmp97 == 0
    tmp105 = tmp103 & tmp104
    tmp106 = tmp105 == 0
    tmp107 = tmp40 & tmp106
    tmp108 = tmp80 & tmp78
    tmp109 = tmp92 == 0
    tmp110 = tmp108 & tmp109
    tmp111 = tmp107 | tmp110
    tmp112 = tmp99 == 0
    tmp113 = tmp95 & tmp112
    tmp115 = tmp114 == 0
    tmp116 = tmp115.to(tl.int64)
    tmp117 = (tmp116 != 0)
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp122 = tmp117 | tmp121
    tmp124 = tmp123 == 0
    tmp125 = tmp124.to(tl.int64)
    tmp126 = (tmp125 != 0)
    tmp127 = tmp122 | tmp126
    tmp128 = tmp127 == 0
    tmp129 = tmp113 & tmp128
    tmp130 = tmp80 | tmp129
    tmp131 = tmp130 == 0
    tmp132 = tmp62 & tmp131
    tmp133 = tmp132 | tmp105
    tmp134 = tmp102 == 0
    tmp135 = tmp68 & tmp134
    tmp136 = tl.full([1], 27.0, tl.float64)
    tmp137 = tmp136 <= tmp71
    tmp138 = tmp135 & tmp137
    tmp139 = tmp111 == 0
    tmp140 = tmp138 & tmp139
    tmp141 = tmp133 == 0
    tmp143 = tmp141 | tmp142
    tmp144 = tmp140 & tmp143
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp147 | tmp150
    tmp153 = tmp152.to(tl.int64)
    tmp154 = (tmp153 != 0)
    tmp155 = tmp151 | tmp154
    tmp156 = tmp144 & tmp155
    tmp157 = tmp140 & tmp133
    tmp158 = tmp142 == 0
    tmp159 = tmp157 & tmp158
    tmp161 = tmp160 == 0
    tmp163 = tmp161 | tmp162
    tmp164 = tmp159 & tmp163
    tmp165 = tmp164 | tmp156
    tmp166 = tmp102 | tmp165
    tmp167 = tmp138 & tmp111
    tmp168 = tmp161 == 0
    tmp169 = tmp167 & tmp168
    tmp170 = tmp169 == 0
    tmp171 = tmp111 & tmp170
    tmp172 = tmp144 & tmp142
    tmp173 = tmp156 == 0
    tmp174 = tmp172 & tmp173
    tmp175 = tmp171 | tmp174
    tmp176 = tmp163 == 0
    tmp177 = tmp159 & tmp176
    tmp179 = tmp178 == 0
    tmp180 = tmp179.to(tl.int64)
    tmp181 = (tmp180 != 0)
    tmp183 = tmp182 == 0
    tmp184 = tmp183.to(tl.int64)
    tmp185 = (tmp184 != 0)
    tmp186 = tmp181 | tmp185
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp186 | tmp190
    tmp192 = tmp191 == 0
    tmp193 = tmp177 & tmp192
    tmp194 = tmp144 | tmp193
    tmp195 = tmp194 == 0
    tmp196 = tmp133 & tmp195
    tmp197 = tmp196 | tmp169
    tmp198 = tmp166 == 0
    tmp199 = tmp68 & tmp198
    tmp200 = tl.full([1], 28.0, tl.float64)
    tmp201 = tmp200 <= tmp71
    tmp202 = tmp199 & tmp201
    tmp203 = tmp175 == 0
    tmp204 = tmp202 & tmp203
    tmp205 = tmp197 == 0
    tmp207 = tmp205 | tmp206
    tmp208 = tmp204 & tmp207
    tmp210 = tmp209.to(tl.int64)
    tmp211 = (tmp210 != 0)
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tmp211 | tmp214
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp220 = tmp208 & tmp219
    tmp221 = tmp204 & tmp197
    tmp222 = tmp206 == 0
    tmp223 = tmp221 & tmp222
    tmp225 = tmp224 == 0
    tmp227 = tmp225 | tmp226
    tmp228 = tmp223 & tmp227
    tmp229 = tmp228 | tmp220
    tmp230 = tmp166 | tmp229
    tmp231 = tmp202 & tmp175
    tmp232 = tmp225 == 0
    tmp233 = tmp231 & tmp232
    tmp234 = tmp233 == 0
    tmp235 = tmp175 & tmp234
    tmp236 = tmp208 & tmp206
    tmp237 = tmp220 == 0
    tmp238 = tmp236 & tmp237
    tmp239 = tmp235 | tmp238
    tmp240 = tmp227 == 0
    tmp241 = tmp223 & tmp240
    tmp243 = tmp242 == 0
    tmp244 = tmp243.to(tl.int64)
    tmp245 = (tmp244 != 0)
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp250 = tmp245 | tmp249
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp250 | tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp241 & tmp256
    tmp258 = tmp208 | tmp257
    tmp259 = tmp258 == 0
    tmp260 = tmp197 & tmp259
    tmp261 = tmp260 | tmp233
    tmp262 = tmp230 == 0
    tmp263 = tmp68 & tmp262
    tmp264 = tl.full([1], 29.0, tl.float64)
    tmp265 = tmp264 <= tmp71
    tmp266 = tmp263 & tmp265
    tmp267 = tmp239 == 0
    tmp268 = tmp266 & tmp267
    tmp269 = tmp261 == 0
    tmp271 = tmp269 | tmp270
    tmp272 = tmp268 & tmp271
    tmp274 = tmp273.to(tl.int64)
    tmp275 = (tmp274 != 0)
    tmp277 = tmp276.to(tl.int64)
    tmp278 = (tmp277 != 0)
    tmp279 = tmp275 | tmp278
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp284 = tmp272 & tmp283
    tmp285 = tmp268 & tmp261
    tmp286 = tmp270 == 0
    tmp287 = tmp285 & tmp286
    tmp289 = tmp288 == 0
    tmp291 = tmp289 | tmp290
    tmp292 = tmp287 & tmp291
    tmp293 = tmp292 | tmp284
    tmp294 = tmp230 | tmp293
    tmp295 = tmp266 & tmp239
    tmp296 = tmp289 == 0
    tmp297 = tmp295 & tmp296
    tmp298 = tmp297 == 0
    tmp299 = tmp239 & tmp298
    tmp300 = tmp272 & tmp270
    tmp301 = tmp284 == 0
    tmp302 = tmp300 & tmp301
    tmp303 = tmp299 | tmp302
    tmp304 = tmp291 == 0
    tmp305 = tmp287 & tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp314 = tmp309 | tmp313
    tmp316 = tmp315 == 0
    tmp317 = tmp316.to(tl.int64)
    tmp318 = (tmp317 != 0)
    tmp319 = tmp314 | tmp318
    tmp320 = tmp319 == 0
    tmp321 = tmp305 & tmp320
    tmp322 = tmp272 | tmp321
    tmp323 = tmp322 == 0
    tmp324 = tmp261 & tmp323
    tmp325 = tmp324 | tmp297
    tmp326 = tmp294 == 0
    tmp327 = tmp68 & tmp326
    tmp328 = tl.full([1], 30.0, tl.float64)
    tmp329 = tmp328 <= tmp71
    tmp330 = tmp327 & tmp329
    tmp331 = tmp303 == 0
    tmp332 = tmp330 & tmp331
    tmp333 = tmp325 == 0
    tmp335 = tmp333 | tmp334
    tmp336 = tmp332 & tmp335
    tmp338 = tmp337.to(tl.int64)
    tmp339 = (tmp338 != 0)
    tmp341 = tmp340.to(tl.int64)
    tmp342 = (tmp341 != 0)
    tmp343 = tmp339 | tmp342
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp348 = tmp336 & tmp347
    tmp349 = tmp332 & tmp325
    tmp350 = tmp334 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = tmp352 == 0
    tmp355 = tmp353 | tmp354
    tmp356 = tmp351 & tmp355
    tmp357 = tmp356 | tmp348
    tmp358 = tmp294 | tmp357
    tmp359 = tmp330 & tmp303
    tmp360 = tmp353 == 0
    tmp361 = tmp359 & tmp360
    tmp362 = tmp361 == 0
    tmp363 = tmp303 & tmp362
    tmp364 = tmp336 & tmp334
    tmp365 = tmp348 == 0
    tmp366 = tmp364 & tmp365
    tmp367 = tmp363 | tmp366
    tmp368 = tmp355 == 0
    tmp369 = tmp351 & tmp368
    tmp371 = tmp370 == 0
    tmp372 = tmp371.to(tl.int64)
    tmp373 = (tmp372 != 0)
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp378 = tmp373 | tmp377
    tmp380 = tmp379 == 0
    tmp381 = tmp380.to(tl.int64)
    tmp382 = (tmp381 != 0)
    tmp383 = tmp378 | tmp382
    tmp384 = tmp383 == 0
    tmp385 = tmp369 & tmp384
    tmp386 = tmp336 | tmp385
    tmp387 = tmp386 == 0
    tmp388 = tmp325 & tmp387
    tmp389 = tmp388 | tmp361
    tmp390 = tmp358 == 0
    tmp391 = tmp68 & tmp390
    tmp392 = tl.full([1], 31.0, tl.float64)
    tmp393 = tmp392 <= tmp71
    tmp394 = tmp391 & tmp393
    tmp395 = tmp367 == 0
    tmp396 = tmp394 & tmp395
    tmp397 = tmp389 == 0
    tmp399 = tmp397 | tmp398
    tmp400 = tmp396 & tmp399
    tmp402 = tmp401.to(tl.int64)
    tmp403 = (tmp402 != 0)
    tmp405 = tmp404.to(tl.int64)
    tmp406 = (tmp405 != 0)
    tmp407 = tmp403 | tmp406
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp412 = tmp400 & tmp411
    tmp413 = tmp396 & tmp389
    tmp414 = tmp398 == 0
    tmp415 = tmp413 & tmp414
    tmp417 = tmp416 == 0
    tmp419 = tmp417 | tmp418
    tmp420 = tmp415 & tmp419
    tmp421 = tmp420 | tmp412
    tmp422 = tmp358 | tmp421
    tmp423 = tmp394 & tmp367
    tmp424 = tmp417 == 0
    tmp425 = tmp423 & tmp424
    tmp426 = tmp425 == 0
    tmp427 = tmp367 & tmp426
    tmp428 = tmp400 & tmp398
    tmp429 = tmp412 == 0
    tmp430 = tmp428 & tmp429
    tmp431 = tmp427 | tmp430
    tmp432 = tmp419 == 0
    tmp433 = tmp415 & tmp432
    tmp435 = tmp434 == 0
    tmp436 = tmp435.to(tl.int64)
    tmp437 = (tmp436 != 0)
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp442 = tmp437 | tmp441
    tmp444 = tmp443 == 0
    tmp445 = tmp444.to(tl.int64)
    tmp446 = (tmp445 != 0)
    tmp447 = tmp442 | tmp446
    tmp448 = tmp447 == 0
    tmp449 = tmp433 & tmp448
    tmp450 = tmp400 | tmp449
    tmp451 = tmp450 == 0
    tmp452 = tmp389 & tmp451
    tmp453 = tmp452 | tmp425
    tmp454 = tmp422 == 0
    tmp455 = tmp68 & tmp454
    tmp456 = tl.full([1], 32.0, tl.float64)
    tmp457 = tmp456 <= tmp71
    tmp458 = tmp455 & tmp457
    tmp459 = tmp431 == 0
    tmp460 = tmp458 & tmp459
    tmp461 = tmp453 == 0
    tmp463 = tmp461 | tmp462
    tmp464 = tmp460 & tmp463
    tmp466 = tmp465.to(tl.int64)
    tmp467 = (tmp466 != 0)
    tmp469 = tmp468.to(tl.int64)
    tmp470 = (tmp469 != 0)
    tmp471 = tmp467 | tmp470
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp476 = tmp464 & tmp475
    tmp477 = tmp460 & tmp453
    tmp478 = tmp462 == 0
    tmp479 = tmp477 & tmp478
    tmp481 = tmp480 == 0
    tmp483 = tmp481 | tmp482
    tmp484 = tmp483 == 0
    tmp485 = tmp479 & tmp484
    tmp487 = tmp486 == 0
    tmp488 = tmp487.to(tl.int64)
    tmp489 = (tmp488 != 0)
    tmp491 = tmp490 == 0
    tmp492 = tmp491.to(tl.int64)
    tmp493 = (tmp492 != 0)
    tmp494 = tmp489 | tmp493
    tmp496 = tmp495 == 0
    tmp497 = tmp496.to(tl.int64)
    tmp498 = (tmp497 != 0)
    tmp499 = tmp494 | tmp498
    tmp500 = tmp499 == 0
    tmp501 = tmp485 & tmp500
    tmp502 = tmp458 & tmp431
    tmp503 = tmp481 == 0
    tmp504 = tmp502 & tmp503
    tmp505 = tmp504 == 0
    tmp506 = tmp431 & tmp505
    tmp507 = tmp464 & tmp462
    tmp508 = tmp476 == 0
    tmp509 = tmp507 & tmp508
    tmp510 = tmp506 | tmp509
    tmp511 = tmp63 == 0
    tmp512 = tmp511 | tmp64
    tmp513 = tmp510 & tmp512
    tmp514 = tmp464 | tmp501
    tmp515 = tmp514 == 0
    tmp516 = tmp453 & tmp515
    tmp517 = tmp516 | tmp504
    tmp518 = tmp517 & tmp512
    tmp519 = tmp479 & tmp483
    tmp520 = tmp519 | tmp476
    tmp521 = tmp422 | tmp520
    tl.store(out_ptr22 + (x0), tmp513, xmask)
    tl.store(in_out_ptr8 + (x0), tmp518, xmask)
    tl.store(in_out_ptr0 + (x0), tmp521, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1 = args
        args.clear()
        assert_size_stride_grouped((arg2_1, arg3_1, arg0_1, arg1_1, arg4_1, arg5_1), ((16, 2), (16, 2), (16, ), (16, ), (16, ), (16, )), ((2, 1), (2, 1), (1, ), (1, ), (1, ), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            buf4 = empty_strided_cuda((16, ), (1, ), torch.float64)
            buf12 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf13 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf17 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf22 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf35 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf40 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf53 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf58 = empty_strided_cuda((16, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, delta, norm, abs_1, mul, add_1, truediv, ceil, count, stack_10, gap, amin_5, getitem_52, amax_3, getitem_53, mul_1, sum_1, neg, square, sum_2, clamp_min_1, truediv_1, alpha, getitem, mul_2, add_2, distance, add_3, new_full, hypot, add_4, near, and__4, and_, gt, overflow, invert_1, and__5, triton_kernel_wrapper_mutation, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_54, getitem_10, add_10, padded_high, getitem_55, and__6, invert_2, and__7, triton_kernel_wrapper_mutation_1, amin_13, getitem_181, amax_9, getitem_182, and__186, invert_117, and__187, triton_kernel_wrapper_mutation_2, getitem_183, getitem_184, and__188, invert_118, and__189, triton_kernel_wrapper_mutation_3, amin_21, getitem_310, amax_15, getitem_311, and__368, invert_233, and__369, triton_kernel_wrapper_mutation_4, getitem_312, getitem_313, and__370, invert_234, and__371, triton_kernel_wrapper_mutation_5], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.remainder, aten.linalg_vector_norm, aten.abs, aten.mul, aten.ceil, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.sum, aten.pow, aten.clamp, aten.hypot, aten.le, aten.bitwise_and, aten.gt, aten.bitwise_not, aten.cos, aten.rsub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_stack_sub_sum_unbind_unsqueeze_view_0.run(arg2_1, arg3_1, arg0_1, arg1_1, arg4_1, arg5_1, buf4, buf12, buf13, buf17, buf22, buf35, buf40, buf53, buf58, 16, stream=raw_stream0)
            buf0 = empty_strided_cuda((16, 6), (6, 1), torch.float64)
            buf1 = empty_strided_cuda((16, 6), (6, 1), torch.float64)
            buf20 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf38 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf56 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf74 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf21 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf39 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf57 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            buf75 = empty_strided_cuda((16, 1, 3, 2), (6, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_54, getitem_10, add_10, padded_high, getitem_55, and__6, invert_2, and__7, triton_kernel_wrapper_mutation_1, getitem_183, getitem_184, and__188, invert_118, and__189, triton_kernel_wrapper_mutation_3, getitem_312, getitem_313, and__370, invert_234, and__371, triton_kernel_wrapper_mutation_5, getitem_441, getitem_442, and__552, invert_350, and__553, triton_kernel_wrapper_mutation_7], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1.run(arg4_1, arg0_1, arg1_1, buf4, buf0, buf1, buf20, buf38, buf56, buf74, buf21, buf39, buf57, buf75, 96, stream=raw_stream0)
            assert_size_stride(arg6_1, (2, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            buf2 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf3 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf24 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf25 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf42 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf43 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf60 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf61 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_neg_stack_unbind_view_2.run(arg6_1, buf2, buf3, buf24, buf25, buf42, buf43, buf60, buf61, 8, stream=raw_stream0)
            del arg6_1
            buf9 = empty_strided_cuda((16, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            buf7 = reinterpret_tensor(buf9, (16, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf8 = reinterpret_tensor(buf9, (16, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            buf30 = empty_strided_cuda((16, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            buf28 = reinterpret_tensor(buf30, (16, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf29 = reinterpret_tensor(buf30, (16, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            buf48 = empty_strided_cuda((16, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            buf46 = reinterpret_tensor(buf48, (16, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf47 = reinterpret_tensor(buf48, (16, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            buf66 = empty_strided_cuda((16, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            buf64 = reinterpret_tensor(buf66, (16, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf65 = reinterpret_tensor(buf66, (16, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_5, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_7, getitem_16, sub, add, remainder, dy, getitem_17, ticks, sub_11, delta, getitem_12, truediv_5, previous, mul_6, add_12, getitem_20, c, mul_7, s, mul_8, sub_12, stack_13, mul_9, mul_10, add_13, getitem_13, getitem_14, getitem_15, mul_5, add_11, getitem_23, last, getitem_27, getitem_28, getitem_11, truediv_4, fraction, mul_12, add_16, getitem_31, c_1, mul_13, s_1, mul_14, sub_13, stack_15, mul_15, mul_16, add_17, getitem_24, getitem_25, getitem_26, mul_11, add_15, getitem_34, current, unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_9, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_11, getitem_145, getitem_146, ticks_1, sub_26, getitem_141, truediv_9, previous_1, mul_18, add_21, getitem_149, c_2, mul_19, s_2, mul_20, sub_27, stack_20, mul_21, mul_22, add_22, getitem_142, getitem_143, getitem_144, mul_17, add_20, getitem_152, last_1, getitem_156, getitem_157, getitem_140, truediv_8, fraction_1, mul_24, add_25, getitem_160, c_3, mul_25, s_3, mul_26, sub_28, stack_22, mul_27, mul_28, add_26, getitem_153, getitem_154, getitem_155, mul_23, add_24, getitem_163, current_1, unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_13, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_15, getitem_274, getitem_275, ticks_2, sub_41, getitem_270, truediv_13, previous_2, mul_30, add_30, getitem_278, c_4, mul_31, s_4, mul_32, sub_42, stack_27, mul_33, mul_34, add_31, getitem_271, getitem_272, getitem_273, mul_29, add_29, getitem_281, last_2, getitem_285, getitem_286, getitem_269, truediv_12, fraction_2, mul_36, add_34, getitem_289, c_5, mul_37, s_5, mul_38, sub_43, stack_29, mul_39, mul_40, add_35, getitem_282, getitem_283, getitem_284, mul_35, add_33, getitem_292, current_2, unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_17, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7, unbind_19, getitem_403, getitem_404, ticks_3, sub_56, getitem_399, truediv_17, previous_3, mul_42, add_39, getitem_407, c_6, mul_43, s_6, mul_44, sub_57, stack_34, mul_45, mul_46, add_40, getitem_400, getitem_401, getitem_402, mul_41, add_38, getitem_410, last_3, getitem_414, getitem_415, getitem_398, truediv_16, fraction_3, mul_48, add_43, getitem_418, c_7, mul_49, s_7, mul_50, sub_58, stack_36, mul_51, mul_52, add_44, getitem_411, getitem_412, getitem_413, mul_47, add_42, getitem_421, current_3], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.unsqueeze, aten.sub, aten.add, aten.remainder, aten.arange, aten.clamp_max, aten.mul, aten.cos, aten.sin]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3.run(arg1_1, arg0_1, buf4, buf2, arg3_1, arg2_1, buf3, buf24, buf25, buf42, buf43, buf60, buf61, buf7, buf8, buf28, buf29, buf46, buf47, buf64, buf65, 1024, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del buf2
            del buf24
            del buf25
            del buf3
            del buf42
            del buf43
            del buf60
            del buf61
            assert_size_stride_grouped((arg7_1, arg8_1), ((28, ), (28, )), ((1, ), (1, )), 'input')
            arg7_1 = copy_if_misaligned(arg7_1)
            arg8_1 = copy_if_misaligned(arg8_1)
            buf10 = empty_strided_cuda((16, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf31 = empty_strided_cuda((16, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf49 = empty_strided_cuda((16, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf67 = empty_strided_cuda((16, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_48, getitem_49, edge, getitem_50, neg_20, axes_1, getitem_51, eye, basis, axes_2, getitem_177, getitem_178, edge_1, getitem_179, neg_32, axes_5, getitem_180, eye_1, basis_1, axes_6, getitem_306, getitem_307, edge_2, getitem_308, neg_44, axes_9, getitem_309, eye_2, basis_2, axes_10, getitem_435, getitem_436, edge_3, getitem_437, neg_56, axes_13, getitem_438, eye_3, basis_3, axes_14], Original ATen: [aten.index, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_eye_index_neg_select_stack_sub_4.run(arg7_1, buf9, arg8_1, buf30, buf48, buf66, buf10, buf31, buf49, buf67, 7680, stream=raw_stream0)
            del arg7_1
            del arg8_1
            buf11 = empty_strided_cuda((16, 8), (8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5.run(arg4_1, buf11, 128, stream=raw_stream0)
            buf14 = empty_strided_cuda((16, 8, 1), (8, 1, 1), torch.bool)
            buf15 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf16 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf33 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf34 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf51 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf52 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf69 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            buf70 = empty_strided_cuda((16, 1, 1, 2), (2, 2, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_52, amax_3, getitem_53, and__4, invert_1, and__5, triton_kernel_wrapper_mutation, amin_13, getitem_181, amax_9, getitem_182, and__186, invert_117, and__187, triton_kernel_wrapper_mutation_2, amin_21, getitem_310, amax_15, getitem_311, and__368, invert_233, and__369, triton_kernel_wrapper_mutation_4, amin_29, getitem_439, amax_21, getitem_440, and__550, invert_349, and__551, triton_kernel_wrapper_mutation_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6.run(buf11, buf15, buf16, buf33, buf34, buf51, buf52, buf69, buf70, 32, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_52, amax_3, getitem_53, and__4, invert_1, and__5, triton_kernel_wrapper_mutation], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_0.run(buf9, buf10, buf15, buf16, buf17, buf14, 128, 1, 1, stream=raw_stream0)
            del buf15
            del buf16
            del buf17
            buf19 = empty_strided_cuda((16, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_54, getitem_10, add_10, padded_high, getitem_55, and__6, invert_2, and__7, triton_kernel_wrapper_mutation_1], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_1.run(buf9, buf10, buf20, buf21, buf22, buf19, 384, 1, 1, stream=raw_stream0)
            del buf10
            del buf20
            del buf21
            del buf22
            buf32 = empty_strided_cuda((16, 8, 1), (8, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_13, getitem_181, amax_9, getitem_182, and__186, invert_117, and__187, triton_kernel_wrapper_mutation_2], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_0.run(buf30, buf31, buf33, buf34, buf35, buf32, 128, 1, 1, stream=raw_stream0)
            del buf33
            del buf34
            del buf35
            buf37 = empty_strided_cuda((16, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_183, getitem_184, and__188, invert_118, and__189, triton_kernel_wrapper_mutation_3], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_1.run(buf30, buf31, buf38, buf39, buf40, buf37, 384, 1, 1, stream=raw_stream0)
            del buf31
            del buf38
            del buf39
            del buf40
            buf50 = empty_strided_cuda((16, 8, 1), (8, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_21, getitem_310, amax_15, getitem_311, and__368, invert_233, and__369, triton_kernel_wrapper_mutation_4], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_0.run(buf48, buf49, buf51, buf52, buf53, buf50, 128, 1, 1, stream=raw_stream0)
            del buf51
            del buf52
            del buf53
            buf55 = empty_strided_cuda((16, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_312, getitem_313, and__370, invert_234, and__371, triton_kernel_wrapper_mutation_5], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_1.run(buf48, buf49, buf56, buf57, buf58, buf55, 384, 1, 1, stream=raw_stream0)
            del buf49
            del buf56
            del buf57
            del buf58
            buf68 = empty_strided_cuda((16, 8, 1), (8, 1, 1), torch.bool)
            buf100 = empty_strided_cuda((16, 3, 8), (24, 8, 1), torch.float64)
            buf92 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 0)  # alias
            buf94 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 2)  # alias
            buf96 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 4)  # alias
            buf98 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_7.run(buf0, buf1, buf92, buf94, buf96, buf98, 48, stream=raw_stream0)
            buf93 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 1)  # alias
            buf95 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 3)  # alias
            buf97 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 5)  # alias
            buf99 = reinterpret_tensor(buf100, (16, 3, 1), (24, 8, 1), 7)  # alias
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_8.run(buf0, buf1, buf93, buf95, buf97, buf99, 48, stream=raw_stream0)
            del buf0
            del buf1
            buf101 = empty_strided_cuda((16, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            buf161 = empty_strided_cuda((16, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_56, roll_2, p_edge_1, expand_3, obstacles, getitem_57, roll_3, q_edge_1, expand_4, edges_1, getitem_58, neg_21, axes_3, getitem_59, getitem_185, roll_6, p_edge_3, expand_8, getitem_186, roll_7, q_edge_3, expand_9, edges_3, getitem_187, neg_33, axes_7, getitem_188], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.view, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9.run(buf8, buf100, buf29, buf101, buf161, 6144, stream=raw_stream0)
            del buf92
            del buf93
            del buf94
            del buf95
            del buf96
            del buf97
            del buf98
            del buf99
            buf102 = empty_strided_cuda((16, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_56, p_1], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_10.run(buf8, buf102, 3072, stream=raw_stream0)
            buf103 = empty_strided_cuda((384, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_56, p_1, m_t_2], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf102, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf101, (384, 2, 8), (16, 1, 2), 0), out=buf103)
            buf104 = buf102; del buf102  # reuse
            buf164 = empty_strided_cuda((16, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_57, q_1, getitem_186, q_3], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_11.run(buf100, buf104, buf164, 3072, stream=raw_stream0)
            buf105 = empty_strided_cuda((384, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_57, q_1, m_t_3], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf104, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf101, (384, 2, 8), (16, 1, 2), 0), out=buf105)
            del buf101
            buf106 = empty_strided_cuda((16, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p_1, amax_4, q_1, amin_6, sub_24, lt_3, amax_5, amin_7, sub_25, lt_4, gap_2, any_3], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12.run(buf103, buf105, buf106, 384, 8, stream=raw_stream0)
            del buf103
            buf78 = empty_strided_cuda((16, 8), (8, 1), torch.bool)
            buf79 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_38, amin_2, sub_18, gt_1, getitem_40, amin_3, getitem_41, le_1, front, getitem_42, getitem_43, sub_19, lt_2, front_1, getitem_44, amin_4, getitem_45, neg_19, sub_20, ge, getitem_46, amax_2, getitem_47, add_19, le_2, and__3, front_2], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13.run(buf79, buf7, buf8, arg2_1, arg3_1, arg4_1, 128, stream=raw_stream0)
            del buf7
            buf80 = empty_strided_cuda((16, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll, p_edge, getitem_35, roll_1, q_edge, expand_1, edges, getitem_36, neg_18, axes, getitem_37], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14.run(buf8, buf11, buf80, 2048, stream=raw_stream0)
            buf81 = empty_strided_cuda((128, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p, m_t], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf8, (128, 4, 2), (16, 2, 1), 0), reinterpret_tensor(buf80, (128, 2, 8), (16, 1, 2), 0), out=buf81)
            del buf8
            buf82 = empty_strided_cuda((16, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_35, q], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15.run(buf11, buf82, 1024, stream=raw_stream0)
            buf83 = empty_strided_cuda((128, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_35, q, m_t_1], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf82, (128, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf80, (128, 2, 8), (16, 1, 2), 0), out=buf83)
            buf84 = empty_strided_cuda((16, 8), (8, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q, amin, sub_16, lt, amax_1, amin_1, sub_17, lt_1, gap_1, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16.run(buf81, buf83, buf84, 128, 8, stream=raw_stream0)
            assert_size_stride_grouped((arg9_1, arg10_1), ((16, ), (16, )), ((1, ), (1, )), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            arg10_1 = copy_if_misaligned(arg10_1)
            buf71 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf76 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf85 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf87 = buf85; del buf85  # reuse
            buf109 = buf87; del buf87  # reuse
            buf115 = buf109; del buf109  # reuse
            buf121 = buf115; del buf115  # reuse
            buf127 = buf121; del buf121  # reuse
            buf133 = buf127; del buf127  # reuse
            buf139 = buf133; del buf133  # reuse
            buf145 = buf139; del buf139  # reuse
            buf147 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf148 = empty_strided_cuda((16, ), (1, ), torch.bool)
            buf149 = buf148; del buf148  # reuse
            buf146 = empty_strided_cuda((16, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, ticks, stack_10, gap, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, ticks_1, amin_29, getitem_439, amax_21, getitem_440, and__550, invert_349, and__551, triton_kernel_wrapper_mutation_6, getitem_441, getitem_442, and__552, invert_350, and__553, triton_kernel_wrapper_mutation_7, and__190, invert_120, and__191, and__162, invert_102, and__163, and__140, invert_88, and__141, and__118, invert_74, and__119, and__96, invert_60, and__97, and__74, invert_46, and__75, and__52, invert_32, and__53, and__30, invert_18, and__31, failed, and__8, invert_4, and__9, invert_5, and__10, getitem_60, le_3, live, invert_6, and__12, and__13, invert_7, and__14, inside, reentry, getitem_62, invalid, invert_11, and__20, invert_12, or__3, working, crossing, getitem_66, hit, or__4, failed_1, invert_19, and__32, getitem_70, le_4, live_1, and__23, getitem_67, invert_13, leaving, invert_16, and__27, and__28, invert_17, and__29, entry, invert_20, and__34, invert_8, and__16, and__17, invert_9, and__18, getitem_64, invert_10, departing_update, invert_3, touching, getitem_68, invert_14, and__25, or__5, invert_15, and__26, departing, and__35, invert_21, and__36, getitem_72, invalid_1, invert_25, and__42, invert_26, or__8, working_1, getitem_76, hit_1, or__9, failed_2, invert_33, and__54, getitem_80, le_5, live_2, and__45, getitem_77, invert_27, leaving_1, invert_30, and__49, and__50, invert_31, and__51, entry_1, invert_34, and__56, invert_22, and__38, and__39, invert_23, and__40, getitem_74, invert_24, departing_update_1, getitem_78, invert_28, and__47, or__10, invert_29, and__48, departing_1, and__57, invert_35, and__58, getitem_82, invalid_2, invert_39, and__64, invert_40, or__13, working_2, getitem_86, hit_2, or__14, failed_3, invert_47, and__76, getitem_90, le_6, live_3, and__67, getitem_87, invert_41, leaving_2, invert_44, and__71, and__72, invert_45, and__73, entry_2, invert_48, and__78, invert_36, and__60, and__61, invert_37, and__62, getitem_84, invert_38, departing_update_2, getitem_88, invert_42, and__69, or__15, invert_43, and__70, departing_2, and__79, invert_49, and__80, getitem_92, invalid_3, invert_53, and__86, invert_54, or__18, working_3, getitem_96, hit_3, or__19, failed_4, invert_61, and__98, getitem_100, le_7, live_4, and__89, getitem_97, invert_55, leaving_3, invert_58, and__93, and__94, invert_59, and__95, entry_3, invert_62, and__100, invert_50, and__82, and__83, invert_51, and__84, getitem_94, invert_52, departing_update_3, getitem_98, invert_56, and__91, or__20, invert_57, and__92, departing_3, and__101, invert_63, and__102, getitem_102, invalid_4, invert_67, and__108, invert_68, or__23, working_4, getitem_106, hit_4, or__24, failed_5, invert_75, and__120, getitem_110, le_8, live_5, and__111, getitem_107, invert_69, leaving_4, invert_72, and__115, and__116, invert_73, and__117, entry_4, invert_76, and__122, invert_64, and__104, and__105, invert_65, and__106, getitem_104, invert_66, departing_update_4, getitem_108, invert_70, and__113, or__25, invert_71, and__114, departing_4, and__123, invert_77, and__124, getitem_112, invalid_5, invert_81, and__130, invert_82, or__28, working_5, getitem_116, hit_5, or__29, failed_6, invert_89, and__142, getitem_120, le_9, live_6, and__133, getitem_117, invert_83, leaving_5, invert_86, and__137, and__138, invert_87, and__139, entry_5, invert_90, and__144, invert_78, and__126, and__127, invert_79, and__128, getitem_114, invert_80, departing_update_5, getitem_118, invert_84, and__135, or__30, invert_85, and__136, departing_5, and__145, invert_91, and__146, getitem_122, invalid_6, invert_95, and__152, invert_96, or__33, working_6, getitem_126, hit_6, or__34, failed_7, invert_103, and__164, getitem_130, le_10, live_7, and__155, getitem_127, invert_97, leaving_6, invert_100, and__159, and__160, invert_101, and__161, entry_6, invert_104, and__166, invert_92, and__148, and__149, invert_93, and__150, getitem_124, invert_94, departing_update_6, getitem_128, invert_98, and__157, or__35, invert_99, and__158, departing_6, and__167, invert_105, and__168, getitem_132, invalid_7, invert_109, and__174, invert_110, or__38, working_7, getitem_136, hit_7, or__39, failed_8, invert_121, and__192, getitem_189, le_13, live_8, and__177, getitem_137, invert_111, leaving_7, invert_114, and__181, and__182, invert_115, and__183, entry_7, invert_106, and__170, and__171, invert_107, and__172, getitem_134, invert_108, departing_update_7, getitem_138, invert_112, and__179, or__40, invert_113, and__180, departing_7], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.remainder, aten.arange, aten.view, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.amin, aten.amax, aten.bitwise_and, aten.bitwise_not, aten.zeros_like, aten.select, aten.le, aten.squeeze, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17.run(buf145, buf149, arg5_1, buf12, buf13, buf4, arg9_1, buf84, arg10_1, buf79, buf14, buf19, buf106, buf71, buf76, buf147, buf146, 16, stream=raw_stream0)
            del arg10_1
            del arg9_1
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_29, getitem_439, amax_21, getitem_440, and__550, invert_349, and__551, triton_kernel_wrapper_mutation_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.amax, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_0.run(buf66, buf67, buf69, buf70, buf71, buf68, 128, 1, 1, stream=raw_stream0)
            del buf69
            del buf70
            buf73 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_441, getitem_442, and__552, invert_350, and__553, triton_kernel_wrapper_mutation_7], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.bitwise_and, aten.bitwise_not]
            raw_stream0 = get_raw_stream(0)
            swept_sat_kernel_1.run(buf66, buf67, buf74, buf75, buf76, buf73, 384, 1, 1, stream=raw_stream0)
            del buf67
            del buf74
            del buf75
            buf150 = buf84; del buf84  # reuse
            buf211 = buf79; del buf79  # reuse
            buf151 = buf150; del buf150  # reuse
            buf212 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_167, amin_10, sub_33, gt_2, getitem_169, amin_11, getitem_170, le_11, front_3, getitem_171, getitem_172, sub_34, lt_7, front_4, getitem_173, amin_12, getitem_174, neg_31, sub_35, ge_1, getitem_175, amax_8, getitem_176, add_28, le_12, and__185, front_5, getitem_296, amin_18, sub_48, gt_3, getitem_298, amin_19, getitem_299, le_21, front_6, getitem_300, getitem_301, sub_49, lt_12, front_7, getitem_302, amin_20, getitem_303, neg_43, sub_50, ge_2, getitem_304, amax_14, getitem_305, add_37, le_22, and__367, front_8], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_18.run(buf151, buf212, buf28, buf29, arg2_1, arg3_1, buf46, buf47, arg4_1, 128, stream=raw_stream0)
            del buf28
            del buf46
            buf152 = buf80; del buf80  # reuse
            buf213 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_4, p_edge_2, getitem_164, roll_5, q_edge_2, expand_6, edges_2, getitem_165, neg_30, axes_4, getitem_166, roll_8, p_edge_4, getitem_293, roll_9, q_edge_4, expand_11, edges_4, getitem_294, neg_42, axes_8, getitem_295], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19.run(buf29, buf11, buf47, buf152, buf213, 2048, stream=raw_stream0)
            buf153 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [p_2, m_t_4], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf29, (128, 4, 2), (16, 2, 1), 0), reinterpret_tensor(buf152, (128, 2, 8), (16, 1, 2), 0), out=buf153)
            buf154 = buf82; del buf82  # reuse
            buf215 = empty_strided_cuda((16, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_164, q_2, getitem_293, q_4], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_20.run(buf11, buf154, buf215, 1024, stream=raw_stream0)
            buf155 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_164, q_2, m_t_5], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf154, (128, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf152, (128, 2, 8), (16, 1, 2), 0), out=buf155)
            del buf152
            del buf154
            buf156 = reinterpret_tensor(buf14, (16, 8), (8, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [p_2, amax_6, q_2, amin_8, sub_31, lt_5, amax_7, amin_9, sub_32, lt_6, gap_3, any_5], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16.run(buf153, buf155, buf156, 128, 8, stream=raw_stream0)
            buf162 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [getitem_185, p_3], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_10.run(buf29, buf162, 3072, stream=raw_stream0)
            del buf29
            del buf30
            buf163 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [getitem_185, p_3, m_t_6], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf162, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf161, (384, 2, 8), (16, 1, 2), 0), out=buf163)
            buf165 = empty_strided_cuda((384, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_186, q_3, m_t_7], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf164, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf161, (384, 2, 8), (16, 1, 2), 0), out=buf165)
            buf166 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [p_3, amax_10, q_3, amin_14, sub_39, lt_8, amax_11, amin_15, sub_40, lt_9, gap_4, any_7], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12.run(buf163, buf165, buf166, 384, 8, stream=raw_stream0)
            buf158 = buf145; del buf145  # reuse
            buf170 = buf158; del buf158  # reuse
            buf176 = buf170; del buf170  # reuse
            buf182 = buf176; del buf176  # reuse
            buf188 = buf182; del buf182  # reuse
            buf194 = buf188; del buf188  # reuse
            buf200 = buf194; del buf194  # reuse
            buf206 = buf200; del buf200  # reuse
            buf208 = buf76; del buf76  # reuse
            buf209 = buf71; del buf71  # reuse
            buf210 = buf209; del buf209  # reuse
            buf207 = empty_strided_cuda((16, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [ticks_1, ticks_2, and__372, invert_236, and__373, and__344, invert_218, and__345, and__322, invert_204, and__323, and__300, invert_190, and__301, and__278, invert_176, and__279, and__256, invert_162, and__257, and__234, invert_148, and__235, and__212, invert_134, and__213, invert_122, and__194, and__195, invert_123, and__196, inside_1, reentry_1, getitem_191, invalid_8, invert_127, and__202, invert_128, or__46, working_8, crossing_1, getitem_195, hit_8, or__47, failed_9, invert_135, and__214, getitem_199, le_14, live_9, and__205, getitem_196, invert_129, leaving_8, invert_132, and__209, and__210, invert_133, and__211, entry_8, invert_136, and__216, invert_124, and__198, and__199, invert_125, and__200, getitem_193, invert_126, departing_update_8, invert_119, touching_1, getitem_197, invert_130, and__207, or__48, invert_131, and__208, departing_8, and__217, invert_137, and__218, getitem_201, invalid_9, invert_141, and__224, invert_142, or__51, working_9, getitem_205, hit_9, or__52, failed_10, invert_149, and__236, getitem_209, le_15, live_10, and__227, getitem_206, invert_143, leaving_9, invert_146, and__231, and__232, invert_147, and__233, entry_9, invert_150, and__238, invert_138, and__220, and__221, invert_139, and__222, getitem_203, invert_140, departing_update_9, getitem_207, invert_144, and__229, or__53, invert_145, and__230, departing_9, and__239, invert_151, and__240, getitem_211, invalid_10, invert_155, and__246, invert_156, or__56, working_10, getitem_215, hit_10, or__57, failed_11, invert_163, and__258, getitem_219, le_16, live_11, and__249, getitem_216, invert_157, leaving_10, invert_160, and__253, and__254, invert_161, and__255, entry_10, invert_164, and__260, invert_152, and__242, and__243, invert_153, and__244, getitem_213, invert_154, departing_update_10, getitem_217, invert_158, and__251, or__58, invert_159, and__252, departing_10, and__261, invert_165, and__262, getitem_221, invalid_11, invert_169, and__268, invert_170, or__61, working_11, getitem_225, hit_11, or__62, failed_12, invert_177, and__280, getitem_229, le_17, live_12, and__271, getitem_226, invert_171, leaving_11, invert_174, and__275, and__276, invert_175, and__277, entry_11, invert_178, and__282, invert_166, and__264, and__265, invert_167, and__266, getitem_223, invert_168, departing_update_11, getitem_227, invert_172, and__273, or__63, invert_173, and__274, departing_11, and__283, invert_179, and__284, getitem_231, invalid_12, invert_183, and__290, invert_184, or__66, working_12, getitem_235, hit_12, or__67, failed_13, invert_191, and__302, getitem_239, le_18, live_13, and__293, getitem_236, invert_185, leaving_12, invert_188, and__297, and__298, invert_189, and__299, entry_12, invert_192, and__304, invert_180, and__286, and__287, invert_181, and__288, getitem_233, invert_182, departing_update_12, getitem_237, invert_186, and__295, or__68, invert_187, and__296, departing_12, and__305, invert_193, and__306, getitem_241, invalid_13, invert_197, and__312, invert_198, or__71, working_13, getitem_245, hit_13, or__72, failed_14, invert_205, and__324, getitem_249, le_19, live_14, and__315, getitem_246, invert_199, leaving_13, invert_202, and__319, and__320, invert_203, and__321, entry_13, invert_206, and__326, invert_194, and__308, and__309, invert_195, and__310, getitem_243, invert_196, departing_update_13, getitem_247, invert_200, and__317, or__73, invert_201, and__318, departing_13, and__327, invert_207, and__328, getitem_251, invalid_14, invert_211, and__334, invert_212, or__76, working_14, getitem_255, hit_14, or__77, failed_15, invert_219, and__346, getitem_259, le_20, live_15, and__337, getitem_256, invert_213, leaving_14, invert_216, and__341, and__342, invert_217, and__343, entry_14, invert_220, and__348, invert_208, and__330, and__331, invert_209, and__332, getitem_253, invert_210, departing_update_14, getitem_257, invert_214, and__339, or__78, invert_215, and__340, departing_14, and__349, invert_221, and__350, getitem_261, invalid_15, invert_225, and__356, invert_226, or__81, working_15, getitem_265, hit_15, or__82, failed_16, invert_237, and__374, getitem_318, le_23, live_16, and__359, getitem_266, invert_227, leaving_15, invert_230, and__363, and__364, invert_231, and__365, entry_15, invert_222, and__352, and__353, invert_223, and__354, getitem_263, invert_224, departing_update_15, getitem_267, invert_228, and__361, or__83, invert_229, and__362, departing_15], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_21.run(buf206, buf210, buf146, buf147, buf149, buf151, buf37, buf156, buf32, buf166, arg5_1, buf12, buf13, buf4, buf208, buf207, 16, stream=raw_stream0)
            del buf151
            del buf156
            del buf166
            buf214 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [p_4, m_t_8], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf47, (128, 4, 2), (16, 2, 1), 0), reinterpret_tensor(buf213, (128, 2, 8), (16, 1, 2), 0), out=buf214)
            buf216 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_293, q_4, m_t_9], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf215, (128, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf213, (128, 2, 8), (16, 1, 2), 0), out=buf216)
            del buf213
            buf217 = reinterpret_tensor(buf32, (16, 8), (8, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [p_4, amax_12, q_4, amin_16, sub_46, lt_10, amax_13, amin_17, sub_47, lt_11, gap_5, any_9], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16.run(buf214, buf216, buf217, 128, 8, stream=raw_stream0)
            buf222 = buf161; del buf161  # reuse
            buf283 = empty_strided_cuda((16, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_314, roll_10, p_edge_5, expand_13, getitem_315, roll_11, q_edge_5, expand_14, edges_5, getitem_316, neg_45, axes_11, getitem_317, getitem_443, roll_14, p_edge_7, expand_18, getitem_444, roll_15, q_edge_7, expand_19, edges_7, getitem_445, neg_57, axes_15, getitem_446], Original ATen: [aten.view, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_9.run(buf47, buf100, buf65, buf222, buf283, 6144, stream=raw_stream0)
            buf223 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [getitem_314, p_5], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_10.run(buf47, buf223, 3072, stream=raw_stream0)
            del buf47
            buf224 = buf165; del buf165  # reuse
            # Topologically Sorted Source Nodes: [getitem_314, p_5, m_t_10], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf223, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf222, (384, 2, 8), (16, 1, 2), 0), out=buf224)
            buf225 = buf223; del buf223  # reuse
            buf286 = buf162; del buf162  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_315, q_5, getitem_444, q_7], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_11.run(buf100, buf225, buf286, 3072, stream=raw_stream0)
            del buf100
            buf226 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_315, q_5, m_t_11], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf225, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf222, (384, 2, 8), (16, 1, 2), 0), out=buf226)
            del buf222
            buf227 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [p_5, amax_16, q_5, amin_22, sub_54, lt_13, amax_17, amin_23, sub_55, lt_14, gap_6, any_11], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12.run(buf224, buf226, buf227, 384, 8, stream=raw_stream0)
            buf219 = buf206; del buf206  # reuse
            buf231 = buf219; del buf219  # reuse
            buf237 = buf231; del buf231  # reuse
            buf243 = buf237; del buf237  # reuse
            buf249 = buf243; del buf243  # reuse
            buf255 = buf249; del buf249  # reuse
            buf261 = buf255; del buf255  # reuse
            buf267 = buf261; del buf261  # reuse
            buf269 = buf149; del buf149  # reuse
            buf270 = buf147; del buf147  # reuse
            buf271 = buf270; del buf270  # reuse
            buf268 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [ticks_2, ticks_3, and__554, invert_352, and__555, and__526, invert_334, and__527, and__504, invert_320, and__505, and__482, invert_306, and__483, and__460, invert_292, and__461, and__438, invert_278, and__439, and__416, invert_264, and__417, and__394, invert_250, and__395, invert_238, and__376, and__377, invert_239, and__378, inside_2, reentry_2, getitem_320, invalid_16, invert_243, and__384, invert_244, or__89, working_16, crossing_2, getitem_324, hit_16, or__90, failed_17, invert_251, and__396, getitem_328, le_24, live_17, and__387, getitem_325, invert_245, leaving_16, invert_248, and__391, and__392, invert_249, and__393, entry_16, invert_252, and__398, invert_240, and__380, and__381, invert_241, and__382, getitem_322, invert_242, departing_update_16, invert_235, touching_2, getitem_326, invert_246, and__389, or__91, invert_247, and__390, departing_16, and__399, invert_253, and__400, getitem_330, invalid_17, invert_257, and__406, invert_258, or__94, working_17, getitem_334, hit_17, or__95, failed_18, invert_265, and__418, getitem_338, le_25, live_18, and__409, getitem_335, invert_259, leaving_17, invert_262, and__413, and__414, invert_263, and__415, entry_17, invert_266, and__420, invert_254, and__402, and__403, invert_255, and__404, getitem_332, invert_256, departing_update_17, getitem_336, invert_260, and__411, or__96, invert_261, and__412, departing_17, and__421, invert_267, and__422, getitem_340, invalid_18, invert_271, and__428, invert_272, or__99, working_18, getitem_344, hit_18, or__100, failed_19, invert_279, and__440, getitem_348, le_26, live_19, and__431, getitem_345, invert_273, leaving_18, invert_276, and__435, and__436, invert_277, and__437, entry_18, invert_280, and__442, invert_268, and__424, and__425, invert_269, and__426, getitem_342, invert_270, departing_update_18, getitem_346, invert_274, and__433, or__101, invert_275, and__434, departing_18, and__443, invert_281, and__444, getitem_350, invalid_19, invert_285, and__450, invert_286, or__104, working_19, getitem_354, hit_19, or__105, failed_20, invert_293, and__462, getitem_358, le_27, live_20, and__453, getitem_355, invert_287, leaving_19, invert_290, and__457, and__458, invert_291, and__459, entry_19, invert_294, and__464, invert_282, and__446, and__447, invert_283, and__448, getitem_352, invert_284, departing_update_19, getitem_356, invert_288, and__455, or__106, invert_289, and__456, departing_19, and__465, invert_295, and__466, getitem_360, invalid_20, invert_299, and__472, invert_300, or__109, working_20, getitem_364, hit_20, or__110, failed_21, invert_307, and__484, getitem_368, le_28, live_21, and__475, getitem_365, invert_301, leaving_20, invert_304, and__479, and__480, invert_305, and__481, entry_20, invert_308, and__486, invert_296, and__468, and__469, invert_297, and__470, getitem_362, invert_298, departing_update_20, getitem_366, invert_302, and__477, or__111, invert_303, and__478, departing_20, and__487, invert_309, and__488, getitem_370, invalid_21, invert_313, and__494, invert_314, or__114, working_21, getitem_374, hit_21, or__115, failed_22, invert_321, and__506, getitem_378, le_29, live_22, and__497, getitem_375, invert_315, leaving_21, invert_318, and__501, and__502, invert_319, and__503, entry_21, invert_322, and__508, invert_310, and__490, and__491, invert_311, and__492, getitem_372, invert_312, departing_update_21, getitem_376, invert_316, and__499, or__116, invert_317, and__500, departing_21, and__509, invert_323, and__510, getitem_380, invalid_22, invert_327, and__516, invert_328, or__119, working_22, getitem_384, hit_22, or__120, failed_23, invert_335, and__528, getitem_388, le_30, live_23, and__519, getitem_385, invert_329, leaving_22, invert_332, and__523, and__524, invert_333, and__525, entry_22, invert_336, and__530, invert_324, and__512, and__513, invert_325, and__514, getitem_382, invert_326, departing_update_22, getitem_386, invert_330, and__521, or__121, invert_331, and__522, departing_22, and__531, invert_337, and__532, getitem_390, invalid_23, invert_341, and__538, invert_342, or__124, working_23, getitem_394, hit_23, or__125, failed_24, invert_353, and__556, getitem_447, le_33, live_24, and__541, getitem_395, invert_343, leaving_23, invert_346, and__545, and__546, invert_347, and__547, entry_23, invert_338, and__534, and__535, invert_339, and__536, getitem_392, invert_340, departing_update_23, getitem_396, invert_344, and__543, or__126, invert_345, and__544, departing_23], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22.run(buf267, buf271, buf207, buf208, buf210, buf212, buf55, buf217, buf50, buf227, arg5_1, buf12, buf13, buf4, buf269, buf268, 16, stream=raw_stream0)
            del buf207
            del buf212
            del buf227
            buf272 = reinterpret_tensor(buf50, (16, 8), (8, 1), 0); del buf50  # reuse
            buf273 = buf272; del buf272  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_425, amin_26, sub_63, gt_4, getitem_427, amin_27, getitem_428, le_31, front_9, getitem_429, getitem_430, sub_64, lt_17, front_10, getitem_431, amin_28, getitem_432, neg_55, sub_65, ge_3, getitem_433, amax_20, getitem_434, add_46, le_32, and__549, front_11], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_13.run(buf273, buf64, buf65, arg2_1, arg3_1, arg4_1, 128, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del buf64
            buf274 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_12, p_edge_6, getitem_422, roll_13, q_edge_6, expand_16, edges_6, getitem_423, neg_54, axes_12, getitem_424], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_14.run(buf65, buf11, buf274, 2048, stream=raw_stream0)
            buf275 = buf216; del buf216  # reuse
            # Topologically Sorted Source Nodes: [p_6, m_t_12], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf65, (128, 4, 2), (16, 2, 1), 0), reinterpret_tensor(buf274, (128, 2, 8), (16, 1, 2), 0), out=buf275)
            buf276 = buf215; del buf215  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_422, q_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_15.run(buf11, buf276, 1024, stream=raw_stream0)
            del buf11
            buf277 = buf214; del buf214  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_422, q_6, m_t_13], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf276, (128, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf274, (128, 2, 8), (16, 1, 2), 0), out=buf277)
            del buf274
            del buf276
            buf278 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [p_6, amax_18, q_6, amin_24, sub_61, lt_15, amax_19, amin_25, sub_62, lt_16, gap_7, any_13], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_16.run(buf275, buf277, buf278, 128, 8, stream=raw_stream0)
            del buf275
            del buf277
            buf284 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [getitem_443, p_7], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_10.run(buf65, buf284, 3072, stream=raw_stream0)
            del buf65
            del buf66
            buf285 = buf226; del buf226  # reuse
            # Topologically Sorted Source Nodes: [getitem_443, p_7, m_t_14], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf284, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf283, (384, 2, 8), (16, 1, 2), 0), out=buf285)
            del buf284
            buf287 = buf224; del buf224  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_444, q_7, m_t_15], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf286, (384, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf283, (384, 2, 8), (16, 1, 2), 0), out=buf287)
            del buf283
            del buf286
            buf288 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [p_7, amax_22, q_7, amin_30, sub_69, lt_18, amax_23, amin_31, sub_70, lt_19, gap_8, any_15], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_12.run(buf285, buf287, buf288, 384, 8, stream=raw_stream0)
            del buf285
            del buf287
            buf280 = buf267; del buf267  # reuse
            buf292 = buf280; del buf280  # reuse
            buf298 = buf292; del buf292  # reuse
            buf304 = buf298; del buf298  # reuse
            buf310 = buf304; del buf304  # reuse
            buf316 = buf310; del buf310  # reuse
            buf322 = buf316; del buf316  # reuse
            buf329 = buf210; del buf210  # reuse
            buf328 = buf208; del buf208  # reuse
            buf330 = buf329; del buf329  # reuse
            buf331 = buf322; del buf322  # reuse
            # Topologically Sorted Source Nodes: [ticks_3, and__708, invert_450, and__709, and__686, invert_436, and__687, and__664, invert_422, and__665, and__642, invert_408, and__643, and__620, invert_394, and__621, and__598, invert_380, and__599, and__576, invert_366, and__577, invert_354, and__558, and__559, invert_355, and__560, inside_3, reentry_3, getitem_449, invalid_24, invert_359, and__566, invert_360, or__132, working_24, crossing_3, getitem_453, hit_24, or__133, failed_25, invert_367, and__578, getitem_457, le_34, live_25, and__569, getitem_454, invert_361, leaving_24, invert_364, and__573, and__574, invert_365, and__575, entry_24, invert_368, and__580, invert_356, and__562, and__563, invert_357, and__564, getitem_451, invert_358, departing_update_24, invert_351, touching_3, getitem_455, invert_362, and__571, or__134, invert_363, and__572, departing_24, and__581, invert_369, and__582, getitem_459, invalid_25, invert_373, and__588, invert_374, or__137, working_25, getitem_463, hit_25, or__138, failed_26, invert_381, and__600, getitem_467, le_35, live_26, and__591, getitem_464, invert_375, leaving_25, invert_378, and__595, and__596, invert_379, and__597, entry_25, invert_382, and__602, invert_370, and__584, and__585, invert_371, and__586, getitem_461, invert_372, departing_update_25, getitem_465, invert_376, and__593, or__139, invert_377, and__594, departing_25, and__603, invert_383, and__604, getitem_469, invalid_26, invert_387, and__610, invert_388, or__142, working_26, getitem_473, hit_26, or__143, failed_27, invert_395, and__622, getitem_477, le_36, live_27, and__613, getitem_474, invert_389, leaving_26, invert_392, and__617, and__618, invert_393, and__619, entry_26, invert_396, and__624, invert_384, and__606, and__607, invert_385, and__608, getitem_471, invert_386, departing_update_26, getitem_475, invert_390, and__615, or__144, invert_391, and__616, departing_26, and__625, invert_397, and__626, getitem_479, invalid_27, invert_401, and__632, invert_402, or__147, working_27, getitem_483, hit_27, or__148, failed_28, invert_409, and__644, getitem_487, le_37, live_28, and__635, getitem_484, invert_403, leaving_27, invert_406, and__639, and__640, invert_407, and__641, entry_27, invert_410, and__646, invert_398, and__628, and__629, invert_399, and__630, getitem_481, invert_400, departing_update_27, getitem_485, invert_404, and__637, or__149, invert_405, and__638, departing_27, and__647, invert_411, and__648, getitem_489, invalid_28, invert_415, and__654, invert_416, or__152, working_28, getitem_493, hit_28, or__153, failed_29, invert_423, and__666, getitem_497, le_38, live_29, and__657, getitem_494, invert_417, leaving_28, invert_420, and__661, and__662, invert_421, and__663, entry_28, invert_424, and__668, invert_412, and__650, and__651, invert_413, and__652, getitem_491, invert_414, departing_update_28, getitem_495, invert_418, and__659, or__154, invert_419, and__660, departing_28, and__669, invert_425, and__670, getitem_499, invalid_29, invert_429, and__676, invert_430, or__157, working_29, getitem_503, hit_29, or__158, failed_30, invert_437, and__688, getitem_507, le_39, live_30, and__679, getitem_504, invert_431, leaving_29, invert_434, and__683, and__684, invert_435, and__685, entry_29, invert_438, and__690, invert_426, and__672, and__673, invert_427, and__674, getitem_501, invert_428, departing_update_29, getitem_505, invert_432, and__681, or__159, invert_433, and__682, departing_29, and__691, invert_439, and__692, getitem_509, invalid_30, invert_443, and__698, invert_444, or__162, working_30, getitem_513, hit_30, or__163, failed_31, invert_451, and__710, getitem_517, le_40, live_31, and__701, getitem_514, invert_445, leaving_30, invert_448, and__705, and__706, invert_449, and__707, entry_30, and__723, getitem_524, invert_459, leaving_31, invert_462, and__727, invert_457, and__720, invert_440, and__694, and__695, invert_441, and__696, getitem_511, invert_442, departing_update_30, getitem_515, invert_446, and__703, or__164, invert_447, and__704, departing_30, invert_458, or__167, working_31, and__728, getitem_523, hit_31, invert_463, and__729, entry_31, invert_465, or__173, entry_32, invert_454, and__716, and__717, invert_455, and__718, getitem_521, invert_456, departing_update_31, getitem_525, invert_460, and__725, or__169, invert_461, and__726, departing_31, invert_464, or__172, departing_32, invert_452, and__712, and__713, invert_453, and__714, getitem_519, invalid_31, or__168, failed_32], Original ATen: [aten.arange, aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23.run(buf331, buf330, buf268, buf269, buf271, buf273, buf73, buf278, buf68, buf288, arg5_1, buf12, buf13, buf4, buf328, 16, stream=raw_stream0)
            del arg5_1
            del buf12
            del buf268
            del buf269
            del buf271
            del buf273
            del buf278
            del buf288
            del buf4
            del buf68
            del buf73
        return (buf328, buf330, buf331, buf13, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    _shared_storage_7 = rand_strided((56,), (1,), device='cuda:0', dtype=torch.int64)
    arg0_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((16, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((16, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg6_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg7_1 = torch.as_strided(_shared_storage_7, (28, ), (1, ))
    arg8_1 = torch.as_strided(_shared_storage_7, (28, ), (1, ))
    arg9_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg10_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.bool)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
