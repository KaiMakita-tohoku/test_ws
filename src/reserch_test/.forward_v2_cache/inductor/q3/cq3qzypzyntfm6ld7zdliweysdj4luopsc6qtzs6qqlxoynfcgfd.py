# AOT ID: ['24_inference']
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qo/cqolitcu7u422dvurvvjmappbusfnq2gxye53ry5uetcxitj2agf.py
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
#   reshape_4 => view_48
#   reshape_5 => view_49
#   reshape_6 => view_92
#   reshape_7 => view_93
#   reshape_8 => view_136
#   reshape_9 => view_137
#   stack_12 => cat_12, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   stack_14 => cat_14, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68
#   stack_19 => cat_23, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111, unsqueeze_112, unsqueeze_113
#   stack_21 => cat_25, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, unsqueeze_130
#   stack_26 => cat_34, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175
#   stack_28 => cat_36, unsqueeze_185, unsqueeze_186, unsqueeze_187, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191, unsqueeze_192
#   stack_33 => cat_45, unsqueeze_230, unsqueeze_231, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, unsqueeze_236, unsqueeze_237
#   stack_35 => cat_47, unsqueeze_247, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253, unsqueeze_254
#   unbind_10 => unbind_10
#   unbind_12 => unbind_12
#   unbind_14 => unbind_14
#   unbind_16 => unbind_16
#   unbind_18 => unbind_18
#   unbind_4 => unbind_4
#   unbind_6 => unbind_6
#   unbind_8 => unbind_8
# Graph fragment:
#   %arg7_1 : Tensor "f64[2][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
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
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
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
#   %unbind_8 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_22 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_16,), kwargs = {})
#   %unsqueeze_106 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_22, 0), kwargs = {})
#   %neg_23 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_17,), kwargs = {})
#   %unsqueeze_107 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_23, 0), kwargs = {})
#   %unsqueeze_108 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_16, 0), kwargs = {})
#   %neg_24 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_17,), kwargs = {})
#   %unsqueeze_109 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_24, 0), kwargs = {})
#   %unsqueeze_110 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_16, 0), kwargs = {})
#   %unsqueeze_111 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_17, 0), kwargs = {})
#   %neg_25 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_16,), kwargs = {})
#   %unsqueeze_112 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_25, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_17, 0), kwargs = {})
#   %cat_23 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_106, %unsqueeze_107, %unsqueeze_108, %unsqueeze_109, %unsqueeze_110, %unsqueeze_111, %unsqueeze_112, %unsqueeze_113],), kwargs = {})
#   %view_48 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_23, [4, 2]), kwargs = {})
#   %div_10 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_48, 2), kwargs = {})
#   %unbind_10 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_26 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_20,), kwargs = {})
#   %unsqueeze_123 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_26, 0), kwargs = {})
#   %neg_27 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_21,), kwargs = {})
#   %unsqueeze_124 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_27, 0), kwargs = {})
#   %unsqueeze_125 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_20, 0), kwargs = {})
#   %neg_28 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_21,), kwargs = {})
#   %unsqueeze_126 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_28, 0), kwargs = {})
#   %unsqueeze_127 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_20, 0), kwargs = {})
#   %unsqueeze_128 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_21, 0), kwargs = {})
#   %neg_29 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_20,), kwargs = {})
#   %unsqueeze_129 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_29, 0), kwargs = {})
#   %unsqueeze_130 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_21, 0), kwargs = {})
#   %cat_25 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_123, %unsqueeze_124, %unsqueeze_125, %unsqueeze_126, %unsqueeze_127, %unsqueeze_128, %unsqueeze_129, %unsqueeze_130],), kwargs = {})
#   %view_49 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_25, [4, 2]), kwargs = {})
#   %div_11 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_49, 2), kwargs = {})
#   %unbind_12 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_34 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_24,), kwargs = {})
#   %unsqueeze_168 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_34, 0), kwargs = {})
#   %neg_35 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_25,), kwargs = {})
#   %unsqueeze_169 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_35, 0), kwargs = {})
#   %unsqueeze_170 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_24, 0), kwargs = {})
#   %neg_36 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_25,), kwargs = {})
#   %unsqueeze_171 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_36, 0), kwargs = {})
#   %unsqueeze_172 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_24, 0), kwargs = {})
#   %unsqueeze_173 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_25, 0), kwargs = {})
#   %neg_37 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_24,), kwargs = {})
#   %unsqueeze_174 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_37, 0), kwargs = {})
#   %unsqueeze_175 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_25, 0), kwargs = {})
#   %cat_34 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_168, %unsqueeze_169, %unsqueeze_170, %unsqueeze_171, %unsqueeze_172, %unsqueeze_173, %unsqueeze_174, %unsqueeze_175],), kwargs = {})
#   %view_92 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_34, [4, 2]), kwargs = {})
#   %div_14 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_92, 2), kwargs = {})
#   %unbind_14 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_38 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_185 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_38, 0), kwargs = {})
#   %neg_39 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_186 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_39, 0), kwargs = {})
#   %unsqueeze_187 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %neg_40 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_29,), kwargs = {})
#   %unsqueeze_188 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_40, 0), kwargs = {})
#   %unsqueeze_189 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_28, 0), kwargs = {})
#   %unsqueeze_190 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %neg_41 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_28,), kwargs = {})
#   %unsqueeze_191 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_41, 0), kwargs = {})
#   %unsqueeze_192 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_29, 0), kwargs = {})
#   %cat_36 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_185, %unsqueeze_186, %unsqueeze_187, %unsqueeze_188, %unsqueeze_189, %unsqueeze_190, %unsqueeze_191, %unsqueeze_192],), kwargs = {})
#   %view_93 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_36, [4, 2]), kwargs = {})
#   %div_15 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_93, 2), kwargs = {})
#   %unbind_16 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_46 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_230 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_46, 0), kwargs = {})
#   %neg_47 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_231 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_47, 0), kwargs = {})
#   %unsqueeze_232 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %neg_48 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_33,), kwargs = {})
#   %unsqueeze_233 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_48, 0), kwargs = {})
#   %unsqueeze_234 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_32, 0), kwargs = {})
#   %unsqueeze_235 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %neg_49 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_32,), kwargs = {})
#   %unsqueeze_236 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_49, 0), kwargs = {})
#   %unsqueeze_237 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_33, 0), kwargs = {})
#   %cat_45 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_230, %unsqueeze_231, %unsqueeze_232, %unsqueeze_233, %unsqueeze_234, %unsqueeze_235, %unsqueeze_236, %unsqueeze_237],), kwargs = {})
#   %view_136 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_45, [4, 2]), kwargs = {})
#   %div_18 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_136, 2), kwargs = {})
#   %unbind_18 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
#   %neg_50 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_36,), kwargs = {})
#   %unsqueeze_247 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_50, 0), kwargs = {})
#   %neg_51 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_37,), kwargs = {})
#   %unsqueeze_248 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_51, 0), kwargs = {})
#   %unsqueeze_249 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_36, 0), kwargs = {})
#   %neg_52 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_37,), kwargs = {})
#   %unsqueeze_250 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_52, 0), kwargs = {})
#   %unsqueeze_251 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_36, 0), kwargs = {})
#   %unsqueeze_252 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_37, 0), kwargs = {})
#   %neg_53 : Tensor "f64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_36,), kwargs = {})
#   %unsqueeze_253 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_53, 0), kwargs = {})
#   %unsqueeze_254 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_37, 0), kwargs = {})
#   %cat_47 : Tensor "f64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_247, %unsqueeze_248, %unsqueeze_249, %unsqueeze_250, %unsqueeze_251, %unsqueeze_252, %unsqueeze_253, %unsqueeze_254],), kwargs = {})
#   %view_137 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_47, [4, 2]), kwargs = {})
#   %div_19 : Tensor "f64[4, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_137, 2), kwargs = {})
#   return %div_6,%div_7,%div_10,%div_11,%div_14,%div_15,%div_18,%div_19
triton_poi_fused_div_neg_stack_unbind_view_0 = async_compile.triton('triton_poi_fused_div_neg_stack_unbind_view_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_div_neg_stack_unbind_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_neg_stack_unbind_view_0(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fc/cfciek6nmb7cn265ftirjnmvhucqrilscordqjlct6f6ifwreh36.py
# Topologically Sorted Source Nodes: [half, delta, mul_1, sum_1, neg, square, sum_2, clamp_min_1, truediv_1, alpha, getitem, mul_2, add_2, distance, add_3, new_full, hypot, add_4, near, and_, norm, sub, add, remainder, dy, abs_1, mul, add_1, truediv, ceil, count, gt, overflow, and__4, invert_4, and__5, invert_5, and__6, getitem_58, le_3, live], Original ATen: [aten.div, aten.sub, aten.mul, aten.sum, aten.neg, aten.pow, aten.clamp_min, aten.clamp, aten.unsqueeze, aten.add, aten.linalg_vector_norm, aten.new_full, aten.hypot, aten.le, aten.bitwise_and, aten.remainder, aten.abs, aten.ceil, aten.gt, aten.bitwise_not, aten.select]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   add => add
#   add_1 => add_1
#   add_2 => add_2
#   add_3 => add_3
#   add_4 => add_4
#   alpha => clamp_max, clamp_min_2
#   and_ => bitwise_and
#   and__4 => bitwise_and_6
#   and__5 => bitwise_and_7
#   and__6 => bitwise_and_8
#   ceil => ceil
#   clamp_min_1 => clamp_min_1
#   count => clamp_min
#   delta => sub_2
#   distance => pow_4, pow_5, sum_4
#   dy => sub_1
#   getitem => unsqueeze
#   getitem_58 => select_12
#   gt => gt
#   half => div_2
#   hypot => hypot
#   invert_4 => bitwise_not_4
#   invert_5 => full_default_8
#   le_3 => le_3
#   live => bitwise_and_9
#   mul => mul
#   mul_1 => mul_1
#   mul_2 => mul_2
#   near => le
#   neg => neg
#   new_full => full_default
#   norm => pow_1, pow_2, sum_1
#   overflow => bitwise_and_1
#   remainder => remainder
#   square => pow_3
#   sub => sub
#   sum_1 => sum_2
#   sum_2 => sum_3
#   truediv => div
#   truediv_1 => div_1
# Graph fragment:
#   %arg3_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg2_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg5_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=le]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %arg6_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %sub_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_2), kwargs = {})
#   %sum_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_1, [-1]), kwargs = {})
#   %neg : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_2,), kwargs = {})
#   %pow_3 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_2, 2), kwargs = {})
#   %sum_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_3, [-1]), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_3, 1e-30), kwargs = {})
#   %div_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg, %clamp_min_1), kwargs = {})
#   %clamp_min_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_1, 0), kwargs = {})
#   %clamp_max : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max, 1), kwargs = {})
#   %mul_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze, %sub_2), kwargs = {})
#   %add_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, %mul_2), kwargs = {})
#   %pow_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_2, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_4, [1]), kwargs = {})
#   %pow_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 0.5), kwargs = {})
#   %add_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %full_default : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %hypot : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.hypot.default](args = (%add_3, %full_default), kwargs = {})
#   %add_4 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%hypot, 0.0282842712474619), kwargs = {})
#   %le : Tensor "b8[1024][1]cuda:0"[num_users=35] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_5, %add_4), kwargs = {})
#   %bitwise_and : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %pow_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_2, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [1]), kwargs = {})
#   %pow_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_1, 0.5), kwargs = {})
#   %sub : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[1024][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %abs_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%abs_1, 0.0282842712474619), kwargs = {})
#   %add_1 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%pow_2, %mul), kwargs = {})
#   %div : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, 0.002), kwargs = {})
#   %ceil : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%div,), kwargs = {})
#   %clamp_min : Tensor "f64[1024][1]cuda:0"[num_users=42] = call_function[target=torch.ops.aten.clamp_min.default](args = (%ceil, 1), kwargs = {})
#   %gt : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%clamp_min, 32), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1024][1]cuda:0"[num_users=33] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %gt), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_4 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %bitwise_not_4), kwargs = {})
#   %full_default_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %bitwise_and_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %full_default_8), kwargs = {})
#   %select_12 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 0), kwargs = {})
#   %le_3 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_12, %clamp_min), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %le_3), kwargs = {})
#   return %le,%clamp_min,%bitwise_and_1,%bitwise_and_9
triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1 = async_compile.triton('triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*i1', 'out_ptr1': '*fp64', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 48128}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x0), xmask)
    tmp39 = tl.load(in_ptr3 + (x0), xmask)
    tmp40 = tl.load(in_ptr4 + (x0), xmask)
    tmp62 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp2 = tmp1 - tmp0
    tmp3 = tmp0 * tmp2
    tmp6 = tmp5 - tmp4
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = -tmp8
    tmp10 = tmp2 * tmp2
    tmp11 = tmp6 * tmp6
    tmp12 = tmp10 + tmp11
    tmp13 = tl.full([1], 1e-30, tl.float64)
    tmp14 = tl.maximum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = (tmp9 / tmp14)
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.maximum(tmp15, tmp16, tl.PropagateNan.ALL)
    tmp18 = tl.full([1], 1.0, tl.float64)
    tmp19 = tl.minimum(tmp17, tmp18, tl.PropagateNan.ALL)
    tmp20 = tmp19 * tmp2
    tmp21 = tmp0 + tmp20
    tmp22 = tmp21 * tmp21
    tmp23 = tmp19 * tmp6
    tmp24 = tmp4 + tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = libdevice.sqrt(tmp26)
    tmp29 = tl.full([1], 0.5, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full([1], 0.005, tl.float64)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.full([1], 0.04, tl.float64)
    tmp34 = libdevice.hypot(tmp32, tmp33)
    tmp35 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp36 = tmp34 + tmp35
    tmp37 = tmp27 <= tmp36
    tmp38 = libdevice.sqrt(tmp12)
    tmp41 = tmp39 - tmp40
    tmp42 = tl.full([1], 3.141592653589793, tl.float64)
    tmp43 = tmp41 + tmp42
    tmp44 = tl.full([1], 6.283185307179586, tl.float64)
    tmp45 = (tmp43 % tmp44)
    tmp46 = tl.full([1], 0, tl.int32)
    tmp47 = tmp45 != tmp46
    tmp48 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp49 = (libdevice.signbit(tmp44) != 0) if (tmp44).dtype is tl.float32 or (tmp44).dtype is tl.float64 else tmp44 < 0
    tmp50 = tmp48 != tmp49
    tmp51 = tmp47 & tmp50
    tmp52 = tmp45 + tmp44
    tmp53 = tl.where(tmp51, tmp52, tmp45)
    tmp54 = tmp53 - tmp42
    tmp55 = tl_math.abs(tmp54)
    tmp56 = tmp55 * tmp35
    tmp57 = tmp38 + tmp56
    tmp58 = tl.full([1], 500.0, tl.float64)
    tmp59 = tmp57 * tmp58
    tmp60 = libdevice.ceil(tmp59)
    tmp61 = tl.maximum(tmp60, tmp18, tl.PropagateNan.ALL)
    tmp63 = tmp62 & tmp37
    tmp64 = tl.full([1], 32.0, tl.float64)
    tmp65 = tmp61 > tmp64
    tmp66 = tmp63 & tmp65
    tmp67 = tmp66 == 0
    tmp68 = tmp63 & tmp67
    tmp69 = tl.full([1], True, tl.int1)
    tmp70 = tmp68 & tmp69
    tmp73 = tmp72.to(tl.float64)
    tmp74 = tmp73 <= tmp61
    tmp75 = tmp70 & tmp74
    tl.store(out_ptr0 + (x0), tmp37, xmask)
    tl.store(out_ptr1 + (x0), tmp61, xmask)
    tl.store(out_ptr2 + (x0), tmp66, xmask)
    tl.store(out_ptr3 + (x0), tmp75, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ig/cigwdh2b4scgndnpu5tcz2qgpml4oozwzbrdju5rtn5qxz77upm6.py
# Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add]
# Source node to ATen node mapping:
#   add_5 => add_5
#   add_6 => add_6
#   half => div_2
#   high => cat_7
#   low => cat_3
#   neg_3 => neg_3
#   neg_5 => neg_5
#   neg_6 => neg_6
#   stack => cat, full_default_2, unsqueeze_2
#   stack_1 => cat_1, full_default_3, unsqueeze_4
#   stack_2 => cat_2, full_default_4, unsqueeze_6
#   stack_4 => cat_4, unsqueeze_7, unsqueeze_8
#   stack_5 => cat_5, unsqueeze_10, unsqueeze_9
#   stack_6 => cat_6, full_default_5, unsqueeze_12
#   sub_3 => sub_3
#   sub_5 => sub_5
#   tip => full_2
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   return %cat_3,%cat_7
triton_poi_fused_add_div_neg_new_full_stack_sub_2 = async_compile.triton('triton_poi_fused_add_div_neg_new_full_stack_sub_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_neg_new_full_stack_sub_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 204800}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_neg_new_full_stack_sub_2(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 6)
    x1 = xindex // 6
    x2 = xindex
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
    tl.store(out_ptr0 + (x2), tmp90, xmask)
    tl.store(out_ptr1 + (x2), tmp119, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/np/cnp5t72ipwoojszk27vh2gdv4advrjp5xyor5pzzrs6zjxnahdvb.py
# Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_5, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_7, delta, sub, add, remainder, dy, getitem_16, getitem_17, sub_11, getitem_12, truediv_5, previous, mul_6, add_12, getitem_20, c, mul_7, s, mul_8, sub_12, stack_13, mul_9, mul_10, add_13, getitem_13, getitem_14, getitem_15, mul_5, add_11, getitem_23, last, getitem_27, getitem_28, getitem_11, truediv_4, fraction, mul_12, add_16, getitem_31, c_1, mul_13, s_1, mul_14, sub_13, stack_15, mul_15, mul_16, add_17, getitem_24, getitem_25, getitem_26, mul_11, add_15, getitem_34, current, hull], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.sub, aten.add, aten.remainder, aten.unsqueeze, aten.clamp_max, aten.mul, aten.cos, aten.sin, aten.cat]
# Source node to ATen node mapping:
#   add => add
#   add_11 => add_11
#   add_12 => add_12
#   add_13 => add_13
#   add_15 => add_15
#   add_16 => add_16
#   add_17 => add_17
#   c => cos_1
#   c_1 => cos_2
#   current => add_18
#   delta => sub_2
#   dy => sub_1
#   fraction => clamp_max_1
#   getitem_11 => unsqueeze_37
#   getitem_12 => unsqueeze_38
#   getitem_13 => unsqueeze_39
#   getitem_14 => unsqueeze_40
#   getitem_15 => unsqueeze_41
#   getitem_16 => unsqueeze_42
#   getitem_17 => unsqueeze_43
#   getitem_20 => unsqueeze_52
#   getitem_23 => unsqueeze_55
#   getitem_24 => unsqueeze_56
#   getitem_25 => unsqueeze_57
#   getitem_26 => unsqueeze_58
#   getitem_27 => unsqueeze_59
#   getitem_28 => unsqueeze_60
#   getitem_31 => unsqueeze_69
#   getitem_34 => unsqueeze_72
#   hull => cat_18
#   last => add_14
#   local => div_6
#   local_1 => div_7
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_5 => mul_5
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
#   previous => clamp_max_2
#   remainder => remainder
#   reshape_2 => view_4
#   reshape_3 => view_5
#   s => sin
#   s_1 => sin_1
#   stack_12 => cat_12, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51
#   stack_13 => cat_13, unsqueeze_53, unsqueeze_54
#   stack_14 => cat_14, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68
#   stack_15 => cat_15, unsqueeze_70, unsqueeze_71
#   sub => sub
#   sub_11 => sub_11
#   sub_12 => sub_12
#   sub_13 => sub_13
#   truediv_4 => div_4
#   truediv_5 => div_5
#   unbind_4 => unbind_4
#   unbind_5 => unbind_5
#   unbind_6 => unbind_6
#   unbind_7 => unbind_7
# Graph fragment:
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg6_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %div_6 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_6]
#   %cat_13 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %arg3_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg2_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %add_14 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=add_14]
#   %div_7 : Tensor "f64[4, 2][2, 1]cuda:0" = PlaceHolder[target=div_7]
#   %cat_15 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=cat_15]
#   %expand_2 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %unbind_4 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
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
#   %unbind_6 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%arg7_1, -1), kwargs = {})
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
#   %sub_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg2_1, %arg3_1), kwargs = {})
#   %sub : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[1024][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %unsqueeze_42 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %sub_11 : Tensor "i64[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg6_1, 1), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_5 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_11, %unsqueeze_38), kwargs = {})
#   %clamp_max_2 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_5, 1.0), kwargs = {})
#   %mul_6 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_43, %clamp_max_2), kwargs = {})
#   %add_12 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_42, %mul_6), kwargs = {})
#   %unsqueeze_52 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_12, 2), kwargs = {})
#   %cos_1 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_52,), kwargs = {})
#   %mul_7 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_10), kwargs = {})
#   %sin : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_52,), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem_11), kwargs = {})
#   %sub_12 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %unsqueeze_53 : Tensor "f64[1024, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_12, 3), kwargs = {})
#   %mul_9 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin, %getitem_10), kwargs = {})
#   %mul_10 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_1, %getitem_11), kwargs = {})
#   %add_13 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %unsqueeze_54 : Tensor "f64[1024, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_13, 3), kwargs = {})
#   %cat_13 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_53, %unsqueeze_54], -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_2, 2), kwargs = {})
#   %mul_5 : Tensor "f64[1024, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_40, %unsqueeze_41), kwargs = {})
#   %add_11 : Tensor "f64[1024, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_39, %mul_5), kwargs = {})
#   %unsqueeze_55 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_11, 2), kwargs = {})
#   %add_14 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_13, %unsqueeze_55), kwargs = {})
#   %unsqueeze_59 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 1), kwargs = {})
#   %unsqueeze_60 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 1), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, 1), kwargs = {})
#   %div_4 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg6_1, %unsqueeze_37), kwargs = {})
#   %clamp_max_1 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%div_4, 1.0), kwargs = {})
#   %mul_12 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_60, %clamp_max_1), kwargs = {})
#   %add_16 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_59, %mul_12), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_16, 2), kwargs = {})
#   %cos_2 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%unsqueeze_69,), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_14), kwargs = {})
#   %sin_1 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sin.default](args = (%unsqueeze_69,), kwargs = {})
#   %mul_14 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_1, %getitem_15), kwargs = {})
#   %sub_13 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[1024, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_13, 3), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sin_1, %getitem_14), kwargs = {})
#   %mul_16 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cos_2, %getitem_15), kwargs = {})
#   %add_17 : Tensor "f64[1024, 8, 4][32, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %mul_16), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[1024, 8, 4, 1][32, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_17, 3), kwargs = {})
#   %cat_15 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_70, %unsqueeze_71], -1), kwargs = {})
#   %unsqueeze_56 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %unsqueeze_57 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_2, 1), kwargs = {})
#   %unsqueeze_58 : Tensor "f64[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_max_1, 2), kwargs = {})
#   %mul_11 : Tensor "f64[1024, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_57, %unsqueeze_58), kwargs = {})
#   %add_15 : Tensor "f64[1024, 8, 2][16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_56, %mul_11), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_15, 2), kwargs = {})
#   %add_18 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_15, %unsqueeze_72), kwargs = {})
#   %cat_18 : Tensor "f64[1024, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.cat.default](args = ([%add_14, %add_18], -2), kwargs = {})
#   return %cat_13,%add_14,%buf26,%cat_15,%expand_2,%buf27
triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3 = async_compile.triton('triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 20, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4251712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x3 = xindex // 64
    x2 = ((xindex // 8) % 8)
    x1 = ((xindex // 2) % 4)
    x6 = xindex
    x4 = (xindex % 8)
    x5 = xindex // 8
    tmp81 = tl.load(in_ptr5 + (x0 + 2*x3), None, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr6 + (x0 + 2*x3), None, eviction_policy='evict_last')
    tmp84 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last')
    tmp87 = tl.load(in_ptr3 + (x3), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x3), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x3), tmp6, eviction_policy='evict_last', other=0.0)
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
    tmp23 = tl.load(in_ptr2 + (x2), tmp6, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.full([1], 1, tl.int64)
    tmp25 = tmp23 - tmp24
    tmp26 = tmp25.to(tl.float64)
    tmp27 = tl.load(in_ptr3 + (x3), tmp6, eviction_policy='evict_last', other=0.0)
    tmp28 = (tmp26 / tmp27)
    tmp29 = tl.full([1], 1.0, tl.float64)
    tmp30 = tl.minimum(tmp28, tmp29, tl.PropagateNan.ALL)
    tmp31 = tmp22 * tmp30
    tmp32 = tmp7 + tmp31
    tmp33 = libdevice.cos(tmp32)
    tmp34 = tl.load(in_ptr4 + (2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = libdevice.sin(tmp32)
    tmp37 = tl.load(in_ptr4 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp35 - tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp6, tmp39, tmp40)
    tmp42 = tmp0 >= tmp5
    tmp43 = tl.full([1], 2, tl.int64)
    tmp44 = tmp0 < tmp43
    tmp45 = tl.load(in_ptr0 + (x3), tmp42, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr1 + (x3), tmp42, eviction_policy='evict_last', other=0.0)
    tmp47 = tmp46 - tmp45
    tmp48 = tl.full([1], 3.141592653589793, tl.float64)
    tmp49 = tmp47 + tmp48
    tmp50 = tl.full([1], 6.283185307179586, tl.float64)
    tmp51 = (tmp49 % tmp50)
    tmp52 = tl.full([1], 0, tl.int32)
    tmp53 = tmp51 != tmp52
    tmp54 = (libdevice.signbit(tmp51) != 0) if (tmp51).dtype is tl.float32 or (tmp51).dtype is tl.float64 else tmp51 < 0
    tmp55 = (libdevice.signbit(tmp50) != 0) if (tmp50).dtype is tl.float32 or (tmp50).dtype is tl.float64 else tmp50 < 0
    tmp56 = tmp54 != tmp55
    tmp57 = tmp53 & tmp56
    tmp58 = tmp51 + tmp50
    tmp59 = tl.where(tmp57, tmp58, tmp51)
    tmp60 = tmp59 - tmp48
    tmp61 = tl.load(in_ptr2 + (x2), tmp42, eviction_policy='evict_last', other=0.0)
    tmp62 = tl.full([1], 1, tl.int64)
    tmp63 = tmp61 - tmp62
    tmp64 = tmp63.to(tl.float64)
    tmp65 = tl.load(in_ptr3 + (x3), tmp42, eviction_policy='evict_last', other=0.0)
    tmp66 = (tmp64 / tmp65)
    tmp67 = tl.full([1], 1.0, tl.float64)
    tmp68 = tl.minimum(tmp66, tmp67, tl.PropagateNan.ALL)
    tmp69 = tmp60 * tmp68
    tmp70 = tmp45 + tmp69
    tmp71 = libdevice.sin(tmp70)
    tmp72 = tl.load(in_ptr4 + (2*x1), tmp42, eviction_policy='evict_last', other=0.0)
    tmp73 = tmp71 * tmp72
    tmp74 = libdevice.cos(tmp70)
    tmp75 = tl.load(in_ptr4 + (1 + 2*x1), tmp42, eviction_policy='evict_last', other=0.0)
    tmp76 = tmp74 * tmp75
    tmp77 = tmp73 + tmp76
    tmp78 = tl.full(tmp77.shape, 0.0, tmp77.dtype)
    tmp79 = tl.where(tmp42, tmp77, tmp78)
    tmp80 = tl.where(tmp6, tmp41, tmp79)
    tmp83 = tmp82 - tmp81
    tmp85 = tmp84 - tmp5
    tmp86 = tmp85.to(tl.float64)
    tmp88 = (tmp86 / tmp87)
    tmp89 = tl.full([1], 1.0, tl.float64)
    tmp90 = tl.minimum(tmp88, tmp89, tl.PropagateNan.ALL)
    tmp91 = tmp83 * tmp90
    tmp92 = tmp81 + tmp91
    tmp93 = tmp80 + tmp92
    tmp94 = tmp23.to(tl.float64)
    tmp95 = (tmp94 / tmp27)
    tmp96 = tl.minimum(tmp95, tmp29, tl.PropagateNan.ALL)
    tmp97 = tmp22 * tmp96
    tmp98 = tmp7 + tmp97
    tmp99 = libdevice.cos(tmp98)
    tmp100 = tl.load(in_ptr7 + (2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp101 = tmp99 * tmp100
    tmp102 = libdevice.sin(tmp98)
    tmp103 = tl.load(in_ptr7 + (1 + 2*x1), tmp6, eviction_policy='evict_last', other=0.0)
    tmp104 = tmp102 * tmp103
    tmp105 = tmp101 - tmp104
    tmp106 = tl.full(tmp105.shape, 0.0, tmp105.dtype)
    tmp107 = tl.where(tmp6, tmp105, tmp106)
    tmp108 = tmp61.to(tl.float64)
    tmp109 = (tmp108 / tmp65)
    tmp110 = tl.minimum(tmp109, tmp67, tl.PropagateNan.ALL)
    tmp111 = tmp60 * tmp110
    tmp112 = tmp45 + tmp111
    tmp113 = libdevice.sin(tmp112)
    tmp114 = tl.load(in_ptr7 + (2*x1), tmp42, eviction_policy='evict_last', other=0.0)
    tmp115 = tmp113 * tmp114
    tmp116 = libdevice.cos(tmp112)
    tmp117 = tl.load(in_ptr7 + (1 + 2*x1), tmp42, eviction_policy='evict_last', other=0.0)
    tmp118 = tmp116 * tmp117
    tmp119 = tmp115 + tmp118
    tmp120 = tl.full(tmp119.shape, 0.0, tmp119.dtype)
    tmp121 = tl.where(tmp42, tmp119, tmp120)
    tmp122 = tl.where(tmp6, tmp107, tmp121)
    tmp123 = tmp84.to(tl.float64)
    tmp124 = (tmp123 / tmp87)
    tmp125 = tl.minimum(tmp124, tmp89, tl.PropagateNan.ALL)
    tmp126 = tmp83 * tmp125
    tmp127 = tmp81 + tmp126
    tmp128 = tmp122 + tmp127
    tl.store(in_out_ptr0 + (x6), tmp93, None)
    tl.store(out_ptr0 + (x4 + 16*x5), tmp93, None)
    tl.store(in_out_ptr1 + (x6), tmp128, None)
    tl.store(out_ptr1 + (x4 + 16*x5), tmp128, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/dv/cdv7cbfkoy4udim35nvbto726liitu6x3yiwpzhjbe23x73ut5t4.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, getitem_38, amin_2, sub_18, gt_1, getitem_40, amin_3, getitem_41, le_1, front, getitem_42, getitem_43, sub_19, lt_2, front_1, getitem_44, amin_4, getitem_45, neg_19, sub_20, ge, getitem_46, amax_2, getitem_47, add_19, le_2, and__3, front_2, stack_10], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.select, aten.amin, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.ge, aten.amax]
# Source node to ATen node mapping:
#   add_19 => add_21
#   add_7 => add_7
#   amax_2 => amax_2
#   amin_2 => amin_2
#   amin_3 => amin_3
#   amin_4 => amin_4
#   and__3 => bitwise_and_4
#   cavity_half => clamp_min_3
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
#   neg_9 => neg_9
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_18 => full_default_7
#   sub_19 => sub_19
#   sub_20 => sub_20
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %add_14 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=add_14]
#   %expand_2 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %arg2_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %bitwise_and_3 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_3]
#   %arg4_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %select_2 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_14, 3, 0), kwargs = {})
#   %amin_2 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_2, [-1]), kwargs = {})
#   %full_default_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], 0.034999999000000004), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %gt_1 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Tensor](args = (%amin_2, %full_default_7), kwargs = {})
#   %select_3 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 0), kwargs = {})
#   %amin_3 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_3, [-1]), kwargs = {})
#   %unsqueeze_77 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %le_1 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amin_3, %unsqueeze_77), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt_1, %le_1), kwargs = {})
#   %unsqueeze_78 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 1), kwargs = {})
#   %select_4 : Tensor "f64[1024, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_78, 2, 0), kwargs = {})
#   %unsqueeze_79 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select_5 : Tensor "f64[1024, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_79, 2, 0), kwargs = {})
#   %sub_19 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_5, 1e-10), kwargs = {})
#   %lt_2 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%select_4, %sub_19), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %lt_2), kwargs = {})
#   %select_6 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 1), kwargs = {})
#   %amin_4 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_6, [-1]), kwargs = {})
#   %unsqueeze_80 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %neg_19 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_80,), kwargs = {})
#   %sub_20 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_19, 1e-09), kwargs = {})
#   %ge : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%amin_4, %sub_20), kwargs = {})
#   %select_7 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_18, 3, 1), kwargs = {})
#   %amax_2 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%select_7, [-1]), kwargs = {})
#   %unsqueeze_81 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %add_21 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_81, 1e-09), kwargs = {})
#   %le_2 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amax_2, %add_21), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %le_2), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=32] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %bitwise_and_4), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   return %bitwise_and_3,%bitwise_and_5,%cat_10
triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4 = async_compile.triton('triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 155648}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x1 = xindex // 8
    x0 = (xindex % 8)
    tmp0 = tl.load(in_ptr0 + (8*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (8*x2), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), None, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (1 + 8*x2), None, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + 8*x2), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (5 + 8*x2), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr1 + (7 + 8*x2), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last')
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
    tmp46 = (x0).to(tl.int32)
    tmp47 = tl.full([1], 0, tl.int64)
    tmp48 = tmp46 >= tmp47
    tmp49 = (x0).to(tl.int64)
    tmp50 = (tmp49).to(tl.int64)
    tmp51 = tl.full([1], 1, tl.int64)
    tmp52 = tmp50 < tmp51
    tmp53 = tl.full([1], 0, tl.int64)
    tmp54 = tmp53 >= tmp53
    tmp55 = tl.full([1], 1, tl.int64)
    tmp56 = tmp53 < tmp55
    tmp57 = tmp56 & tmp52
    tmp58 = tl.full([1], -0.035, tl.float64)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp57, tmp58, tmp59)
    tmp61 = tmp53 >= tmp55
    tmp62 = tl.full([1], 2, tl.int64)
    tmp63 = tmp53 < tmp62
    tmp64 = tmp61 & tmp52
    tmp65 = tl.load(in_ptr4 + (x1), tmp64, eviction_policy='evict_last', other=0.0)
    tmp66 = tl.full([1], 0.5, tl.float64)
    tmp67 = tmp65 * tmp66
    tmp68 = tl.full([1], 1e-09, tl.float64)
    tmp69 = tl.maximum(tmp67, tmp68, tl.PropagateNan.ALL)
    tmp70 = -tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp64, tmp70, tmp71)
    tmp73 = tl.where(tmp56, tmp60, tmp72)
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp52, tmp73, tmp74)
    tmp76 = tmp50 >= tmp51
    tmp77 = tl.full([1], 2, tl.int64)
    tmp78 = tmp50 < tmp77
    tmp79 = tmp76 & tmp78
    tmp80 = tl.full([1], 1, tl.int64)
    tmp81 = tl.full([1], 0, tl.int64)
    tmp82 = tmp80 >= tmp81
    tmp83 = tmp80 < tmp80
    tmp84 = tmp83 & tmp79
    tmp85 = tl.full([1], -0.035, tl.float64)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp84, tmp85, tmp86)
    tmp88 = tmp80 >= tmp80
    tmp89 = tl.full([1], 2, tl.int64)
    tmp90 = tmp80 < tmp89
    tmp91 = tmp88 & tmp79
    tmp92 = tl.load(in_ptr4 + (x1), tmp91, eviction_policy='evict_last', other=0.0)
    tmp93 = tl.full([1], 0.5, tl.float64)
    tmp94 = tmp92 * tmp93
    tmp95 = tl.full([1], 1e-09, tl.float64)
    tmp96 = tl.maximum(tmp94, tmp95, tl.PropagateNan.ALL)
    tmp97 = -tmp96
    tmp98 = tl.full(tmp97.shape, 0.0, tmp97.dtype)
    tmp99 = tl.where(tmp91, tmp97, tmp98)
    tmp100 = tl.where(tmp83, tmp87, tmp99)
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp79, tmp100, tmp101)
    tmp103 = tmp50 >= tmp77
    tmp104 = tl.full([1], 3, tl.int64)
    tmp105 = tmp50 < tmp104
    tmp106 = tmp103 & tmp105
    tmp107 = tl.full([1], 0, tl.int64)
    tmp108 = tmp107 >= tmp107
    tmp109 = tl.full([1], 1, tl.int64)
    tmp110 = tmp107 < tmp109
    tmp111 = tmp110 & tmp106
    tmp112 = tl.full([1], -0.035, tl.float64)
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp111, tmp112, tmp113)
    tmp115 = tmp107 >= tmp109
    tmp116 = tl.full([1], 2, tl.int64)
    tmp117 = tmp107 < tmp116
    tmp118 = tmp115 & tmp106
    tmp119 = tl.load(in_ptr4 + (x1), tmp118, eviction_policy='evict_last', other=0.0)
    tmp120 = tl.full([1], 0.5, tl.float64)
    tmp121 = tmp119 * tmp120
    tmp122 = tl.full([1], 1e-09, tl.float64)
    tmp123 = tl.maximum(tmp121, tmp122, tl.PropagateNan.ALL)
    tmp124 = -tmp123
    tmp125 = tl.full(tmp124.shape, 0.0, tmp124.dtype)
    tmp126 = tl.where(tmp118, tmp124, tmp125)
    tmp127 = tl.where(tmp110, tmp114, tmp126)
    tmp128 = tl.full([1], 0.035, tl.float64)
    tmp129 = tl.full(tmp128.shape, 0.0, tmp128.dtype)
    tmp130 = tl.where(tmp111, tmp128, tmp129)
    tmp131 = tl.full(tmp123.shape, 0.0, tmp123.dtype)
    tmp132 = tl.where(tmp118, tmp123, tmp131)
    tmp133 = tl.where(tmp110, tmp130, tmp132)
    tmp134 = tmp133 - tmp127
    tmp135 = tmp127 + tmp134
    tmp136 = tl.full(tmp135.shape, 0.0, tmp135.dtype)
    tmp137 = tl.where(tmp106, tmp135, tmp136)
    tmp138 = tmp50 >= tmp104
    tmp139 = tl.full([1], 4, tl.int64)
    tmp140 = tmp50 < tmp139
    tmp141 = tmp138 & tmp140
    tmp142 = tl.full([1], 1, tl.int64)
    tmp143 = tl.full([1], 0, tl.int64)
    tmp144 = tmp142 >= tmp143
    tmp145 = tmp142 < tmp142
    tmp146 = tmp145 & tmp141
    tmp147 = tl.full([1], -0.035, tl.float64)
    tmp148 = tl.full(tmp147.shape, 0.0, tmp147.dtype)
    tmp149 = tl.where(tmp146, tmp147, tmp148)
    tmp150 = tmp142 >= tmp142
    tmp151 = tl.full([1], 2, tl.int64)
    tmp152 = tmp142 < tmp151
    tmp153 = tmp150 & tmp141
    tmp154 = tl.load(in_ptr4 + (x1), tmp153, eviction_policy='evict_last', other=0.0)
    tmp155 = tl.full([1], 0.5, tl.float64)
    tmp156 = tmp154 * tmp155
    tmp157 = tl.full([1], 1e-09, tl.float64)
    tmp158 = tl.maximum(tmp156, tmp157, tl.PropagateNan.ALL)
    tmp159 = -tmp158
    tmp160 = tl.full(tmp159.shape, 0.0, tmp159.dtype)
    tmp161 = tl.where(tmp153, tmp159, tmp160)
    tmp162 = tl.where(tmp145, tmp149, tmp161)
    tmp163 = tl.full(tmp162.shape, 0.0, tmp162.dtype)
    tmp164 = tl.where(tmp141, tmp162, tmp163)
    tmp165 = tmp50 >= tmp139
    tmp166 = tl.full([1], 5, tl.int64)
    tmp167 = tmp50 < tmp166
    tmp168 = tmp165 & tmp167
    tmp169 = tl.full([1], 0, tl.int64)
    tmp170 = tmp169 >= tmp169
    tmp171 = tl.full([1], 1, tl.int64)
    tmp172 = tmp169 < tmp171
    tmp173 = tmp172 & tmp168
    tmp174 = tl.full([1], -0.035, tl.float64)
    tmp175 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp176 = tl.where(tmp173, tmp174, tmp175)
    tmp177 = tmp169 >= tmp171
    tmp178 = tl.full([1], 2, tl.int64)
    tmp179 = tmp169 < tmp178
    tmp180 = tmp177 & tmp168
    tmp181 = tl.load(in_ptr4 + (x1), tmp180, eviction_policy='evict_last', other=0.0)
    tmp182 = tl.full([1], 0.5, tl.float64)
    tmp183 = tmp181 * tmp182
    tmp184 = tl.full([1], 1e-09, tl.float64)
    tmp185 = tl.maximum(tmp183, tmp184, tl.PropagateNan.ALL)
    tmp186 = -tmp185
    tmp187 = tl.full(tmp186.shape, 0.0, tmp186.dtype)
    tmp188 = tl.where(tmp180, tmp186, tmp187)
    tmp189 = tl.where(tmp172, tmp176, tmp188)
    tmp190 = tl.full([1], 0.035, tl.float64)
    tmp191 = tl.full(tmp190.shape, 0.0, tmp190.dtype)
    tmp192 = tl.where(tmp173, tmp190, tmp191)
    tmp193 = tl.full(tmp185.shape, 0.0, tmp185.dtype)
    tmp194 = tl.where(tmp180, tmp185, tmp193)
    tmp195 = tl.where(tmp172, tmp192, tmp194)
    tmp196 = tmp195 - tmp189
    tmp197 = tmp189 + tmp196
    tmp198 = tl.full(tmp197.shape, 0.0, tmp197.dtype)
    tmp199 = tl.where(tmp168, tmp197, tmp198)
    tmp200 = tmp50 >= tmp166
    tmp201 = tl.full([1], 6, tl.int64)
    tmp202 = tmp50 < tmp201
    tmp203 = tmp200 & tmp202
    tmp204 = tl.full([1], 1, tl.int64)
    tmp205 = tl.full([1], 0, tl.int64)
    tmp206 = tmp204 >= tmp205
    tmp207 = tmp204 < tmp204
    tmp208 = tmp207 & tmp203
    tmp209 = tl.full([1], -0.035, tl.float64)
    tmp210 = tl.full(tmp209.shape, 0.0, tmp209.dtype)
    tmp211 = tl.where(tmp208, tmp209, tmp210)
    tmp212 = tmp204 >= tmp204
    tmp213 = tl.full([1], 2, tl.int64)
    tmp214 = tmp204 < tmp213
    tmp215 = tmp212 & tmp203
    tmp216 = tl.load(in_ptr4 + (x1), tmp215, eviction_policy='evict_last', other=0.0)
    tmp217 = tl.full([1], 0.5, tl.float64)
    tmp218 = tmp216 * tmp217
    tmp219 = tl.full([1], 1e-09, tl.float64)
    tmp220 = tl.maximum(tmp218, tmp219, tl.PropagateNan.ALL)
    tmp221 = -tmp220
    tmp222 = tl.full(tmp221.shape, 0.0, tmp221.dtype)
    tmp223 = tl.where(tmp215, tmp221, tmp222)
    tmp224 = tl.where(tmp207, tmp211, tmp223)
    tmp225 = tl.full([1], 0.035, tl.float64)
    tmp226 = tl.full(tmp225.shape, 0.0, tmp225.dtype)
    tmp227 = tl.where(tmp208, tmp225, tmp226)
    tmp228 = tl.full(tmp220.shape, 0.0, tmp220.dtype)
    tmp229 = tl.where(tmp215, tmp220, tmp228)
    tmp230 = tl.where(tmp207, tmp227, tmp229)
    tmp231 = tmp230 - tmp224
    tmp232 = tmp224 + tmp231
    tmp233 = tl.full(tmp232.shape, 0.0, tmp232.dtype)
    tmp234 = tl.where(tmp203, tmp232, tmp233)
    tmp235 = tmp50 >= tmp201
    tmp236 = tl.full([1], 7, tl.int64)
    tmp237 = tmp50 < tmp236
    tmp238 = tmp235 & tmp237
    tmp239 = tl.full([1], 0, tl.int64)
    tmp240 = tmp239 >= tmp239
    tmp241 = tl.full([1], 1, tl.int64)
    tmp242 = tmp239 < tmp241
    tmp243 = tmp242 & tmp238
    tmp244 = tl.full([1], -0.035, tl.float64)
    tmp245 = tl.full(tmp244.shape, 0.0, tmp244.dtype)
    tmp246 = tl.where(tmp243, tmp244, tmp245)
    tmp247 = tmp239 >= tmp241
    tmp248 = tl.full([1], 2, tl.int64)
    tmp249 = tmp239 < tmp248
    tmp250 = tmp247 & tmp238
    tmp251 = tl.load(in_ptr4 + (x1), tmp250, eviction_policy='evict_last', other=0.0)
    tmp252 = tl.full([1], 0.5, tl.float64)
    tmp253 = tmp251 * tmp252
    tmp254 = tl.full([1], 1e-09, tl.float64)
    tmp255 = tl.maximum(tmp253, tmp254, tl.PropagateNan.ALL)
    tmp256 = -tmp255
    tmp257 = tl.full(tmp256.shape, 0.0, tmp256.dtype)
    tmp258 = tl.where(tmp250, tmp256, tmp257)
    tmp259 = tl.where(tmp242, tmp246, tmp258)
    tmp260 = tl.full(tmp259.shape, 0.0, tmp259.dtype)
    tmp261 = tl.where(tmp238, tmp259, tmp260)
    tmp262 = tmp46 >= tmp236
    tmp263 = tl.full([1], 8, tl.int64)
    tmp264 = tmp46 < tmp263
    tmp265 = tl.full([1], 1, tl.int64)
    tmp266 = tl.full([1], 0, tl.int64)
    tmp267 = tmp265 >= tmp266
    tmp268 = tmp265 < tmp265
    tmp269 = tmp268 & tmp262
    tmp270 = tl.full([1], -0.035, tl.float64)
    tmp271 = tl.full(tmp270.shape, 0.0, tmp270.dtype)
    tmp272 = tl.where(tmp269, tmp270, tmp271)
    tmp273 = tmp265 >= tmp265
    tmp274 = tl.full([1], 2, tl.int64)
    tmp275 = tmp265 < tmp274
    tmp276 = tmp273 & tmp262
    tmp277 = tl.load(in_ptr4 + (x1), tmp276, eviction_policy='evict_last', other=0.0)
    tmp278 = tl.full([1], 0.5, tl.float64)
    tmp279 = tmp277 * tmp278
    tmp280 = tl.full([1], 1e-09, tl.float64)
    tmp281 = tl.maximum(tmp279, tmp280, tl.PropagateNan.ALL)
    tmp282 = -tmp281
    tmp283 = tl.full(tmp282.shape, 0.0, tmp282.dtype)
    tmp284 = tl.where(tmp276, tmp282, tmp283)
    tmp285 = tl.where(tmp268, tmp272, tmp284)
    tmp286 = tl.full([1], 0.035, tl.float64)
    tmp287 = tl.full(tmp286.shape, 0.0, tmp286.dtype)
    tmp288 = tl.where(tmp269, tmp286, tmp287)
    tmp289 = tl.full(tmp281.shape, 0.0, tmp281.dtype)
    tmp290 = tl.where(tmp276, tmp281, tmp289)
    tmp291 = tl.where(tmp268, tmp288, tmp290)
    tmp292 = tmp291 - tmp285
    tmp293 = tmp285 + tmp292
    tmp294 = tl.full(tmp293.shape, 0.0, tmp293.dtype)
    tmp295 = tl.where(tmp262, tmp293, tmp294)
    tmp296 = tl.where(tmp238, tmp261, tmp295)
    tmp297 = tl.where(tmp203, tmp234, tmp296)
    tmp298 = tl.where(tmp168, tmp199, tmp297)
    tmp299 = tl.where(tmp141, tmp164, tmp298)
    tmp300 = tl.where(tmp106, tmp137, tmp299)
    tmp301 = tl.where(tmp79, tmp102, tmp300)
    tmp302 = tl.where(tmp52, tmp75, tmp301)
    tl.store(in_out_ptr0 + (x2), tmp45, None)
    tl.store(out_ptr0 + (x2), tmp302, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/wb/cwbkzojthlf7ayltgnehfyajc2pat4xpzh3cn6yrhtb6aqwhrfzd.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, roll, p_edge, stack_10, gap, getitem_35, roll_1, q_edge, expand_1, edges, getitem_36, neg_18, axes, getitem_37], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.roll, aten.view, aten.unsqueeze, aten.expand, aten.cat, aten.select]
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
#   roll => add_19, fmod, index, iota
#   roll_1 => add_20, fmod_1, index_1, iota_1
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %expand_2 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %iota : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_19 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 1), kwargs = {})
#   %fmod : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_19, 4), kwargs = {})
#   %index : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_18, [None, None, %fmod]), kwargs = {})
#   %sub_14 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %add_18), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [1024, 4, 2]), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1024, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %iota_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_20 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 1), kwargs = {})
#   %fmod_1 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_20, 4), kwargs = {})
#   %index_1 : Tensor "f64[1024, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_73, [None, None, %fmod_1]), kwargs = {})
#   %sub_15 : Tensor "f64[1024, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %unsqueeze_73), kwargs = {})
#   %expand_1 : Tensor "f64[1024, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_15, [1024, 8, 4, 2]), kwargs = {})
#   %cat_16 : Tensor "f64[1024, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %expand_1], -2), kwargs = {})
#   %select : Tensor "f64[1024, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_16, 3, 1), kwargs = {})
#   %neg_18 : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select,), kwargs = {})
#   %unsqueeze_74 : Tensor "f64[1024, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_18, 3), kwargs = {})
#   %select_1 : Tensor "f64[1024, 8, 8][128, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_16, 3, 0), kwargs = {})
#   %unsqueeze_75 : Tensor "f64[1024, 8, 8, 1][128, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_1, 3), kwargs = {})
#   %cat_17 : Tensor "f64[1024, 8, 8, 2][128, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_74, %unsqueeze_75], -1), kwargs = {})
#   return %cat_17
triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5 = async_compile.triton('triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2097152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 8*x4), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 8*x4), tmp14, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp23, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x3), tmp23, eviction_policy='evict_last', other=0.0)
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
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 8*x4), tmp43, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 8*x4), tmp43, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp52, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x3), tmp52, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tl.store(out_ptr0 + (x5), tmp61, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/eh/cehtehar64iaopn37csrsotv2elnte35eouxsy46blabuxbnxb7q.py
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
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [1024, 4, 2]), kwargs = {})
#   %unsqueeze_73 : Tensor "f64[1024, 1, 4, 2][8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %expand_4 : Tensor "f64[1024, 8, 4, 2][8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_73, [1024, 8, 4, 2]), kwargs = {})
#   %clone : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6 = async_compile.triton('triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1114112}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 8)
    x2 = xindex // 64
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/uu/cuuvwfxy5la4ibdndiskflergxzkt7kqlpn6l3ui4gax6iurzmtg.py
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
#   %bmm : Tensor "f64[8192, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm]
#   %bmm_1 : Tensor "f64[8192, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_8 : Tensor "f64[1024, 8, 4, 8][256, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1024, 8, 4, 8]), kwargs = {})
#   %amax : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_8, [-2]), kwargs = {})
#   %view_11 : Tensor "f64[1024, 8, 4, 8][256, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 8, 4, 8]), kwargs = {})
#   %amin : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_11, [-2]), kwargs = {})
#   %sub_16 : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin, 1e-12), kwargs = {})
#   %lt : Tensor "b8[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax, %sub_16), kwargs = {})
#   %amax_1 : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_11, [-2]), kwargs = {})
#   %amin_1 : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_8, [-2]), kwargs = {})
#   %sub_17 : Tensor "f64[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_1, 1e-12), kwargs = {})
#   %lt_1 : Tensor "b8[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_1, %sub_17), kwargs = {})
#   %bitwise_or : Tensor "b8[1024, 8, 8][64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt, %lt_1), kwargs = {})
#   %any_1 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or, -1), kwargs = {})
#   return %any_1
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 16384, 'r0_': 4194304}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8192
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/np/cnpjgbvqcltzzxykknjsi52klwbkt3zgjsqqoq4e3e5ts57n4az7.py
# Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_50, matmul_3, amax_3, getitem_51, matmul_4, matmul_5, matmul_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten.amax]
# Source node to ATen node mapping:
#   add_7 => add_7
#   amax_3 => amax_3
#   amin_5 => amin_5
#   cavity_half => clamp_min_3
#   gap => view_2
#   getitem_50 => unsqueeze_85, unsqueeze_86
#   getitem_51 => unsqueeze_87, unsqueeze_88
#   half => div_2
#   matmul_3 => clone_1, expand_9
#   matmul_4 => clone_2, expand_11
#   matmul_5 => clone_3, expand_13
#   matmul_6 => clone_4, expand_15
#   neg_9 => neg_9
#   stack_10 => cat_10, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24
#   stack_8 => cat_8, full_default_6, unsqueeze_14
#   stack_9 => cat_9, unsqueeze_15, unsqueeze_16
#   sub_6 => sub_6
#   tip => full_2
#   unbind => unbind
#   unbind_1 => unbind_1
# Graph fragment:
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_2, 1e-09), kwargs = {})
#   %neg_9 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%clamp_min_3,), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 1), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_6, %unsqueeze_14], -1), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%cat_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min_3, 1), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_15, %unsqueeze_16], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_9, %cat_8), kwargs = {})
#   %add_7 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_8, %sub_6), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_7, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_18 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 1), kwargs = {})
#   %unsqueeze_22 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 1), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 1][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 1), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_17, %unsqueeze_18, %unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24], -1), kwargs = {})
#   %view_2 : Tensor "f64[1024, 4, 2][8, 2, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [1024, 4, 2]), kwargs = {})
#   %amin_5 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_85 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_5, 1), kwargs = {})
#   %unsqueeze_86 : Tensor "f64[1024, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 2), kwargs = {})
#   %expand_9 : Tensor "f64[1024, 8, 1, 2][2, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_86, [1024, 8, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_9,), kwargs = {memory_format: torch.contiguous_format})
#   %amax_3 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_2, [-2]), kwargs = {})
#   %unsqueeze_87 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_3, 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f64[1024, 1, 1, 2][2, 2, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_87, 2), kwargs = {})
#   %expand_11 : Tensor "f64[1024, 8, 1, 2][2, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_88, [1024, 8, 1, 2]), kwargs = {})
#   %clone_2 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_11,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_13 : Tensor "f64[1024, 8, 1, 2][2, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_88, [1024, 8, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_13,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_15 : Tensor "f64[1024, 8, 1, 2][2, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_86, [1024, 8, 1, 2]), kwargs = {})
#   %clone_4 : Tensor "f64[1024, 8, 1, 2][16, 2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_15,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1,%clone_2,%clone_3,%clone_4
triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8 = async_compile.triton('triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1114112}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x2 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + x0 + 8*x2), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + x0 + 8*x2), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + x0 + 8*x2), None, eviction_policy='evict_last')
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp8 = tl.maximum(tmp7, tmp3, tl.PropagateNan.ALL)
    tmp9 = tl.maximum(tmp8, tmp5, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x3), tmp6, None)
    tl.store(out_ptr1 + (x3), tmp9, None)
    tl.store(out_ptr2 + (x3), tmp9, None)
    tl.store(out_ptr3 + (x3), tmp6, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tn/ctnes5cnrhelvrpr2moment2v6vkvrfdlqfv5nj7zonknufflp4v.py
# Topologically Sorted Source Nodes: [index_select, index_select_1, edge, getitem_48, neg_20, axes_1, getitem_49, eye, basis, axes_2, clamp_min_3, clamp_max_2, clamp_min_4, clamp_max_3, clamp_min_5, clamp_max_4, clamp_min_6, clamp_max_5], Original ATen: [aten.index_select, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat, aten.clamp_min, aten.clamp_max]
# Source node to ATen node mapping:
#   axes_1 => cat_19, unsqueeze_82, unsqueeze_83
#   axes_2 => cat_20
#   basis => expand_6
#   clamp_max_2 => clamp_max_3
#   clamp_max_3 => clamp_max_4
#   clamp_max_4 => clamp_max_5
#   clamp_max_5 => clamp_max_6
#   clamp_min_3 => clamp_min_4
#   clamp_min_4 => clamp_min_5
#   clamp_min_5 => clamp_min_6
#   clamp_min_6 => clamp_min_7
#   edge => sub_21
#   eye => convert_element_type, eq, iota_2, iota_3, unsqueeze_84
#   getitem_48 => select_8
#   getitem_49 => select_9
#   index_select => index_2
#   index_select_1 => index_3
#   neg_20 => neg_20
# Graph fragment:
#   %arg8_1 : Tensor "i64[28][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %expand_17 : Tensor "f64[1024, 8, 8, 2][128, 16, 2, 1]cuda:0" = PlaceHolder[target=expand_17]
#   %arg9_1 : Tensor "i64[28][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %cat_20 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0" = PlaceHolder[target=cat_20]
#   %index_2 : Tensor "f64[1024, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %arg8_1]), kwargs = {})
#   %index_3 : Tensor "f64[1024, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %arg9_1]), kwargs = {})
#   %sub_21 : Tensor "f64[1024, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %select_8 : Tensor "f64[1024, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_21, 3, 1), kwargs = {})
#   %neg_20 : Tensor "f64[1024, 8, 28][224, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_8,), kwargs = {})
#   %unsqueeze_82 : Tensor "f64[1024, 8, 28, 1][224, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_20, 3), kwargs = {})
#   %select_9 : Tensor "f64[1024, 8, 28][448, 56, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sub_21, 3, 0), kwargs = {})
#   %unsqueeze_83 : Tensor "f64[1024, 8, 28, 1][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_9, 3), kwargs = {})
#   %cat_19 : Tensor "f64[1024, 8, 28, 2][448, 56, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_82, %unsqueeze_83], -1), kwargs = {})
#   %iota_2 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_84 : Tensor "u8[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, -1), kwargs = {})
#   %iota_3 : Tensor "u8[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_84, %iota_3), kwargs = {})
#   %convert_element_type : Tensor "f64[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %expand_6 : Tensor "f64[1024, 8, 2, 2][0, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%convert_element_type, [1024, 8, 2, 2]), kwargs = {})
#   %cat_20 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_19, %expand_6], -2), kwargs = {})
#   %clamp_min_4 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_max_3 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_min_5 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_max_4 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_min_6 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_max_5 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_min_7 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%cat_20, 0), kwargs = {})
#   %clamp_max_6 : Tensor "f64[1024, 8, 30, 2][480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%cat_20, 0), kwargs = {})
#   return %cat_20,%clamp_min_4,%clamp_max_3,%clamp_min_5,%clamp_max_4,%clamp_min_6,%clamp_max_5,%clamp_min_7,%clamp_max_6
triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9 = async_compile.triton('triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 9, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 70779328}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 491520
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 2) % 30)
    x0 = (xindex % 2)
    x2 = xindex // 60
    x3 = xindex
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
    tmp15 = tl.load(in_ptr0 + (x1), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp15 < 0
    tmp19 = tl.where(tmp18, tmp17, tmp15)
    tl.device_assert(((0 <= tl.broadcast_to(tmp19, [XBLOCK])) & (tl.broadcast_to(tmp19, [XBLOCK]) < 8)) | ~(tmp14), "index out of bounds: 0 <= tl.broadcast_to(tmp19, [XBLOCK]) < 8")
    tmp21 = tl.load(in_ptr1 + (1 + 2*tmp19 + 16*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.load(in_ptr2 + (x1), tmp14, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 + tmp16
    tmp24 = tmp22 < 0
    tmp25 = tl.where(tmp24, tmp23, tmp22)
    tl.device_assert(((0 <= tl.broadcast_to(tmp25, [XBLOCK])) & (tl.broadcast_to(tmp25, [XBLOCK]) < 8)) | ~(tmp14), "index out of bounds: 0 <= tl.broadcast_to(tmp25, [XBLOCK]) < 8")
    tmp27 = tl.load(in_ptr1 + (1 + 2*tmp25 + 16*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp21 - tmp27
    tmp29 = -tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp14, tmp29, tmp30)
    tmp32 = tmp7 >= tmp12
    tmp33 = tl.full([1], 2, tl.int64)
    tmp34 = tmp7 < tmp33
    tmp35 = tmp32 & tmp6
    tmp36 = tl.load(in_ptr0 + (x1), tmp35, eviction_policy='evict_last', other=0.0)
    tmp37 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp38 = tmp36 + tmp37
    tmp39 = tmp36 < 0
    tmp40 = tl.where(tmp39, tmp38, tmp36)
    tl.device_assert(((0 <= tl.broadcast_to(tmp40, [XBLOCK])) & (tl.broadcast_to(tmp40, [XBLOCK]) < 8)) | ~(tmp35), "index out of bounds: 0 <= tl.broadcast_to(tmp40, [XBLOCK]) < 8")
    tmp42 = tl.load(in_ptr1 + (2*tmp40 + 16*x2), tmp35, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr2 + (x1), tmp35, eviction_policy='evict_last', other=0.0)
    tmp44 = tmp43 + tmp37
    tmp45 = tmp43 < 0
    tmp46 = tl.where(tmp45, tmp44, tmp43)
    tl.device_assert(((0 <= tl.broadcast_to(tmp46, [XBLOCK])) & (tl.broadcast_to(tmp46, [XBLOCK]) < 8)) | ~(tmp35), "index out of bounds: 0 <= tl.broadcast_to(tmp46, [XBLOCK]) < 8")
    tmp48 = tl.load(in_ptr1 + (2*tmp46 + 16*x2), tmp35, eviction_policy='evict_last', other=0.0)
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
    tmp67 = tl.full([1], 0.0, tl.float64)
    tmp68 = tl.maximum(tmp66, tmp67, tl.PropagateNan.ALL)
    tmp69 = tl.minimum(tmp66, tmp67, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x3), tmp66, None)
    tl.store(out_ptr1 + (x3), tmp68, None)
    tl.store(out_ptr2 + (x3), tmp69, None)
    tl.store(out_ptr3 + (x3), tmp68, None)
    tl.store(out_ptr4 + (x3), tmp69, None)
    tl.store(out_ptr5 + (x3), tmp68, None)
    tl.store(out_ptr6 + (x3), tmp69, None)
    tl.store(out_ptr7 + (x3), tmp68, None)
    tl.store(out_ptr8 + (x3), tmp69, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/6h/c6htactdouvrzcpqmgxfp34alk46sx662a3iriwawqmtjblhaije.py
# Topologically Sorted Source Nodes: [p_1, amax_4, amin_6], Original ATen: [aten.view, aten.amax, aten.amin]
# Source node to ATen node mapping:
#   amax_4 => amax_4
#   amin_6 => amin_6
#   p_1 => view_14
# Graph fragment:
#   %bmm_2 : Tensor "f64[8192, 8, 30][240, 30, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %view_14 : Tensor "f64[1024, 8, 8, 30][1920, 240, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 8, 8, 30]), kwargs = {})
#   %amax_4 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_14, [-2]), kwargs = {})
#   %amin_6 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_14, [-2]), kwargs = {})
#   return %amax_4,%amin_6
triton_per_fused_amax_amin_view_10 = async_compile.triton('triton_per_fused_amax_amin_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 8},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 23592960, 'r0_': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_view_10(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 245760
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
    r0_2 = r0_index
    x0 = (xindex % 30)
    x1 = xindex // 30
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 30*r0_2 + 240*x1), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask, tmp1, float("-inf"))
    tmp4 = triton_helpers.max2(tmp3, 1)[:, None].to(tl.float64)
    tmp6 = tl.where(r0_mask, tmp1, float("inf"))
    tmp7 = triton_helpers.min2(tmp6, 1)[:, None].to(tl.float64)
    tl.store(out_ptr0 + (x3), tmp4, None)
    tl.store(out_ptr1 + (x3), tmp7, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/jw/cjwbufozcqthqyvayeunj3rebshsp5vw7iwvopt4ixloo3vgxywv.py
# Topologically Sorted Source Nodes: [unsqueeze, matmul_3, matmul_4, a, sub_22, lt_3, matmul_5, matmul_6, b, unsqueeze_1, sub_23, lt_4, or__1, any_2], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   a => add_22
#   any_2 => any_2
#   b => add_23
#   lt_3 => lt_3
#   lt_4 => lt_4
#   matmul_3 => view_17
#   matmul_4 => view_20
#   matmul_5 => view_23
#   matmul_6 => view_26
#   or__1 => bitwise_or_1
#   sub_22 => sub_22
#   sub_23 => sub_23
#   unsqueeze => unsqueeze_89
#   unsqueeze_1 => unsqueeze_90
# Graph fragment:
#   %amax_4 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0" = PlaceHolder[target=amax_4]
#   %bmm_3 : Tensor "f64[8192, 1, 30][30, 30, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %bmm_4 : Tensor "f64[8192, 1, 30][30, 30, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %bmm_5 : Tensor "f64[8192, 1, 30][30, 30, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %bmm_6 : Tensor "f64[8192, 1, 30][30, 30, 1]cuda:0" = PlaceHolder[target=bmm_6]
#   %amin_6 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0" = PlaceHolder[target=amin_6]
#   %unsqueeze_89 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_4, -2), kwargs = {})
#   %view_17 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 8, 1, 30]), kwargs = {})
#   %view_20 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 8, 1, 30]), kwargs = {})
#   %add_22 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_17, %view_20), kwargs = {})
#   %sub_22 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_22, 1e-12), kwargs = {})
#   %lt_3 : Tensor "b8[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%unsqueeze_89, %sub_22), kwargs = {})
#   %view_23 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 8, 1, 30]), kwargs = {})
#   %view_26 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 8, 1, 30]), kwargs = {})
#   %add_23 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_23, %view_26), kwargs = {})
#   %unsqueeze_90 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_6, -2), kwargs = {})
#   %sub_23 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_90, 1e-12), kwargs = {})
#   %lt_4 : Tensor "b8[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%add_23, %sub_23), kwargs = {})
#   %bitwise_or_1 : Tensor "b8[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_3, %lt_4), kwargs = {})
#   %any_2 : Tensor "b8[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_1, -1), kwargs = {})
#   return %any_2
triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11 = async_compile.triton('triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 16384, 'r0_': 11796480}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8192
    r0_numel = 30
    R0_BLOCK: tl.constexpr = 32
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr4 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr5 + (r0_1 + 30*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tl.full([1, 1], 1e-12, tl.float64)
    tmp5 = tmp3 - tmp4
    tmp6 = tmp0 < tmp5
    tmp9 = tmp7 + tmp8
    tmp11 = tmp10 - tmp4
    tmp12 = tmp9 < tmp11
    tmp13 = tmp6 | tmp12
    tmp14 = tmp13.to(tl.int64)
    tmp15 = (tmp14 != 0)
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask, tmp16, False)
    tmp19 = triton_helpers.any(tmp18, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp19, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/fp/cfpzbdbacvhg2a6ztqdzei3occ5pqhkh67d5k34zusgtrbhzs6jc.py
# Topologically Sorted Source Nodes: [getitem_54, p_3], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   getitem_54 => unsqueeze_95
#   p_3 => clone_9, expand_29
# Graph fragment:
#   %expand_2 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %unsqueeze_95 : Tensor "f64[1024, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %expand_29 : Tensor "f64[1024, 8, 3, 4, 2][64, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_95, [1024, 8, 3, 4, 2]), kwargs = {})
#   %clone_9 : Tensor "f64[1024, 8, 3, 4, 2][192, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_29,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_9
triton_poi_fused_clone_expand_unsqueeze_12 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3670016}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_12(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 8)
    x2 = xindex // 24
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ys/cysy4d6hl57aovfyzdnge2ydtblj4hblgmnmsalgcversctgu4uy.py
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
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [1024, 3, 2]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [1024, 3, 2]), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %view), kwargs = {})
#   %add_8 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %sub_7), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30, %unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   return %buf66,%buf68,%buf70,%buf72
triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_13 = async_compile.triton('triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_13(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/tg/ctgcrndikrkj2e3ejozf3r2qeqvez3fpp2mvps32na4nnn34zbqh.py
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
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [1024, 3, 2]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [1024, 3, 2]), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %view), kwargs = {})
#   %add_8 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %sub_7), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1024, 3, 1][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 3, 8][24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30, %unsqueeze_31, %unsqueeze_32], -1), kwargs = {})
#   return %buf67,%buf69,%buf71,%buf73
triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_14 = async_compile.triton('triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_14(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/om/comao757cuercbvlxohh7jwfpbkq7jrvdiicjfz6jtcqoyqoisak.py
# Topologically Sorted Source Nodes: [getitem_54, roll_2, p_edge_1, expand_3, obstacles, getitem_55, roll_3, q_edge_1, expand_4, edges_1, getitem_56, neg_21, axes_3, getitem_57], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.view, aten.cat, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   axes_3 => cat_22, unsqueeze_97, unsqueeze_98
#   edges_1 => cat_21
#   expand_3 => expand_27
#   expand_4 => expand_28
#   getitem_54 => unsqueeze_95
#   getitem_55 => unsqueeze_96
#   getitem_56 => select_10
#   getitem_57 => select_11
#   neg_21 => neg_21
#   obstacles => view_3
#   p_edge_1 => sub_26
#   q_edge_1 => sub_27
#   roll_2 => add_26, fmod_2, index_4, iota_4
#   roll_3 => add_27, fmod_3, index_5, iota_5
# Graph fragment:
#   %expand_2 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_2]
#   %cat_11 : Tensor "f64[1024, 3, 8][24, 8, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %unsqueeze_95 : Tensor "f64[1024, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_18, 2), kwargs = {})
#   %iota_4 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_26 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 1), kwargs = {})
#   %fmod_2 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_26, 4), kwargs = {})
#   %index_4 : Tensor "f64[1024, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_95, [None, None, None, %fmod_2]), kwargs = {})
#   %sub_26 : Tensor "f64[1024, 8, 1, 4, 2][64, 8, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_4, %unsqueeze_95), kwargs = {})
#   %expand_27 : Tensor "f64[1024, 8, 3, 4, 2][64, 8, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_26, [1024, 8, 3, 4, 2]), kwargs = {})
#   %view_3 : Tensor "f64[1024, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [1024, 3, 4, 2]), kwargs = {})
#   %unsqueeze_96 : Tensor "f64[1024, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %iota_5 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_27 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_5, 1), kwargs = {})
#   %fmod_3 : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_27, 4), kwargs = {})
#   %index_5 : Tensor "f64[1024, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%unsqueeze_96, [None, None, None, %fmod_3]), kwargs = {})
#   %sub_27 : Tensor "f64[1024, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_5, %unsqueeze_96), kwargs = {})
#   %expand_28 : Tensor "f64[1024, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sub_27, [1024, 8, 3, 4, 2]), kwargs = {})
#   %cat_21 : Tensor "f64[1024, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_27, %expand_28], -2), kwargs = {})
#   %select_10 : Tensor "f64[1024, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 4, 1), kwargs = {})
#   %neg_21 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_10,), kwargs = {})
#   %unsqueeze_97 : Tensor "f64[1024, 8, 3, 8, 1][192, 24, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_21, 4), kwargs = {})
#   %select_11 : Tensor "f64[1024, 8, 3, 8][384, 48, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cat_21, 4, 0), kwargs = {})
#   %unsqueeze_98 : Tensor "f64[1024, 8, 3, 8, 1][384, 48, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_11, 4), kwargs = {})
#   %cat_22 : Tensor "f64[1024, 8, 3, 8, 2][384, 48, 16, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_97, %unsqueeze_98], -1), kwargs = {})
#   return %cat_22
triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15 = async_compile.triton('triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291456}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 8*x5), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 8*x5), tmp14, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2 + 24*x4), tmp23, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x2 + 24*x4), tmp23, eviction_policy='evict_last', other=0.0)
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
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 8*x5), tmp43, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 8*x5), tmp43, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2 + 24*x4), tmp52, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x2 + 24*x4), tmp52, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tl.store(out_ptr0 + (x6), tmp61, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/qj/cqjgoxjx3abk6xo2lpgwdl7lcpovacoxmhqkygsifblcgkecnibz.py
# Topologically Sorted Source Nodes: [obstacles, getitem_55, q_1], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   getitem_55 => unsqueeze_96
#   obstacles => view_3
#   q_1 => clone_10, expand_31
# Graph fragment:
#   %cat_11 : Tensor "f64[1024, 3, 8][24, 8, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %view_3 : Tensor "f64[1024, 3, 4, 2][24, 8, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [1024, 3, 4, 2]), kwargs = {})
#   %unsqueeze_96 : Tensor "f64[1024, 1, 3, 4, 2][24, 24, 8, 2, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_3, 1), kwargs = {})
#   %expand_31 : Tensor "f64[1024, 8, 3, 4, 2][24, 0, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_96, [1024, 8, 3, 4, 2]), kwargs = {})
#   %clone_10 : Tensor "f64[1024, 8, 3, 4, 2][192, 24, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_31,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_10
triton_poi_fused_clone_expand_unsqueeze_view_16 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_view_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3342336}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_view_16(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 24)
    x2 = xindex // 192
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 24*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/eq/ceqyaaxdj5vesnhlykst5ia6kjtm3yxsly2ewb7we32endjuc6gt.py
# Topologically Sorted Source Nodes: [p_3, amax_6, q_1, amin_8, sub_28, lt_7, amax_7, amin_9, sub_29, lt_8, gap_2, any_5], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   amax_6 => amax_6
#   amax_7 => amax_7
#   amin_8 => amin_8
#   amin_9 => amin_9
#   any_5 => any_5
#   gap_2 => bitwise_or_4
#   lt_7 => lt_7
#   lt_8 => lt_8
#   p_3 => view_44
#   q_1 => view_47
#   sub_28 => sub_28
#   sub_29 => sub_29
# Graph fragment:
#   %bmm_12 : Tensor "f64[24576, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_12]
#   %bmm_13 : Tensor "f64[24576, 4, 8][32, 8, 1]cuda:0" = PlaceHolder[target=bmm_13]
#   %view_44 : Tensor "f64[1024, 8, 3, 4, 8][768, 96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_12, [1024, 8, 3, 4, 8]), kwargs = {})
#   %amax_6 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_44, [-2]), kwargs = {})
#   %view_47 : Tensor "f64[1024, 8, 3, 4, 8][768, 96, 32, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_13, [1024, 8, 3, 4, 8]), kwargs = {})
#   %amin_8 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_47, [-2]), kwargs = {})
#   %sub_28 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_8, 1e-12), kwargs = {})
#   %lt_7 : Tensor "b8[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_6, %sub_28), kwargs = {})
#   %amax_7 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_47, [-2]), kwargs = {})
#   %amin_9 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%view_44, [-2]), kwargs = {})
#   %sub_29 : Tensor "f64[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%amin_9, 1e-12), kwargs = {})
#   %lt_8 : Tensor "b8[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%amax_7, %sub_29), kwargs = {})
#   %bitwise_or_4 : Tensor "b8[1024, 8, 3, 8][192, 24, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_7, %lt_8), kwargs = {})
#   %any_5 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_4, -1), kwargs = {})
#   return %any_5
triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17 = async_compile.triton('triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 49152, 'r0_': 12582912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/vb/cvbwn55x3pt77tif6bh5s6ndnn3zqd2kddjx7u5fmak4mgj524uh.py
# Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_52, matmul_8, getitem_10, add_10, padded_high, getitem_53, matmul_9, matmul_10, matmul_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   abs_2 => abs_2
#   add => add
#   add_10 => add_10
#   add_5 => add_5
#   add_6 => add_6
#   cos => cos
#   dy => sub_1
#   getitem_10 => unsqueeze_35, unsqueeze_36
#   getitem_52 => unsqueeze_91
#   getitem_53 => unsqueeze_92
#   getitem_9 => unsqueeze_33, unsqueeze_34
#   half => div_2
#   high => cat_7, view_1
#   low => cat_3, view
#   matmul_10 => clone_7, expand_23
#   matmul_11 => clone_8, expand_25
#   matmul_8 => clone_5, expand_19
#   matmul_9 => clone_6, expand_21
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
#   truediv_3 => div_3
# Graph fragment:
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg0_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %full_default_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %cat : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_2, %unsqueeze_2], -1), kwargs = {})
#   %full_default_3 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_3, 0.005), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 1), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %unsqueeze_4], -1), kwargs = {})
#   %full_default_4 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.04), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %sub_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_5, 0.005), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_5, 1), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_4, %unsqueeze_6], -1), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat, %cat_1, %cat_2], 1), kwargs = {})
#   %view : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [1024, 3, 2]), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %add_5 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 1), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_7, %unsqueeze_8], -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %neg_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 1), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_9, %unsqueeze_10], -1), kwargs = {})
#   %full_default_5 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], -0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_6 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_2, 0.005), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 1), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %unsqueeze_12], -1), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%cat_4, %cat_5, %cat_6], 1), kwargs = {})
#   %view_1 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [1024, 3, 2]), kwargs = {})
#   %sub : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %add : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 3.141592653589793), kwargs = {})
#   %remainder : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add, 6.283185307179586), kwargs = {})
#   %sub_1 : Tensor "f64[1024][1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%remainder, 3.141592653589793), kwargs = {})
#   %abs_2 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %mul_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_min, 2), kwargs = {})
#   %div_3 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_2, %mul_3), kwargs = {})
#   %cos : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%div_3,), kwargs = {})
#   %sub_8 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %cos), kwargs = {})
#   %mul_4 : Tensor "f64[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.0282842712474619), kwargs = {})
#   %unsqueeze_33 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_33, 2), kwargs = {})
#   %sub_9 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %unsqueeze_34), kwargs = {})
#   %add_9 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_9, 1e-09), kwargs = {})
#   %unsqueeze_91 : Tensor "f64[1024, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 1), kwargs = {})
#   %expand_19 : Tensor "f64[1024, 8, 3, 2][6, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_91, [1024, 8, 3, 2]), kwargs = {})
#   %clone_5 : Tensor "f64[1024, 8, 3, 2][48, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_19,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_35 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_4, 1), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_35, 2), kwargs = {})
#   %add_10 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %unsqueeze_36), kwargs = {})
#   %sub_10 : Tensor "f64[1024, 3, 2][6, 2, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, 1e-09), kwargs = {})
#   %unsqueeze_92 : Tensor "f64[1024, 1, 3, 2][6, 6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_10, 1), kwargs = {})
#   %expand_21 : Tensor "f64[1024, 8, 3, 2][6, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_92, [1024, 8, 3, 2]), kwargs = {})
#   %clone_6 : Tensor "f64[1024, 8, 3, 2][48, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_21,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_23 : Tensor "f64[1024, 8, 3, 2][6, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_92, [1024, 8, 3, 2]), kwargs = {})
#   %clone_7 : Tensor "f64[1024, 8, 3, 2][48, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_23,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_25 : Tensor "f64[1024, 8, 3, 2][6, 0, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_91, [1024, 8, 3, 2]), kwargs = {})
#   %clone_8 : Tensor "f64[1024, 8, 3, 2][48, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_25,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_5,%clone_8,%clone_6,%clone_7
triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18 = async_compile.triton('triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3268608}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 6)
    x2 = xindex // 48
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 6*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr3 + (x2), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x0 + 6*x2), None, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp4 = tl.full([1], 3.141592653589793, tl.float64)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 6.283185307179586, tl.float64)
    tmp7 = (tmp5 % tmp6)
    tmp8 = tl.full([1], 0, tl.int32)
    tmp9 = tmp7 != tmp8
    tmp10 = (libdevice.signbit(tmp7) != 0) if (tmp7).dtype is tl.float32 or (tmp7).dtype is tl.float64 else tmp7 < 0
    tmp11 = (libdevice.signbit(tmp6) != 0) if (tmp6).dtype is tl.float32 or (tmp6).dtype is tl.float64 else tmp6 < 0
    tmp12 = tmp10 != tmp11
    tmp13 = tmp9 & tmp12
    tmp14 = tmp7 + tmp6
    tmp15 = tl.where(tmp13, tmp14, tmp7)
    tmp16 = tmp15 - tmp4
    tmp17 = tl_math.abs(tmp16)
    tmp19 = tl.full([1], 2.0, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = (tmp17 / tmp20)
    tmp22 = libdevice.cos(tmp21)
    tmp23 = tl.full([1], 1.0, tl.float64)
    tmp24 = tmp23 - tmp22
    tmp25 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp0 - tmp26
    tmp28 = tl.full([1], 1e-09, tl.float64)
    tmp29 = tmp27 + tmp28
    tmp31 = tmp30 + tmp26
    tmp32 = tmp31 - tmp28
    tl.store(out_ptr0 + (x3), tmp29, None)
    tl.store(out_ptr1 + (x3), tmp29, None)
    tl.store(out_ptr2 + (x3), tmp32, None)
    tl.store(out_ptr3 + (x3), tmp32, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ya/cyabi73ztparrap2zkohgtwykzcpnimhnevijx7lvvhipwqmbqiq.py
# Topologically Sorted Source Nodes: [unsqueeze_2, matmul_8, matmul_9, a_1, sub_24, lt_5, matmul_10, matmul_11, b_1, unsqueeze_3, sub_25, lt_6, or__3, any_3], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
# Source node to ATen node mapping:
#   a_1 => add_24
#   any_3 => any_3
#   b_1 => add_25
#   lt_5 => lt_5
#   lt_6 => lt_6
#   matmul_10 => view_38
#   matmul_11 => view_41
#   matmul_8 => view_32
#   matmul_9 => view_35
#   or__3 => bitwise_or_3
#   sub_24 => sub_24
#   sub_25 => sub_25
#   unsqueeze_2 => unsqueeze_93
#   unsqueeze_3 => unsqueeze_94
# Graph fragment:
#   %amax_5 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0" = PlaceHolder[target=amax_5]
#   %bmm_8 : Tensor "f64[8192, 3, 30][90, 30, 1]cuda:0" = PlaceHolder[target=bmm_8]
#   %bmm_9 : Tensor "f64[8192, 3, 30][90, 30, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %bmm_10 : Tensor "f64[8192, 3, 30][90, 30, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %bmm_11 : Tensor "f64[8192, 3, 30][90, 30, 1]cuda:0" = PlaceHolder[target=bmm_11]
#   %amin_7 : Tensor "f64[1024, 8, 30][240, 30, 1]cuda:0" = PlaceHolder[target=amin_7]
#   %unsqueeze_93 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amax_5, -2), kwargs = {})
#   %view_32 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [1024, 8, 3, 30]), kwargs = {})
#   %view_35 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1024, 8, 3, 30]), kwargs = {})
#   %add_24 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_32, %view_35), kwargs = {})
#   %sub_24 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_24, 1e-12), kwargs = {})
#   %lt_5 : Tensor "b8[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%unsqueeze_93, %sub_24), kwargs = {})
#   %view_38 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [1024, 8, 3, 30]), kwargs = {})
#   %view_41 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [1024, 8, 3, 30]), kwargs = {})
#   %add_25 : Tensor "f64[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_38, %view_41), kwargs = {})
#   %unsqueeze_94 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%amin_7, -2), kwargs = {})
#   %sub_25 : Tensor "f64[1024, 8, 1, 30][240, 30, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_94, 1e-12), kwargs = {})
#   %lt_6 : Tensor "b8[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%add_25, %sub_25), kwargs = {})
#   %bitwise_or_3 : Tensor "b8[1024, 8, 3, 30][720, 90, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%lt_5, %lt_6), kwargs = {})
#   %any_3 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_or_3, -1), kwargs = {})
#   return %any_3
triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19 = async_compile.triton('triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32768, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 49152, 'r0_': 27525120}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 24576
    r0_numel = 30
    R0_BLOCK: tl.constexpr = 32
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
    r0_2 = r0_index
    x1 = xindex // 3
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 30*x1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 30*x3), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 30*x3), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_2 + 30*x3), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr4 + (r0_2 + 30*x3), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr5 + (r0_2 + 30*x1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tl.full([1, 1], 1e-12, tl.float64)
    tmp5 = tmp3 - tmp4
    tmp6 = tmp0 < tmp5
    tmp9 = tmp7 + tmp8
    tmp11 = tmp10 - tmp4
    tmp12 = tmp9 < tmp11
    tmp13 = tmp6 | tmp12
    tmp14 = tmp13.to(tl.int64)
    tmp15 = (tmp14 != 0)
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask, tmp16, False)
    tmp19 = triton_helpers.any(tmp18, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (x3), tmp19, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/s4/cs4frbol7mqzng3upkfo4d3sr6lmc53nwo5mirqb35sfpejpv2z2.py
# Topologically Sorted Source Nodes: [and__182, invert_120, and__183, and__158, invert_102, and__159, and__136, invert_88, and__137, and__114, invert_74, and__115, and__92, invert_60, and__93, and__70, invert_46, and__71, and__48, invert_32, and__49, and__26, invert_18, and__27, failed, invert_6, and__8, and__9, invert_7, and__10, inside, invert_1, squeeze, reentry, getitem_60, invalid, invert_11, and__16, invert_12, or__5, working, invert_2, crossing, getitem_64, hit, or__6, failed_1, invert_19, and__28, getitem_68, le_4, live_1, and__19, getitem_65, invert_13, leaving, invert_16, and__23, and__24, invert_17, and__25, entry, invert_20, and__30, invert_8, and__12, and__13, invert_9, and__14, getitem_62, invert_10, departing_update, invert_3, touching, getitem_66, invert_14, and__21, or__7, invert_15, and__22, departing, and__31, invert_21, and__32, getitem_70, invalid_1, invert_25, and__38, invert_26, or__10, working_1, getitem_74, hit_1, or__11, failed_2, invert_33, and__50, getitem_78, le_5, live_2, and__41, getitem_75, invert_27, leaving_1, invert_30, and__45, and__46, invert_31, and__47, entry_1, invert_34, and__52, invert_22, and__34, and__35, invert_23, and__36, getitem_72, invert_24, departing_update_1, getitem_76, invert_28, and__43, or__12, invert_29, and__44, departing_1, and__53, invert_35, and__54, getitem_80, invalid_2, invert_39, and__60, invert_40, or__15, working_2, getitem_84, hit_2, or__16, failed_3, invert_47, and__72, getitem_88, le_6, live_3, and__63, getitem_85, invert_41, leaving_2, invert_44, and__67, and__68, invert_45, and__69, entry_2, invert_48, and__74, invert_36, and__56, and__57, invert_37, and__58, getitem_82, invert_38, departing_update_2, getitem_86, invert_42, and__65, or__17, invert_43, and__66, departing_2, and__75, invert_49, and__76, getitem_90, invalid_3, invert_53, and__82, invert_54, or__20, working_3, getitem_94, hit_3, or__21, failed_4, invert_61, and__94, getitem_98, le_7, live_4, and__85, getitem_95, invert_55, leaving_3, invert_58, and__89, and__90, invert_59, and__91, entry_3, invert_62, and__96, invert_50, and__78, and__79, invert_51, and__80, getitem_92, invert_52, departing_update_3, getitem_96, invert_56, and__87, or__22, invert_57, and__88, departing_3, and__97, invert_63, and__98, getitem_100, invalid_4, invert_67, and__104, invert_68, or__25, working_4, getitem_104, hit_4, or__26, failed_5, invert_75, and__116, getitem_108, le_8, live_5, and__107, getitem_105, invert_69, leaving_4, invert_72, and__111, and__112, invert_73, and__113, entry_4, invert_76, and__118, invert_64, and__100, and__101, invert_65, and__102, getitem_102, invert_66, departing_update_4, getitem_106, invert_70, and__109, or__27, invert_71, and__110, departing_4, and__119, invert_77, and__120, getitem_110, invalid_5, invert_81, and__126, invert_82, or__30, working_5, getitem_114, hit_5, or__31, failed_6, invert_89, and__138, getitem_118, le_9, live_6, and__129, getitem_115, invert_83, leaving_5, invert_86, and__133, and__134, invert_87, and__135, entry_5, invert_90, and__140, invert_78, and__122, and__123, invert_79, and__124, getitem_112, invert_80, departing_update_5, getitem_116, invert_84, and__131, or__32, invert_85, and__132, departing_5, and__141, invert_91, and__142, getitem_120, invalid_6, invert_95, and__148, invert_96, or__35, working_6, getitem_124, hit_6, or__36, failed_7, invert_103, and__160, getitem_128, le_10, live_7, and__151, getitem_125, invert_97, leaving_6, invert_100, and__155, and__156, invert_101, and__157, entry_6, invert_104, and__162, invert_92, and__144, and__145, invert_93, and__146, getitem_122, invert_94, departing_update_6, getitem_126, invert_98, and__153, or__37, invert_99, and__154, departing_6, and__163, invert_105, and__164, getitem_130, invalid_7, invert_109, and__170, invert_110, or__40, working_7, getitem_134, hit_7, or__41, failed_8, invert_121, and__184, getitem_185, le_13, live_8, and__173, getitem_135, invert_111, leaving_7, invert_114, and__177, and__178, invert_115, and__179, entry_7, invert_106, and__166, and__167, invert_107, and__168, getitem_132, invert_108, departing_update_7, getitem_136, invert_112, and__175, or__42, invert_113, and__176, departing_7], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.zeros_like, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__10 => bitwise_and_12
#   and__100 => bitwise_and_102
#   and__101 => bitwise_and_103
#   and__102 => bitwise_and_104
#   and__104 => bitwise_and_106
#   and__107 => bitwise_and_109
#   and__109 => bitwise_and_111
#   and__110 => bitwise_and_112
#   and__111 => bitwise_and_113
#   and__112 => bitwise_and_114, select_81
#   and__113 => bitwise_and_115
#   and__114 => bitwise_and_116
#   and__115 => bitwise_and_117
#   and__116 => bitwise_and_118
#   and__118 => bitwise_and_120
#   and__119 => bitwise_and_121
#   and__12 => bitwise_and_14
#   and__120 => bitwise_and_122
#   and__122 => bitwise_and_124
#   and__123 => bitwise_and_125
#   and__124 => bitwise_and_126
#   and__126 => bitwise_and_128
#   and__129 => bitwise_and_131
#   and__13 => bitwise_and_15
#   and__131 => bitwise_and_133
#   and__132 => bitwise_and_134
#   and__133 => bitwise_and_135
#   and__134 => bitwise_and_136, select_95
#   and__135 => bitwise_and_137
#   and__136 => bitwise_and_138
#   and__137 => bitwise_and_139
#   and__138 => bitwise_and_140
#   and__14 => bitwise_and_16
#   and__140 => bitwise_and_142
#   and__141 => bitwise_and_143
#   and__142 => bitwise_and_144
#   and__144 => bitwise_and_146
#   and__145 => bitwise_and_147
#   and__146 => bitwise_and_148
#   and__148 => bitwise_and_150
#   and__151 => bitwise_and_153
#   and__153 => bitwise_and_155
#   and__154 => bitwise_and_156
#   and__155 => bitwise_and_157
#   and__156 => bitwise_and_158, select_109
#   and__157 => bitwise_and_159
#   and__158 => bitwise_and_160
#   and__159 => bitwise_and_161
#   and__16 => bitwise_and_18
#   and__160 => bitwise_and_162
#   and__162 => bitwise_and_164
#   and__163 => bitwise_and_165
#   and__164 => bitwise_and_166
#   and__166 => bitwise_and_168
#   and__167 => bitwise_and_169
#   and__168 => bitwise_and_170
#   and__170 => bitwise_and_172
#   and__173 => bitwise_and_175
#   and__175 => bitwise_and_177
#   and__176 => bitwise_and_178
#   and__177 => bitwise_and_179
#   and__178 => bitwise_and_180, select_123
#   and__179 => bitwise_and_181
#   and__182 => bitwise_and_186
#   and__183 => bitwise_and_187
#   and__184 => bitwise_and_188
#   and__19 => bitwise_and_21
#   and__21 => bitwise_and_23
#   and__22 => bitwise_and_24
#   and__23 => bitwise_and_25
#   and__24 => bitwise_and_26, select_25
#   and__25 => bitwise_and_27
#   and__26 => bitwise_and_28
#   and__27 => bitwise_and_29
#   and__28 => bitwise_and_30
#   and__30 => bitwise_and_32
#   and__31 => bitwise_and_33
#   and__32 => bitwise_and_34
#   and__34 => bitwise_and_36
#   and__35 => bitwise_and_37
#   and__36 => bitwise_and_38
#   and__38 => bitwise_and_40
#   and__41 => bitwise_and_43
#   and__43 => bitwise_and_45
#   and__44 => bitwise_and_46
#   and__45 => bitwise_and_47
#   and__46 => bitwise_and_48, select_39
#   and__47 => bitwise_and_49
#   and__48 => bitwise_and_50
#   and__49 => bitwise_and_51
#   and__50 => bitwise_and_52
#   and__52 => bitwise_and_54
#   and__53 => bitwise_and_55
#   and__54 => bitwise_and_56
#   and__56 => bitwise_and_58
#   and__57 => bitwise_and_59
#   and__58 => bitwise_and_60
#   and__60 => bitwise_and_62
#   and__63 => bitwise_and_65
#   and__65 => bitwise_and_67
#   and__66 => bitwise_and_68
#   and__67 => bitwise_and_69
#   and__68 => bitwise_and_70, select_53
#   and__69 => bitwise_and_71
#   and__70 => bitwise_and_72
#   and__71 => bitwise_and_73
#   and__72 => bitwise_and_74
#   and__74 => bitwise_and_76
#   and__75 => bitwise_and_77
#   and__76 => bitwise_and_78
#   and__78 => bitwise_and_80
#   and__79 => bitwise_and_81
#   and__8 => bitwise_and_10
#   and__80 => bitwise_and_82
#   and__82 => bitwise_and_84
#   and__85 => bitwise_and_87
#   and__87 => bitwise_and_89
#   and__88 => bitwise_and_90
#   and__89 => bitwise_and_91
#   and__9 => bitwise_and_11
#   and__90 => bitwise_and_92, select_67
#   and__91 => bitwise_and_93
#   and__92 => bitwise_and_94
#   and__93 => bitwise_and_95
#   and__94 => bitwise_and_96
#   and__96 => bitwise_and_98
#   and__97 => bitwise_and_99
#   and__98 => bitwise_and_100
#   crossing => any_4
#   departing => bitwise_or_9
#   departing_1 => bitwise_or_15
#   departing_2 => bitwise_or_21
#   departing_3 => bitwise_or_27
#   departing_4 => bitwise_or_33
#   departing_5 => bitwise_or_39
#   departing_6 => bitwise_or_45
#   departing_7 => bitwise_or_51
#   departing_update => bitwise_and_17
#   departing_update_1 => bitwise_and_39
#   departing_update_2 => bitwise_and_61
#   departing_update_3 => bitwise_and_83
#   departing_update_4 => bitwise_and_105
#   departing_update_5 => bitwise_and_127
#   departing_update_6 => bitwise_and_149
#   departing_update_7 => bitwise_and_171
#   entry => bitwise_or_10
#   entry_1 => bitwise_or_16
#   entry_2 => bitwise_or_22
#   entry_3 => bitwise_or_28
#   entry_4 => bitwise_or_34
#   entry_5 => bitwise_or_40
#   entry_6 => bitwise_or_46
#   entry_7 => bitwise_or_52
#   failed => full_default_1
#   failed_1 => bitwise_or_7
#   failed_2 => bitwise_or_13
#   failed_3 => bitwise_or_19
#   failed_4 => bitwise_or_25
#   failed_5 => bitwise_or_31
#   failed_6 => bitwise_or_37
#   failed_7 => bitwise_or_43
#   failed_8 => bitwise_or_49
#   getitem_100 => select_71
#   getitem_102 => select_74
#   getitem_104 => select_77
#   getitem_105 => select_78
#   getitem_106 => select_79
#   getitem_108 => select_82
#   getitem_110 => select_85
#   getitem_112 => select_88
#   getitem_114 => select_91
#   getitem_115 => select_92
#   getitem_116 => select_93
#   getitem_118 => select_96
#   getitem_120 => select_99
#   getitem_122 => select_102
#   getitem_124 => select_105
#   getitem_125 => select_106
#   getitem_126 => select_107
#   getitem_128 => select_110
#   getitem_130 => select_113
#   getitem_132 => select_116
#   getitem_134 => select_119
#   getitem_135 => select_120
#   getitem_136 => select_121
#   getitem_185 => select_136
#   getitem_60 => select_15
#   getitem_62 => select_18
#   getitem_64 => select_21
#   getitem_65 => select_22
#   getitem_66 => select_23
#   getitem_68 => select_26
#   getitem_70 => select_29
#   getitem_72 => select_32
#   getitem_74 => select_35
#   getitem_75 => select_36
#   getitem_76 => select_37
#   getitem_78 => select_40
#   getitem_80 => select_43
#   getitem_82 => select_46
#   getitem_84 => select_49
#   getitem_85 => select_50
#   getitem_86 => select_51
#   getitem_88 => select_54
#   getitem_90 => select_57
#   getitem_92 => select_60
#   getitem_94 => select_63
#   getitem_95 => select_64
#   getitem_96 => select_65
#   getitem_98 => select_68
#   hit => bitwise_and_20
#   hit_1 => bitwise_and_42
#   hit_2 => bitwise_and_64
#   hit_3 => bitwise_and_86
#   hit_4 => bitwise_and_108
#   hit_5 => bitwise_and_130
#   hit_6 => bitwise_and_152
#   hit_7 => bitwise_and_174
#   inside => bitwise_not
#   invalid => bitwise_and_13
#   invalid_1 => bitwise_and_35
#   invalid_2 => bitwise_and_57
#   invalid_3 => bitwise_and_79
#   invalid_4 => bitwise_and_101
#   invalid_5 => bitwise_and_123
#   invalid_6 => bitwise_and_145
#   invalid_7 => bitwise_and_167
#   invert_1 => bitwise_not_1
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
#   invert_2 => bitwise_not_2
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
#   invert_35 => bitwise_not_35, select_42
#   invert_36 => bitwise_not_36
#   invert_37 => bitwise_not_37, select_45
#   invert_38 => bitwise_not_38
#   invert_39 => bitwise_not_39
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
#   le_4 => le_4
#   le_5 => le_5
#   le_6 => le_6
#   le_7 => le_7
#   le_8 => le_8
#   le_9 => le_9
#   leaving => bitwise_and_22
#   leaving_1 => bitwise_and_44
#   leaving_2 => bitwise_and_66
#   leaving_3 => bitwise_and_88
#   leaving_4 => bitwise_and_110
#   leaving_5 => bitwise_and_132
#   leaving_6 => bitwise_and_154
#   leaving_7 => bitwise_and_176
#   live_1 => bitwise_and_31
#   live_2 => bitwise_and_53
#   live_3 => bitwise_and_75
#   live_4 => bitwise_and_97
#   live_5 => bitwise_and_119
#   live_6 => bitwise_and_141
#   live_7 => bitwise_and_163
#   live_8 => bitwise_and_189
#   or__10 => bitwise_or_11, select_34
#   or__11 => bitwise_or_12
#   or__12 => bitwise_or_14
#   or__15 => bitwise_or_17, select_48
#   or__16 => bitwise_or_18
#   or__17 => bitwise_or_20
#   or__20 => bitwise_or_23, select_62
#   or__21 => bitwise_or_24
#   or__22 => bitwise_or_26
#   or__25 => bitwise_or_29, select_76
#   or__26 => bitwise_or_30
#   or__27 => bitwise_or_32
#   or__30 => bitwise_or_35, select_90
#   or__31 => bitwise_or_36
#   or__32 => bitwise_or_38
#   or__35 => bitwise_or_41, select_104
#   or__36 => bitwise_or_42
#   or__37 => bitwise_or_44
#   or__40 => bitwise_or_47, select_118
#   or__41 => bitwise_or_48
#   or__42 => bitwise_or_50
#   or__5 => bitwise_or_5, select_20
#   or__6 => bitwise_or_6
#   or__7 => bitwise_or_8
#   reentry => bitwise_or_2
#   squeeze => squeeze
#   touching => any_6
#   working => bitwise_and_19
#   working_1 => bitwise_and_41
#   working_2 => bitwise_and_63
#   working_3 => bitwise_and_85
#   working_4 => bitwise_and_107
#   working_5 => bitwise_and_129
#   working_6 => bitwise_and_151
#   working_7 => bitwise_and_173
# Graph fragment:
#   %bitwise_and_9 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_9]
#   %arg10_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg11_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %bitwise_and_5 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_5]
#   %any_3 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_3]
#   %any_1 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=any_1]
#   %any_2 : Tensor "b8[1024, 8, 1][8, 1, 8192]cuda:0" = PlaceHolder[target=any_2]
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_20]
#   %any_5 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_5]
#   %bitwise_and_23 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_23]
#   %arg5_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_7 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_7]
#   %arg6_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_31 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_31]
#   %bitwise_or_10 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_10]
#   %bitwise_or_9 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_9]
#   %bitwise_and_42 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_42]
#   %bitwise_and_45 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_45]
#   %bitwise_or_13 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_13]
#   %bitwise_and_53 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_53]
#   %bitwise_or_16 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_16]
#   %bitwise_or_15 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_15]
#   %bitwise_and_64 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_64]
#   %bitwise_and_67 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_67]
#   %bitwise_or_19 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_19]
#   %bitwise_and_75 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_75]
#   %bitwise_or_22 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_22]
#   %bitwise_or_21 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_21]
#   %bitwise_and_86 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_86]
#   %bitwise_and_89 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_89]
#   %bitwise_or_25 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_25]
#   %bitwise_and_97 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_97]
#   %bitwise_or_28 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_28]
#   %bitwise_or_27 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_27]
#   %bitwise_and_108 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_108]
#   %bitwise_and_111 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_111]
#   %bitwise_or_31 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_31]
#   %bitwise_and_119 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_119]
#   %bitwise_or_34 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_34]
#   %bitwise_or_33 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_33]
#   %bitwise_and_130 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_130]
#   %bitwise_and_133 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_133]
#   %bitwise_or_37 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_37]
#   %bitwise_and_141 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_141]
#   %bitwise_or_40 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_40]
#   %bitwise_or_39 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_39]
#   %bitwise_and_152 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_152]
#   %bitwise_and_155 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_155]
#   %bitwise_or_43 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_43]
#   %bitwise_and_163 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_163]
#   %bitwise_or_46 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_46]
#   %bitwise_or_45 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_45]
#   %bitwise_and_174 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_174]
#   %bitwise_and_177 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_177]
#   %bitwise_or_49 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_49]
#   %arg12_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %bitwise_and_186 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_120 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_187 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_186, %bitwise_not_120), kwargs = {})
#   %bitwise_and_160 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_102 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_161 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_160, %bitwise_not_102), kwargs = {})
#   %bitwise_and_138 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_88 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_139 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_138, %bitwise_not_88), kwargs = {})
#   %bitwise_and_116 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_74 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_117 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_116, %bitwise_not_74), kwargs = {})
#   %bitwise_and_94 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_60 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_95 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_94, %bitwise_not_60), kwargs = {})
#   %bitwise_and_72 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_46 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_73 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_72, %bitwise_not_46), kwargs = {})
#   %bitwise_and_50 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_32 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_51 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_50, %bitwise_not_32), kwargs = {})
#   %bitwise_and_28 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_18 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_29 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_28, %bitwise_not_18), kwargs = {})
#   %full_default_1 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024], False), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %bitwise_not_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg10_1,), kwargs = {})
#   %bitwise_and_10 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %bitwise_not_6), kwargs = {})
#   %bitwise_and_11 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_10, %arg11_1), kwargs = {})
#   %select_14 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_not_7 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_14,), kwargs = {})
#   %bitwise_and_12 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_11, %bitwise_not_7), kwargs = {})
#   %bitwise_not : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_1,), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_2,), kwargs = {})
#   %squeeze : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%bitwise_not_1, -1), kwargs = {})
#   %bitwise_or_2 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not, %squeeze), kwargs = {})
#   %select_15 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 0), kwargs = {})
#   %bitwise_and_13 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_12, %select_15), kwargs = {})
#   %bitwise_not_11 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg10_1,), kwargs = {})
#   %bitwise_and_18 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %bitwise_not_11), kwargs = {})
#   %bitwise_not_12 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg11_1,), kwargs = {})
#   %select_20 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_or_5 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_12, %select_20), kwargs = {})
#   %bitwise_and_19 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_18, %bitwise_or_5), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_3,), kwargs = {})
#   %any_4 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_2, -1), kwargs = {})
#   %select_21 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 0), kwargs = {})
#   %bitwise_and_20 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_19, %select_21), kwargs = {})
#   %bitwise_or_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_13, %bitwise_and_20), kwargs = {})
#   %bitwise_or_7 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%full_default_1, %bitwise_or_6), kwargs = {})
#   %bitwise_not_19 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_7,), kwargs = {})
#   %bitwise_and_30 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_29, %bitwise_not_19), kwargs = {})
#   %select_26 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 1), kwargs = {})
#   %le_4 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_26, %clamp_min), kwargs = {})
#   %bitwise_and_31 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_30, %le_4), kwargs = {})
#   %bitwise_and_21 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %arg10_1), kwargs = {})
#   %select_22 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 0), kwargs = {})
#   %bitwise_not_13 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_22,), kwargs = {})
#   %bitwise_and_22 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_21, %bitwise_not_13), kwargs = {})
#   %bitwise_not_16 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_22,), kwargs = {})
#   %bitwise_and_25 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg10_1, %bitwise_not_16), kwargs = {})
#   %select_25 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_and_26 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_19, %select_25), kwargs = {})
#   %bitwise_not_17 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_20,), kwargs = {})
#   %bitwise_and_27 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_26, %bitwise_not_17), kwargs = {})
#   %bitwise_or_10 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_25, %bitwise_and_27), kwargs = {})
#   %bitwise_not_20 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_10,), kwargs = {})
#   %bitwise_and_32 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %bitwise_not_20), kwargs = {})
#   %bitwise_not_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg10_1,), kwargs = {})
#   %bitwise_and_14 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_9, %bitwise_not_8), kwargs = {})
#   %bitwise_and_15 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_14, %arg11_1), kwargs = {})
#   %select_17 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 0), kwargs = {})
#   %bitwise_not_9 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_17,), kwargs = {})
#   %bitwise_and_16 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_15, %bitwise_not_9), kwargs = {})
#   %select_18 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 0), kwargs = {})
#   %bitwise_not_10 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_18,), kwargs = {})
#   %bitwise_and_17 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_16, %bitwise_not_10), kwargs = {})
#   %bitwise_not_3 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_5,), kwargs = {})
#   %any_6 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_3, -1), kwargs = {})
#   %select_23 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 0), kwargs = {})
#   %bitwise_not_14 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_23,), kwargs = {})
#   %bitwise_and_23 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_17, %bitwise_not_14), kwargs = {})
#   %bitwise_or_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_19, %bitwise_and_23), kwargs = {})
#   %bitwise_not_15 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_8,), kwargs = {})
#   %bitwise_and_24 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg11_1, %bitwise_not_15), kwargs = {})
#   %bitwise_or_9 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_24, %bitwise_and_22), kwargs = {})
#   %bitwise_and_33 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_32, %bitwise_or_9), kwargs = {})
#   %select_28 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_not_21 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_28,), kwargs = {})
#   %bitwise_and_34 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_33, %bitwise_not_21), kwargs = {})
#   %select_29 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 1), kwargs = {})
#   %bitwise_and_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_34, %select_29), kwargs = {})
#   %bitwise_not_25 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_10,), kwargs = {})
#   %bitwise_and_40 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %bitwise_not_25), kwargs = {})
#   %bitwise_not_26 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_9,), kwargs = {})
#   %select_34 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_or_11 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_26, %select_34), kwargs = {})
#   %bitwise_and_41 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_40, %bitwise_or_11), kwargs = {})
#   %select_35 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 1), kwargs = {})
#   %bitwise_and_42 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_41, %select_35), kwargs = {})
#   %bitwise_or_12 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_35, %bitwise_and_42), kwargs = {})
#   %bitwise_or_13 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_7, %bitwise_or_12), kwargs = {})
#   %bitwise_not_33 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_13,), kwargs = {})
#   %bitwise_and_52 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_51, %bitwise_not_33), kwargs = {})
#   %select_40 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 2), kwargs = {})
#   %le_5 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_40, %clamp_min), kwargs = {})
#   %bitwise_and_53 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_52, %le_5), kwargs = {})
#   %bitwise_and_43 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %bitwise_or_10), kwargs = {})
#   %select_36 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 1), kwargs = {})
#   %bitwise_not_27 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_36,), kwargs = {})
#   %bitwise_and_44 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_43, %bitwise_not_27), kwargs = {})
#   %bitwise_not_30 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_44,), kwargs = {})
#   %bitwise_and_47 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_10, %bitwise_not_30), kwargs = {})
#   %select_39 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_and_48 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_41, %select_39), kwargs = {})
#   %bitwise_not_31 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_42,), kwargs = {})
#   %bitwise_and_49 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_48, %bitwise_not_31), kwargs = {})
#   %bitwise_or_16 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_47, %bitwise_and_49), kwargs = {})
#   %bitwise_not_34 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_16,), kwargs = {})
#   %bitwise_and_54 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_53, %bitwise_not_34), kwargs = {})
#   %bitwise_not_22 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_10,), kwargs = {})
#   %bitwise_and_36 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %bitwise_not_22), kwargs = {})
#   %bitwise_and_37 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_36, %bitwise_or_9), kwargs = {})
#   %select_31 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 1), kwargs = {})
#   %bitwise_not_23 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_31,), kwargs = {})
#   %bitwise_and_38 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_37, %bitwise_not_23), kwargs = {})
#   %select_32 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 1), kwargs = {})
#   %bitwise_not_24 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_32,), kwargs = {})
#   %bitwise_and_39 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_38, %bitwise_not_24), kwargs = {})
#   %select_37 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 1), kwargs = {})
#   %bitwise_not_28 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_37,), kwargs = {})
#   %bitwise_and_45 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_39, %bitwise_not_28), kwargs = {})
#   %bitwise_or_14 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_41, %bitwise_and_45), kwargs = {})
#   %bitwise_not_29 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_14,), kwargs = {})
#   %bitwise_and_46 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_9, %bitwise_not_29), kwargs = {})
#   %bitwise_or_15 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_46, %bitwise_and_44), kwargs = {})
#   %bitwise_and_55 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_54, %bitwise_or_15), kwargs = {})
#   %select_42 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_not_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_42,), kwargs = {})
#   %bitwise_and_56 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_55, %bitwise_not_35), kwargs = {})
#   %select_43 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 2), kwargs = {})
#   %bitwise_and_57 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_56, %select_43), kwargs = {})
#   %bitwise_not_39 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_16,), kwargs = {})
#   %bitwise_and_62 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_53, %bitwise_not_39), kwargs = {})
#   %bitwise_not_40 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_15,), kwargs = {})
#   %select_48 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_or_17 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_40, %select_48), kwargs = {})
#   %bitwise_and_63 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_62, %bitwise_or_17), kwargs = {})
#   %select_49 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 2), kwargs = {})
#   %bitwise_and_64 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_63, %select_49), kwargs = {})
#   %bitwise_or_18 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_57, %bitwise_and_64), kwargs = {})
#   %bitwise_or_19 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_13, %bitwise_or_18), kwargs = {})
#   %bitwise_not_47 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_19,), kwargs = {})
#   %bitwise_and_74 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_73, %bitwise_not_47), kwargs = {})
#   %select_54 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 3), kwargs = {})
#   %le_6 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_54, %clamp_min), kwargs = {})
#   %bitwise_and_75 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_74, %le_6), kwargs = {})
#   %bitwise_and_65 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_53, %bitwise_or_16), kwargs = {})
#   %select_50 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 2), kwargs = {})
#   %bitwise_not_41 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_50,), kwargs = {})
#   %bitwise_and_66 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_65, %bitwise_not_41), kwargs = {})
#   %bitwise_not_44 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_66,), kwargs = {})
#   %bitwise_and_69 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_16, %bitwise_not_44), kwargs = {})
#   %select_53 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_and_70 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_63, %select_53), kwargs = {})
#   %bitwise_not_45 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_64,), kwargs = {})
#   %bitwise_and_71 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_70, %bitwise_not_45), kwargs = {})
#   %bitwise_or_22 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_69, %bitwise_and_71), kwargs = {})
#   %bitwise_not_48 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_22,), kwargs = {})
#   %bitwise_and_76 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_75, %bitwise_not_48), kwargs = {})
#   %bitwise_not_36 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_16,), kwargs = {})
#   %bitwise_and_58 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_53, %bitwise_not_36), kwargs = {})
#   %bitwise_and_59 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_58, %bitwise_or_15), kwargs = {})
#   %select_45 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 2), kwargs = {})
#   %bitwise_not_37 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_45,), kwargs = {})
#   %bitwise_and_60 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_59, %bitwise_not_37), kwargs = {})
#   %select_46 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 2), kwargs = {})
#   %bitwise_not_38 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_46,), kwargs = {})
#   %bitwise_and_61 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_60, %bitwise_not_38), kwargs = {})
#   %select_51 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 2), kwargs = {})
#   %bitwise_not_42 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_51,), kwargs = {})
#   %bitwise_and_67 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_61, %bitwise_not_42), kwargs = {})
#   %bitwise_or_20 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_63, %bitwise_and_67), kwargs = {})
#   %bitwise_not_43 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_20,), kwargs = {})
#   %bitwise_and_68 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_15, %bitwise_not_43), kwargs = {})
#   %bitwise_or_21 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_68, %bitwise_and_66), kwargs = {})
#   %bitwise_and_77 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_76, %bitwise_or_21), kwargs = {})
#   %select_56 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_not_49 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_56,), kwargs = {})
#   %bitwise_and_78 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_77, %bitwise_not_49), kwargs = {})
#   %select_57 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 3), kwargs = {})
#   %bitwise_and_79 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_78, %select_57), kwargs = {})
#   %bitwise_not_53 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_22,), kwargs = {})
#   %bitwise_and_84 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_75, %bitwise_not_53), kwargs = {})
#   %bitwise_not_54 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_21,), kwargs = {})
#   %select_62 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_or_23 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_54, %select_62), kwargs = {})
#   %bitwise_and_85 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_84, %bitwise_or_23), kwargs = {})
#   %select_63 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 3), kwargs = {})
#   %bitwise_and_86 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_85, %select_63), kwargs = {})
#   %bitwise_or_24 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_79, %bitwise_and_86), kwargs = {})
#   %bitwise_or_25 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_19, %bitwise_or_24), kwargs = {})
#   %bitwise_not_61 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_25,), kwargs = {})
#   %bitwise_and_96 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_95, %bitwise_not_61), kwargs = {})
#   %select_68 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 4), kwargs = {})
#   %le_7 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_68, %clamp_min), kwargs = {})
#   %bitwise_and_97 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_96, %le_7), kwargs = {})
#   %bitwise_and_87 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_75, %bitwise_or_22), kwargs = {})
#   %select_64 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 3), kwargs = {})
#   %bitwise_not_55 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_64,), kwargs = {})
#   %bitwise_and_88 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_87, %bitwise_not_55), kwargs = {})
#   %bitwise_not_58 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_88,), kwargs = {})
#   %bitwise_and_91 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_22, %bitwise_not_58), kwargs = {})
#   %select_67 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_and_92 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_85, %select_67), kwargs = {})
#   %bitwise_not_59 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_86,), kwargs = {})
#   %bitwise_and_93 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_92, %bitwise_not_59), kwargs = {})
#   %bitwise_or_28 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_91, %bitwise_and_93), kwargs = {})
#   %bitwise_not_62 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_28,), kwargs = {})
#   %bitwise_and_98 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_97, %bitwise_not_62), kwargs = {})
#   %bitwise_not_50 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_22,), kwargs = {})
#   %bitwise_and_80 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_75, %bitwise_not_50), kwargs = {})
#   %bitwise_and_81 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_80, %bitwise_or_21), kwargs = {})
#   %select_59 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 3), kwargs = {})
#   %bitwise_not_51 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_59,), kwargs = {})
#   %bitwise_and_82 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_81, %bitwise_not_51), kwargs = {})
#   %select_60 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 3), kwargs = {})
#   %bitwise_not_52 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_60,), kwargs = {})
#   %bitwise_and_83 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %bitwise_not_52), kwargs = {})
#   %select_65 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 3), kwargs = {})
#   %bitwise_not_56 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_65,), kwargs = {})
#   %bitwise_and_89 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_83, %bitwise_not_56), kwargs = {})
#   %bitwise_or_26 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_85, %bitwise_and_89), kwargs = {})
#   %bitwise_not_57 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_26,), kwargs = {})
#   %bitwise_and_90 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_21, %bitwise_not_57), kwargs = {})
#   %bitwise_or_27 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_90, %bitwise_and_88), kwargs = {})
#   %bitwise_and_99 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_98, %bitwise_or_27), kwargs = {})
#   %select_70 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_not_63 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_70,), kwargs = {})
#   %bitwise_and_100 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_99, %bitwise_not_63), kwargs = {})
#   %select_71 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 4), kwargs = {})
#   %bitwise_and_101 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_100, %select_71), kwargs = {})
#   %bitwise_not_67 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_28,), kwargs = {})
#   %bitwise_and_106 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_97, %bitwise_not_67), kwargs = {})
#   %bitwise_not_68 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_27,), kwargs = {})
#   %select_76 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_or_29 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_68, %select_76), kwargs = {})
#   %bitwise_and_107 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_106, %bitwise_or_29), kwargs = {})
#   %select_77 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 4), kwargs = {})
#   %bitwise_and_108 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_107, %select_77), kwargs = {})
#   %bitwise_or_30 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_101, %bitwise_and_108), kwargs = {})
#   %bitwise_or_31 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_25, %bitwise_or_30), kwargs = {})
#   %bitwise_not_75 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_31,), kwargs = {})
#   %bitwise_and_118 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_117, %bitwise_not_75), kwargs = {})
#   %select_82 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 5), kwargs = {})
#   %le_8 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_82, %clamp_min), kwargs = {})
#   %bitwise_and_119 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_118, %le_8), kwargs = {})
#   %bitwise_and_109 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_97, %bitwise_or_28), kwargs = {})
#   %select_78 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 4), kwargs = {})
#   %bitwise_not_69 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_78,), kwargs = {})
#   %bitwise_and_110 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_109, %bitwise_not_69), kwargs = {})
#   %bitwise_not_72 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_110,), kwargs = {})
#   %bitwise_and_113 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_28, %bitwise_not_72), kwargs = {})
#   %select_81 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_and_114 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_107, %select_81), kwargs = {})
#   %bitwise_not_73 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_108,), kwargs = {})
#   %bitwise_and_115 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_114, %bitwise_not_73), kwargs = {})
#   %bitwise_or_34 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_113, %bitwise_and_115), kwargs = {})
#   %bitwise_not_76 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_34,), kwargs = {})
#   %bitwise_and_120 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_119, %bitwise_not_76), kwargs = {})
#   %bitwise_not_64 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_28,), kwargs = {})
#   %bitwise_and_102 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_97, %bitwise_not_64), kwargs = {})
#   %bitwise_and_103 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_102, %bitwise_or_27), kwargs = {})
#   %select_73 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 4), kwargs = {})
#   %bitwise_not_65 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_73,), kwargs = {})
#   %bitwise_and_104 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_103, %bitwise_not_65), kwargs = {})
#   %select_74 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 4), kwargs = {})
#   %bitwise_not_66 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_74,), kwargs = {})
#   %bitwise_and_105 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_104, %bitwise_not_66), kwargs = {})
#   %select_79 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 4), kwargs = {})
#   %bitwise_not_70 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_79,), kwargs = {})
#   %bitwise_and_111 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_105, %bitwise_not_70), kwargs = {})
#   %bitwise_or_32 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_107, %bitwise_and_111), kwargs = {})
#   %bitwise_not_71 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_32,), kwargs = {})
#   %bitwise_and_112 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_27, %bitwise_not_71), kwargs = {})
#   %bitwise_or_33 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_112, %bitwise_and_110), kwargs = {})
#   %bitwise_and_121 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_120, %bitwise_or_33), kwargs = {})
#   %select_84 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_not_77 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_84,), kwargs = {})
#   %bitwise_and_122 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_121, %bitwise_not_77), kwargs = {})
#   %select_85 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 5), kwargs = {})
#   %bitwise_and_123 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_122, %select_85), kwargs = {})
#   %bitwise_not_81 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_34,), kwargs = {})
#   %bitwise_and_128 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_119, %bitwise_not_81), kwargs = {})
#   %bitwise_not_82 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_33,), kwargs = {})
#   %select_90 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_or_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_82, %select_90), kwargs = {})
#   %bitwise_and_129 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_128, %bitwise_or_35), kwargs = {})
#   %select_91 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 5), kwargs = {})
#   %bitwise_and_130 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_129, %select_91), kwargs = {})
#   %bitwise_or_36 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_123, %bitwise_and_130), kwargs = {})
#   %bitwise_or_37 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_31, %bitwise_or_36), kwargs = {})
#   %bitwise_not_89 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_37,), kwargs = {})
#   %bitwise_and_140 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_139, %bitwise_not_89), kwargs = {})
#   %select_96 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 6), kwargs = {})
#   %le_9 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_96, %clamp_min), kwargs = {})
#   %bitwise_and_141 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_140, %le_9), kwargs = {})
#   %bitwise_and_131 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_119, %bitwise_or_34), kwargs = {})
#   %select_92 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 5), kwargs = {})
#   %bitwise_not_83 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_92,), kwargs = {})
#   %bitwise_and_132 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_131, %bitwise_not_83), kwargs = {})
#   %bitwise_not_86 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_132,), kwargs = {})
#   %bitwise_and_135 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_34, %bitwise_not_86), kwargs = {})
#   %select_95 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_and_136 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_129, %select_95), kwargs = {})
#   %bitwise_not_87 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_130,), kwargs = {})
#   %bitwise_and_137 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_136, %bitwise_not_87), kwargs = {})
#   %bitwise_or_40 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_135, %bitwise_and_137), kwargs = {})
#   %bitwise_not_90 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_40,), kwargs = {})
#   %bitwise_and_142 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_141, %bitwise_not_90), kwargs = {})
#   %bitwise_not_78 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_34,), kwargs = {})
#   %bitwise_and_124 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_119, %bitwise_not_78), kwargs = {})
#   %bitwise_and_125 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_124, %bitwise_or_33), kwargs = {})
#   %select_87 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 5), kwargs = {})
#   %bitwise_not_79 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_87,), kwargs = {})
#   %bitwise_and_126 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_125, %bitwise_not_79), kwargs = {})
#   %select_88 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 5), kwargs = {})
#   %bitwise_not_80 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_88,), kwargs = {})
#   %bitwise_and_127 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_126, %bitwise_not_80), kwargs = {})
#   %select_93 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 5), kwargs = {})
#   %bitwise_not_84 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_93,), kwargs = {})
#   %bitwise_and_133 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_127, %bitwise_not_84), kwargs = {})
#   %bitwise_or_38 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_129, %bitwise_and_133), kwargs = {})
#   %bitwise_not_85 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_38,), kwargs = {})
#   %bitwise_and_134 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_33, %bitwise_not_85), kwargs = {})
#   %bitwise_or_39 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_134, %bitwise_and_132), kwargs = {})
#   %bitwise_and_143 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_142, %bitwise_or_39), kwargs = {})
#   %select_98 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_not_91 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_98,), kwargs = {})
#   %bitwise_and_144 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_143, %bitwise_not_91), kwargs = {})
#   %select_99 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 6), kwargs = {})
#   %bitwise_and_145 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_144, %select_99), kwargs = {})
#   %bitwise_not_95 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_40,), kwargs = {})
#   %bitwise_and_150 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_141, %bitwise_not_95), kwargs = {})
#   %bitwise_not_96 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_39,), kwargs = {})
#   %select_104 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_or_41 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_96, %select_104), kwargs = {})
#   %bitwise_and_151 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_150, %bitwise_or_41), kwargs = {})
#   %select_105 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 6), kwargs = {})
#   %bitwise_and_152 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_151, %select_105), kwargs = {})
#   %bitwise_or_42 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_145, %bitwise_and_152), kwargs = {})
#   %bitwise_or_43 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_37, %bitwise_or_42), kwargs = {})
#   %bitwise_not_103 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_43,), kwargs = {})
#   %bitwise_and_162 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_161, %bitwise_not_103), kwargs = {})
#   %select_110 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg6_1, 0, 7), kwargs = {})
#   %le_10 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_110, %clamp_min), kwargs = {})
#   %bitwise_and_163 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_162, %le_10), kwargs = {})
#   %bitwise_and_153 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_141, %bitwise_or_40), kwargs = {})
#   %select_106 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 6), kwargs = {})
#   %bitwise_not_97 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_106,), kwargs = {})
#   %bitwise_and_154 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_153, %bitwise_not_97), kwargs = {})
#   %bitwise_not_100 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_154,), kwargs = {})
#   %bitwise_and_157 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_40, %bitwise_not_100), kwargs = {})
#   %select_109 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_and_158 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_151, %select_109), kwargs = {})
#   %bitwise_not_101 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_152,), kwargs = {})
#   %bitwise_and_159 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_158, %bitwise_not_101), kwargs = {})
#   %bitwise_or_46 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_157, %bitwise_and_159), kwargs = {})
#   %bitwise_not_104 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_46,), kwargs = {})
#   %bitwise_and_164 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_163, %bitwise_not_104), kwargs = {})
#   %bitwise_not_92 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_40,), kwargs = {})
#   %bitwise_and_146 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_141, %bitwise_not_92), kwargs = {})
#   %bitwise_and_147 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_146, %bitwise_or_39), kwargs = {})
#   %select_101 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 6), kwargs = {})
#   %bitwise_not_93 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_101,), kwargs = {})
#   %bitwise_and_148 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_147, %bitwise_not_93), kwargs = {})
#   %select_102 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 6), kwargs = {})
#   %bitwise_not_94 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_102,), kwargs = {})
#   %bitwise_and_149 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_148, %bitwise_not_94), kwargs = {})
#   %select_107 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 6), kwargs = {})
#   %bitwise_not_98 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_107,), kwargs = {})
#   %bitwise_and_155 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_149, %bitwise_not_98), kwargs = {})
#   %bitwise_or_44 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_151, %bitwise_and_155), kwargs = {})
#   %bitwise_not_99 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_44,), kwargs = {})
#   %bitwise_and_156 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_39, %bitwise_not_99), kwargs = {})
#   %bitwise_or_45 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_156, %bitwise_and_154), kwargs = {})
#   %bitwise_and_165 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_164, %bitwise_or_45), kwargs = {})
#   %select_112 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_not_105 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_112,), kwargs = {})
#   %bitwise_and_166 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_165, %bitwise_not_105), kwargs = {})
#   %select_113 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 7), kwargs = {})
#   %bitwise_and_167 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_166, %select_113), kwargs = {})
#   %bitwise_not_109 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_46,), kwargs = {})
#   %bitwise_and_172 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_163, %bitwise_not_109), kwargs = {})
#   %bitwise_not_110 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_45,), kwargs = {})
#   %select_118 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_or_47 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_110, %select_118), kwargs = {})
#   %bitwise_and_173 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_172, %bitwise_or_47), kwargs = {})
#   %select_119 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_4, 1, 7), kwargs = {})
#   %bitwise_and_174 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_173, %select_119), kwargs = {})
#   %bitwise_or_48 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_167, %bitwise_and_174), kwargs = {})
#   %bitwise_or_49 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_43, %bitwise_or_48), kwargs = {})
#   %bitwise_not_121 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_49,), kwargs = {})
#   %bitwise_and_188 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_187, %bitwise_not_121), kwargs = {})
#   %select_136 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 0), kwargs = {})
#   %le_13 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_136, %clamp_min), kwargs = {})
#   %bitwise_and_189 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_188, %le_13), kwargs = {})
#   %bitwise_and_175 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_163, %bitwise_or_46), kwargs = {})
#   %select_120 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not, 1, 7), kwargs = {})
#   %bitwise_not_111 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_120,), kwargs = {})
#   %bitwise_and_176 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_175, %bitwise_not_111), kwargs = {})
#   %bitwise_not_114 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_176,), kwargs = {})
#   %bitwise_and_179 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_46, %bitwise_not_114), kwargs = {})
#   %select_123 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_and_180 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_173, %select_123), kwargs = {})
#   %bitwise_not_115 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_174,), kwargs = {})
#   %bitwise_and_181 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_180, %bitwise_not_115), kwargs = {})
#   %bitwise_or_52 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_179, %bitwise_and_181), kwargs = {})
#   %bitwise_not_106 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_46,), kwargs = {})
#   %bitwise_and_168 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_163, %bitwise_not_106), kwargs = {})
#   %bitwise_and_169 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_168, %bitwise_or_45), kwargs = {})
#   %select_115 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_5, 1, 7), kwargs = {})
#   %bitwise_not_107 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_115,), kwargs = {})
#   %bitwise_and_170 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_169, %bitwise_not_107), kwargs = {})
#   %select_116 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_2, 1, 7), kwargs = {})
#   %bitwise_not_108 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_116,), kwargs = {})
#   %bitwise_and_171 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_170, %bitwise_not_108), kwargs = {})
#   %select_121 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_6, 1, 7), kwargs = {})
#   %bitwise_not_112 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_121,), kwargs = {})
#   %bitwise_and_177 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_171, %bitwise_not_112), kwargs = {})
#   %bitwise_or_50 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_173, %bitwise_and_177), kwargs = {})
#   %bitwise_not_113 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_50,), kwargs = {})
#   %bitwise_and_178 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_45, %bitwise_not_113), kwargs = {})
#   %bitwise_or_51 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_178, %bitwise_and_176), kwargs = {})
#   return %bitwise_and_20,%bitwise_or_7,%bitwise_or_10,%bitwise_and_23,%bitwise_or_9,%bitwise_and_31,%bitwise_and_42,%bitwise_or_13,%bitwise_or_16,%bitwise_and_45,%bitwise_or_15,%bitwise_and_53,%bitwise_and_64,%bitwise_or_19,%bitwise_or_22,%bitwise_and_67,%bitwise_or_21,%bitwise_and_75,%bitwise_and_86,%bitwise_or_25,%bitwise_or_28,%bitwise_and_89,%bitwise_or_27,%bitwise_and_97,%bitwise_and_108,%bitwise_or_31,%bitwise_or_34,%bitwise_and_111,%bitwise_or_33,%bitwise_and_119,%bitwise_and_130,%bitwise_or_37,%bitwise_or_40,%bitwise_and_133,%bitwise_or_39,%bitwise_and_141,%bitwise_and_152,%bitwise_or_43,%bitwise_or_46,%bitwise_and_155,%bitwise_or_45,%bitwise_and_163,%bitwise_and_174,%bitwise_or_49,%bitwise_or_52,%bitwise_and_177,%bitwise_or_51,%bitwise_and_189
triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_zeros_like_20 = async_compile.triton('triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_zeros_like_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i64', 'in_ptr12': '*fp64', 'in_ptr13': '*i64', 'out_ptr22': '*i1', 'out_ptr23': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_zeros_like_20', 'mutated_arg_names': ['in_out_ptr1', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 87, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22528}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_zeros_like_20(in_out_ptr1, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp13 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp27 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp29 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp51 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp56 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp67 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp68 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp70 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp75 = tl.load(in_ptr11 + (1))
    tmp76 = tl.broadcast_to(tmp75, [XBLOCK])
    tmp78 = tl.load(in_ptr12 + (x0), xmask)
    tmp84 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp87 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp91 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp105 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp107 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp124 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp128 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp133 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr11 + (2))
    tmp147 = tl.broadcast_to(tmp146, [XBLOCK])
    tmp154 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp157 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp161 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp175 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp177 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp194 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp198 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp203 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr11 + (3))
    tmp217 = tl.broadcast_to(tmp216, [XBLOCK])
    tmp224 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp227 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp231 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp236 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp245 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp247 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp268 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp286 = tl.load(in_ptr11 + (4))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp294 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp297 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp301 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp317 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp338 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp343 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp356 = tl.load(in_ptr11 + (5))
    tmp357 = tl.broadcast_to(tmp356, [XBLOCK])
    tmp364 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp367 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp371 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp376 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp385 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp387 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp413 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp426 = tl.load(in_ptr11 + (6))
    tmp427 = tl.broadcast_to(tmp426, [XBLOCK])
    tmp434 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp437 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp441 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp446 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp455 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp457 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp474 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp478 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp483 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp496 = tl.load(in_ptr11 + (7))
    tmp497 = tl.broadcast_to(tmp496, [XBLOCK])
    tmp504 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp511 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp516 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp525 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp527 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp544 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp548 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp553 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp566 = tl.load(in_ptr13 + (0))
    tmp567 = tl.broadcast_to(tmp566, [XBLOCK])
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9 == 0
    tmp11 = tmp10.to(tl.int64)
    tmp12 = (tmp11 != 0)
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp12 | tmp16
    tmp19 = tmp18 == 0
    tmp20 = tmp19.to(tl.int64)
    tmp21 = (tmp20 != 0)
    tmp22 = tmp17 | tmp21
    tmp23 = tmp8 & tmp22
    tmp24 = tmp3 & tmp4
    tmp25 = tmp6 == 0
    tmp26 = tmp24 & tmp25
    tmp28 = tmp27 == 0
    tmp30 = tmp29 == 0
    tmp31 = tmp28 | tmp30
    tmp32 = tmp26 & tmp31
    tmp33 = tmp32 | tmp23
    tmp34 = tl.full([1], False, tl.int1)
    tmp35 = tmp34 | tmp33
    tmp36 = tmp0 & tmp1
    tmp37 = tmp28 == 0
    tmp38 = tmp36 & tmp37
    tmp39 = tmp38 == 0
    tmp40 = tmp1 & tmp39
    tmp41 = tmp8 & tmp6
    tmp42 = tmp23 == 0
    tmp43 = tmp41 & tmp42
    tmp44 = tmp40 | tmp43
    tmp45 = tmp31 == 0
    tmp46 = tmp26 & tmp45
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp52 = tmp51 == 0
    tmp53 = tmp52.to(tl.int64)
    tmp54 = (tmp53 != 0)
    tmp55 = tmp50 | tmp54
    tmp57 = tmp56 == 0
    tmp58 = tmp57.to(tl.int64)
    tmp59 = (tmp58 != 0)
    tmp60 = tmp55 | tmp59
    tmp61 = tmp60 == 0
    tmp62 = tmp46 & tmp61
    tmp63 = tmp8 | tmp62
    tmp64 = tmp63 == 0
    tmp65 = tmp4 & tmp64
    tmp66 = tmp65 | tmp38
    tmp69 = tmp67 & tmp68
    tmp71 = tmp70 == 0
    tmp72 = tmp69 & tmp71
    tmp73 = tmp35 == 0
    tmp74 = tmp72 & tmp73
    tmp77 = tmp76.to(tl.float64)
    tmp79 = tmp77 <= tmp78
    tmp80 = tmp74 & tmp79
    tmp81 = tmp44 == 0
    tmp82 = tmp80 & tmp81
    tmp83 = tmp66 == 0
    tmp85 = tmp83 | tmp84
    tmp86 = tmp82 & tmp85
    tmp88 = tmp87 == 0
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp92 = tmp91 == 0
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp90 | tmp94
    tmp97 = tmp96 == 0
    tmp98 = tmp97.to(tl.int64)
    tmp99 = (tmp98 != 0)
    tmp100 = tmp95 | tmp99
    tmp101 = tmp86 & tmp100
    tmp102 = tmp82 & tmp66
    tmp103 = tmp84 == 0
    tmp104 = tmp102 & tmp103
    tmp106 = tmp105 == 0
    tmp108 = tmp107 == 0
    tmp109 = tmp106 | tmp108
    tmp110 = tmp104 & tmp109
    tmp111 = tmp110 | tmp101
    tmp112 = tmp35 | tmp111
    tmp113 = tmp80 & tmp44
    tmp114 = tmp106 == 0
    tmp115 = tmp113 & tmp114
    tmp116 = tmp115 == 0
    tmp117 = tmp44 & tmp116
    tmp118 = tmp86 & tmp84
    tmp119 = tmp101 == 0
    tmp120 = tmp118 & tmp119
    tmp121 = tmp117 | tmp120
    tmp122 = tmp109 == 0
    tmp123 = tmp104 & tmp122
    tmp125 = tmp124 == 0
    tmp126 = tmp125.to(tl.int64)
    tmp127 = (tmp126 != 0)
    tmp129 = tmp128 == 0
    tmp130 = tmp129.to(tl.int64)
    tmp131 = (tmp130 != 0)
    tmp132 = tmp127 | tmp131
    tmp134 = tmp133 == 0
    tmp135 = tmp134.to(tl.int64)
    tmp136 = (tmp135 != 0)
    tmp137 = tmp132 | tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp123 & tmp138
    tmp140 = tmp86 | tmp139
    tmp141 = tmp140 == 0
    tmp142 = tmp66 & tmp141
    tmp143 = tmp142 | tmp115
    tmp144 = tmp112 == 0
    tmp145 = tmp72 & tmp144
    tmp148 = tmp147.to(tl.float64)
    tmp149 = tmp148 <= tmp78
    tmp150 = tmp145 & tmp149
    tmp151 = tmp121 == 0
    tmp152 = tmp150 & tmp151
    tmp153 = tmp143 == 0
    tmp155 = tmp153 | tmp154
    tmp156 = tmp152 & tmp155
    tmp158 = tmp157 == 0
    tmp159 = tmp158.to(tl.int64)
    tmp160 = (tmp159 != 0)
    tmp162 = tmp161 == 0
    tmp163 = tmp162.to(tl.int64)
    tmp164 = (tmp163 != 0)
    tmp165 = tmp160 | tmp164
    tmp167 = tmp166 == 0
    tmp168 = tmp167.to(tl.int64)
    tmp169 = (tmp168 != 0)
    tmp170 = tmp165 | tmp169
    tmp171 = tmp156 & tmp170
    tmp172 = tmp152 & tmp143
    tmp173 = tmp154 == 0
    tmp174 = tmp172 & tmp173
    tmp176 = tmp175 == 0
    tmp178 = tmp177 == 0
    tmp179 = tmp176 | tmp178
    tmp180 = tmp174 & tmp179
    tmp181 = tmp180 | tmp171
    tmp182 = tmp112 | tmp181
    tmp183 = tmp150 & tmp121
    tmp184 = tmp176 == 0
    tmp185 = tmp183 & tmp184
    tmp186 = tmp185 == 0
    tmp187 = tmp121 & tmp186
    tmp188 = tmp156 & tmp154
    tmp189 = tmp171 == 0
    tmp190 = tmp188 & tmp189
    tmp191 = tmp187 | tmp190
    tmp192 = tmp179 == 0
    tmp193 = tmp174 & tmp192
    tmp195 = tmp194 == 0
    tmp196 = tmp195.to(tl.int64)
    tmp197 = (tmp196 != 0)
    tmp199 = tmp198 == 0
    tmp200 = tmp199.to(tl.int64)
    tmp201 = (tmp200 != 0)
    tmp202 = tmp197 | tmp201
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp202 | tmp206
    tmp208 = tmp207 == 0
    tmp209 = tmp193 & tmp208
    tmp210 = tmp156 | tmp209
    tmp211 = tmp210 == 0
    tmp212 = tmp143 & tmp211
    tmp213 = tmp212 | tmp185
    tmp214 = tmp182 == 0
    tmp215 = tmp72 & tmp214
    tmp218 = tmp217.to(tl.float64)
    tmp219 = tmp218 <= tmp78
    tmp220 = tmp215 & tmp219
    tmp221 = tmp191 == 0
    tmp222 = tmp220 & tmp221
    tmp223 = tmp213 == 0
    tmp225 = tmp223 | tmp224
    tmp226 = tmp222 & tmp225
    tmp228 = tmp227 == 0
    tmp229 = tmp228.to(tl.int64)
    tmp230 = (tmp229 != 0)
    tmp232 = tmp231 == 0
    tmp233 = tmp232.to(tl.int64)
    tmp234 = (tmp233 != 0)
    tmp235 = tmp230 | tmp234
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp235 | tmp239
    tmp241 = tmp226 & tmp240
    tmp242 = tmp222 & tmp213
    tmp243 = tmp224 == 0
    tmp244 = tmp242 & tmp243
    tmp246 = tmp245 == 0
    tmp248 = tmp247 == 0
    tmp249 = tmp246 | tmp248
    tmp250 = tmp244 & tmp249
    tmp251 = tmp250 | tmp241
    tmp252 = tmp182 | tmp251
    tmp253 = tmp220 & tmp191
    tmp254 = tmp246 == 0
    tmp255 = tmp253 & tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp191 & tmp256
    tmp258 = tmp226 & tmp224
    tmp259 = tmp241 == 0
    tmp260 = tmp258 & tmp259
    tmp261 = tmp257 | tmp260
    tmp262 = tmp249 == 0
    tmp263 = tmp244 & tmp262
    tmp265 = tmp264 == 0
    tmp266 = tmp265.to(tl.int64)
    tmp267 = (tmp266 != 0)
    tmp269 = tmp268 == 0
    tmp270 = tmp269.to(tl.int64)
    tmp271 = (tmp270 != 0)
    tmp272 = tmp267 | tmp271
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp277 = tmp272 | tmp276
    tmp278 = tmp277 == 0
    tmp279 = tmp263 & tmp278
    tmp280 = tmp226 | tmp279
    tmp281 = tmp280 == 0
    tmp282 = tmp213 & tmp281
    tmp283 = tmp282 | tmp255
    tmp284 = tmp252 == 0
    tmp285 = tmp72 & tmp284
    tmp288 = tmp287.to(tl.float64)
    tmp289 = tmp288 <= tmp78
    tmp290 = tmp285 & tmp289
    tmp291 = tmp261 == 0
    tmp292 = tmp290 & tmp291
    tmp293 = tmp283 == 0
    tmp295 = tmp293 | tmp294
    tmp296 = tmp292 & tmp295
    tmp298 = tmp297 == 0
    tmp299 = tmp298.to(tl.int64)
    tmp300 = (tmp299 != 0)
    tmp302 = tmp301 == 0
    tmp303 = tmp302.to(tl.int64)
    tmp304 = (tmp303 != 0)
    tmp305 = tmp300 | tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp310 = tmp305 | tmp309
    tmp311 = tmp296 & tmp310
    tmp312 = tmp292 & tmp283
    tmp313 = tmp294 == 0
    tmp314 = tmp312 & tmp313
    tmp316 = tmp315 == 0
    tmp318 = tmp317 == 0
    tmp319 = tmp316 | tmp318
    tmp320 = tmp314 & tmp319
    tmp321 = tmp320 | tmp311
    tmp322 = tmp252 | tmp321
    tmp323 = tmp290 & tmp261
    tmp324 = tmp316 == 0
    tmp325 = tmp323 & tmp324
    tmp326 = tmp325 == 0
    tmp327 = tmp261 & tmp326
    tmp328 = tmp296 & tmp294
    tmp329 = tmp311 == 0
    tmp330 = tmp328 & tmp329
    tmp331 = tmp327 | tmp330
    tmp332 = tmp319 == 0
    tmp333 = tmp314 & tmp332
    tmp335 = tmp334 == 0
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp339 = tmp338 == 0
    tmp340 = tmp339.to(tl.int64)
    tmp341 = (tmp340 != 0)
    tmp342 = tmp337 | tmp341
    tmp344 = tmp343 == 0
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp342 | tmp346
    tmp348 = tmp347 == 0
    tmp349 = tmp333 & tmp348
    tmp350 = tmp296 | tmp349
    tmp351 = tmp350 == 0
    tmp352 = tmp283 & tmp351
    tmp353 = tmp352 | tmp325
    tmp354 = tmp322 == 0
    tmp355 = tmp72 & tmp354
    tmp358 = tmp357.to(tl.float64)
    tmp359 = tmp358 <= tmp78
    tmp360 = tmp355 & tmp359
    tmp361 = tmp331 == 0
    tmp362 = tmp360 & tmp361
    tmp363 = tmp353 == 0
    tmp365 = tmp363 | tmp364
    tmp366 = tmp362 & tmp365
    tmp368 = tmp367 == 0
    tmp369 = tmp368.to(tl.int64)
    tmp370 = (tmp369 != 0)
    tmp372 = tmp371 == 0
    tmp373 = tmp372.to(tl.int64)
    tmp374 = (tmp373 != 0)
    tmp375 = tmp370 | tmp374
    tmp377 = tmp376 == 0
    tmp378 = tmp377.to(tl.int64)
    tmp379 = (tmp378 != 0)
    tmp380 = tmp375 | tmp379
    tmp381 = tmp366 & tmp380
    tmp382 = tmp362 & tmp353
    tmp383 = tmp364 == 0
    tmp384 = tmp382 & tmp383
    tmp386 = tmp385 == 0
    tmp388 = tmp387 == 0
    tmp389 = tmp386 | tmp388
    tmp390 = tmp384 & tmp389
    tmp391 = tmp390 | tmp381
    tmp392 = tmp322 | tmp391
    tmp393 = tmp360 & tmp331
    tmp394 = tmp386 == 0
    tmp395 = tmp393 & tmp394
    tmp396 = tmp395 == 0
    tmp397 = tmp331 & tmp396
    tmp398 = tmp366 & tmp364
    tmp399 = tmp381 == 0
    tmp400 = tmp398 & tmp399
    tmp401 = tmp397 | tmp400
    tmp402 = tmp389 == 0
    tmp403 = tmp384 & tmp402
    tmp405 = tmp404 == 0
    tmp406 = tmp405.to(tl.int64)
    tmp407 = (tmp406 != 0)
    tmp409 = tmp408 == 0
    tmp410 = tmp409.to(tl.int64)
    tmp411 = (tmp410 != 0)
    tmp412 = tmp407 | tmp411
    tmp414 = tmp413 == 0
    tmp415 = tmp414.to(tl.int64)
    tmp416 = (tmp415 != 0)
    tmp417 = tmp412 | tmp416
    tmp418 = tmp417 == 0
    tmp419 = tmp403 & tmp418
    tmp420 = tmp366 | tmp419
    tmp421 = tmp420 == 0
    tmp422 = tmp353 & tmp421
    tmp423 = tmp422 | tmp395
    tmp424 = tmp392 == 0
    tmp425 = tmp72 & tmp424
    tmp428 = tmp427.to(tl.float64)
    tmp429 = tmp428 <= tmp78
    tmp430 = tmp425 & tmp429
    tmp431 = tmp401 == 0
    tmp432 = tmp430 & tmp431
    tmp433 = tmp423 == 0
    tmp435 = tmp433 | tmp434
    tmp436 = tmp432 & tmp435
    tmp438 = tmp437 == 0
    tmp439 = tmp438.to(tl.int64)
    tmp440 = (tmp439 != 0)
    tmp442 = tmp441 == 0
    tmp443 = tmp442.to(tl.int64)
    tmp444 = (tmp443 != 0)
    tmp445 = tmp440 | tmp444
    tmp447 = tmp446 == 0
    tmp448 = tmp447.to(tl.int64)
    tmp449 = (tmp448 != 0)
    tmp450 = tmp445 | tmp449
    tmp451 = tmp436 & tmp450
    tmp452 = tmp432 & tmp423
    tmp453 = tmp434 == 0
    tmp454 = tmp452 & tmp453
    tmp456 = tmp455 == 0
    tmp458 = tmp457 == 0
    tmp459 = tmp456 | tmp458
    tmp460 = tmp454 & tmp459
    tmp461 = tmp460 | tmp451
    tmp462 = tmp392 | tmp461
    tmp463 = tmp430 & tmp401
    tmp464 = tmp456 == 0
    tmp465 = tmp463 & tmp464
    tmp466 = tmp465 == 0
    tmp467 = tmp401 & tmp466
    tmp468 = tmp436 & tmp434
    tmp469 = tmp451 == 0
    tmp470 = tmp468 & tmp469
    tmp471 = tmp467 | tmp470
    tmp472 = tmp459 == 0
    tmp473 = tmp454 & tmp472
    tmp475 = tmp474 == 0
    tmp476 = tmp475.to(tl.int64)
    tmp477 = (tmp476 != 0)
    tmp479 = tmp478 == 0
    tmp480 = tmp479.to(tl.int64)
    tmp481 = (tmp480 != 0)
    tmp482 = tmp477 | tmp481
    tmp484 = tmp483 == 0
    tmp485 = tmp484.to(tl.int64)
    tmp486 = (tmp485 != 0)
    tmp487 = tmp482 | tmp486
    tmp488 = tmp487 == 0
    tmp489 = tmp473 & tmp488
    tmp490 = tmp436 | tmp489
    tmp491 = tmp490 == 0
    tmp492 = tmp423 & tmp491
    tmp493 = tmp492 | tmp465
    tmp494 = tmp462 == 0
    tmp495 = tmp72 & tmp494
    tmp498 = tmp497.to(tl.float64)
    tmp499 = tmp498 <= tmp78
    tmp500 = tmp495 & tmp499
    tmp501 = tmp471 == 0
    tmp502 = tmp500 & tmp501
    tmp503 = tmp493 == 0
    tmp505 = tmp503 | tmp504
    tmp506 = tmp502 & tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp512 = tmp511 == 0
    tmp513 = tmp512.to(tl.int64)
    tmp514 = (tmp513 != 0)
    tmp515 = tmp510 | tmp514
    tmp517 = tmp516 == 0
    tmp518 = tmp517.to(tl.int64)
    tmp519 = (tmp518 != 0)
    tmp520 = tmp515 | tmp519
    tmp521 = tmp506 & tmp520
    tmp522 = tmp502 & tmp493
    tmp523 = tmp504 == 0
    tmp524 = tmp522 & tmp523
    tmp526 = tmp525 == 0
    tmp528 = tmp527 == 0
    tmp529 = tmp526 | tmp528
    tmp530 = tmp524 & tmp529
    tmp531 = tmp530 | tmp521
    tmp532 = tmp462 | tmp531
    tmp533 = tmp500 & tmp471
    tmp534 = tmp526 == 0
    tmp535 = tmp533 & tmp534
    tmp536 = tmp535 == 0
    tmp537 = tmp471 & tmp536
    tmp538 = tmp506 & tmp504
    tmp539 = tmp521 == 0
    tmp540 = tmp538 & tmp539
    tmp541 = tmp537 | tmp540
    tmp542 = tmp529 == 0
    tmp543 = tmp524 & tmp542
    tmp545 = tmp544 == 0
    tmp546 = tmp545.to(tl.int64)
    tmp547 = (tmp546 != 0)
    tmp549 = tmp548 == 0
    tmp550 = tmp549.to(tl.int64)
    tmp551 = (tmp550 != 0)
    tmp552 = tmp547 | tmp551
    tmp554 = tmp553 == 0
    tmp555 = tmp554.to(tl.int64)
    tmp556 = (tmp555 != 0)
    tmp557 = tmp552 | tmp556
    tmp558 = tmp557 == 0
    tmp559 = tmp543 & tmp558
    tmp560 = tmp506 | tmp559
    tmp561 = tmp560 == 0
    tmp562 = tmp493 & tmp561
    tmp563 = tmp562 | tmp535
    tmp564 = tmp532 == 0
    tmp565 = tmp72 & tmp564
    tmp568 = tmp567.to(tl.float64)
    tmp569 = tmp568 <= tmp78
    tmp570 = tmp565 & tmp569
    tl.store(in_out_ptr1 + (x0), tmp532, xmask)
    tl.store(out_ptr22 + (x0), tmp541, xmask)
    tl.store(in_out_ptr8 + (x0), tmp563, xmask)
    tl.store(out_ptr23 + (x0), tmp570, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/kc/ckcahs433y2cpyx3p4q5tn7evben3rhfvzqouspzkn4shmwc7ajt.py
# Topologically Sorted Source Nodes: [tip, half, getitem_165, amin_12, sub_37, gt_2, getitem_167, amin_13, getitem_168, le_11, front_3, getitem_169, getitem_170, sub_38, lt_11, front_4, getitem_171, amin_14, getitem_172, neg_31, sub_39, ge_1, getitem_173, amax_10, getitem_174, add_32, le_12, and__181, front_5], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
# Source node to ATen node mapping:
#   add_32 => add_38
#   amax_10 => amax_10
#   amin_12 => amin_12
#   amin_13 => amin_13
#   amin_14 => amin_14
#   and__181 => bitwise_and_184
#   front_3 => bitwise_and_182
#   front_4 => bitwise_and_183
#   front_5 => bitwise_and_185
#   ge_1 => ge_1
#   getitem_165 => select_126
#   getitem_167 => select_127
#   getitem_168 => unsqueeze_139
#   getitem_169 => select_128, unsqueeze_140
#   getitem_170 => select_129, unsqueeze_141
#   getitem_171 => select_130
#   getitem_172 => unsqueeze_142
#   getitem_173 => select_131
#   getitem_174 => unsqueeze_143
#   gt_2 => gt_2
#   half => div_2
#   le_11 => le_11
#   le_12 => le_12
#   lt_11 => lt_11
#   neg_31 => neg_31
#   sub_37 => full_default_9
#   sub_38 => sub_38
#   sub_39 => sub_39
#   tip => full_2
# Graph fragment:
#   %add_31 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=add_31]
#   %expand_35 : Tensor "f64[1024, 8, 4, 2][64, 8, 2, 1]cuda:0" = PlaceHolder[target=expand_35]
#   %arg2_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 2][2, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %bitwise_and_183 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_183]
#   %arg4_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %full_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.full.default](args = ([1024], 0.035), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_2 : Tensor "f64[1024][1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.div.Tensor](args = (%arg4_1, 2), kwargs = {})
#   %select_126 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_31, 3, 0), kwargs = {})
#   %amin_12 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_126, [-1]), kwargs = {})
#   %full_default_9 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1], 0.034999999000000004), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %gt_2 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Tensor](args = (%amin_12, %full_default_9), kwargs = {})
#   %select_127 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_35, 3, 0), kwargs = {})
#   %amin_13 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_127, [-1]), kwargs = {})
#   %unsqueeze_139 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_2, 1), kwargs = {})
#   %le_11 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amin_13, %unsqueeze_139), kwargs = {})
#   %bitwise_and_182 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%gt_2, %le_11), kwargs = {})
#   %unsqueeze_140 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 1), kwargs = {})
#   %select_128 : Tensor "f64[1024, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_140, 2, 0), kwargs = {})
#   %unsqueeze_141 : Tensor "f64[1024, 1, 2][2, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 1), kwargs = {})
#   %select_129 : Tensor "f64[1024, 1][2, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%unsqueeze_141, 2, 0), kwargs = {})
#   %sub_38 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_129, 1e-10), kwargs = {})
#   %lt_11 : Tensor "b8[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%select_128, %sub_38), kwargs = {})
#   %bitwise_and_183 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_182, %lt_11), kwargs = {})
#   %select_130 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_35, 3, 1), kwargs = {})
#   %amin_14 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amin.default](args = (%select_130, [-1]), kwargs = {})
#   %unsqueeze_142 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %neg_31 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_142,), kwargs = {})
#   %sub_39 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%neg_31, 1e-09), kwargs = {})
#   %ge_1 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%amin_14, %sub_39), kwargs = {})
#   %select_131 : Tensor "f64[1024, 8, 4][64, 8, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_35, 3, 1), kwargs = {})
#   %amax_10 : Tensor "f64[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%select_131, [-1]), kwargs = {})
#   %unsqueeze_143 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_2, 1), kwargs = {})
#   %add_38 : Tensor "f64[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_143, 1e-09), kwargs = {})
#   %le_12 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%amax_10, %add_38), kwargs = {})
#   %bitwise_and_184 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_1, %le_12), kwargs = {})
#   %bitwise_and_185 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=32] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_183, %bitwise_and_184), kwargs = {})
#   return %bitwise_and_183,%bitwise_and_185
triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21 = async_compile.triton('triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x1 = xindex // 8
    tmp0 = tl.load(in_ptr0 + (8*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (8*x2), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), None, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (1 + 8*x2), None, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + 8*x2), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (5 + 8*x2), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr1 + (7 + 8*x2), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last')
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
    tl.store(in_out_ptr0 + (x2), tmp45, None)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/z7/cz7n2va5asgnayqa7rdnxgkra4d3osejr6qkj7tgunriaoc25cpp.py
# Topologically Sorted Source Nodes: [and__360, invert_236, and__361, and__336, invert_218, and__337, and__314, invert_204, and__315, and__292, invert_190, and__293, and__270, invert_176, and__271, and__248, invert_162, and__249, and__226, invert_148, and__227, and__204, invert_134, and__205, invert_122, and__186, and__187, invert_123, and__188, inside_1, invert_117, squeeze_1, reentry_1, getitem_187, invalid_8, invert_127, and__194, invert_128, or__50, working_8, invert_118, crossing_1, getitem_191, hit_8, or__51, failed_9, invert_135, and__206, getitem_195, le_14, live_9, and__197, getitem_192, invert_129, leaving_8, invert_132, and__201, and__202, invert_133, and__203, entry_8, invert_136, and__208, invert_124, and__190, and__191, invert_125, and__192, getitem_189, invert_126, departing_update_8, invert_119, touching_1, getitem_193, invert_130, and__199, or__52, invert_131, and__200, departing_8, and__209, invert_137, and__210, getitem_197, invalid_9, invert_141, and__216, invert_142, or__55, working_9, getitem_201, hit_9, or__56, failed_10, invert_149, and__228, getitem_205, le_15, live_10, and__219, getitem_202, invert_143, leaving_9, invert_146, and__223, and__224, invert_147, and__225, entry_9, invert_150, and__230, invert_138, and__212, and__213, invert_139, and__214, getitem_199, invert_140, departing_update_9, getitem_203, invert_144, and__221, or__57, invert_145, and__222, departing_9, and__231, invert_151, and__232, getitem_207, invalid_10, invert_155, and__238, invert_156, or__60, working_10, getitem_211, hit_10, or__61, failed_11, invert_163, and__250, getitem_215, le_16, live_11, and__241, getitem_212, invert_157, leaving_10, invert_160, and__245, and__246, invert_161, and__247, entry_10, invert_164, and__252, invert_152, and__234, and__235, invert_153, and__236, getitem_209, invert_154, departing_update_10, getitem_213, invert_158, and__243, or__62, invert_159, and__244, departing_10, and__253, invert_165, and__254, getitem_217, invalid_11, invert_169, and__260, invert_170, or__65, working_11, getitem_221, hit_11, or__66, failed_12, invert_177, and__272, getitem_225, le_17, live_12, and__263, getitem_222, invert_171, leaving_11, invert_174, and__267, and__268, invert_175, and__269, entry_11, invert_178, and__274, invert_166, and__256, and__257, invert_167, and__258, getitem_219, invert_168, departing_update_11, getitem_223, invert_172, and__265, or__67, invert_173, and__266, departing_11, and__275, invert_179, and__276, getitem_227, invalid_12, invert_183, and__282, invert_184, or__70, working_12, getitem_231, hit_12, or__71, failed_13, invert_191, and__294, getitem_235, le_18, live_13, and__285, getitem_232, invert_185, leaving_12, invert_188, and__289, and__290, invert_189, and__291, entry_12, invert_192, and__296, invert_180, and__278, and__279, invert_181, and__280, getitem_229, invert_182, departing_update_12, getitem_233, invert_186, and__287, or__72, invert_187, and__288, departing_12, and__297, invert_193, and__298, getitem_237, invalid_13, invert_197, and__304, invert_198, or__75, working_13, getitem_241, hit_13, or__76, failed_14, invert_205, and__316, getitem_245, le_19, live_14, and__307, getitem_242, invert_199, leaving_13, invert_202, and__311, and__312, invert_203, and__313, entry_13, invert_206, and__318, invert_194, and__300, and__301, invert_195, and__302, getitem_239, invert_196, departing_update_13, getitem_243, invert_200, and__309, or__77, invert_201, and__310, departing_13, and__319, invert_207, and__320, getitem_247, invalid_14, invert_211, and__326, invert_212, or__80, working_14, getitem_251, hit_14, or__81, failed_15, invert_219, and__338, getitem_255, le_20, live_15, and__329, getitem_252, invert_213, leaving_14, invert_216, and__333, and__334, invert_217, and__335, entry_14, invert_220, and__340, invert_208, and__322, and__323, invert_209, and__324, getitem_249, invert_210, departing_update_14, getitem_253, invert_214, and__331, or__82, invert_215, and__332, departing_14, and__341, invert_221, and__342, getitem_257, invalid_15, invert_225, and__348, invert_226, or__85, working_15, getitem_261, hit_15, or__86, failed_16, invert_237, and__362, getitem_312, le_23, live_16, and__351, getitem_262, invert_227, leaving_15, invert_230, and__355, and__356, invert_231, and__357, entry_15, invert_222, and__344, and__345, invert_223, and__346, getitem_259, invert_224, departing_update_15, getitem_263, invert_228, and__353, or__87, invert_229, and__354, departing_15], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__186 => bitwise_and_190
#   and__187 => bitwise_and_191
#   and__188 => bitwise_and_192
#   and__190 => bitwise_and_194
#   and__191 => bitwise_and_195
#   and__192 => bitwise_and_196
#   and__194 => bitwise_and_198
#   and__197 => bitwise_and_201
#   and__199 => bitwise_and_203
#   and__200 => bitwise_and_204
#   and__201 => bitwise_and_205
#   and__202 => bitwise_and_206, select_149
#   and__203 => bitwise_and_207
#   and__204 => bitwise_and_208
#   and__205 => bitwise_and_209
#   and__206 => bitwise_and_210
#   and__208 => bitwise_and_212
#   and__209 => bitwise_and_213
#   and__210 => bitwise_and_214
#   and__212 => bitwise_and_216
#   and__213 => bitwise_and_217
#   and__214 => bitwise_and_218
#   and__216 => bitwise_and_220
#   and__219 => bitwise_and_223
#   and__221 => bitwise_and_225
#   and__222 => bitwise_and_226
#   and__223 => bitwise_and_227
#   and__224 => bitwise_and_228, select_163
#   and__225 => bitwise_and_229
#   and__226 => bitwise_and_230
#   and__227 => bitwise_and_231
#   and__228 => bitwise_and_232
#   and__230 => bitwise_and_234
#   and__231 => bitwise_and_235
#   and__232 => bitwise_and_236
#   and__234 => bitwise_and_238
#   and__235 => bitwise_and_239
#   and__236 => bitwise_and_240
#   and__238 => bitwise_and_242
#   and__241 => bitwise_and_245
#   and__243 => bitwise_and_247
#   and__244 => bitwise_and_248
#   and__245 => bitwise_and_249
#   and__246 => bitwise_and_250, select_177
#   and__247 => bitwise_and_251
#   and__248 => bitwise_and_252
#   and__249 => bitwise_and_253
#   and__250 => bitwise_and_254
#   and__252 => bitwise_and_256
#   and__253 => bitwise_and_257
#   and__254 => bitwise_and_258
#   and__256 => bitwise_and_260
#   and__257 => bitwise_and_261
#   and__258 => bitwise_and_262
#   and__260 => bitwise_and_264
#   and__263 => bitwise_and_267
#   and__265 => bitwise_and_269
#   and__266 => bitwise_and_270
#   and__267 => bitwise_and_271
#   and__268 => bitwise_and_272, select_191
#   and__269 => bitwise_and_273
#   and__270 => bitwise_and_274
#   and__271 => bitwise_and_275
#   and__272 => bitwise_and_276
#   and__274 => bitwise_and_278
#   and__275 => bitwise_and_279
#   and__276 => bitwise_and_280
#   and__278 => bitwise_and_282
#   and__279 => bitwise_and_283
#   and__280 => bitwise_and_284
#   and__282 => bitwise_and_286
#   and__285 => bitwise_and_289
#   and__287 => bitwise_and_291
#   and__288 => bitwise_and_292
#   and__289 => bitwise_and_293
#   and__290 => bitwise_and_294, select_205
#   and__291 => bitwise_and_295
#   and__292 => bitwise_and_296
#   and__293 => bitwise_and_297
#   and__294 => bitwise_and_298
#   and__296 => bitwise_and_300
#   and__297 => bitwise_and_301
#   and__298 => bitwise_and_302
#   and__300 => bitwise_and_304
#   and__301 => bitwise_and_305
#   and__302 => bitwise_and_306
#   and__304 => bitwise_and_308
#   and__307 => bitwise_and_311
#   and__309 => bitwise_and_313
#   and__310 => bitwise_and_314
#   and__311 => bitwise_and_315
#   and__312 => bitwise_and_316, select_219
#   and__313 => bitwise_and_317
#   and__314 => bitwise_and_318
#   and__315 => bitwise_and_319
#   and__316 => bitwise_and_320
#   and__318 => bitwise_and_322
#   and__319 => bitwise_and_323
#   and__320 => bitwise_and_324
#   and__322 => bitwise_and_326
#   and__323 => bitwise_and_327
#   and__324 => bitwise_and_328
#   and__326 => bitwise_and_330
#   and__329 => bitwise_and_333
#   and__331 => bitwise_and_335
#   and__332 => bitwise_and_336
#   and__333 => bitwise_and_337
#   and__334 => bitwise_and_338, select_233
#   and__335 => bitwise_and_339
#   and__336 => bitwise_and_340
#   and__337 => bitwise_and_341
#   and__338 => bitwise_and_342
#   and__340 => bitwise_and_344
#   and__341 => bitwise_and_345
#   and__342 => bitwise_and_346
#   and__344 => bitwise_and_348
#   and__345 => bitwise_and_349
#   and__346 => bitwise_and_350
#   and__348 => bitwise_and_352
#   and__351 => bitwise_and_355
#   and__353 => bitwise_and_357
#   and__354 => bitwise_and_358
#   and__355 => bitwise_and_359
#   and__356 => bitwise_and_360, select_247
#   and__357 => bitwise_and_361
#   and__360 => bitwise_and_366
#   and__361 => bitwise_and_367
#   and__362 => bitwise_and_368
#   crossing_1 => any_10
#   departing_10 => bitwise_or_74
#   departing_11 => bitwise_or_80
#   departing_12 => bitwise_or_86
#   departing_13 => bitwise_or_92
#   departing_14 => bitwise_or_98
#   departing_15 => bitwise_or_104
#   departing_8 => bitwise_or_62
#   departing_9 => bitwise_or_68
#   departing_update_10 => bitwise_and_241
#   departing_update_11 => bitwise_and_263
#   departing_update_12 => bitwise_and_285
#   departing_update_13 => bitwise_and_307
#   departing_update_14 => bitwise_and_329
#   departing_update_15 => bitwise_and_351
#   departing_update_8 => bitwise_and_197
#   departing_update_9 => bitwise_and_219
#   entry_10 => bitwise_or_75
#   entry_11 => bitwise_or_81
#   entry_12 => bitwise_or_87
#   entry_13 => bitwise_or_93
#   entry_14 => bitwise_or_99
#   entry_15 => bitwise_or_105
#   entry_8 => bitwise_or_63
#   entry_9 => bitwise_or_69
#   failed_10 => bitwise_or_66
#   failed_11 => bitwise_or_72
#   failed_12 => bitwise_or_78
#   failed_13 => bitwise_or_84
#   failed_14 => bitwise_or_90
#   failed_15 => bitwise_or_96
#   failed_16 => bitwise_or_102
#   failed_9 => bitwise_or_60
#   getitem_187 => select_139
#   getitem_189 => select_142
#   getitem_191 => select_145
#   getitem_192 => select_146
#   getitem_193 => select_147
#   getitem_195 => select_150
#   getitem_197 => select_153
#   getitem_199 => select_156
#   getitem_201 => select_159
#   getitem_202 => select_160
#   getitem_203 => select_161
#   getitem_205 => select_164
#   getitem_207 => select_167
#   getitem_209 => select_170
#   getitem_211 => select_173
#   getitem_212 => select_174
#   getitem_213 => select_175
#   getitem_215 => select_178
#   getitem_217 => select_181
#   getitem_219 => select_184
#   getitem_221 => select_187
#   getitem_222 => select_188
#   getitem_223 => select_189
#   getitem_225 => select_192
#   getitem_227 => select_195
#   getitem_229 => select_198
#   getitem_231 => select_201
#   getitem_232 => select_202
#   getitem_233 => select_203
#   getitem_235 => select_206
#   getitem_237 => select_209
#   getitem_239 => select_212
#   getitem_241 => select_215
#   getitem_242 => select_216
#   getitem_243 => select_217
#   getitem_245 => select_220
#   getitem_247 => select_223
#   getitem_249 => select_226
#   getitem_251 => select_229
#   getitem_252 => select_230
#   getitem_253 => select_231
#   getitem_255 => select_234
#   getitem_257 => select_237
#   getitem_259 => select_240
#   getitem_261 => select_243
#   getitem_262 => select_244
#   getitem_263 => select_245
#   getitem_312 => select_260
#   hit_10 => bitwise_and_244
#   hit_11 => bitwise_and_266
#   hit_12 => bitwise_and_288
#   hit_13 => bitwise_and_310
#   hit_14 => bitwise_and_332
#   hit_15 => bitwise_and_354
#   hit_8 => bitwise_and_200
#   hit_9 => bitwise_and_222
#   inside_1 => bitwise_not_116
#   invalid_10 => bitwise_and_237
#   invalid_11 => bitwise_and_259
#   invalid_12 => bitwise_and_281
#   invalid_13 => bitwise_and_303
#   invalid_14 => bitwise_and_325
#   invalid_15 => bitwise_and_347
#   invalid_8 => bitwise_and_193
#   invalid_9 => bitwise_and_215
#   invert_117 => bitwise_not_117
#   invert_118 => bitwise_not_118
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
#   leaving_10 => bitwise_and_246
#   leaving_11 => bitwise_and_268
#   leaving_12 => bitwise_and_290
#   leaving_13 => bitwise_and_312
#   leaving_14 => bitwise_and_334
#   leaving_15 => bitwise_and_356
#   leaving_8 => bitwise_and_202
#   leaving_9 => bitwise_and_224
#   live_10 => bitwise_and_233
#   live_11 => bitwise_and_255
#   live_12 => bitwise_and_277
#   live_13 => bitwise_and_299
#   live_14 => bitwise_and_321
#   live_15 => bitwise_and_343
#   live_16 => bitwise_and_369
#   live_9 => bitwise_and_211
#   or__50 => bitwise_or_58, select_144
#   or__51 => bitwise_or_59
#   or__52 => bitwise_or_61
#   or__55 => bitwise_or_64, select_158
#   or__56 => bitwise_or_65
#   or__57 => bitwise_or_67
#   or__60 => bitwise_or_70, select_172
#   or__61 => bitwise_or_71
#   or__62 => bitwise_or_73
#   or__65 => bitwise_or_76, select_186
#   or__66 => bitwise_or_77
#   or__67 => bitwise_or_79
#   or__70 => bitwise_or_82, select_200
#   or__71 => bitwise_or_83
#   or__72 => bitwise_or_85
#   or__75 => bitwise_or_88, select_214
#   or__76 => bitwise_or_89
#   or__77 => bitwise_or_91
#   or__80 => bitwise_or_94, select_228
#   or__81 => bitwise_or_95
#   or__82 => bitwise_or_97
#   or__85 => bitwise_or_100, select_242
#   or__86 => bitwise_or_101
#   or__87 => bitwise_or_103
#   reentry_1 => bitwise_or_55
#   squeeze_1 => squeeze_1
#   touching_1 => any_12
#   working_10 => bitwise_and_243
#   working_11 => bitwise_and_265
#   working_12 => bitwise_and_287
#   working_13 => bitwise_and_309
#   working_14 => bitwise_and_331
#   working_15 => bitwise_and_353
#   working_8 => bitwise_and_199
#   working_9 => bitwise_and_221
# Graph fragment:
#   %bitwise_and_189 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_189]
#   %bitwise_or_52 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_52]
#   %bitwise_or_51 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_51]
#   %bitwise_and_185 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_185]
#   %any_9 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_9]
#   %bitwise_or_49 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_49]
#   %any_7 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=any_7]
#   %any_8 : Tensor "b8[1024, 8, 1][8, 1, 8192]cuda:0" = PlaceHolder[target=any_8]
#   %bitwise_and_200 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_200]
#   %any_11 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_11]
#   %bitwise_and_203 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_203]
#   %arg5_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_60 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_60]
#   %arg12_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_211 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_211]
#   %bitwise_or_63 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_63]
#   %bitwise_or_62 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_62]
#   %bitwise_and_222 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_222]
#   %bitwise_and_225 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_225]
#   %bitwise_or_66 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_66]
#   %bitwise_and_233 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_233]
#   %bitwise_or_69 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_69]
#   %bitwise_or_68 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_68]
#   %bitwise_and_244 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_244]
#   %bitwise_and_247 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_247]
#   %bitwise_or_72 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_72]
#   %bitwise_and_255 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_255]
#   %bitwise_or_75 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_75]
#   %bitwise_or_74 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_74]
#   %bitwise_and_266 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_266]
#   %bitwise_and_269 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_269]
#   %bitwise_or_78 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_78]
#   %bitwise_and_277 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_277]
#   %bitwise_or_81 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_81]
#   %bitwise_or_80 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_80]
#   %bitwise_and_288 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_288]
#   %bitwise_and_291 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_291]
#   %bitwise_or_84 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_84]
#   %bitwise_and_299 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_299]
#   %bitwise_or_87 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_87]
#   %bitwise_or_86 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_86]
#   %bitwise_and_310 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_310]
#   %bitwise_and_313 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_313]
#   %bitwise_or_90 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_90]
#   %bitwise_and_321 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_321]
#   %bitwise_or_93 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_93]
#   %bitwise_or_92 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_92]
#   %bitwise_and_332 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_332]
#   %bitwise_and_335 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_335]
#   %bitwise_or_96 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_96]
#   %bitwise_and_343 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_343]
#   %bitwise_or_99 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_99]
#   %bitwise_or_98 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_98]
#   %bitwise_and_354 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_354]
#   %bitwise_and_357 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_357]
#   %bitwise_or_102 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_102]
#   %arg13_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %bitwise_and_366 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_236 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_367 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_366, %bitwise_not_236), kwargs = {})
#   %bitwise_and_340 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_218 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_341 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_340, %bitwise_not_218), kwargs = {})
#   %bitwise_and_318 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_204 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_319 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_318, %bitwise_not_204), kwargs = {})
#   %bitwise_and_296 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_190 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_297 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_296, %bitwise_not_190), kwargs = {})
#   %bitwise_and_274 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_176 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_275 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_274, %bitwise_not_176), kwargs = {})
#   %bitwise_and_252 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_162 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_253 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_252, %bitwise_not_162), kwargs = {})
#   %bitwise_and_230 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_148 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_231 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_230, %bitwise_not_148), kwargs = {})
#   %bitwise_and_208 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_134 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_209 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_208, %bitwise_not_134), kwargs = {})
#   %bitwise_not_122 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_52,), kwargs = {})
#   %bitwise_and_190 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_189, %bitwise_not_122), kwargs = {})
#   %bitwise_and_191 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_190, %bitwise_or_51), kwargs = {})
#   %select_138 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 0), kwargs = {})
#   %bitwise_not_123 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_138,), kwargs = {})
#   %bitwise_and_192 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_191, %bitwise_not_123), kwargs = {})
#   %bitwise_not_116 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_7,), kwargs = {})
#   %bitwise_not_117 : Tensor "b8[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_8,), kwargs = {})
#   %squeeze_1 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%bitwise_not_117, -1), kwargs = {})
#   %bitwise_or_55 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_116, %squeeze_1), kwargs = {})
#   %select_139 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 0), kwargs = {})
#   %bitwise_and_193 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_192, %select_139), kwargs = {})
#   %bitwise_not_127 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_52,), kwargs = {})
#   %bitwise_and_198 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_189, %bitwise_not_127), kwargs = {})
#   %bitwise_not_128 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_51,), kwargs = {})
#   %select_144 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 0), kwargs = {})
#   %bitwise_or_58 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_128, %select_144), kwargs = {})
#   %bitwise_and_199 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_198, %bitwise_or_58), kwargs = {})
#   %bitwise_not_118 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_9,), kwargs = {})
#   %any_10 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_118, -1), kwargs = {})
#   %select_145 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 0), kwargs = {})
#   %bitwise_and_200 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_199, %select_145), kwargs = {})
#   %bitwise_or_59 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_193, %bitwise_and_200), kwargs = {})
#   %bitwise_or_60 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_49, %bitwise_or_59), kwargs = {})
#   %bitwise_not_135 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_60,), kwargs = {})
#   %bitwise_and_210 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_209, %bitwise_not_135), kwargs = {})
#   %select_150 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 1), kwargs = {})
#   %le_14 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_150, %clamp_min), kwargs = {})
#   %bitwise_and_211 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_210, %le_14), kwargs = {})
#   %bitwise_and_201 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_189, %bitwise_or_52), kwargs = {})
#   %select_146 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 0), kwargs = {})
#   %bitwise_not_129 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_146,), kwargs = {})
#   %bitwise_and_202 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_201, %bitwise_not_129), kwargs = {})
#   %bitwise_not_132 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_202,), kwargs = {})
#   %bitwise_and_205 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_52, %bitwise_not_132), kwargs = {})
#   %select_149 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 0), kwargs = {})
#   %bitwise_and_206 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_199, %select_149), kwargs = {})
#   %bitwise_not_133 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_200,), kwargs = {})
#   %bitwise_and_207 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_206, %bitwise_not_133), kwargs = {})
#   %bitwise_or_63 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_205, %bitwise_and_207), kwargs = {})
#   %bitwise_not_136 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_63,), kwargs = {})
#   %bitwise_and_212 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_211, %bitwise_not_136), kwargs = {})
#   %bitwise_not_124 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_52,), kwargs = {})
#   %bitwise_and_194 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_189, %bitwise_not_124), kwargs = {})
#   %bitwise_and_195 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_194, %bitwise_or_51), kwargs = {})
#   %select_141 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 0), kwargs = {})
#   %bitwise_not_125 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_141,), kwargs = {})
#   %bitwise_and_196 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_195, %bitwise_not_125), kwargs = {})
#   %select_142 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 0), kwargs = {})
#   %bitwise_not_126 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_142,), kwargs = {})
#   %bitwise_and_197 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_196, %bitwise_not_126), kwargs = {})
#   %bitwise_not_119 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_11,), kwargs = {})
#   %any_12 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_119, -1), kwargs = {})
#   %select_147 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 0), kwargs = {})
#   %bitwise_not_130 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_147,), kwargs = {})
#   %bitwise_and_203 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_197, %bitwise_not_130), kwargs = {})
#   %bitwise_or_61 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_199, %bitwise_and_203), kwargs = {})
#   %bitwise_not_131 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_61,), kwargs = {})
#   %bitwise_and_204 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_51, %bitwise_not_131), kwargs = {})
#   %bitwise_or_62 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_204, %bitwise_and_202), kwargs = {})
#   %bitwise_and_213 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_212, %bitwise_or_62), kwargs = {})
#   %select_152 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 1), kwargs = {})
#   %bitwise_not_137 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_152,), kwargs = {})
#   %bitwise_and_214 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_213, %bitwise_not_137), kwargs = {})
#   %select_153 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 1), kwargs = {})
#   %bitwise_and_215 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_214, %select_153), kwargs = {})
#   %bitwise_not_141 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_63,), kwargs = {})
#   %bitwise_and_220 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_211, %bitwise_not_141), kwargs = {})
#   %bitwise_not_142 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_62,), kwargs = {})
#   %select_158 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 1), kwargs = {})
#   %bitwise_or_64 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_142, %select_158), kwargs = {})
#   %bitwise_and_221 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_220, %bitwise_or_64), kwargs = {})
#   %select_159 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 1), kwargs = {})
#   %bitwise_and_222 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_221, %select_159), kwargs = {})
#   %bitwise_or_65 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_215, %bitwise_and_222), kwargs = {})
#   %bitwise_or_66 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_60, %bitwise_or_65), kwargs = {})
#   %bitwise_not_149 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_66,), kwargs = {})
#   %bitwise_and_232 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_231, %bitwise_not_149), kwargs = {})
#   %select_164 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 2), kwargs = {})
#   %le_15 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_164, %clamp_min), kwargs = {})
#   %bitwise_and_233 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_232, %le_15), kwargs = {})
#   %bitwise_and_223 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_211, %bitwise_or_63), kwargs = {})
#   %select_160 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 1), kwargs = {})
#   %bitwise_not_143 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_160,), kwargs = {})
#   %bitwise_and_224 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_223, %bitwise_not_143), kwargs = {})
#   %bitwise_not_146 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_224,), kwargs = {})
#   %bitwise_and_227 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_63, %bitwise_not_146), kwargs = {})
#   %select_163 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 1), kwargs = {})
#   %bitwise_and_228 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_221, %select_163), kwargs = {})
#   %bitwise_not_147 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_222,), kwargs = {})
#   %bitwise_and_229 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_228, %bitwise_not_147), kwargs = {})
#   %bitwise_or_69 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_227, %bitwise_and_229), kwargs = {})
#   %bitwise_not_150 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_69,), kwargs = {})
#   %bitwise_and_234 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_233, %bitwise_not_150), kwargs = {})
#   %bitwise_not_138 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_63,), kwargs = {})
#   %bitwise_and_216 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_211, %bitwise_not_138), kwargs = {})
#   %bitwise_and_217 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_216, %bitwise_or_62), kwargs = {})
#   %select_155 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 1), kwargs = {})
#   %bitwise_not_139 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_155,), kwargs = {})
#   %bitwise_and_218 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_217, %bitwise_not_139), kwargs = {})
#   %select_156 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 1), kwargs = {})
#   %bitwise_not_140 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_156,), kwargs = {})
#   %bitwise_and_219 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_218, %bitwise_not_140), kwargs = {})
#   %select_161 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 1), kwargs = {})
#   %bitwise_not_144 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_161,), kwargs = {})
#   %bitwise_and_225 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_219, %bitwise_not_144), kwargs = {})
#   %bitwise_or_67 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_221, %bitwise_and_225), kwargs = {})
#   %bitwise_not_145 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_67,), kwargs = {})
#   %bitwise_and_226 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_62, %bitwise_not_145), kwargs = {})
#   %bitwise_or_68 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_226, %bitwise_and_224), kwargs = {})
#   %bitwise_and_235 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_234, %bitwise_or_68), kwargs = {})
#   %select_166 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 2), kwargs = {})
#   %bitwise_not_151 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_166,), kwargs = {})
#   %bitwise_and_236 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_235, %bitwise_not_151), kwargs = {})
#   %select_167 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 2), kwargs = {})
#   %bitwise_and_237 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_236, %select_167), kwargs = {})
#   %bitwise_not_155 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_69,), kwargs = {})
#   %bitwise_and_242 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_233, %bitwise_not_155), kwargs = {})
#   %bitwise_not_156 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_68,), kwargs = {})
#   %select_172 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 2), kwargs = {})
#   %bitwise_or_70 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_156, %select_172), kwargs = {})
#   %bitwise_and_243 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_242, %bitwise_or_70), kwargs = {})
#   %select_173 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 2), kwargs = {})
#   %bitwise_and_244 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_243, %select_173), kwargs = {})
#   %bitwise_or_71 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_237, %bitwise_and_244), kwargs = {})
#   %bitwise_or_72 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_66, %bitwise_or_71), kwargs = {})
#   %bitwise_not_163 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_72,), kwargs = {})
#   %bitwise_and_254 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_253, %bitwise_not_163), kwargs = {})
#   %select_178 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 3), kwargs = {})
#   %le_16 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_178, %clamp_min), kwargs = {})
#   %bitwise_and_255 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_254, %le_16), kwargs = {})
#   %bitwise_and_245 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_233, %bitwise_or_69), kwargs = {})
#   %select_174 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 2), kwargs = {})
#   %bitwise_not_157 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_174,), kwargs = {})
#   %bitwise_and_246 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_245, %bitwise_not_157), kwargs = {})
#   %bitwise_not_160 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_246,), kwargs = {})
#   %bitwise_and_249 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_69, %bitwise_not_160), kwargs = {})
#   %select_177 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 2), kwargs = {})
#   %bitwise_and_250 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_243, %select_177), kwargs = {})
#   %bitwise_not_161 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_244,), kwargs = {})
#   %bitwise_and_251 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_250, %bitwise_not_161), kwargs = {})
#   %bitwise_or_75 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_249, %bitwise_and_251), kwargs = {})
#   %bitwise_not_164 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_75,), kwargs = {})
#   %bitwise_and_256 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_255, %bitwise_not_164), kwargs = {})
#   %bitwise_not_152 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_69,), kwargs = {})
#   %bitwise_and_238 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_233, %bitwise_not_152), kwargs = {})
#   %bitwise_and_239 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_238, %bitwise_or_68), kwargs = {})
#   %select_169 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 2), kwargs = {})
#   %bitwise_not_153 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_169,), kwargs = {})
#   %bitwise_and_240 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_239, %bitwise_not_153), kwargs = {})
#   %select_170 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 2), kwargs = {})
#   %bitwise_not_154 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_170,), kwargs = {})
#   %bitwise_and_241 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_240, %bitwise_not_154), kwargs = {})
#   %select_175 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 2), kwargs = {})
#   %bitwise_not_158 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_175,), kwargs = {})
#   %bitwise_and_247 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_241, %bitwise_not_158), kwargs = {})
#   %bitwise_or_73 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_243, %bitwise_and_247), kwargs = {})
#   %bitwise_not_159 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_73,), kwargs = {})
#   %bitwise_and_248 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_68, %bitwise_not_159), kwargs = {})
#   %bitwise_or_74 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_248, %bitwise_and_246), kwargs = {})
#   %bitwise_and_257 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_256, %bitwise_or_74), kwargs = {})
#   %select_180 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 3), kwargs = {})
#   %bitwise_not_165 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_180,), kwargs = {})
#   %bitwise_and_258 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_257, %bitwise_not_165), kwargs = {})
#   %select_181 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 3), kwargs = {})
#   %bitwise_and_259 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_258, %select_181), kwargs = {})
#   %bitwise_not_169 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_75,), kwargs = {})
#   %bitwise_and_264 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_255, %bitwise_not_169), kwargs = {})
#   %bitwise_not_170 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_74,), kwargs = {})
#   %select_186 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 3), kwargs = {})
#   %bitwise_or_76 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_170, %select_186), kwargs = {})
#   %bitwise_and_265 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_264, %bitwise_or_76), kwargs = {})
#   %select_187 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 3), kwargs = {})
#   %bitwise_and_266 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_265, %select_187), kwargs = {})
#   %bitwise_or_77 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_259, %bitwise_and_266), kwargs = {})
#   %bitwise_or_78 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_72, %bitwise_or_77), kwargs = {})
#   %bitwise_not_177 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_78,), kwargs = {})
#   %bitwise_and_276 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_275, %bitwise_not_177), kwargs = {})
#   %select_192 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 4), kwargs = {})
#   %le_17 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_192, %clamp_min), kwargs = {})
#   %bitwise_and_277 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_276, %le_17), kwargs = {})
#   %bitwise_and_267 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_255, %bitwise_or_75), kwargs = {})
#   %select_188 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 3), kwargs = {})
#   %bitwise_not_171 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_188,), kwargs = {})
#   %bitwise_and_268 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_267, %bitwise_not_171), kwargs = {})
#   %bitwise_not_174 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_268,), kwargs = {})
#   %bitwise_and_271 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_75, %bitwise_not_174), kwargs = {})
#   %select_191 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 3), kwargs = {})
#   %bitwise_and_272 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_265, %select_191), kwargs = {})
#   %bitwise_not_175 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_266,), kwargs = {})
#   %bitwise_and_273 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_272, %bitwise_not_175), kwargs = {})
#   %bitwise_or_81 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_271, %bitwise_and_273), kwargs = {})
#   %bitwise_not_178 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_81,), kwargs = {})
#   %bitwise_and_278 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_277, %bitwise_not_178), kwargs = {})
#   %bitwise_not_166 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_75,), kwargs = {})
#   %bitwise_and_260 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_255, %bitwise_not_166), kwargs = {})
#   %bitwise_and_261 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_260, %bitwise_or_74), kwargs = {})
#   %select_183 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 3), kwargs = {})
#   %bitwise_not_167 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_183,), kwargs = {})
#   %bitwise_and_262 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_261, %bitwise_not_167), kwargs = {})
#   %select_184 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 3), kwargs = {})
#   %bitwise_not_168 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_184,), kwargs = {})
#   %bitwise_and_263 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_262, %bitwise_not_168), kwargs = {})
#   %select_189 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 3), kwargs = {})
#   %bitwise_not_172 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_189,), kwargs = {})
#   %bitwise_and_269 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_263, %bitwise_not_172), kwargs = {})
#   %bitwise_or_79 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_265, %bitwise_and_269), kwargs = {})
#   %bitwise_not_173 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_79,), kwargs = {})
#   %bitwise_and_270 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_74, %bitwise_not_173), kwargs = {})
#   %bitwise_or_80 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_270, %bitwise_and_268), kwargs = {})
#   %bitwise_and_279 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_278, %bitwise_or_80), kwargs = {})
#   %select_194 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 4), kwargs = {})
#   %bitwise_not_179 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_194,), kwargs = {})
#   %bitwise_and_280 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_279, %bitwise_not_179), kwargs = {})
#   %select_195 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 4), kwargs = {})
#   %bitwise_and_281 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_280, %select_195), kwargs = {})
#   %bitwise_not_183 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_81,), kwargs = {})
#   %bitwise_and_286 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_277, %bitwise_not_183), kwargs = {})
#   %bitwise_not_184 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_80,), kwargs = {})
#   %select_200 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 4), kwargs = {})
#   %bitwise_or_82 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_184, %select_200), kwargs = {})
#   %bitwise_and_287 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_286, %bitwise_or_82), kwargs = {})
#   %select_201 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 4), kwargs = {})
#   %bitwise_and_288 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_287, %select_201), kwargs = {})
#   %bitwise_or_83 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_281, %bitwise_and_288), kwargs = {})
#   %bitwise_or_84 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_78, %bitwise_or_83), kwargs = {})
#   %bitwise_not_191 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_84,), kwargs = {})
#   %bitwise_and_298 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_297, %bitwise_not_191), kwargs = {})
#   %select_206 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 5), kwargs = {})
#   %le_18 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_206, %clamp_min), kwargs = {})
#   %bitwise_and_299 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_298, %le_18), kwargs = {})
#   %bitwise_and_289 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_277, %bitwise_or_81), kwargs = {})
#   %select_202 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 4), kwargs = {})
#   %bitwise_not_185 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_202,), kwargs = {})
#   %bitwise_and_290 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_289, %bitwise_not_185), kwargs = {})
#   %bitwise_not_188 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_290,), kwargs = {})
#   %bitwise_and_293 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_81, %bitwise_not_188), kwargs = {})
#   %select_205 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 4), kwargs = {})
#   %bitwise_and_294 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_287, %select_205), kwargs = {})
#   %bitwise_not_189 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_288,), kwargs = {})
#   %bitwise_and_295 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_294, %bitwise_not_189), kwargs = {})
#   %bitwise_or_87 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_293, %bitwise_and_295), kwargs = {})
#   %bitwise_not_192 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_87,), kwargs = {})
#   %bitwise_and_300 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_299, %bitwise_not_192), kwargs = {})
#   %bitwise_not_180 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_81,), kwargs = {})
#   %bitwise_and_282 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_277, %bitwise_not_180), kwargs = {})
#   %bitwise_and_283 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_282, %bitwise_or_80), kwargs = {})
#   %select_197 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 4), kwargs = {})
#   %bitwise_not_181 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_197,), kwargs = {})
#   %bitwise_and_284 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_283, %bitwise_not_181), kwargs = {})
#   %select_198 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 4), kwargs = {})
#   %bitwise_not_182 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_198,), kwargs = {})
#   %bitwise_and_285 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_284, %bitwise_not_182), kwargs = {})
#   %select_203 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 4), kwargs = {})
#   %bitwise_not_186 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_203,), kwargs = {})
#   %bitwise_and_291 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_285, %bitwise_not_186), kwargs = {})
#   %bitwise_or_85 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_287, %bitwise_and_291), kwargs = {})
#   %bitwise_not_187 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_85,), kwargs = {})
#   %bitwise_and_292 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_80, %bitwise_not_187), kwargs = {})
#   %bitwise_or_86 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_292, %bitwise_and_290), kwargs = {})
#   %bitwise_and_301 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_300, %bitwise_or_86), kwargs = {})
#   %select_208 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 5), kwargs = {})
#   %bitwise_not_193 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_208,), kwargs = {})
#   %bitwise_and_302 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_301, %bitwise_not_193), kwargs = {})
#   %select_209 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 5), kwargs = {})
#   %bitwise_and_303 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_302, %select_209), kwargs = {})
#   %bitwise_not_197 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_87,), kwargs = {})
#   %bitwise_and_308 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_299, %bitwise_not_197), kwargs = {})
#   %bitwise_not_198 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_86,), kwargs = {})
#   %select_214 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 5), kwargs = {})
#   %bitwise_or_88 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_198, %select_214), kwargs = {})
#   %bitwise_and_309 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_308, %bitwise_or_88), kwargs = {})
#   %select_215 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 5), kwargs = {})
#   %bitwise_and_310 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_309, %select_215), kwargs = {})
#   %bitwise_or_89 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_303, %bitwise_and_310), kwargs = {})
#   %bitwise_or_90 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_84, %bitwise_or_89), kwargs = {})
#   %bitwise_not_205 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_90,), kwargs = {})
#   %bitwise_and_320 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_319, %bitwise_not_205), kwargs = {})
#   %select_220 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 6), kwargs = {})
#   %le_19 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_220, %clamp_min), kwargs = {})
#   %bitwise_and_321 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_320, %le_19), kwargs = {})
#   %bitwise_and_311 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_299, %bitwise_or_87), kwargs = {})
#   %select_216 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 5), kwargs = {})
#   %bitwise_not_199 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_216,), kwargs = {})
#   %bitwise_and_312 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_311, %bitwise_not_199), kwargs = {})
#   %bitwise_not_202 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_312,), kwargs = {})
#   %bitwise_and_315 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_87, %bitwise_not_202), kwargs = {})
#   %select_219 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 5), kwargs = {})
#   %bitwise_and_316 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_309, %select_219), kwargs = {})
#   %bitwise_not_203 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_310,), kwargs = {})
#   %bitwise_and_317 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_316, %bitwise_not_203), kwargs = {})
#   %bitwise_or_93 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_315, %bitwise_and_317), kwargs = {})
#   %bitwise_not_206 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_93,), kwargs = {})
#   %bitwise_and_322 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_321, %bitwise_not_206), kwargs = {})
#   %bitwise_not_194 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_87,), kwargs = {})
#   %bitwise_and_304 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_299, %bitwise_not_194), kwargs = {})
#   %bitwise_and_305 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_304, %bitwise_or_86), kwargs = {})
#   %select_211 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 5), kwargs = {})
#   %bitwise_not_195 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_211,), kwargs = {})
#   %bitwise_and_306 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_305, %bitwise_not_195), kwargs = {})
#   %select_212 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 5), kwargs = {})
#   %bitwise_not_196 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_212,), kwargs = {})
#   %bitwise_and_307 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_306, %bitwise_not_196), kwargs = {})
#   %select_217 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 5), kwargs = {})
#   %bitwise_not_200 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_217,), kwargs = {})
#   %bitwise_and_313 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_307, %bitwise_not_200), kwargs = {})
#   %bitwise_or_91 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_309, %bitwise_and_313), kwargs = {})
#   %bitwise_not_201 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_91,), kwargs = {})
#   %bitwise_and_314 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_86, %bitwise_not_201), kwargs = {})
#   %bitwise_or_92 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_314, %bitwise_and_312), kwargs = {})
#   %bitwise_and_323 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_322, %bitwise_or_92), kwargs = {})
#   %select_222 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 6), kwargs = {})
#   %bitwise_not_207 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_222,), kwargs = {})
#   %bitwise_and_324 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_323, %bitwise_not_207), kwargs = {})
#   %select_223 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 6), kwargs = {})
#   %bitwise_and_325 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_324, %select_223), kwargs = {})
#   %bitwise_not_211 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_93,), kwargs = {})
#   %bitwise_and_330 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_321, %bitwise_not_211), kwargs = {})
#   %bitwise_not_212 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_92,), kwargs = {})
#   %select_228 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 6), kwargs = {})
#   %bitwise_or_94 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_212, %select_228), kwargs = {})
#   %bitwise_and_331 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_330, %bitwise_or_94), kwargs = {})
#   %select_229 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 6), kwargs = {})
#   %bitwise_and_332 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_331, %select_229), kwargs = {})
#   %bitwise_or_95 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_325, %bitwise_and_332), kwargs = {})
#   %bitwise_or_96 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_90, %bitwise_or_95), kwargs = {})
#   %bitwise_not_219 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_96,), kwargs = {})
#   %bitwise_and_342 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_341, %bitwise_not_219), kwargs = {})
#   %select_234 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg12_1, 0, 7), kwargs = {})
#   %le_20 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_234, %clamp_min), kwargs = {})
#   %bitwise_and_343 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_342, %le_20), kwargs = {})
#   %bitwise_and_333 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_321, %bitwise_or_93), kwargs = {})
#   %select_230 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 6), kwargs = {})
#   %bitwise_not_213 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_230,), kwargs = {})
#   %bitwise_and_334 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_333, %bitwise_not_213), kwargs = {})
#   %bitwise_not_216 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_334,), kwargs = {})
#   %bitwise_and_337 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_93, %bitwise_not_216), kwargs = {})
#   %select_233 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 6), kwargs = {})
#   %bitwise_and_338 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_331, %select_233), kwargs = {})
#   %bitwise_not_217 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_332,), kwargs = {})
#   %bitwise_and_339 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_338, %bitwise_not_217), kwargs = {})
#   %bitwise_or_99 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_337, %bitwise_and_339), kwargs = {})
#   %bitwise_not_220 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_99,), kwargs = {})
#   %bitwise_and_344 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_343, %bitwise_not_220), kwargs = {})
#   %bitwise_not_208 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_93,), kwargs = {})
#   %bitwise_and_326 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_321, %bitwise_not_208), kwargs = {})
#   %bitwise_and_327 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_326, %bitwise_or_92), kwargs = {})
#   %select_225 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 6), kwargs = {})
#   %bitwise_not_209 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_225,), kwargs = {})
#   %bitwise_and_328 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_327, %bitwise_not_209), kwargs = {})
#   %select_226 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 6), kwargs = {})
#   %bitwise_not_210 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_226,), kwargs = {})
#   %bitwise_and_329 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_328, %bitwise_not_210), kwargs = {})
#   %select_231 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 6), kwargs = {})
#   %bitwise_not_214 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_231,), kwargs = {})
#   %bitwise_and_335 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_329, %bitwise_not_214), kwargs = {})
#   %bitwise_or_97 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_331, %bitwise_and_335), kwargs = {})
#   %bitwise_not_215 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_97,), kwargs = {})
#   %bitwise_and_336 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_92, %bitwise_not_215), kwargs = {})
#   %bitwise_or_98 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_336, %bitwise_and_334), kwargs = {})
#   %bitwise_and_345 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_344, %bitwise_or_98), kwargs = {})
#   %select_236 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 7), kwargs = {})
#   %bitwise_not_221 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_236,), kwargs = {})
#   %bitwise_and_346 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_345, %bitwise_not_221), kwargs = {})
#   %select_237 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 7), kwargs = {})
#   %bitwise_and_347 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_346, %select_237), kwargs = {})
#   %bitwise_not_225 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_99,), kwargs = {})
#   %bitwise_and_352 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_343, %bitwise_not_225), kwargs = {})
#   %bitwise_not_226 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_98,), kwargs = {})
#   %select_242 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 7), kwargs = {})
#   %bitwise_or_100 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_226, %select_242), kwargs = {})
#   %bitwise_and_353 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_352, %bitwise_or_100), kwargs = {})
#   %select_243 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_10, 1, 7), kwargs = {})
#   %bitwise_and_354 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_353, %select_243), kwargs = {})
#   %bitwise_or_101 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_347, %bitwise_and_354), kwargs = {})
#   %bitwise_or_102 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_96, %bitwise_or_101), kwargs = {})
#   %bitwise_not_237 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_102,), kwargs = {})
#   %bitwise_and_368 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_367, %bitwise_not_237), kwargs = {})
#   %select_260 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg13_1, 0, 0), kwargs = {})
#   %le_23 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_260, %clamp_min), kwargs = {})
#   %bitwise_and_369 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_368, %le_23), kwargs = {})
#   %bitwise_and_355 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_343, %bitwise_or_99), kwargs = {})
#   %select_244 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_116, 1, 7), kwargs = {})
#   %bitwise_not_227 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_244,), kwargs = {})
#   %bitwise_and_356 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_355, %bitwise_not_227), kwargs = {})
#   %bitwise_not_230 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_356,), kwargs = {})
#   %bitwise_and_359 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_99, %bitwise_not_230), kwargs = {})
#   %select_247 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 7), kwargs = {})
#   %bitwise_and_360 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_353, %select_247), kwargs = {})
#   %bitwise_not_231 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_354,), kwargs = {})
#   %bitwise_and_361 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_360, %bitwise_not_231), kwargs = {})
#   %bitwise_or_105 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_359, %bitwise_and_361), kwargs = {})
#   %bitwise_not_222 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_99,), kwargs = {})
#   %bitwise_and_348 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_343, %bitwise_not_222), kwargs = {})
#   %bitwise_and_349 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_348, %bitwise_or_98), kwargs = {})
#   %select_239 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_185, 1, 7), kwargs = {})
#   %bitwise_not_223 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_239,), kwargs = {})
#   %bitwise_and_350 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_349, %bitwise_not_223), kwargs = {})
#   %select_240 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_55, 1, 7), kwargs = {})
#   %bitwise_not_224 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_240,), kwargs = {})
#   %bitwise_and_351 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_350, %bitwise_not_224), kwargs = {})
#   %select_245 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_12, 1, 7), kwargs = {})
#   %bitwise_not_228 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_245,), kwargs = {})
#   %bitwise_and_357 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_351, %bitwise_not_228), kwargs = {})
#   %bitwise_or_103 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_353, %bitwise_and_357), kwargs = {})
#   %bitwise_not_229 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_103,), kwargs = {})
#   %bitwise_and_358 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_98, %bitwise_not_229), kwargs = {})
#   %bitwise_or_104 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_358, %bitwise_and_356), kwargs = {})
#   return %bitwise_and_200,%bitwise_or_60,%bitwise_or_63,%bitwise_and_203,%bitwise_or_62,%bitwise_and_211,%bitwise_and_222,%bitwise_or_66,%bitwise_or_69,%bitwise_and_225,%bitwise_or_68,%bitwise_and_233,%bitwise_and_244,%bitwise_or_72,%bitwise_or_75,%bitwise_and_247,%bitwise_or_74,%bitwise_and_255,%bitwise_and_266,%bitwise_or_78,%bitwise_or_81,%bitwise_and_269,%bitwise_or_80,%bitwise_and_277,%bitwise_and_288,%bitwise_or_84,%bitwise_or_87,%bitwise_and_291,%bitwise_or_86,%bitwise_and_299,%bitwise_and_310,%bitwise_or_90,%bitwise_or_93,%bitwise_and_313,%bitwise_or_92,%bitwise_and_321,%bitwise_and_332,%bitwise_or_96,%bitwise_or_99,%bitwise_and_335,%bitwise_or_98,%bitwise_and_343,%bitwise_and_354,%bitwise_or_102,%bitwise_or_105,%bitwise_and_357,%bitwise_or_104,%bitwise_and_369
triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22 = async_compile.triton('triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i64', 'in_ptr12': '*fp64', 'in_ptr13': '*i64', 'out_ptr22': '*i1', 'out_ptr23': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 88, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 23552}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp13 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp24 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp28 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp30 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp51 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp56 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp67 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp68 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp70 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp75 = tl.load(in_ptr11 + (1))
    tmp76 = tl.broadcast_to(tmp75, [XBLOCK])
    tmp78 = tl.load(in_ptr12 + (x0), xmask)
    tmp84 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp87 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp91 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp105 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp107 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp124 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp128 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp133 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr11 + (2))
    tmp147 = tl.broadcast_to(tmp146, [XBLOCK])
    tmp154 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp157 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp161 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp175 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp177 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp194 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp198 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp203 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr11 + (3))
    tmp217 = tl.broadcast_to(tmp216, [XBLOCK])
    tmp224 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp227 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp231 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp236 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp245 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp247 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp268 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp286 = tl.load(in_ptr11 + (4))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp294 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp297 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp301 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp317 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp338 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp343 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp356 = tl.load(in_ptr11 + (5))
    tmp357 = tl.broadcast_to(tmp356, [XBLOCK])
    tmp364 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp367 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp371 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp376 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp385 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp387 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp413 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp426 = tl.load(in_ptr11 + (6))
    tmp427 = tl.broadcast_to(tmp426, [XBLOCK])
    tmp434 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp437 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp441 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp446 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp455 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp457 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp474 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp478 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp483 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp496 = tl.load(in_ptr11 + (7))
    tmp497 = tl.broadcast_to(tmp496, [XBLOCK])
    tmp504 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp511 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp516 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp525 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp527 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp544 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp548 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp553 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp566 = tl.load(in_ptr13 + (0))
    tmp567 = tl.broadcast_to(tmp566, [XBLOCK])
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9 == 0
    tmp11 = tmp10.to(tl.int64)
    tmp12 = (tmp11 != 0)
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp12 | tmp16
    tmp19 = tmp18 == 0
    tmp20 = tmp19.to(tl.int64)
    tmp21 = (tmp20 != 0)
    tmp22 = tmp17 | tmp21
    tmp23 = tmp8 & tmp22
    tmp25 = tmp3 & tmp4
    tmp26 = tmp6 == 0
    tmp27 = tmp25 & tmp26
    tmp29 = tmp28 == 0
    tmp31 = tmp30 == 0
    tmp32 = tmp29 | tmp31
    tmp33 = tmp27 & tmp32
    tmp34 = tmp33 | tmp23
    tmp35 = tmp24 | tmp34
    tmp36 = tmp0 & tmp1
    tmp37 = tmp29 == 0
    tmp38 = tmp36 & tmp37
    tmp39 = tmp38 == 0
    tmp40 = tmp1 & tmp39
    tmp41 = tmp8 & tmp6
    tmp42 = tmp23 == 0
    tmp43 = tmp41 & tmp42
    tmp44 = tmp40 | tmp43
    tmp45 = tmp32 == 0
    tmp46 = tmp27 & tmp45
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp52 = tmp51 == 0
    tmp53 = tmp52.to(tl.int64)
    tmp54 = (tmp53 != 0)
    tmp55 = tmp50 | tmp54
    tmp57 = tmp56 == 0
    tmp58 = tmp57.to(tl.int64)
    tmp59 = (tmp58 != 0)
    tmp60 = tmp55 | tmp59
    tmp61 = tmp60 == 0
    tmp62 = tmp46 & tmp61
    tmp63 = tmp8 | tmp62
    tmp64 = tmp63 == 0
    tmp65 = tmp4 & tmp64
    tmp66 = tmp65 | tmp38
    tmp69 = tmp67 & tmp68
    tmp71 = tmp70 == 0
    tmp72 = tmp69 & tmp71
    tmp73 = tmp35 == 0
    tmp74 = tmp72 & tmp73
    tmp77 = tmp76.to(tl.float64)
    tmp79 = tmp77 <= tmp78
    tmp80 = tmp74 & tmp79
    tmp81 = tmp44 == 0
    tmp82 = tmp80 & tmp81
    tmp83 = tmp66 == 0
    tmp85 = tmp83 | tmp84
    tmp86 = tmp82 & tmp85
    tmp88 = tmp87 == 0
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp92 = tmp91 == 0
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp90 | tmp94
    tmp97 = tmp96 == 0
    tmp98 = tmp97.to(tl.int64)
    tmp99 = (tmp98 != 0)
    tmp100 = tmp95 | tmp99
    tmp101 = tmp86 & tmp100
    tmp102 = tmp82 & tmp66
    tmp103 = tmp84 == 0
    tmp104 = tmp102 & tmp103
    tmp106 = tmp105 == 0
    tmp108 = tmp107 == 0
    tmp109 = tmp106 | tmp108
    tmp110 = tmp104 & tmp109
    tmp111 = tmp110 | tmp101
    tmp112 = tmp35 | tmp111
    tmp113 = tmp80 & tmp44
    tmp114 = tmp106 == 0
    tmp115 = tmp113 & tmp114
    tmp116 = tmp115 == 0
    tmp117 = tmp44 & tmp116
    tmp118 = tmp86 & tmp84
    tmp119 = tmp101 == 0
    tmp120 = tmp118 & tmp119
    tmp121 = tmp117 | tmp120
    tmp122 = tmp109 == 0
    tmp123 = tmp104 & tmp122
    tmp125 = tmp124 == 0
    tmp126 = tmp125.to(tl.int64)
    tmp127 = (tmp126 != 0)
    tmp129 = tmp128 == 0
    tmp130 = tmp129.to(tl.int64)
    tmp131 = (tmp130 != 0)
    tmp132 = tmp127 | tmp131
    tmp134 = tmp133 == 0
    tmp135 = tmp134.to(tl.int64)
    tmp136 = (tmp135 != 0)
    tmp137 = tmp132 | tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp123 & tmp138
    tmp140 = tmp86 | tmp139
    tmp141 = tmp140 == 0
    tmp142 = tmp66 & tmp141
    tmp143 = tmp142 | tmp115
    tmp144 = tmp112 == 0
    tmp145 = tmp72 & tmp144
    tmp148 = tmp147.to(tl.float64)
    tmp149 = tmp148 <= tmp78
    tmp150 = tmp145 & tmp149
    tmp151 = tmp121 == 0
    tmp152 = tmp150 & tmp151
    tmp153 = tmp143 == 0
    tmp155 = tmp153 | tmp154
    tmp156 = tmp152 & tmp155
    tmp158 = tmp157 == 0
    tmp159 = tmp158.to(tl.int64)
    tmp160 = (tmp159 != 0)
    tmp162 = tmp161 == 0
    tmp163 = tmp162.to(tl.int64)
    tmp164 = (tmp163 != 0)
    tmp165 = tmp160 | tmp164
    tmp167 = tmp166 == 0
    tmp168 = tmp167.to(tl.int64)
    tmp169 = (tmp168 != 0)
    tmp170 = tmp165 | tmp169
    tmp171 = tmp156 & tmp170
    tmp172 = tmp152 & tmp143
    tmp173 = tmp154 == 0
    tmp174 = tmp172 & tmp173
    tmp176 = tmp175 == 0
    tmp178 = tmp177 == 0
    tmp179 = tmp176 | tmp178
    tmp180 = tmp174 & tmp179
    tmp181 = tmp180 | tmp171
    tmp182 = tmp112 | tmp181
    tmp183 = tmp150 & tmp121
    tmp184 = tmp176 == 0
    tmp185 = tmp183 & tmp184
    tmp186 = tmp185 == 0
    tmp187 = tmp121 & tmp186
    tmp188 = tmp156 & tmp154
    tmp189 = tmp171 == 0
    tmp190 = tmp188 & tmp189
    tmp191 = tmp187 | tmp190
    tmp192 = tmp179 == 0
    tmp193 = tmp174 & tmp192
    tmp195 = tmp194 == 0
    tmp196 = tmp195.to(tl.int64)
    tmp197 = (tmp196 != 0)
    tmp199 = tmp198 == 0
    tmp200 = tmp199.to(tl.int64)
    tmp201 = (tmp200 != 0)
    tmp202 = tmp197 | tmp201
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp202 | tmp206
    tmp208 = tmp207 == 0
    tmp209 = tmp193 & tmp208
    tmp210 = tmp156 | tmp209
    tmp211 = tmp210 == 0
    tmp212 = tmp143 & tmp211
    tmp213 = tmp212 | tmp185
    tmp214 = tmp182 == 0
    tmp215 = tmp72 & tmp214
    tmp218 = tmp217.to(tl.float64)
    tmp219 = tmp218 <= tmp78
    tmp220 = tmp215 & tmp219
    tmp221 = tmp191 == 0
    tmp222 = tmp220 & tmp221
    tmp223 = tmp213 == 0
    tmp225 = tmp223 | tmp224
    tmp226 = tmp222 & tmp225
    tmp228 = tmp227 == 0
    tmp229 = tmp228.to(tl.int64)
    tmp230 = (tmp229 != 0)
    tmp232 = tmp231 == 0
    tmp233 = tmp232.to(tl.int64)
    tmp234 = (tmp233 != 0)
    tmp235 = tmp230 | tmp234
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp235 | tmp239
    tmp241 = tmp226 & tmp240
    tmp242 = tmp222 & tmp213
    tmp243 = tmp224 == 0
    tmp244 = tmp242 & tmp243
    tmp246 = tmp245 == 0
    tmp248 = tmp247 == 0
    tmp249 = tmp246 | tmp248
    tmp250 = tmp244 & tmp249
    tmp251 = tmp250 | tmp241
    tmp252 = tmp182 | tmp251
    tmp253 = tmp220 & tmp191
    tmp254 = tmp246 == 0
    tmp255 = tmp253 & tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp191 & tmp256
    tmp258 = tmp226 & tmp224
    tmp259 = tmp241 == 0
    tmp260 = tmp258 & tmp259
    tmp261 = tmp257 | tmp260
    tmp262 = tmp249 == 0
    tmp263 = tmp244 & tmp262
    tmp265 = tmp264 == 0
    tmp266 = tmp265.to(tl.int64)
    tmp267 = (tmp266 != 0)
    tmp269 = tmp268 == 0
    tmp270 = tmp269.to(tl.int64)
    tmp271 = (tmp270 != 0)
    tmp272 = tmp267 | tmp271
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp277 = tmp272 | tmp276
    tmp278 = tmp277 == 0
    tmp279 = tmp263 & tmp278
    tmp280 = tmp226 | tmp279
    tmp281 = tmp280 == 0
    tmp282 = tmp213 & tmp281
    tmp283 = tmp282 | tmp255
    tmp284 = tmp252 == 0
    tmp285 = tmp72 & tmp284
    tmp288 = tmp287.to(tl.float64)
    tmp289 = tmp288 <= tmp78
    tmp290 = tmp285 & tmp289
    tmp291 = tmp261 == 0
    tmp292 = tmp290 & tmp291
    tmp293 = tmp283 == 0
    tmp295 = tmp293 | tmp294
    tmp296 = tmp292 & tmp295
    tmp298 = tmp297 == 0
    tmp299 = tmp298.to(tl.int64)
    tmp300 = (tmp299 != 0)
    tmp302 = tmp301 == 0
    tmp303 = tmp302.to(tl.int64)
    tmp304 = (tmp303 != 0)
    tmp305 = tmp300 | tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp310 = tmp305 | tmp309
    tmp311 = tmp296 & tmp310
    tmp312 = tmp292 & tmp283
    tmp313 = tmp294 == 0
    tmp314 = tmp312 & tmp313
    tmp316 = tmp315 == 0
    tmp318 = tmp317 == 0
    tmp319 = tmp316 | tmp318
    tmp320 = tmp314 & tmp319
    tmp321 = tmp320 | tmp311
    tmp322 = tmp252 | tmp321
    tmp323 = tmp290 & tmp261
    tmp324 = tmp316 == 0
    tmp325 = tmp323 & tmp324
    tmp326 = tmp325 == 0
    tmp327 = tmp261 & tmp326
    tmp328 = tmp296 & tmp294
    tmp329 = tmp311 == 0
    tmp330 = tmp328 & tmp329
    tmp331 = tmp327 | tmp330
    tmp332 = tmp319 == 0
    tmp333 = tmp314 & tmp332
    tmp335 = tmp334 == 0
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp339 = tmp338 == 0
    tmp340 = tmp339.to(tl.int64)
    tmp341 = (tmp340 != 0)
    tmp342 = tmp337 | tmp341
    tmp344 = tmp343 == 0
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp342 | tmp346
    tmp348 = tmp347 == 0
    tmp349 = tmp333 & tmp348
    tmp350 = tmp296 | tmp349
    tmp351 = tmp350 == 0
    tmp352 = tmp283 & tmp351
    tmp353 = tmp352 | tmp325
    tmp354 = tmp322 == 0
    tmp355 = tmp72 & tmp354
    tmp358 = tmp357.to(tl.float64)
    tmp359 = tmp358 <= tmp78
    tmp360 = tmp355 & tmp359
    tmp361 = tmp331 == 0
    tmp362 = tmp360 & tmp361
    tmp363 = tmp353 == 0
    tmp365 = tmp363 | tmp364
    tmp366 = tmp362 & tmp365
    tmp368 = tmp367 == 0
    tmp369 = tmp368.to(tl.int64)
    tmp370 = (tmp369 != 0)
    tmp372 = tmp371 == 0
    tmp373 = tmp372.to(tl.int64)
    tmp374 = (tmp373 != 0)
    tmp375 = tmp370 | tmp374
    tmp377 = tmp376 == 0
    tmp378 = tmp377.to(tl.int64)
    tmp379 = (tmp378 != 0)
    tmp380 = tmp375 | tmp379
    tmp381 = tmp366 & tmp380
    tmp382 = tmp362 & tmp353
    tmp383 = tmp364 == 0
    tmp384 = tmp382 & tmp383
    tmp386 = tmp385 == 0
    tmp388 = tmp387 == 0
    tmp389 = tmp386 | tmp388
    tmp390 = tmp384 & tmp389
    tmp391 = tmp390 | tmp381
    tmp392 = tmp322 | tmp391
    tmp393 = tmp360 & tmp331
    tmp394 = tmp386 == 0
    tmp395 = tmp393 & tmp394
    tmp396 = tmp395 == 0
    tmp397 = tmp331 & tmp396
    tmp398 = tmp366 & tmp364
    tmp399 = tmp381 == 0
    tmp400 = tmp398 & tmp399
    tmp401 = tmp397 | tmp400
    tmp402 = tmp389 == 0
    tmp403 = tmp384 & tmp402
    tmp405 = tmp404 == 0
    tmp406 = tmp405.to(tl.int64)
    tmp407 = (tmp406 != 0)
    tmp409 = tmp408 == 0
    tmp410 = tmp409.to(tl.int64)
    tmp411 = (tmp410 != 0)
    tmp412 = tmp407 | tmp411
    tmp414 = tmp413 == 0
    tmp415 = tmp414.to(tl.int64)
    tmp416 = (tmp415 != 0)
    tmp417 = tmp412 | tmp416
    tmp418 = tmp417 == 0
    tmp419 = tmp403 & tmp418
    tmp420 = tmp366 | tmp419
    tmp421 = tmp420 == 0
    tmp422 = tmp353 & tmp421
    tmp423 = tmp422 | tmp395
    tmp424 = tmp392 == 0
    tmp425 = tmp72 & tmp424
    tmp428 = tmp427.to(tl.float64)
    tmp429 = tmp428 <= tmp78
    tmp430 = tmp425 & tmp429
    tmp431 = tmp401 == 0
    tmp432 = tmp430 & tmp431
    tmp433 = tmp423 == 0
    tmp435 = tmp433 | tmp434
    tmp436 = tmp432 & tmp435
    tmp438 = tmp437 == 0
    tmp439 = tmp438.to(tl.int64)
    tmp440 = (tmp439 != 0)
    tmp442 = tmp441 == 0
    tmp443 = tmp442.to(tl.int64)
    tmp444 = (tmp443 != 0)
    tmp445 = tmp440 | tmp444
    tmp447 = tmp446 == 0
    tmp448 = tmp447.to(tl.int64)
    tmp449 = (tmp448 != 0)
    tmp450 = tmp445 | tmp449
    tmp451 = tmp436 & tmp450
    tmp452 = tmp432 & tmp423
    tmp453 = tmp434 == 0
    tmp454 = tmp452 & tmp453
    tmp456 = tmp455 == 0
    tmp458 = tmp457 == 0
    tmp459 = tmp456 | tmp458
    tmp460 = tmp454 & tmp459
    tmp461 = tmp460 | tmp451
    tmp462 = tmp392 | tmp461
    tmp463 = tmp430 & tmp401
    tmp464 = tmp456 == 0
    tmp465 = tmp463 & tmp464
    tmp466 = tmp465 == 0
    tmp467 = tmp401 & tmp466
    tmp468 = tmp436 & tmp434
    tmp469 = tmp451 == 0
    tmp470 = tmp468 & tmp469
    tmp471 = tmp467 | tmp470
    tmp472 = tmp459 == 0
    tmp473 = tmp454 & tmp472
    tmp475 = tmp474 == 0
    tmp476 = tmp475.to(tl.int64)
    tmp477 = (tmp476 != 0)
    tmp479 = tmp478 == 0
    tmp480 = tmp479.to(tl.int64)
    tmp481 = (tmp480 != 0)
    tmp482 = tmp477 | tmp481
    tmp484 = tmp483 == 0
    tmp485 = tmp484.to(tl.int64)
    tmp486 = (tmp485 != 0)
    tmp487 = tmp482 | tmp486
    tmp488 = tmp487 == 0
    tmp489 = tmp473 & tmp488
    tmp490 = tmp436 | tmp489
    tmp491 = tmp490 == 0
    tmp492 = tmp423 & tmp491
    tmp493 = tmp492 | tmp465
    tmp494 = tmp462 == 0
    tmp495 = tmp72 & tmp494
    tmp498 = tmp497.to(tl.float64)
    tmp499 = tmp498 <= tmp78
    tmp500 = tmp495 & tmp499
    tmp501 = tmp471 == 0
    tmp502 = tmp500 & tmp501
    tmp503 = tmp493 == 0
    tmp505 = tmp503 | tmp504
    tmp506 = tmp502 & tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp512 = tmp511 == 0
    tmp513 = tmp512.to(tl.int64)
    tmp514 = (tmp513 != 0)
    tmp515 = tmp510 | tmp514
    tmp517 = tmp516 == 0
    tmp518 = tmp517.to(tl.int64)
    tmp519 = (tmp518 != 0)
    tmp520 = tmp515 | tmp519
    tmp521 = tmp506 & tmp520
    tmp522 = tmp502 & tmp493
    tmp523 = tmp504 == 0
    tmp524 = tmp522 & tmp523
    tmp526 = tmp525 == 0
    tmp528 = tmp527 == 0
    tmp529 = tmp526 | tmp528
    tmp530 = tmp524 & tmp529
    tmp531 = tmp530 | tmp521
    tmp532 = tmp462 | tmp531
    tmp533 = tmp500 & tmp471
    tmp534 = tmp526 == 0
    tmp535 = tmp533 & tmp534
    tmp536 = tmp535 == 0
    tmp537 = tmp471 & tmp536
    tmp538 = tmp506 & tmp504
    tmp539 = tmp521 == 0
    tmp540 = tmp538 & tmp539
    tmp541 = tmp537 | tmp540
    tmp542 = tmp529 == 0
    tmp543 = tmp524 & tmp542
    tmp545 = tmp544 == 0
    tmp546 = tmp545.to(tl.int64)
    tmp547 = (tmp546 != 0)
    tmp549 = tmp548 == 0
    tmp550 = tmp549.to(tl.int64)
    tmp551 = (tmp550 != 0)
    tmp552 = tmp547 | tmp551
    tmp554 = tmp553 == 0
    tmp555 = tmp554.to(tl.int64)
    tmp556 = (tmp555 != 0)
    tmp557 = tmp552 | tmp556
    tmp558 = tmp557 == 0
    tmp559 = tmp543 & tmp558
    tmp560 = tmp506 | tmp559
    tmp561 = tmp560 == 0
    tmp562 = tmp493 & tmp561
    tmp563 = tmp562 | tmp535
    tmp564 = tmp532 == 0
    tmp565 = tmp72 & tmp564
    tmp568 = tmp567.to(tl.float64)
    tmp569 = tmp568 <= tmp78
    tmp570 = tmp565 & tmp569
    tl.store(in_out_ptr0 + (x0), tmp532, xmask)
    tl.store(out_ptr22 + (x0), tmp541, xmask)
    tl.store(in_out_ptr8 + (x0), tmp563, xmask)
    tl.store(out_ptr23 + (x0), tmp570, xmask)
''', device_str='cuda')


# kernel path: /home/makita/test_ws/src/reserch_test/.forward_v2_cache/inductor/ub/cubu6oigc3mmx35fsdiemcthsyls3n4jmat3bhusp5skuhwpjp5l.py
# Topologically Sorted Source Nodes: [and__692, invert_450, and__693, and__670, invert_436, and__671, and__648, invert_422, and__649, and__626, invert_408, and__627, and__604, invert_394, and__605, and__582, invert_380, and__583, and__560, invert_366, and__561, invert_354, and__542, and__543, invert_355, and__544, inside_3, invert_349, squeeze_3, reentry_3, getitem_441, invalid_24, invert_359, and__550, invert_360, or__140, working_24, invert_350, crossing_3, getitem_445, hit_24, or__141, failed_25, invert_367, and__562, getitem_449, le_34, live_25, and__553, getitem_446, invert_361, leaving_24, invert_364, and__557, and__558, invert_365, and__559, entry_24, invert_368, and__564, invert_356, and__546, and__547, invert_357, and__548, getitem_443, invert_358, departing_update_24, invert_351, touching_3, getitem_447, invert_362, and__555, or__142, invert_363, and__556, departing_24, and__565, invert_369, and__566, getitem_451, invalid_25, invert_373, and__572, invert_374, or__145, working_25, getitem_455, hit_25, or__146, failed_26, invert_381, and__584, getitem_459, le_35, live_26, and__575, getitem_456, invert_375, leaving_25, invert_378, and__579, and__580, invert_379, and__581, entry_25, invert_382, and__586, invert_370, and__568, and__569, invert_371, and__570, getitem_453, invert_372, departing_update_25, getitem_457, invert_376, and__577, or__147, invert_377, and__578, departing_25, and__587, invert_383, and__588, getitem_461, invalid_26, invert_387, and__594, invert_388, or__150, working_26, getitem_465, hit_26, or__151, failed_27, invert_395, and__606, getitem_469, le_36, live_27, and__597, getitem_466, invert_389, leaving_26, invert_392, and__601, and__602, invert_393, and__603, entry_26, invert_396, and__608, invert_384, and__590, and__591, invert_385, and__592, getitem_463, invert_386, departing_update_26, getitem_467, invert_390, and__599, or__152, invert_391, and__600, departing_26, and__609, invert_397, and__610, getitem_471, invalid_27, invert_401, and__616, invert_402, or__155, working_27, getitem_475, hit_27, or__156, failed_28, invert_409, and__628, getitem_479, le_37, live_28, and__619, getitem_476, invert_403, leaving_27, invert_406, and__623, and__624, invert_407, and__625, entry_27, invert_410, and__630, invert_398, and__612, and__613, invert_399, and__614, getitem_473, invert_400, departing_update_27, getitem_477, invert_404, and__621, or__157, invert_405, and__622, departing_27, and__631, invert_411, and__632, getitem_481, invalid_28, invert_415, and__638, invert_416, or__160, working_28, getitem_485, hit_28, or__161, failed_29, invert_423, and__650, getitem_489, le_38, live_29, and__641, getitem_486, invert_417, leaving_28, invert_420, and__645, and__646, invert_421, and__647, entry_28, invert_424, and__652, invert_412, and__634, and__635, invert_413, and__636, getitem_483, invert_414, departing_update_28, getitem_487, invert_418, and__643, or__162, invert_419, and__644, departing_28, and__653, invert_425, and__654, getitem_491, invalid_29, invert_429, and__660, invert_430, or__165, working_29, getitem_495, hit_29, or__166, failed_30, invert_437, and__672, getitem_499, le_39, live_30, and__663, getitem_496, invert_431, leaving_29, invert_434, and__667, and__668, invert_435, and__669, entry_29, invert_438, and__674, invert_426, and__656, and__657, invert_427, and__658, getitem_493, invert_428, departing_update_29, getitem_497, invert_432, and__665, or__167, invert_433, and__666, departing_29, and__675, invert_439, and__676, getitem_501, invalid_30, invert_443, and__682, invert_444, or__170, working_30, getitem_505, hit_30, or__171, failed_31, invert_451, and__694, getitem_509, le_40, live_31, and__685, getitem_506, invert_445, leaving_30, invert_448, and__689, and__690, invert_449, and__691, entry_30, and__707, getitem_516, invert_459, leaving_31, invert_462, and__711, invert_457, and__704, invert_440, and__678, and__679, invert_441, and__680, getitem_503, invert_442, departing_update_30, getitem_507, invert_446, and__687, or__172, invert_447, and__688, departing_30, invert_458, or__175, working_31, and__712, getitem_515, hit_31, invert_463, and__713, entry_31, invert_465, or__181, entry_32, invert_454, and__700, and__701, invert_455, and__702, getitem_513, invert_456, departing_update_31, getitem_517, invert_460, and__709, or__177, invert_461, and__710, departing_31, invert_464, or__180, departing_32, invert_452, and__696, and__697, invert_453, and__698, getitem_511, invalid_31, or__176, failed_32], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
# Source node to ATen node mapping:
#   and__542 => bitwise_and_550
#   and__543 => bitwise_and_551
#   and__544 => bitwise_and_552
#   and__546 => bitwise_and_554
#   and__547 => bitwise_and_555
#   and__548 => bitwise_and_556
#   and__550 => bitwise_and_558
#   and__553 => bitwise_and_561
#   and__555 => bitwise_and_563
#   and__556 => bitwise_and_564
#   and__557 => bitwise_and_565
#   and__558 => bitwise_and_566, select_397
#   and__559 => bitwise_and_567
#   and__560 => bitwise_and_568
#   and__561 => bitwise_and_569
#   and__562 => bitwise_and_570
#   and__564 => bitwise_and_572
#   and__565 => bitwise_and_573
#   and__566 => bitwise_and_574
#   and__568 => bitwise_and_576
#   and__569 => bitwise_and_577
#   and__570 => bitwise_and_578
#   and__572 => bitwise_and_580
#   and__575 => bitwise_and_583
#   and__577 => bitwise_and_585
#   and__578 => bitwise_and_586
#   and__579 => bitwise_and_587
#   and__580 => bitwise_and_588, select_411
#   and__581 => bitwise_and_589
#   and__582 => bitwise_and_590
#   and__583 => bitwise_and_591
#   and__584 => bitwise_and_592
#   and__586 => bitwise_and_594
#   and__587 => bitwise_and_595
#   and__588 => bitwise_and_596
#   and__590 => bitwise_and_598
#   and__591 => bitwise_and_599
#   and__592 => bitwise_and_600
#   and__594 => bitwise_and_602
#   and__597 => bitwise_and_605
#   and__599 => bitwise_and_607
#   and__600 => bitwise_and_608
#   and__601 => bitwise_and_609
#   and__602 => bitwise_and_610, select_425
#   and__603 => bitwise_and_611
#   and__604 => bitwise_and_612
#   and__605 => bitwise_and_613
#   and__606 => bitwise_and_614
#   and__608 => bitwise_and_616
#   and__609 => bitwise_and_617
#   and__610 => bitwise_and_618
#   and__612 => bitwise_and_620
#   and__613 => bitwise_and_621
#   and__614 => bitwise_and_622
#   and__616 => bitwise_and_624
#   and__619 => bitwise_and_627
#   and__621 => bitwise_and_629
#   and__622 => bitwise_and_630
#   and__623 => bitwise_and_631
#   and__624 => bitwise_and_632, select_439
#   and__625 => bitwise_and_633
#   and__626 => bitwise_and_634
#   and__627 => bitwise_and_635
#   and__628 => bitwise_and_636
#   and__630 => bitwise_and_638
#   and__631 => bitwise_and_639
#   and__632 => bitwise_and_640
#   and__634 => bitwise_and_642
#   and__635 => bitwise_and_643
#   and__636 => bitwise_and_644
#   and__638 => bitwise_and_646
#   and__641 => bitwise_and_649
#   and__643 => bitwise_and_651
#   and__644 => bitwise_and_652
#   and__645 => bitwise_and_653
#   and__646 => bitwise_and_654, select_453
#   and__647 => bitwise_and_655
#   and__648 => bitwise_and_656
#   and__649 => bitwise_and_657
#   and__650 => bitwise_and_658
#   and__652 => bitwise_and_660
#   and__653 => bitwise_and_661
#   and__654 => bitwise_and_662
#   and__656 => bitwise_and_664
#   and__657 => bitwise_and_665
#   and__658 => bitwise_and_666
#   and__660 => bitwise_and_668
#   and__663 => bitwise_and_671
#   and__665 => bitwise_and_673
#   and__666 => bitwise_and_674
#   and__667 => bitwise_and_675
#   and__668 => bitwise_and_676, select_467
#   and__669 => bitwise_and_677
#   and__670 => bitwise_and_678
#   and__671 => bitwise_and_679
#   and__672 => bitwise_and_680
#   and__674 => bitwise_and_682
#   and__675 => bitwise_and_683
#   and__676 => bitwise_and_684
#   and__678 => bitwise_and_686
#   and__679 => bitwise_and_687
#   and__680 => bitwise_and_688
#   and__682 => bitwise_and_690
#   and__685 => bitwise_and_693
#   and__687 => bitwise_and_695
#   and__688 => bitwise_and_696
#   and__689 => bitwise_and_697
#   and__690 => bitwise_and_698, select_481
#   and__691 => bitwise_and_699
#   and__692 => bitwise_and_700
#   and__693 => bitwise_and_701
#   and__694 => bitwise_and_702
#   and__696 => bitwise_and_704
#   and__697 => bitwise_and_705
#   and__698 => bitwise_and_706
#   and__700 => bitwise_and_708
#   and__701 => bitwise_and_709
#   and__702 => bitwise_and_710
#   and__704 => bitwise_and_712
#   and__707 => bitwise_and_715
#   and__709 => bitwise_and_717
#   and__710 => bitwise_and_718
#   and__711 => bitwise_and_719
#   and__712 => bitwise_and_720, select_495
#   and__713 => bitwise_and_721
#   crossing_3 => any_22
#   departing_24 => bitwise_or_168
#   departing_25 => bitwise_or_174
#   departing_26 => bitwise_or_180
#   departing_27 => bitwise_or_186
#   departing_28 => bitwise_or_192
#   departing_29 => bitwise_or_198
#   departing_30 => bitwise_or_204
#   departing_31 => bitwise_or_210
#   departing_32 => bitwise_and_722
#   departing_update_24 => bitwise_and_557
#   departing_update_25 => bitwise_and_579
#   departing_update_26 => bitwise_and_601
#   departing_update_27 => bitwise_and_623
#   departing_update_28 => bitwise_and_645
#   departing_update_29 => bitwise_and_667
#   departing_update_30 => bitwise_and_689
#   departing_update_31 => bitwise_and_711
#   entry_24 => bitwise_or_169
#   entry_25 => bitwise_or_175
#   entry_26 => bitwise_or_181
#   entry_27 => bitwise_or_187
#   entry_28 => bitwise_or_193
#   entry_29 => bitwise_or_199
#   entry_30 => bitwise_or_205
#   entry_31 => bitwise_or_211
#   entry_32 => bitwise_and_723
#   failed_25 => bitwise_or_166
#   failed_26 => bitwise_or_172
#   failed_27 => bitwise_or_178
#   failed_28 => bitwise_or_184
#   failed_29 => bitwise_or_190
#   failed_30 => bitwise_or_196
#   failed_31 => bitwise_or_202
#   failed_32 => bitwise_or_208
#   getitem_441 => select_387
#   getitem_443 => select_390
#   getitem_445 => select_393
#   getitem_446 => select_394
#   getitem_447 => select_395
#   getitem_449 => select_398
#   getitem_451 => select_401
#   getitem_453 => select_404
#   getitem_455 => select_407
#   getitem_456 => select_408
#   getitem_457 => select_409
#   getitem_459 => select_412
#   getitem_461 => select_415
#   getitem_463 => select_418
#   getitem_465 => select_421
#   getitem_466 => select_422
#   getitem_467 => select_423
#   getitem_469 => select_426
#   getitem_471 => select_429
#   getitem_473 => select_432
#   getitem_475 => select_435
#   getitem_476 => select_436
#   getitem_477 => select_437
#   getitem_479 => select_440
#   getitem_481 => select_443
#   getitem_483 => select_446
#   getitem_485 => select_449
#   getitem_486 => select_450
#   getitem_487 => select_451
#   getitem_489 => select_454
#   getitem_491 => select_457
#   getitem_493 => select_460
#   getitem_495 => select_463
#   getitem_496 => select_464
#   getitem_497 => select_465
#   getitem_499 => select_468
#   getitem_501 => select_471
#   getitem_503 => select_474
#   getitem_505 => select_477
#   getitem_506 => select_478
#   getitem_507 => select_479
#   getitem_509 => select_482
#   getitem_511 => select_485
#   getitem_513 => select_488
#   getitem_515 => select_491
#   getitem_516 => select_492
#   getitem_517 => select_493
#   hit_24 => bitwise_and_560
#   hit_25 => bitwise_and_582
#   hit_26 => bitwise_and_604
#   hit_27 => bitwise_and_626
#   hit_28 => bitwise_and_648
#   hit_29 => bitwise_and_670
#   hit_30 => bitwise_and_692
#   hit_31 => bitwise_and_714
#   inside_3 => bitwise_not_348
#   invalid_24 => bitwise_and_553
#   invalid_25 => bitwise_and_575
#   invalid_26 => bitwise_and_597
#   invalid_27 => bitwise_and_619
#   invalid_28 => bitwise_and_641
#   invalid_29 => bitwise_and_663
#   invalid_30 => bitwise_and_685
#   invalid_31 => bitwise_and_707
#   invert_349 => bitwise_not_349
#   invert_350 => bitwise_not_350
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
#   leaving_24 => bitwise_and_562
#   leaving_25 => bitwise_and_584
#   leaving_26 => bitwise_and_606
#   leaving_27 => bitwise_and_628
#   leaving_28 => bitwise_and_650
#   leaving_29 => bitwise_and_672
#   leaving_30 => bitwise_and_694
#   leaving_31 => bitwise_and_716
#   live_25 => bitwise_and_571
#   live_26 => bitwise_and_593
#   live_27 => bitwise_and_615
#   live_28 => bitwise_and_637
#   live_29 => bitwise_and_659
#   live_30 => bitwise_and_681
#   live_31 => bitwise_and_703
#   or__140 => bitwise_or_164, select_392
#   or__141 => bitwise_or_165
#   or__142 => bitwise_or_167
#   or__145 => bitwise_or_170, select_406
#   or__146 => bitwise_or_171
#   or__147 => bitwise_or_173
#   or__150 => bitwise_or_176, select_420
#   or__151 => bitwise_or_177
#   or__152 => bitwise_or_179
#   or__155 => bitwise_or_182, select_434
#   or__156 => bitwise_or_183
#   or__157 => bitwise_or_185
#   or__160 => bitwise_or_188, select_448
#   or__161 => bitwise_or_189
#   or__162 => bitwise_or_191
#   or__165 => bitwise_or_194, select_462
#   or__166 => bitwise_or_195
#   or__167 => bitwise_or_197
#   or__170 => bitwise_or_200, select_476
#   or__171 => bitwise_or_201
#   or__172 => bitwise_or_203
#   or__175 => bitwise_or_206, select_490
#   or__176 => bitwise_or_207
#   or__177 => bitwise_or_209
#   or__180 => bitwise_or_212
#   or__181 => bitwise_or_213
#   reentry_3 => bitwise_or_161
#   squeeze_3 => squeeze_3
#   touching_3 => any_24
#   working_24 => bitwise_and_559
#   working_25 => bitwise_and_581
#   working_26 => bitwise_and_603
#   working_27 => bitwise_and_625
#   working_28 => bitwise_and_647
#   working_29 => bitwise_and_669
#   working_30 => bitwise_and_691
#   working_31 => bitwise_and_713
# Graph fragment:
#   %bitwise_and_549 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_549]
#   %bitwise_or_158 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_158]
#   %bitwise_or_157 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_157]
#   %bitwise_and_545 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=bitwise_and_545]
#   %any_21 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_21]
#   %bitwise_or_155 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_155]
#   %any_19 : Tensor "b8[1024, 8][8, 1]cuda:0" = PlaceHolder[target=any_19]
#   %any_20 : Tensor "b8[1024, 8, 1][8, 1, 8192]cuda:0" = PlaceHolder[target=any_20]
#   %bitwise_and_560 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_560]
#   %any_23 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0" = PlaceHolder[target=any_23]
#   %bitwise_and_563 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_563]
#   %arg5_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %le : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=le]
#   %bitwise_and_1 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %bitwise_or_166 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_166]
#   %arg14_1 : Tensor "i64[8][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %clamp_min : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=clamp_min]
#   %bitwise_and_571 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_571]
#   %bitwise_or_169 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_169]
#   %bitwise_or_168 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_168]
#   %bitwise_and_582 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_582]
#   %bitwise_and_585 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_585]
#   %bitwise_or_172 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_172]
#   %bitwise_and_593 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_593]
#   %bitwise_or_175 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_175]
#   %bitwise_or_174 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_174]
#   %bitwise_and_604 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_604]
#   %bitwise_and_607 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_607]
#   %bitwise_or_178 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_178]
#   %bitwise_and_615 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_615]
#   %bitwise_or_181 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_181]
#   %bitwise_or_180 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_180]
#   %bitwise_and_626 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_626]
#   %bitwise_and_629 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_629]
#   %bitwise_or_184 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_184]
#   %bitwise_and_637 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_637]
#   %bitwise_or_187 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_187]
#   %bitwise_or_186 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_186]
#   %bitwise_and_648 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_648]
#   %bitwise_and_651 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_651]
#   %bitwise_or_190 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_190]
#   %bitwise_and_659 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_659]
#   %bitwise_or_193 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_193]
#   %bitwise_or_192 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_192]
#   %bitwise_and_670 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_670]
#   %bitwise_and_673 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_673]
#   %bitwise_or_196 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_196]
#   %bitwise_and_681 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_681]
#   %bitwise_or_199 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_199]
#   %bitwise_or_198 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_198]
#   %bitwise_and_692 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_692]
#   %bitwise_and_695 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_695]
#   %bitwise_or_202 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_202]
#   %bitwise_and_703 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_703]
#   %bitwise_or_205 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_205]
#   %bitwise_or_204 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_or_204]
#   %bitwise_and_714 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_714]
#   %bitwise_and_717 : Tensor "b8[1024][1]cuda:0" = PlaceHolder[target=bitwise_and_717]
#   %bitwise_and_700 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_450 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_701 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_700, %bitwise_not_450), kwargs = {})
#   %bitwise_and_678 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_436 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_679 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_678, %bitwise_not_436), kwargs = {})
#   %bitwise_and_656 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_422 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_657 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_656, %bitwise_not_422), kwargs = {})
#   %bitwise_and_634 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_408 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_635 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_634, %bitwise_not_408), kwargs = {})
#   %bitwise_and_612 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_394 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_613 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_612, %bitwise_not_394), kwargs = {})
#   %bitwise_and_590 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_380 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_591 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_590, %bitwise_not_380), kwargs = {})
#   %bitwise_and_568 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%arg5_1, %le), kwargs = {})
#   %bitwise_not_366 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_1,), kwargs = {})
#   %bitwise_and_569 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_568, %bitwise_not_366), kwargs = {})
#   %bitwise_not_354 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_158,), kwargs = {})
#   %bitwise_and_550 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_549, %bitwise_not_354), kwargs = {})
#   %bitwise_and_551 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_550, %bitwise_or_157), kwargs = {})
#   %select_386 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 0), kwargs = {})
#   %bitwise_not_355 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_386,), kwargs = {})
#   %bitwise_and_552 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_551, %bitwise_not_355), kwargs = {})
#   %bitwise_not_348 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_19,), kwargs = {})
#   %bitwise_not_349 : Tensor "b8[1024, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_20,), kwargs = {})
#   %squeeze_3 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%bitwise_not_349, -1), kwargs = {})
#   %bitwise_or_161 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=16] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_348, %squeeze_3), kwargs = {})
#   %select_387 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 0), kwargs = {})
#   %bitwise_and_553 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_552, %select_387), kwargs = {})
#   %bitwise_not_359 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_158,), kwargs = {})
#   %bitwise_and_558 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_549, %bitwise_not_359), kwargs = {})
#   %bitwise_not_360 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_157,), kwargs = {})
#   %select_392 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 0), kwargs = {})
#   %bitwise_or_164 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_360, %select_392), kwargs = {})
#   %bitwise_and_559 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_558, %bitwise_or_164), kwargs = {})
#   %bitwise_not_350 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_21,), kwargs = {})
#   %any_22 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_350, -1), kwargs = {})
#   %select_393 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 0), kwargs = {})
#   %bitwise_and_560 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_559, %select_393), kwargs = {})
#   %bitwise_or_165 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_553, %bitwise_and_560), kwargs = {})
#   %bitwise_or_166 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_155, %bitwise_or_165), kwargs = {})
#   %bitwise_not_367 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_166,), kwargs = {})
#   %bitwise_and_570 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_569, %bitwise_not_367), kwargs = {})
#   %select_398 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 1), kwargs = {})
#   %le_34 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_398, %clamp_min), kwargs = {})
#   %bitwise_and_571 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_570, %le_34), kwargs = {})
#   %bitwise_and_561 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_549, %bitwise_or_158), kwargs = {})
#   %select_394 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 0), kwargs = {})
#   %bitwise_not_361 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_394,), kwargs = {})
#   %bitwise_and_562 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_561, %bitwise_not_361), kwargs = {})
#   %bitwise_not_364 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_562,), kwargs = {})
#   %bitwise_and_565 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_158, %bitwise_not_364), kwargs = {})
#   %select_397 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 0), kwargs = {})
#   %bitwise_and_566 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_559, %select_397), kwargs = {})
#   %bitwise_not_365 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_560,), kwargs = {})
#   %bitwise_and_567 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_566, %bitwise_not_365), kwargs = {})
#   %bitwise_or_169 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_565, %bitwise_and_567), kwargs = {})
#   %bitwise_not_368 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_169,), kwargs = {})
#   %bitwise_and_572 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_571, %bitwise_not_368), kwargs = {})
#   %bitwise_not_356 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_158,), kwargs = {})
#   %bitwise_and_554 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_549, %bitwise_not_356), kwargs = {})
#   %bitwise_and_555 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_554, %bitwise_or_157), kwargs = {})
#   %select_389 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 0), kwargs = {})
#   %bitwise_not_357 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_389,), kwargs = {})
#   %bitwise_and_556 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_555, %bitwise_not_357), kwargs = {})
#   %select_390 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 0), kwargs = {})
#   %bitwise_not_358 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_390,), kwargs = {})
#   %bitwise_and_557 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_556, %bitwise_not_358), kwargs = {})
#   %bitwise_not_351 : Tensor "b8[1024, 8, 3][24, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%any_23,), kwargs = {})
#   %any_24 : Tensor "b8[1024, 8][8, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.any.dim](args = (%bitwise_not_351, -1), kwargs = {})
#   %select_395 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 0), kwargs = {})
#   %bitwise_not_362 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_395,), kwargs = {})
#   %bitwise_and_563 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_557, %bitwise_not_362), kwargs = {})
#   %bitwise_or_167 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_559, %bitwise_and_563), kwargs = {})
#   %bitwise_not_363 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_167,), kwargs = {})
#   %bitwise_and_564 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_157, %bitwise_not_363), kwargs = {})
#   %bitwise_or_168 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_564, %bitwise_and_562), kwargs = {})
#   %bitwise_and_573 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_572, %bitwise_or_168), kwargs = {})
#   %select_400 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 1), kwargs = {})
#   %bitwise_not_369 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_400,), kwargs = {})
#   %bitwise_and_574 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_573, %bitwise_not_369), kwargs = {})
#   %select_401 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 1), kwargs = {})
#   %bitwise_and_575 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_574, %select_401), kwargs = {})
#   %bitwise_not_373 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_169,), kwargs = {})
#   %bitwise_and_580 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_571, %bitwise_not_373), kwargs = {})
#   %bitwise_not_374 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_168,), kwargs = {})
#   %select_406 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 1), kwargs = {})
#   %bitwise_or_170 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_374, %select_406), kwargs = {})
#   %bitwise_and_581 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_580, %bitwise_or_170), kwargs = {})
#   %select_407 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 1), kwargs = {})
#   %bitwise_and_582 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_581, %select_407), kwargs = {})
#   %bitwise_or_171 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_575, %bitwise_and_582), kwargs = {})
#   %bitwise_or_172 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_166, %bitwise_or_171), kwargs = {})
#   %bitwise_not_381 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_172,), kwargs = {})
#   %bitwise_and_592 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_591, %bitwise_not_381), kwargs = {})
#   %select_412 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 2), kwargs = {})
#   %le_35 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_412, %clamp_min), kwargs = {})
#   %bitwise_and_593 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_592, %le_35), kwargs = {})
#   %bitwise_and_583 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_571, %bitwise_or_169), kwargs = {})
#   %select_408 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 1), kwargs = {})
#   %bitwise_not_375 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_408,), kwargs = {})
#   %bitwise_and_584 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_583, %bitwise_not_375), kwargs = {})
#   %bitwise_not_378 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_584,), kwargs = {})
#   %bitwise_and_587 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_169, %bitwise_not_378), kwargs = {})
#   %select_411 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 1), kwargs = {})
#   %bitwise_and_588 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_581, %select_411), kwargs = {})
#   %bitwise_not_379 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_582,), kwargs = {})
#   %bitwise_and_589 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_588, %bitwise_not_379), kwargs = {})
#   %bitwise_or_175 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_587, %bitwise_and_589), kwargs = {})
#   %bitwise_not_382 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_175,), kwargs = {})
#   %bitwise_and_594 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_593, %bitwise_not_382), kwargs = {})
#   %bitwise_not_370 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_169,), kwargs = {})
#   %bitwise_and_576 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_571, %bitwise_not_370), kwargs = {})
#   %bitwise_and_577 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_576, %bitwise_or_168), kwargs = {})
#   %select_403 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 1), kwargs = {})
#   %bitwise_not_371 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_403,), kwargs = {})
#   %bitwise_and_578 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_577, %bitwise_not_371), kwargs = {})
#   %select_404 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 1), kwargs = {})
#   %bitwise_not_372 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_404,), kwargs = {})
#   %bitwise_and_579 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_578, %bitwise_not_372), kwargs = {})
#   %select_409 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 1), kwargs = {})
#   %bitwise_not_376 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_409,), kwargs = {})
#   %bitwise_and_585 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_579, %bitwise_not_376), kwargs = {})
#   %bitwise_or_173 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_581, %bitwise_and_585), kwargs = {})
#   %bitwise_not_377 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_173,), kwargs = {})
#   %bitwise_and_586 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_168, %bitwise_not_377), kwargs = {})
#   %bitwise_or_174 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_586, %bitwise_and_584), kwargs = {})
#   %bitwise_and_595 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_594, %bitwise_or_174), kwargs = {})
#   %select_414 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 2), kwargs = {})
#   %bitwise_not_383 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_414,), kwargs = {})
#   %bitwise_and_596 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_595, %bitwise_not_383), kwargs = {})
#   %select_415 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 2), kwargs = {})
#   %bitwise_and_597 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_596, %select_415), kwargs = {})
#   %bitwise_not_387 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_175,), kwargs = {})
#   %bitwise_and_602 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_593, %bitwise_not_387), kwargs = {})
#   %bitwise_not_388 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_174,), kwargs = {})
#   %select_420 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 2), kwargs = {})
#   %bitwise_or_176 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_388, %select_420), kwargs = {})
#   %bitwise_and_603 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_602, %bitwise_or_176), kwargs = {})
#   %select_421 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 2), kwargs = {})
#   %bitwise_and_604 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_603, %select_421), kwargs = {})
#   %bitwise_or_177 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_597, %bitwise_and_604), kwargs = {})
#   %bitwise_or_178 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_172, %bitwise_or_177), kwargs = {})
#   %bitwise_not_395 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_178,), kwargs = {})
#   %bitwise_and_614 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_613, %bitwise_not_395), kwargs = {})
#   %select_426 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 3), kwargs = {})
#   %le_36 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_426, %clamp_min), kwargs = {})
#   %bitwise_and_615 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_614, %le_36), kwargs = {})
#   %bitwise_and_605 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_593, %bitwise_or_175), kwargs = {})
#   %select_422 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 2), kwargs = {})
#   %bitwise_not_389 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_422,), kwargs = {})
#   %bitwise_and_606 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_605, %bitwise_not_389), kwargs = {})
#   %bitwise_not_392 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_606,), kwargs = {})
#   %bitwise_and_609 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_175, %bitwise_not_392), kwargs = {})
#   %select_425 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 2), kwargs = {})
#   %bitwise_and_610 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_603, %select_425), kwargs = {})
#   %bitwise_not_393 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_604,), kwargs = {})
#   %bitwise_and_611 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_610, %bitwise_not_393), kwargs = {})
#   %bitwise_or_181 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_609, %bitwise_and_611), kwargs = {})
#   %bitwise_not_396 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_181,), kwargs = {})
#   %bitwise_and_616 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_615, %bitwise_not_396), kwargs = {})
#   %bitwise_not_384 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_175,), kwargs = {})
#   %bitwise_and_598 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_593, %bitwise_not_384), kwargs = {})
#   %bitwise_and_599 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_598, %bitwise_or_174), kwargs = {})
#   %select_417 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 2), kwargs = {})
#   %bitwise_not_385 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_417,), kwargs = {})
#   %bitwise_and_600 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_599, %bitwise_not_385), kwargs = {})
#   %select_418 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 2), kwargs = {})
#   %bitwise_not_386 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_418,), kwargs = {})
#   %bitwise_and_601 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_600, %bitwise_not_386), kwargs = {})
#   %select_423 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 2), kwargs = {})
#   %bitwise_not_390 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_423,), kwargs = {})
#   %bitwise_and_607 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_601, %bitwise_not_390), kwargs = {})
#   %bitwise_or_179 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_603, %bitwise_and_607), kwargs = {})
#   %bitwise_not_391 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_179,), kwargs = {})
#   %bitwise_and_608 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_174, %bitwise_not_391), kwargs = {})
#   %bitwise_or_180 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_608, %bitwise_and_606), kwargs = {})
#   %bitwise_and_617 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_616, %bitwise_or_180), kwargs = {})
#   %select_428 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 3), kwargs = {})
#   %bitwise_not_397 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_428,), kwargs = {})
#   %bitwise_and_618 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_617, %bitwise_not_397), kwargs = {})
#   %select_429 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 3), kwargs = {})
#   %bitwise_and_619 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_618, %select_429), kwargs = {})
#   %bitwise_not_401 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_181,), kwargs = {})
#   %bitwise_and_624 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_615, %bitwise_not_401), kwargs = {})
#   %bitwise_not_402 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_180,), kwargs = {})
#   %select_434 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 3), kwargs = {})
#   %bitwise_or_182 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_402, %select_434), kwargs = {})
#   %bitwise_and_625 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_624, %bitwise_or_182), kwargs = {})
#   %select_435 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 3), kwargs = {})
#   %bitwise_and_626 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_625, %select_435), kwargs = {})
#   %bitwise_or_183 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_619, %bitwise_and_626), kwargs = {})
#   %bitwise_or_184 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_178, %bitwise_or_183), kwargs = {})
#   %bitwise_not_409 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_184,), kwargs = {})
#   %bitwise_and_636 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_635, %bitwise_not_409), kwargs = {})
#   %select_440 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 4), kwargs = {})
#   %le_37 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_440, %clamp_min), kwargs = {})
#   %bitwise_and_637 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_636, %le_37), kwargs = {})
#   %bitwise_and_627 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_615, %bitwise_or_181), kwargs = {})
#   %select_436 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 3), kwargs = {})
#   %bitwise_not_403 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_436,), kwargs = {})
#   %bitwise_and_628 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_627, %bitwise_not_403), kwargs = {})
#   %bitwise_not_406 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_628,), kwargs = {})
#   %bitwise_and_631 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_181, %bitwise_not_406), kwargs = {})
#   %select_439 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 3), kwargs = {})
#   %bitwise_and_632 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_625, %select_439), kwargs = {})
#   %bitwise_not_407 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_626,), kwargs = {})
#   %bitwise_and_633 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_632, %bitwise_not_407), kwargs = {})
#   %bitwise_or_187 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_631, %bitwise_and_633), kwargs = {})
#   %bitwise_not_410 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_187,), kwargs = {})
#   %bitwise_and_638 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_637, %bitwise_not_410), kwargs = {})
#   %bitwise_not_398 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_181,), kwargs = {})
#   %bitwise_and_620 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_615, %bitwise_not_398), kwargs = {})
#   %bitwise_and_621 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_620, %bitwise_or_180), kwargs = {})
#   %select_431 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 3), kwargs = {})
#   %bitwise_not_399 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_431,), kwargs = {})
#   %bitwise_and_622 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_621, %bitwise_not_399), kwargs = {})
#   %select_432 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 3), kwargs = {})
#   %bitwise_not_400 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_432,), kwargs = {})
#   %bitwise_and_623 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_622, %bitwise_not_400), kwargs = {})
#   %select_437 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 3), kwargs = {})
#   %bitwise_not_404 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_437,), kwargs = {})
#   %bitwise_and_629 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_623, %bitwise_not_404), kwargs = {})
#   %bitwise_or_185 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_625, %bitwise_and_629), kwargs = {})
#   %bitwise_not_405 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_185,), kwargs = {})
#   %bitwise_and_630 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_180, %bitwise_not_405), kwargs = {})
#   %bitwise_or_186 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_630, %bitwise_and_628), kwargs = {})
#   %bitwise_and_639 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_638, %bitwise_or_186), kwargs = {})
#   %select_442 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 4), kwargs = {})
#   %bitwise_not_411 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_442,), kwargs = {})
#   %bitwise_and_640 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_639, %bitwise_not_411), kwargs = {})
#   %select_443 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 4), kwargs = {})
#   %bitwise_and_641 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_640, %select_443), kwargs = {})
#   %bitwise_not_415 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_187,), kwargs = {})
#   %bitwise_and_646 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_637, %bitwise_not_415), kwargs = {})
#   %bitwise_not_416 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_186,), kwargs = {})
#   %select_448 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 4), kwargs = {})
#   %bitwise_or_188 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_416, %select_448), kwargs = {})
#   %bitwise_and_647 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_646, %bitwise_or_188), kwargs = {})
#   %select_449 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 4), kwargs = {})
#   %bitwise_and_648 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_647, %select_449), kwargs = {})
#   %bitwise_or_189 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_641, %bitwise_and_648), kwargs = {})
#   %bitwise_or_190 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_184, %bitwise_or_189), kwargs = {})
#   %bitwise_not_423 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_190,), kwargs = {})
#   %bitwise_and_658 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_657, %bitwise_not_423), kwargs = {})
#   %select_454 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 5), kwargs = {})
#   %le_38 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_454, %clamp_min), kwargs = {})
#   %bitwise_and_659 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_658, %le_38), kwargs = {})
#   %bitwise_and_649 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_637, %bitwise_or_187), kwargs = {})
#   %select_450 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 4), kwargs = {})
#   %bitwise_not_417 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_450,), kwargs = {})
#   %bitwise_and_650 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_649, %bitwise_not_417), kwargs = {})
#   %bitwise_not_420 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_650,), kwargs = {})
#   %bitwise_and_653 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_187, %bitwise_not_420), kwargs = {})
#   %select_453 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 4), kwargs = {})
#   %bitwise_and_654 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_647, %select_453), kwargs = {})
#   %bitwise_not_421 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_648,), kwargs = {})
#   %bitwise_and_655 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_654, %bitwise_not_421), kwargs = {})
#   %bitwise_or_193 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_653, %bitwise_and_655), kwargs = {})
#   %bitwise_not_424 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_193,), kwargs = {})
#   %bitwise_and_660 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_659, %bitwise_not_424), kwargs = {})
#   %bitwise_not_412 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_187,), kwargs = {})
#   %bitwise_and_642 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_637, %bitwise_not_412), kwargs = {})
#   %bitwise_and_643 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_642, %bitwise_or_186), kwargs = {})
#   %select_445 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 4), kwargs = {})
#   %bitwise_not_413 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_445,), kwargs = {})
#   %bitwise_and_644 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_643, %bitwise_not_413), kwargs = {})
#   %select_446 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 4), kwargs = {})
#   %bitwise_not_414 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_446,), kwargs = {})
#   %bitwise_and_645 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_644, %bitwise_not_414), kwargs = {})
#   %select_451 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 4), kwargs = {})
#   %bitwise_not_418 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_451,), kwargs = {})
#   %bitwise_and_651 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_645, %bitwise_not_418), kwargs = {})
#   %bitwise_or_191 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_647, %bitwise_and_651), kwargs = {})
#   %bitwise_not_419 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_191,), kwargs = {})
#   %bitwise_and_652 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_186, %bitwise_not_419), kwargs = {})
#   %bitwise_or_192 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_652, %bitwise_and_650), kwargs = {})
#   %bitwise_and_661 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_660, %bitwise_or_192), kwargs = {})
#   %select_456 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 5), kwargs = {})
#   %bitwise_not_425 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_456,), kwargs = {})
#   %bitwise_and_662 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_661, %bitwise_not_425), kwargs = {})
#   %select_457 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 5), kwargs = {})
#   %bitwise_and_663 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_662, %select_457), kwargs = {})
#   %bitwise_not_429 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_193,), kwargs = {})
#   %bitwise_and_668 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_659, %bitwise_not_429), kwargs = {})
#   %bitwise_not_430 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_192,), kwargs = {})
#   %select_462 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 5), kwargs = {})
#   %bitwise_or_194 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_430, %select_462), kwargs = {})
#   %bitwise_and_669 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_668, %bitwise_or_194), kwargs = {})
#   %select_463 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 5), kwargs = {})
#   %bitwise_and_670 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_669, %select_463), kwargs = {})
#   %bitwise_or_195 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_663, %bitwise_and_670), kwargs = {})
#   %bitwise_or_196 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_190, %bitwise_or_195), kwargs = {})
#   %bitwise_not_437 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_196,), kwargs = {})
#   %bitwise_and_680 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_679, %bitwise_not_437), kwargs = {})
#   %select_468 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 6), kwargs = {})
#   %le_39 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_468, %clamp_min), kwargs = {})
#   %bitwise_and_681 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_680, %le_39), kwargs = {})
#   %bitwise_and_671 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_659, %bitwise_or_193), kwargs = {})
#   %select_464 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 5), kwargs = {})
#   %bitwise_not_431 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_464,), kwargs = {})
#   %bitwise_and_672 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_671, %bitwise_not_431), kwargs = {})
#   %bitwise_not_434 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_672,), kwargs = {})
#   %bitwise_and_675 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_193, %bitwise_not_434), kwargs = {})
#   %select_467 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 5), kwargs = {})
#   %bitwise_and_676 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_669, %select_467), kwargs = {})
#   %bitwise_not_435 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_670,), kwargs = {})
#   %bitwise_and_677 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_676, %bitwise_not_435), kwargs = {})
#   %bitwise_or_199 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_675, %bitwise_and_677), kwargs = {})
#   %bitwise_not_438 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_199,), kwargs = {})
#   %bitwise_and_682 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_681, %bitwise_not_438), kwargs = {})
#   %bitwise_not_426 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_193,), kwargs = {})
#   %bitwise_and_664 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_659, %bitwise_not_426), kwargs = {})
#   %bitwise_and_665 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_664, %bitwise_or_192), kwargs = {})
#   %select_459 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 5), kwargs = {})
#   %bitwise_not_427 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_459,), kwargs = {})
#   %bitwise_and_666 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_665, %bitwise_not_427), kwargs = {})
#   %select_460 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 5), kwargs = {})
#   %bitwise_not_428 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_460,), kwargs = {})
#   %bitwise_and_667 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_666, %bitwise_not_428), kwargs = {})
#   %select_465 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 5), kwargs = {})
#   %bitwise_not_432 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_465,), kwargs = {})
#   %bitwise_and_673 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_667, %bitwise_not_432), kwargs = {})
#   %bitwise_or_197 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_669, %bitwise_and_673), kwargs = {})
#   %bitwise_not_433 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_197,), kwargs = {})
#   %bitwise_and_674 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_192, %bitwise_not_433), kwargs = {})
#   %bitwise_or_198 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_674, %bitwise_and_672), kwargs = {})
#   %bitwise_and_683 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_682, %bitwise_or_198), kwargs = {})
#   %select_470 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 6), kwargs = {})
#   %bitwise_not_439 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_470,), kwargs = {})
#   %bitwise_and_684 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_683, %bitwise_not_439), kwargs = {})
#   %select_471 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 6), kwargs = {})
#   %bitwise_and_685 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_684, %select_471), kwargs = {})
#   %bitwise_not_443 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_199,), kwargs = {})
#   %bitwise_and_690 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_681, %bitwise_not_443), kwargs = {})
#   %bitwise_not_444 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_198,), kwargs = {})
#   %select_476 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 6), kwargs = {})
#   %bitwise_or_200 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_444, %select_476), kwargs = {})
#   %bitwise_and_691 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_690, %bitwise_or_200), kwargs = {})
#   %select_477 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 6), kwargs = {})
#   %bitwise_and_692 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_691, %select_477), kwargs = {})
#   %bitwise_or_201 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_685, %bitwise_and_692), kwargs = {})
#   %bitwise_or_202 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_196, %bitwise_or_201), kwargs = {})
#   %bitwise_not_451 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_202,), kwargs = {})
#   %bitwise_and_702 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_701, %bitwise_not_451), kwargs = {})
#   %select_482 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg14_1, 0, 7), kwargs = {})
#   %le_40 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%select_482, %clamp_min), kwargs = {})
#   %bitwise_and_703 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_702, %le_40), kwargs = {})
#   %bitwise_and_693 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_681, %bitwise_or_199), kwargs = {})
#   %select_478 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 6), kwargs = {})
#   %bitwise_not_445 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_478,), kwargs = {})
#   %bitwise_and_694 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_693, %bitwise_not_445), kwargs = {})
#   %bitwise_not_448 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_694,), kwargs = {})
#   %bitwise_and_697 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_199, %bitwise_not_448), kwargs = {})
#   %select_481 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 6), kwargs = {})
#   %bitwise_and_698 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_691, %select_481), kwargs = {})
#   %bitwise_not_449 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_692,), kwargs = {})
#   %bitwise_and_699 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_698, %bitwise_not_449), kwargs = {})
#   %bitwise_or_205 : Tensor "b8[1024][1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_697, %bitwise_and_699), kwargs = {})
#   %bitwise_and_715 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_703, %bitwise_or_205), kwargs = {})
#   %select_492 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_not_348, 1, 7), kwargs = {})
#   %bitwise_not_459 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_492,), kwargs = {})
#   %bitwise_and_716 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_715, %bitwise_not_459), kwargs = {})
#   %bitwise_not_462 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_716,), kwargs = {})
#   %bitwise_and_719 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_205, %bitwise_not_462), kwargs = {})
#   %bitwise_not_457 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_205,), kwargs = {})
#   %bitwise_and_712 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_703, %bitwise_not_457), kwargs = {})
#   %bitwise_not_440 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_199,), kwargs = {})
#   %bitwise_and_686 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_681, %bitwise_not_440), kwargs = {})
#   %bitwise_and_687 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_686, %bitwise_or_198), kwargs = {})
#   %select_473 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 6), kwargs = {})
#   %bitwise_not_441 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_473,), kwargs = {})
#   %bitwise_and_688 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_687, %bitwise_not_441), kwargs = {})
#   %select_474 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 6), kwargs = {})
#   %bitwise_not_442 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_474,), kwargs = {})
#   %bitwise_and_689 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_688, %bitwise_not_442), kwargs = {})
#   %select_479 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 6), kwargs = {})
#   %bitwise_not_446 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_479,), kwargs = {})
#   %bitwise_and_695 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_689, %bitwise_not_446), kwargs = {})
#   %bitwise_or_203 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_691, %bitwise_and_695), kwargs = {})
#   %bitwise_not_447 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_203,), kwargs = {})
#   %bitwise_and_696 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_198, %bitwise_not_447), kwargs = {})
#   %bitwise_or_204 : Tensor "b8[1024][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_696, %bitwise_and_694), kwargs = {})
#   %bitwise_not_458 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_204,), kwargs = {})
#   %select_490 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 7), kwargs = {})
#   %bitwise_or_206 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_458, %select_490), kwargs = {})
#   %bitwise_and_713 : Tensor "b8[1024][1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_712, %bitwise_or_206), kwargs = {})
#   %select_495 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 7), kwargs = {})
#   %bitwise_and_720 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_713, %select_495), kwargs = {})
#   %select_491 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_22, 1, 7), kwargs = {})
#   %bitwise_and_714 : Tensor "b8[1024][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_713, %select_491), kwargs = {})
#   %bitwise_not_463 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_714,), kwargs = {})
#   %bitwise_and_721 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_720, %bitwise_not_463), kwargs = {})
#   %bitwise_or_211 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_719, %bitwise_and_721), kwargs = {})
#   %bitwise_not_465 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg5_1,), kwargs = {})
#   %bitwise_or_213 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_465, %le), kwargs = {})
#   %bitwise_and_723 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_211, %bitwise_or_213), kwargs = {})
#   %bitwise_not_454 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_205,), kwargs = {})
#   %bitwise_and_708 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_703, %bitwise_not_454), kwargs = {})
#   %bitwise_and_709 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_708, %bitwise_or_204), kwargs = {})
#   %select_487 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 7), kwargs = {})
#   %bitwise_not_455 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_487,), kwargs = {})
#   %bitwise_and_710 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_709, %bitwise_not_455), kwargs = {})
#   %select_488 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 7), kwargs = {})
#   %bitwise_not_456 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_488,), kwargs = {})
#   %bitwise_and_711 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_710, %bitwise_not_456), kwargs = {})
#   %select_493 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%any_24, 1, 7), kwargs = {})
#   %bitwise_not_460 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_493,), kwargs = {})
#   %bitwise_and_717 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_711, %bitwise_not_460), kwargs = {})
#   %bitwise_or_209 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_713, %bitwise_and_717), kwargs = {})
#   %bitwise_not_461 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_209,), kwargs = {})
#   %bitwise_and_718 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_204, %bitwise_not_461), kwargs = {})
#   %bitwise_or_210 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_718, %bitwise_and_716), kwargs = {})
#   %bitwise_not_464 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg5_1,), kwargs = {})
#   %bitwise_or_212 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_not_464, %le), kwargs = {})
#   %bitwise_and_722 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_or_210, %bitwise_or_212), kwargs = {})
#   %bitwise_not_452 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_or_205,), kwargs = {})
#   %bitwise_and_704 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_703, %bitwise_not_452), kwargs = {})
#   %bitwise_and_705 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_704, %bitwise_or_204), kwargs = {})
#   %select_484 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_and_545, 1, 7), kwargs = {})
#   %bitwise_not_453 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%select_484,), kwargs = {})
#   %bitwise_and_706 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_705, %bitwise_not_453), kwargs = {})
#   %select_485 : Tensor "b8[1024][8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%bitwise_or_161, 1, 7), kwargs = {})
#   %bitwise_and_707 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_706, %select_485), kwargs = {})
#   %bitwise_or_207 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_and_707, %bitwise_and_714), kwargs = {})
#   %bitwise_or_208 : Tensor "b8[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_or.Tensor](args = (%bitwise_or_202, %bitwise_or_207), kwargs = {})
#   return %bitwise_and_560,%bitwise_or_166,%bitwise_or_169,%bitwise_and_563,%bitwise_or_168,%bitwise_and_571,%bitwise_and_582,%bitwise_or_172,%bitwise_or_175,%bitwise_and_585,%bitwise_or_174,%bitwise_and_593,%bitwise_and_604,%bitwise_or_178,%bitwise_or_181,%bitwise_and_607,%bitwise_or_180,%bitwise_and_615,%bitwise_and_626,%bitwise_or_184,%bitwise_or_187,%bitwise_and_629,%bitwise_or_186,%bitwise_and_637,%bitwise_and_648,%bitwise_or_190,%bitwise_or_193,%bitwise_and_651,%bitwise_or_192,%bitwise_and_659,%bitwise_and_670,%bitwise_or_196,%bitwise_or_199,%bitwise_and_673,%bitwise_or_198,%bitwise_and_681,%bitwise_and_692,%bitwise_or_202,%bitwise_or_205,%bitwise_and_695,%bitwise_or_204,%bitwise_and_703,%bitwise_and_714,%bitwise_and_717,%bitwise_and_723,%bitwise_and_722,%bitwise_or_208
triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23 = async_compile.triton('triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i64', 'in_ptr12': '*fp64', 'out_ptr22': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 87, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 21504}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr22, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp13 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp24 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp28 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp30 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp51 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp56 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp67 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp68 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp70 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp75 = tl.load(in_ptr11 + (1))
    tmp76 = tl.broadcast_to(tmp75, [XBLOCK])
    tmp78 = tl.load(in_ptr12 + (x0), xmask)
    tmp84 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp87 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp91 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp105 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp107 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp124 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp128 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp133 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr11 + (2))
    tmp147 = tl.broadcast_to(tmp146, [XBLOCK])
    tmp154 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp157 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp161 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp175 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp177 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp194 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp198 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp203 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr11 + (3))
    tmp217 = tl.broadcast_to(tmp216, [XBLOCK])
    tmp224 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp227 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp231 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp236 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp245 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp247 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp268 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp286 = tl.load(in_ptr11 + (4))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp294 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp297 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp301 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp317 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp338 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp343 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp356 = tl.load(in_ptr11 + (5))
    tmp357 = tl.broadcast_to(tmp356, [XBLOCK])
    tmp364 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp367 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp371 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp376 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp385 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp387 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp413 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp426 = tl.load(in_ptr11 + (6))
    tmp427 = tl.broadcast_to(tmp426, [XBLOCK])
    tmp434 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp437 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp441 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp446 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp455 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp457 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp474 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp478 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp483 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp496 = tl.load(in_ptr11 + (7))
    tmp497 = tl.broadcast_to(tmp496, [XBLOCK])
    tmp504 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp511 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp516 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp525 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp527 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp532 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp536 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp541 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9 == 0
    tmp11 = tmp10.to(tl.int64)
    tmp12 = (tmp11 != 0)
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp12 | tmp16
    tmp19 = tmp18 == 0
    tmp20 = tmp19.to(tl.int64)
    tmp21 = (tmp20 != 0)
    tmp22 = tmp17 | tmp21
    tmp23 = tmp8 & tmp22
    tmp25 = tmp3 & tmp4
    tmp26 = tmp6 == 0
    tmp27 = tmp25 & tmp26
    tmp29 = tmp28 == 0
    tmp31 = tmp30 == 0
    tmp32 = tmp29 | tmp31
    tmp33 = tmp27 & tmp32
    tmp34 = tmp33 | tmp23
    tmp35 = tmp24 | tmp34
    tmp36 = tmp0 & tmp1
    tmp37 = tmp29 == 0
    tmp38 = tmp36 & tmp37
    tmp39 = tmp38 == 0
    tmp40 = tmp1 & tmp39
    tmp41 = tmp8 & tmp6
    tmp42 = tmp23 == 0
    tmp43 = tmp41 & tmp42
    tmp44 = tmp40 | tmp43
    tmp45 = tmp32 == 0
    tmp46 = tmp27 & tmp45
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp52 = tmp51 == 0
    tmp53 = tmp52.to(tl.int64)
    tmp54 = (tmp53 != 0)
    tmp55 = tmp50 | tmp54
    tmp57 = tmp56 == 0
    tmp58 = tmp57.to(tl.int64)
    tmp59 = (tmp58 != 0)
    tmp60 = tmp55 | tmp59
    tmp61 = tmp60 == 0
    tmp62 = tmp46 & tmp61
    tmp63 = tmp8 | tmp62
    tmp64 = tmp63 == 0
    tmp65 = tmp4 & tmp64
    tmp66 = tmp65 | tmp38
    tmp69 = tmp67 & tmp68
    tmp71 = tmp70 == 0
    tmp72 = tmp69 & tmp71
    tmp73 = tmp35 == 0
    tmp74 = tmp72 & tmp73
    tmp77 = tmp76.to(tl.float64)
    tmp79 = tmp77 <= tmp78
    tmp80 = tmp74 & tmp79
    tmp81 = tmp44 == 0
    tmp82 = tmp80 & tmp81
    tmp83 = tmp66 == 0
    tmp85 = tmp83 | tmp84
    tmp86 = tmp82 & tmp85
    tmp88 = tmp87 == 0
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp92 = tmp91 == 0
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp90 | tmp94
    tmp97 = tmp96 == 0
    tmp98 = tmp97.to(tl.int64)
    tmp99 = (tmp98 != 0)
    tmp100 = tmp95 | tmp99
    tmp101 = tmp86 & tmp100
    tmp102 = tmp82 & tmp66
    tmp103 = tmp84 == 0
    tmp104 = tmp102 & tmp103
    tmp106 = tmp105 == 0
    tmp108 = tmp107 == 0
    tmp109 = tmp106 | tmp108
    tmp110 = tmp104 & tmp109
    tmp111 = tmp110 | tmp101
    tmp112 = tmp35 | tmp111
    tmp113 = tmp80 & tmp44
    tmp114 = tmp106 == 0
    tmp115 = tmp113 & tmp114
    tmp116 = tmp115 == 0
    tmp117 = tmp44 & tmp116
    tmp118 = tmp86 & tmp84
    tmp119 = tmp101 == 0
    tmp120 = tmp118 & tmp119
    tmp121 = tmp117 | tmp120
    tmp122 = tmp109 == 0
    tmp123 = tmp104 & tmp122
    tmp125 = tmp124 == 0
    tmp126 = tmp125.to(tl.int64)
    tmp127 = (tmp126 != 0)
    tmp129 = tmp128 == 0
    tmp130 = tmp129.to(tl.int64)
    tmp131 = (tmp130 != 0)
    tmp132 = tmp127 | tmp131
    tmp134 = tmp133 == 0
    tmp135 = tmp134.to(tl.int64)
    tmp136 = (tmp135 != 0)
    tmp137 = tmp132 | tmp136
    tmp138 = tmp137 == 0
    tmp139 = tmp123 & tmp138
    tmp140 = tmp86 | tmp139
    tmp141 = tmp140 == 0
    tmp142 = tmp66 & tmp141
    tmp143 = tmp142 | tmp115
    tmp144 = tmp112 == 0
    tmp145 = tmp72 & tmp144
    tmp148 = tmp147.to(tl.float64)
    tmp149 = tmp148 <= tmp78
    tmp150 = tmp145 & tmp149
    tmp151 = tmp121 == 0
    tmp152 = tmp150 & tmp151
    tmp153 = tmp143 == 0
    tmp155 = tmp153 | tmp154
    tmp156 = tmp152 & tmp155
    tmp158 = tmp157 == 0
    tmp159 = tmp158.to(tl.int64)
    tmp160 = (tmp159 != 0)
    tmp162 = tmp161 == 0
    tmp163 = tmp162.to(tl.int64)
    tmp164 = (tmp163 != 0)
    tmp165 = tmp160 | tmp164
    tmp167 = tmp166 == 0
    tmp168 = tmp167.to(tl.int64)
    tmp169 = (tmp168 != 0)
    tmp170 = tmp165 | tmp169
    tmp171 = tmp156 & tmp170
    tmp172 = tmp152 & tmp143
    tmp173 = tmp154 == 0
    tmp174 = tmp172 & tmp173
    tmp176 = tmp175 == 0
    tmp178 = tmp177 == 0
    tmp179 = tmp176 | tmp178
    tmp180 = tmp174 & tmp179
    tmp181 = tmp180 | tmp171
    tmp182 = tmp112 | tmp181
    tmp183 = tmp150 & tmp121
    tmp184 = tmp176 == 0
    tmp185 = tmp183 & tmp184
    tmp186 = tmp185 == 0
    tmp187 = tmp121 & tmp186
    tmp188 = tmp156 & tmp154
    tmp189 = tmp171 == 0
    tmp190 = tmp188 & tmp189
    tmp191 = tmp187 | tmp190
    tmp192 = tmp179 == 0
    tmp193 = tmp174 & tmp192
    tmp195 = tmp194 == 0
    tmp196 = tmp195.to(tl.int64)
    tmp197 = (tmp196 != 0)
    tmp199 = tmp198 == 0
    tmp200 = tmp199.to(tl.int64)
    tmp201 = (tmp200 != 0)
    tmp202 = tmp197 | tmp201
    tmp204 = tmp203 == 0
    tmp205 = tmp204.to(tl.int64)
    tmp206 = (tmp205 != 0)
    tmp207 = tmp202 | tmp206
    tmp208 = tmp207 == 0
    tmp209 = tmp193 & tmp208
    tmp210 = tmp156 | tmp209
    tmp211 = tmp210 == 0
    tmp212 = tmp143 & tmp211
    tmp213 = tmp212 | tmp185
    tmp214 = tmp182 == 0
    tmp215 = tmp72 & tmp214
    tmp218 = tmp217.to(tl.float64)
    tmp219 = tmp218 <= tmp78
    tmp220 = tmp215 & tmp219
    tmp221 = tmp191 == 0
    tmp222 = tmp220 & tmp221
    tmp223 = tmp213 == 0
    tmp225 = tmp223 | tmp224
    tmp226 = tmp222 & tmp225
    tmp228 = tmp227 == 0
    tmp229 = tmp228.to(tl.int64)
    tmp230 = (tmp229 != 0)
    tmp232 = tmp231 == 0
    tmp233 = tmp232.to(tl.int64)
    tmp234 = (tmp233 != 0)
    tmp235 = tmp230 | tmp234
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp235 | tmp239
    tmp241 = tmp226 & tmp240
    tmp242 = tmp222 & tmp213
    tmp243 = tmp224 == 0
    tmp244 = tmp242 & tmp243
    tmp246 = tmp245 == 0
    tmp248 = tmp247 == 0
    tmp249 = tmp246 | tmp248
    tmp250 = tmp244 & tmp249
    tmp251 = tmp250 | tmp241
    tmp252 = tmp182 | tmp251
    tmp253 = tmp220 & tmp191
    tmp254 = tmp246 == 0
    tmp255 = tmp253 & tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp191 & tmp256
    tmp258 = tmp226 & tmp224
    tmp259 = tmp241 == 0
    tmp260 = tmp258 & tmp259
    tmp261 = tmp257 | tmp260
    tmp262 = tmp249 == 0
    tmp263 = tmp244 & tmp262
    tmp265 = tmp264 == 0
    tmp266 = tmp265.to(tl.int64)
    tmp267 = (tmp266 != 0)
    tmp269 = tmp268 == 0
    tmp270 = tmp269.to(tl.int64)
    tmp271 = (tmp270 != 0)
    tmp272 = tmp267 | tmp271
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp277 = tmp272 | tmp276
    tmp278 = tmp277 == 0
    tmp279 = tmp263 & tmp278
    tmp280 = tmp226 | tmp279
    tmp281 = tmp280 == 0
    tmp282 = tmp213 & tmp281
    tmp283 = tmp282 | tmp255
    tmp284 = tmp252 == 0
    tmp285 = tmp72 & tmp284
    tmp288 = tmp287.to(tl.float64)
    tmp289 = tmp288 <= tmp78
    tmp290 = tmp285 & tmp289
    tmp291 = tmp261 == 0
    tmp292 = tmp290 & tmp291
    tmp293 = tmp283 == 0
    tmp295 = tmp293 | tmp294
    tmp296 = tmp292 & tmp295
    tmp298 = tmp297 == 0
    tmp299 = tmp298.to(tl.int64)
    tmp300 = (tmp299 != 0)
    tmp302 = tmp301 == 0
    tmp303 = tmp302.to(tl.int64)
    tmp304 = (tmp303 != 0)
    tmp305 = tmp300 | tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp310 = tmp305 | tmp309
    tmp311 = tmp296 & tmp310
    tmp312 = tmp292 & tmp283
    tmp313 = tmp294 == 0
    tmp314 = tmp312 & tmp313
    tmp316 = tmp315 == 0
    tmp318 = tmp317 == 0
    tmp319 = tmp316 | tmp318
    tmp320 = tmp314 & tmp319
    tmp321 = tmp320 | tmp311
    tmp322 = tmp252 | tmp321
    tmp323 = tmp290 & tmp261
    tmp324 = tmp316 == 0
    tmp325 = tmp323 & tmp324
    tmp326 = tmp325 == 0
    tmp327 = tmp261 & tmp326
    tmp328 = tmp296 & tmp294
    tmp329 = tmp311 == 0
    tmp330 = tmp328 & tmp329
    tmp331 = tmp327 | tmp330
    tmp332 = tmp319 == 0
    tmp333 = tmp314 & tmp332
    tmp335 = tmp334 == 0
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp339 = tmp338 == 0
    tmp340 = tmp339.to(tl.int64)
    tmp341 = (tmp340 != 0)
    tmp342 = tmp337 | tmp341
    tmp344 = tmp343 == 0
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp342 | tmp346
    tmp348 = tmp347 == 0
    tmp349 = tmp333 & tmp348
    tmp350 = tmp296 | tmp349
    tmp351 = tmp350 == 0
    tmp352 = tmp283 & tmp351
    tmp353 = tmp352 | tmp325
    tmp354 = tmp322 == 0
    tmp355 = tmp72 & tmp354
    tmp358 = tmp357.to(tl.float64)
    tmp359 = tmp358 <= tmp78
    tmp360 = tmp355 & tmp359
    tmp361 = tmp331 == 0
    tmp362 = tmp360 & tmp361
    tmp363 = tmp353 == 0
    tmp365 = tmp363 | tmp364
    tmp366 = tmp362 & tmp365
    tmp368 = tmp367 == 0
    tmp369 = tmp368.to(tl.int64)
    tmp370 = (tmp369 != 0)
    tmp372 = tmp371 == 0
    tmp373 = tmp372.to(tl.int64)
    tmp374 = (tmp373 != 0)
    tmp375 = tmp370 | tmp374
    tmp377 = tmp376 == 0
    tmp378 = tmp377.to(tl.int64)
    tmp379 = (tmp378 != 0)
    tmp380 = tmp375 | tmp379
    tmp381 = tmp366 & tmp380
    tmp382 = tmp362 & tmp353
    tmp383 = tmp364 == 0
    tmp384 = tmp382 & tmp383
    tmp386 = tmp385 == 0
    tmp388 = tmp387 == 0
    tmp389 = tmp386 | tmp388
    tmp390 = tmp384 & tmp389
    tmp391 = tmp390 | tmp381
    tmp392 = tmp322 | tmp391
    tmp393 = tmp360 & tmp331
    tmp394 = tmp386 == 0
    tmp395 = tmp393 & tmp394
    tmp396 = tmp395 == 0
    tmp397 = tmp331 & tmp396
    tmp398 = tmp366 & tmp364
    tmp399 = tmp381 == 0
    tmp400 = tmp398 & tmp399
    tmp401 = tmp397 | tmp400
    tmp402 = tmp389 == 0
    tmp403 = tmp384 & tmp402
    tmp405 = tmp404 == 0
    tmp406 = tmp405.to(tl.int64)
    tmp407 = (tmp406 != 0)
    tmp409 = tmp408 == 0
    tmp410 = tmp409.to(tl.int64)
    tmp411 = (tmp410 != 0)
    tmp412 = tmp407 | tmp411
    tmp414 = tmp413 == 0
    tmp415 = tmp414.to(tl.int64)
    tmp416 = (tmp415 != 0)
    tmp417 = tmp412 | tmp416
    tmp418 = tmp417 == 0
    tmp419 = tmp403 & tmp418
    tmp420 = tmp366 | tmp419
    tmp421 = tmp420 == 0
    tmp422 = tmp353 & tmp421
    tmp423 = tmp422 | tmp395
    tmp424 = tmp392 == 0
    tmp425 = tmp72 & tmp424
    tmp428 = tmp427.to(tl.float64)
    tmp429 = tmp428 <= tmp78
    tmp430 = tmp425 & tmp429
    tmp431 = tmp401 == 0
    tmp432 = tmp430 & tmp431
    tmp433 = tmp423 == 0
    tmp435 = tmp433 | tmp434
    tmp436 = tmp432 & tmp435
    tmp438 = tmp437 == 0
    tmp439 = tmp438.to(tl.int64)
    tmp440 = (tmp439 != 0)
    tmp442 = tmp441 == 0
    tmp443 = tmp442.to(tl.int64)
    tmp444 = (tmp443 != 0)
    tmp445 = tmp440 | tmp444
    tmp447 = tmp446 == 0
    tmp448 = tmp447.to(tl.int64)
    tmp449 = (tmp448 != 0)
    tmp450 = tmp445 | tmp449
    tmp451 = tmp436 & tmp450
    tmp452 = tmp432 & tmp423
    tmp453 = tmp434 == 0
    tmp454 = tmp452 & tmp453
    tmp456 = tmp455 == 0
    tmp458 = tmp457 == 0
    tmp459 = tmp456 | tmp458
    tmp460 = tmp454 & tmp459
    tmp461 = tmp460 | tmp451
    tmp462 = tmp392 | tmp461
    tmp463 = tmp430 & tmp401
    tmp464 = tmp456 == 0
    tmp465 = tmp463 & tmp464
    tmp466 = tmp465 == 0
    tmp467 = tmp401 & tmp466
    tmp468 = tmp436 & tmp434
    tmp469 = tmp451 == 0
    tmp470 = tmp468 & tmp469
    tmp471 = tmp467 | tmp470
    tmp472 = tmp459 == 0
    tmp473 = tmp454 & tmp472
    tmp475 = tmp474 == 0
    tmp476 = tmp475.to(tl.int64)
    tmp477 = (tmp476 != 0)
    tmp479 = tmp478 == 0
    tmp480 = tmp479.to(tl.int64)
    tmp481 = (tmp480 != 0)
    tmp482 = tmp477 | tmp481
    tmp484 = tmp483 == 0
    tmp485 = tmp484.to(tl.int64)
    tmp486 = (tmp485 != 0)
    tmp487 = tmp482 | tmp486
    tmp488 = tmp487 == 0
    tmp489 = tmp473 & tmp488
    tmp490 = tmp436 | tmp489
    tmp491 = tmp490 == 0
    tmp492 = tmp423 & tmp491
    tmp493 = tmp492 | tmp465
    tmp494 = tmp462 == 0
    tmp495 = tmp72 & tmp494
    tmp498 = tmp497.to(tl.float64)
    tmp499 = tmp498 <= tmp78
    tmp500 = tmp495 & tmp499
    tmp501 = tmp471 == 0
    tmp502 = tmp500 & tmp501
    tmp503 = tmp493 == 0
    tmp505 = tmp503 | tmp504
    tmp506 = tmp502 & tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp512 = tmp511 == 0
    tmp513 = tmp512.to(tl.int64)
    tmp514 = (tmp513 != 0)
    tmp515 = tmp510 | tmp514
    tmp517 = tmp516 == 0
    tmp518 = tmp517.to(tl.int64)
    tmp519 = (tmp518 != 0)
    tmp520 = tmp515 | tmp519
    tmp521 = tmp506 & tmp520
    tmp522 = tmp502 & tmp493
    tmp523 = tmp504 == 0
    tmp524 = tmp522 & tmp523
    tmp526 = tmp525 == 0
    tmp528 = tmp527 == 0
    tmp529 = tmp526 | tmp528
    tmp530 = tmp529 == 0
    tmp531 = tmp524 & tmp530
    tmp533 = tmp532 == 0
    tmp534 = tmp533.to(tl.int64)
    tmp535 = (tmp534 != 0)
    tmp537 = tmp536 == 0
    tmp538 = tmp537.to(tl.int64)
    tmp539 = (tmp538 != 0)
    tmp540 = tmp535 | tmp539
    tmp542 = tmp541 == 0
    tmp543 = tmp542.to(tl.int64)
    tmp544 = (tmp543 != 0)
    tmp545 = tmp540 | tmp544
    tmp546 = tmp545 == 0
    tmp547 = tmp531 & tmp546
    tmp548 = tmp500 & tmp471
    tmp549 = tmp526 == 0
    tmp550 = tmp548 & tmp549
    tmp551 = tmp550 == 0
    tmp552 = tmp471 & tmp551
    tmp553 = tmp506 & tmp504
    tmp554 = tmp521 == 0
    tmp555 = tmp553 & tmp554
    tmp556 = tmp552 | tmp555
    tmp557 = tmp67 == 0
    tmp558 = tmp557 | tmp68
    tmp559 = tmp556 & tmp558
    tmp560 = tmp506 | tmp547
    tmp561 = tmp560 == 0
    tmp562 = tmp493 & tmp561
    tmp563 = tmp562 | tmp550
    tmp564 = tmp563 & tmp558
    tmp565 = tmp524 & tmp529
    tmp566 = tmp565 | tmp521
    tmp567 = tmp462 | tmp566
    tl.store(out_ptr22 + (x0), tmp559, xmask)
    tl.store(in_out_ptr8 + (x0), tmp564, xmask)
    tl.store(in_out_ptr0 + (x0), tmp567, xmask)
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
        assert_size_stride(arg7_1, (2, ), (1, ), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg7_1 = copy_if_misaligned(arg7_1)
            buf2 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf3 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf4 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf5 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf6 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf7 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf8 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            buf9 = empty_strided_cuda((4, 2), (2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_neg_stack_unbind_view_0.run(arg7_1, buf2, buf3, buf4, buf5, buf6, buf7, buf8, buf9, 8, stream=raw_stream0)
            del arg7_1
            assert_size_stride_grouped((arg3_1, arg2_1, arg4_1, arg0_1, arg1_1, arg5_1, arg6_1), ((1024, 2), (1024, 2), (1024, ), (1024, ), (1024, ), (1024, ), (8, )), ((2, 1), (2, 1), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            arg3_1 = copy_if_misaligned(arg3_1)
            arg2_1 = copy_if_misaligned(arg2_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            arg6_1 = copy_if_misaligned(arg6_1)
            buf10 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf11 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            buf12 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf13 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [half, delta, mul_1, sum_1, neg, square, sum_2, clamp_min_1, truediv_1, alpha, getitem, mul_2, add_2, distance, add_3, new_full, hypot, add_4, near, and_, norm, sub, add, remainder, dy, abs_1, mul, add_1, truediv, ceil, count, gt, overflow, and__4, invert_4, and__5, invert_5, and__6, getitem_58, le_3, live], Original ATen: [aten.div, aten.sub, aten.mul, aten.sum, aten.neg, aten.pow, aten.clamp_min, aten.clamp, aten.unsqueeze, aten.add, aten.linalg_vector_norm, aten.new_full, aten.hypot, aten.le, aten.bitwise_and, aten.remainder, aten.abs, aten.ceil, aten.gt, aten.bitwise_not, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1.run(arg3_1, arg2_1, arg4_1, arg0_1, arg1_1, arg5_1, arg6_1, buf10, buf11, buf12, buf13, 1024, stream=raw_stream0)
            buf0 = empty_strided_cuda((1024, 6), (6, 1), torch.float64)
            buf1 = empty_strided_cuda((1024, 6), (6, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_neg_new_full_stack_sub_2.run(arg4_1, buf0, buf1, 6144, stream=raw_stream0)
            buf14 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf15 = buf14; del buf14  # reuse
            buf28 = empty_strided_cuda((1024, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            buf26 = reinterpret_tensor(buf28, (1024, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf16 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf17 = buf16; del buf16  # reuse
            buf27 = reinterpret_tensor(buf28, (1024, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind_4, neg_10, stack_12, neg_11, neg_12, neg_13, reshape_2, local, unbind_5, unbind_6, neg_14, stack_14, neg_15, neg_16, neg_17, reshape_3, local_1, unbind_7, delta, sub, add, remainder, dy, getitem_16, getitem_17, sub_11, getitem_12, truediv_5, previous, mul_6, add_12, getitem_20, c, mul_7, s, mul_8, sub_12, stack_13, mul_9, mul_10, add_13, getitem_13, getitem_14, getitem_15, mul_5, add_11, getitem_23, last, getitem_27, getitem_28, getitem_11, truediv_4, fraction, mul_12, add_16, getitem_31, c_1, mul_13, s_1, mul_14, sub_13, stack_15, mul_15, mul_16, add_17, getitem_24, getitem_25, getitem_26, mul_11, add_15, getitem_34, current, hull], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.sub, aten.add, aten.remainder, aten.unsqueeze, aten.clamp_max, aten.mul, aten.cos, aten.sin, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3.run(buf15, buf17, arg1_1, arg0_1, arg6_1, buf11, buf2, arg3_1, arg2_1, buf3, buf26, buf27, 65536, stream=raw_stream0)
            del buf2
            del buf3
            buf18 = empty_strided_cuda((1024, 8), (8, 1), torch.bool)
            buf19 = buf18; del buf18  # reuse
            buf20 = empty_strided_cuda((1024, 8), (8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, getitem_38, amin_2, sub_18, gt_1, getitem_40, amin_3, getitem_41, le_1, front, getitem_42, getitem_43, sub_19, lt_2, front_1, getitem_44, amin_4, getitem_45, neg_19, sub_20, ge, getitem_46, amax_2, getitem_47, add_19, le_2, and__3, front_2, stack_10], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.select, aten.amin, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.ge, aten.amax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4.run(buf19, buf15, buf17, arg2_1, arg3_1, arg4_1, buf20, 8192, stream=raw_stream0)
            buf21 = empty_strided_cuda((1024, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, roll, p_edge, stack_10, gap, getitem_35, roll_1, q_edge, expand_1, edges, getitem_36, neg_18, axes, getitem_37], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.roll, aten.view, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5.run(buf17, buf20, buf21, 131072, stream=raw_stream0)
            buf22 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p, m_t], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf17, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf21, (8192, 2, 8), (16, 1, 2), 0), out=buf22)
            buf23 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_35, q], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6.run(buf20, buf23, 65536, stream=raw_stream0)
            buf24 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_35, q, m_t_1], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf23, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf21, (8192, 2, 8), (16, 1, 2), 0), out=buf24)
            del buf21
            del buf23
            buf25 = empty_strided_cuda((1024, 8), (8, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p, amax, q, amin, sub_16, lt, amax_1, amin_1, sub_17, lt_1, gap_1, any_1], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7.run(buf22, buf24, buf25, 8192, 8, stream=raw_stream0)
            del buf22
            del buf24
            buf32 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf35 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf38 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf41 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_50, matmul_3, amax_3, getitem_51, matmul_4, matmul_5, matmul_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten.amax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8.run(buf20, buf32, buf35, buf38, buf41, 16384, stream=raw_stream0)
            assert_size_stride_grouped((arg8_1, arg9_1), ((28, ), (28, )), ((1, ), (1, )), 'input')
            arg8_1 = copy_if_misaligned(arg8_1)
            arg9_1 = copy_if_misaligned(arg9_1)
            buf29 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf33 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf36 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf39 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf42 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf49 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf52 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf55 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf58 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [index_select, index_select_1, edge, getitem_48, neg_20, axes_1, getitem_49, eye, basis, axes_2, clamp_min_3, clamp_max_2, clamp_min_4, clamp_max_3, clamp_min_5, clamp_max_4, clamp_min_6, clamp_max_5], Original ATen: [aten.index_select, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9.run(arg8_1, buf28, arg9_1, buf29, buf33, buf36, buf39, buf42, buf49, buf52, buf55, buf58, 491520, stream=raw_stream0)
            del buf26
            del buf27
            buf34 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_50, matmul_3, clamp_min_3, m_t_3], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf32, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf33, (8192, 2, 30), (60, 1, 2), 0), out=buf34)
            del buf32
            del buf33
            buf37 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_3, getitem_51, matmul_4, clamp_max_2, m_t_4], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf35, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf36, (8192, 2, 30), (60, 1, 2), 0), out=buf37)
            del buf35
            del buf36
            buf40 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_3, getitem_51, matmul_5, clamp_min_4, m_t_5], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf38, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf39, (8192, 2, 30), (60, 1, 2), 0), out=buf40)
            del buf38
            del buf39
            buf43 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_5, getitem_50, matmul_6, clamp_max_3, m_t_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf41, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf42, (8192, 2, 30), (60, 1, 2), 0), out=buf43)
            del buf42
            buf30 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_1, m_t_2], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf28, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf29, (8192, 2, 30), (60, 1, 2), 0), out=buf30)
            buf31 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            buf44 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_1, amax_4, amin_6], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf30, buf31, buf44, 245760, 8, stream=raw_stream0)
            del buf30
            buf45 = empty_strided_cuda((1024, 8, 1), (8, 1, 8192), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze, matmul_3, matmul_4, a, sub_22, lt_3, matmul_5, matmul_6, b, unsqueeze_1, sub_23, lt_4, or__1, any_2], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11.run(buf31, buf34, buf37, buf40, buf43, buf44, buf45, 8192, 30, stream=raw_stream0)
            del buf31
            del buf34
            del buf37
            del buf40
            buf76 = empty_strided_cuda((1024, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_54, p_3], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_12.run(buf17, buf76, 196608, stream=raw_stream0)
            buf74 = empty_strided_cuda((1024, 3, 8), (24, 8, 1), torch.float64)
            buf66 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 0)  # alias
            buf68 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 2)  # alias
            buf70 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 4)  # alias
            buf72 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_13.run(buf0, buf1, buf66, buf68, buf70, buf72, 3072, stream=raw_stream0)
            buf67 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 1)  # alias
            buf69 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 3)  # alias
            buf71 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 5)  # alias
            buf73 = reinterpret_tensor(buf74, (1024, 3, 1), (24, 8, 1), 7)  # alias
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, unbind_2, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub_7, add_8, unbind_3, stack_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.unbind, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_neg_new_full_stack_sub_unbind_14.run(buf0, buf1, buf67, buf69, buf71, buf73, 3072, stream=raw_stream0)
            buf75 = empty_strided_cuda((1024, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_54, roll_2, p_edge_1, expand_3, obstacles, getitem_55, roll_3, q_edge_1, expand_4, edges_1, getitem_56, neg_21, axes_3, getitem_57], Original ATen: [aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.view, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15.run(buf17, buf74, buf75, 393216, stream=raw_stream0)
            del buf17
            del buf66
            del buf67
            del buf68
            del buf69
            del buf70
            del buf71
            del buf72
            del buf73
            buf77 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_54, p_3, m_t_12], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf76, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf75, (24576, 2, 8), (16, 1, 2), 0), out=buf77)
            buf78 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_55, q_1], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_16.run(buf74, buf78, 196608, stream=raw_stream0)
            buf79 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_55, q_1, m_t_13], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf78, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf75, (24576, 2, 8), (16, 1, 2), 0), out=buf79)
            del buf75
            del buf78
            buf80 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p_3, amax_6, q_1, amin_8, sub_28, lt_7, amax_7, amin_9, sub_29, lt_8, gap_2, any_5], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17.run(buf77, buf79, buf80, 24576, 8, stream=raw_stream0)
            del buf77
            del buf79
            buf48 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf57 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf51 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf54 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_52, matmul_8, getitem_10, add_10, padded_high, getitem_53, matmul_9, matmul_10, matmul_11], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18.run(buf0, arg0_1, arg1_1, buf11, buf1, buf48, buf57, buf51, buf54, 49152, stream=raw_stream0)
            buf50 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_52, matmul_8, clamp_min_5, m_t_8], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf48, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf49, (8192, 2, 30), (60, 1, 2), 0), out=buf50)
            del buf48
            del buf49
            buf53 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_53, matmul_9, clamp_max_4, m_t_9], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf51, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf52, (8192, 2, 30), (60, 1, 2), 0), out=buf53)
            del buf51
            del buf52
            buf56 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_53, matmul_10, clamp_min_6, m_t_10], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf54, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf55, (8192, 2, 30), (60, 1, 2), 0), out=buf56)
            del buf54
            del buf55
            buf59 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_52, matmul_11, clamp_max_5, m_t_11], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf57, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf58, (8192, 2, 30), (60, 1, 2), 0), out=buf59)
            del buf57
            del buf58
            buf46 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_2, m_t_7], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf28, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf29, (8192, 2, 30), (60, 1, 2), 0), out=buf46)
            buf47 = buf44; del buf44  # reuse
            buf60 = reinterpret_tensor(buf43, (1024, 8, 30), (240, 30, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [p_2, amax_5, amin_7], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf46, buf47, buf60, 245760, 8, stream=raw_stream0)
            del buf46
            buf61 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze_2, matmul_8, matmul_9, a_1, sub_24, lt_5, matmul_10, matmul_11, b_1, unsqueeze_3, sub_25, lt_6, or__3, any_3], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19.run(buf47, buf50, buf53, buf56, buf59, buf60, buf61, 24576, 30, stream=raw_stream0)
            del buf50
            del buf53
            del buf56
            del buf59
            assert_size_stride_grouped((arg10_1, arg11_1, arg12_1), ((1024, ), (1024, ), (8, )), ((1, ), (1, ), (1, )), 'input')
            arg10_1 = copy_if_misaligned(arg10_1)
            arg11_1 = copy_if_misaligned(arg11_1)
            arg12_1 = copy_if_misaligned(arg12_1)
            buf63 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf84 = buf63; del buf63  # reuse
            buf90 = buf84; del buf84  # reuse
            buf96 = buf90; del buf90  # reuse
            buf102 = buf96; del buf96  # reuse
            buf108 = buf102; del buf102  # reuse
            buf114 = buf108; del buf108  # reuse
            buf120 = buf114; del buf114  # reuse
            buf122 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf123 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf124 = buf123; del buf123  # reuse
            buf121 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [and__182, invert_120, and__183, and__158, invert_102, and__159, and__136, invert_88, and__137, and__114, invert_74, and__115, and__92, invert_60, and__93, and__70, invert_46, and__71, and__48, invert_32, and__49, and__26, invert_18, and__27, failed, invert_6, and__8, and__9, invert_7, and__10, inside, invert_1, squeeze, reentry, getitem_60, invalid, invert_11, and__16, invert_12, or__5, working, invert_2, crossing, getitem_64, hit, or__6, failed_1, invert_19, and__28, getitem_68, le_4, live_1, and__19, getitem_65, invert_13, leaving, invert_16, and__23, and__24, invert_17, and__25, entry, invert_20, and__30, invert_8, and__12, and__13, invert_9, and__14, getitem_62, invert_10, departing_update, invert_3, touching, getitem_66, invert_14, and__21, or__7, invert_15, and__22, departing, and__31, invert_21, and__32, getitem_70, invalid_1, invert_25, and__38, invert_26, or__10, working_1, getitem_74, hit_1, or__11, failed_2, invert_33, and__50, getitem_78, le_5, live_2, and__41, getitem_75, invert_27, leaving_1, invert_30, and__45, and__46, invert_31, and__47, entry_1, invert_34, and__52, invert_22, and__34, and__35, invert_23, and__36, getitem_72, invert_24, departing_update_1, getitem_76, invert_28, and__43, or__12, invert_29, and__44, departing_1, and__53, invert_35, and__54, getitem_80, invalid_2, invert_39, and__60, invert_40, or__15, working_2, getitem_84, hit_2, or__16, failed_3, invert_47, and__72, getitem_88, le_6, live_3, and__63, getitem_85, invert_41, leaving_2, invert_44, and__67, and__68, invert_45, and__69, entry_2, invert_48, and__74, invert_36, and__56, and__57, invert_37, and__58, getitem_82, invert_38, departing_update_2, getitem_86, invert_42, and__65, or__17, invert_43, and__66, departing_2, and__75, invert_49, and__76, getitem_90, invalid_3, invert_53, and__82, invert_54, or__20, working_3, getitem_94, hit_3, or__21, failed_4, invert_61, and__94, getitem_98, le_7, live_4, and__85, getitem_95, invert_55, leaving_3, invert_58, and__89, and__90, invert_59, and__91, entry_3, invert_62, and__96, invert_50, and__78, and__79, invert_51, and__80, getitem_92, invert_52, departing_update_3, getitem_96, invert_56, and__87, or__22, invert_57, and__88, departing_3, and__97, invert_63, and__98, getitem_100, invalid_4, invert_67, and__104, invert_68, or__25, working_4, getitem_104, hit_4, or__26, failed_5, invert_75, and__116, getitem_108, le_8, live_5, and__107, getitem_105, invert_69, leaving_4, invert_72, and__111, and__112, invert_73, and__113, entry_4, invert_76, and__118, invert_64, and__100, and__101, invert_65, and__102, getitem_102, invert_66, departing_update_4, getitem_106, invert_70, and__109, or__27, invert_71, and__110, departing_4, and__119, invert_77, and__120, getitem_110, invalid_5, invert_81, and__126, invert_82, or__30, working_5, getitem_114, hit_5, or__31, failed_6, invert_89, and__138, getitem_118, le_9, live_6, and__129, getitem_115, invert_83, leaving_5, invert_86, and__133, and__134, invert_87, and__135, entry_5, invert_90, and__140, invert_78, and__122, and__123, invert_79, and__124, getitem_112, invert_80, departing_update_5, getitem_116, invert_84, and__131, or__32, invert_85, and__132, departing_5, and__141, invert_91, and__142, getitem_120, invalid_6, invert_95, and__148, invert_96, or__35, working_6, getitem_124, hit_6, or__36, failed_7, invert_103, and__160, getitem_128, le_10, live_7, and__151, getitem_125, invert_97, leaving_6, invert_100, and__155, and__156, invert_101, and__157, entry_6, invert_104, and__162, invert_92, and__144, and__145, invert_93, and__146, getitem_122, invert_94, departing_update_6, getitem_126, invert_98, and__153, or__37, invert_99, and__154, departing_6, and__163, invert_105, and__164, getitem_130, invalid_7, invert_109, and__170, invert_110, or__40, working_7, getitem_134, hit_7, or__41, failed_8, invert_121, and__184, getitem_185, le_13, live_8, and__173, getitem_135, invert_111, leaving_7, invert_114, and__177, and__178, invert_115, and__179, entry_7, invert_106, and__166, and__167, invert_107, and__168, getitem_132, invert_108, departing_update_7, getitem_136, invert_112, and__175, or__42, invert_113, and__176, departing_7], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.zeros_like, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_zeros_like_20.run(buf120, buf124, buf13, arg10_1, arg11_1, buf19, buf61, buf25, buf45, buf80, arg5_1, buf10, buf12, arg6_1, buf11, arg12_1, buf122, buf121, 1024, stream=raw_stream0)
            del arg10_1
            del arg11_1
            del arg6_1
            del buf13
            del buf19
            del buf61
            del buf80
            buf125 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf126 = buf125; del buf125  # reuse
            buf138 = buf28; del buf28  # reuse
            buf136 = reinterpret_tensor(buf138, (1024, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf127 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf128 = buf127; del buf127  # reuse
            buf137 = reinterpret_tensor(buf138, (1024, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind_8, neg_22, stack_19, neg_23, neg_24, neg_25, reshape_4, local_2, unbind_9, unbind_10, neg_26, stack_21, neg_27, neg_28, neg_29, reshape_5, local_3, unbind_11, delta, sub, add, remainder, dy, getitem_143, getitem_144, sub_30, getitem_139, truediv_9, previous_1, mul_18, add_25, getitem_147, c_2, mul_19, s_2, mul_20, sub_31, stack_20, mul_21, mul_22, add_26, getitem_140, getitem_141, getitem_142, mul_17, add_24, getitem_150, last_1, getitem_154, getitem_155, getitem_138, truediv_8, fraction_1, mul_24, add_29, getitem_158, c_3, mul_25, s_3, mul_26, sub_32, stack_22, mul_27, mul_28, add_30, getitem_151, getitem_152, getitem_153, mul_23, add_28, getitem_161, current_1, hull_1], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.sub, aten.add, aten.remainder, aten.unsqueeze, aten.clamp_max, aten.mul, aten.cos, aten.sin, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3.run(buf126, buf128, arg1_1, arg0_1, arg12_1, buf11, buf4, arg3_1, arg2_1, buf5, buf136, buf137, 65536, stream=raw_stream0)
            del buf4
            del buf5
            buf129 = reinterpret_tensor(buf45, (1024, 8), (8, 1), 0); del buf45  # reuse
            buf130 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_165, amin_12, sub_37, gt_2, getitem_167, amin_13, getitem_168, le_11, front_3, getitem_169, getitem_170, sub_38, lt_11, front_4, getitem_171, amin_14, getitem_172, neg_31, sub_39, ge_1, getitem_173, amax_10, getitem_174, add_32, le_12, and__181, front_5], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21.run(buf130, buf126, buf128, arg2_1, arg3_1, arg4_1, 8192, stream=raw_stream0)
            buf131 = empty_strided_cuda((1024, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_4, p_edge_2, getitem_162, roll_5, q_edge_2, expand_6, edges_2, getitem_163, neg_30, axes_4, getitem_164], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5.run(buf128, buf20, buf131, 131072, stream=raw_stream0)
            buf132 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_4, m_t_14], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf128, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf131, (8192, 2, 8), (16, 1, 2), 0), out=buf132)
            buf133 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_162, q_2], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6.run(buf20, buf133, 65536, stream=raw_stream0)
            buf134 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_162, q_2, m_t_15], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf133, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf131, (8192, 2, 8), (16, 1, 2), 0), out=buf134)
            del buf131
            del buf133
            buf135 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [p_4, amax_8, q_2, amin_10, sub_35, lt_9, amax_9, amin_11, sub_36, lt_10, gap_3, any_7], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7.run(buf132, buf134, buf135, 8192, 8, stream=raw_stream0)
            del buf132
            del buf134
            buf142 = buf41; del buf41  # reuse
            buf145 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf148 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf151 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_15, getitem_177, matmul_17, amax_11, getitem_178, matmul_18, matmul_19, matmul_20], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten.amax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8.run(buf20, buf142, buf145, buf148, buf151, 16384, stream=raw_stream0)
            buf139 = buf29; del buf29  # reuse
            buf143 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf146 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf149 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf152 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf159 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf162 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf165 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf168 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [index_select_2, index_select_3, edge_1, getitem_175, neg_32, axes_5, getitem_176, eye_1, basis_1, axes_6, clamp_min_7, clamp_max_8, clamp_min_8, clamp_max_9, clamp_min_9, clamp_max_10, clamp_min_10, clamp_max_11], Original ATen: [aten.index_select, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9.run(arg8_1, buf138, arg9_1, buf139, buf143, buf146, buf149, buf152, buf159, buf162, buf165, buf168, 491520, stream=raw_stream0)
            del buf136
            del buf137
            buf144 = reinterpret_tensor(buf60, (8192, 1, 30), (30, 30, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_15, getitem_177, matmul_17, clamp_min_7, m_t_17], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf142, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf143, (8192, 2, 30), (60, 1, 2), 0), out=buf144)
            del buf142
            del buf143
            buf147 = reinterpret_tensor(buf47, (8192, 1, 30), (30, 30, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_11, getitem_178, matmul_18, clamp_max_8, m_t_18], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf145, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf146, (8192, 2, 30), (60, 1, 2), 0), out=buf147)
            del buf145
            del buf146
            buf150 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_11, getitem_178, matmul_19, clamp_min_8, m_t_19], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf148, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf149, (8192, 2, 30), (60, 1, 2), 0), out=buf150)
            del buf148
            del buf149
            buf153 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_15, getitem_177, matmul_20, clamp_max_9, m_t_20], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf151, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf152, (8192, 2, 30), (60, 1, 2), 0), out=buf153)
            del buf151
            del buf152
            buf140 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_5, m_t_16], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf138, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf139, (8192, 2, 30), (60, 1, 2), 0), out=buf140)
            buf141 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            buf154 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_5, amax_12, amin_16], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf140, buf141, buf154, 245760, 8, stream=raw_stream0)
            del buf140
            buf155 = empty_strided_cuda((1024, 8, 1), (8, 1, 8192), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze_4, matmul_17, matmul_18, a_2, sub_41, lt_12, matmul_19, matmul_20, b_2, unsqueeze_5, sub_42, lt_13, or__46, any_8], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11.run(buf141, buf144, buf147, buf150, buf153, buf154, buf155, 8192, 30, stream=raw_stream0)
            del buf141
            del buf144
            del buf147
            del buf150
            buf177 = empty_strided_cuda((1024, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_181, p_7], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_12.run(buf128, buf177, 196608, stream=raw_stream0)
            buf176 = empty_strided_cuda((1024, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_181, roll_6, p_edge_3, expand_8, getitem_182, roll_7, q_edge_3, expand_9, edges_3, getitem_183, neg_33, axes_7, getitem_184], Original ATen: [aten.view, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15.run(buf128, buf74, buf176, 393216, stream=raw_stream0)
            del buf128
            buf178 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_181, p_7, m_t_26], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf177, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf176, (24576, 2, 8), (16, 1, 2), 0), out=buf178)
            buf179 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_182, q_3], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_16.run(buf74, buf179, 196608, stream=raw_stream0)
            buf180 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_182, q_3, m_t_27], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf179, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf176, (24576, 2, 8), (16, 1, 2), 0), out=buf180)
            del buf176
            del buf179
            buf181 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p_7, amax_14, q_3, amin_18, sub_47, lt_16, amax_15, amin_19, sub_48, lt_17, gap_4, any_11], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17.run(buf178, buf180, buf181, 24576, 8, stream=raw_stream0)
            del buf178
            del buf180
            buf158 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf167 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf161 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf164 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_179, matmul_22, getitem_180, matmul_23, matmul_24, matmul_25], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18.run(buf0, arg0_1, arg1_1, buf11, buf1, buf158, buf167, buf161, buf164, 49152, stream=raw_stream0)
            buf160 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_179, matmul_22, clamp_min_9, m_t_22], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf158, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf159, (8192, 2, 30), (60, 1, 2), 0), out=buf160)
            del buf158
            del buf159
            buf163 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_180, matmul_23, clamp_max_10, m_t_23], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf161, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf162, (8192, 2, 30), (60, 1, 2), 0), out=buf163)
            del buf161
            del buf162
            buf166 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_180, matmul_24, clamp_min_10, m_t_24], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf164, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf165, (8192, 2, 30), (60, 1, 2), 0), out=buf166)
            del buf164
            del buf165
            buf169 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_179, matmul_25, clamp_max_11, m_t_25], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf167, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf168, (8192, 2, 30), (60, 1, 2), 0), out=buf169)
            del buf167
            del buf168
            buf156 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_6, m_t_21], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf138, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf139, (8192, 2, 30), (60, 1, 2), 0), out=buf156)
            buf157 = buf154; del buf154  # reuse
            buf170 = reinterpret_tensor(buf153, (1024, 8, 30), (240, 30, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [p_6, amax_13, amin_17], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf156, buf157, buf170, 245760, 8, stream=raw_stream0)
            del buf156
            buf171 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze_6, matmul_22, matmul_23, a_3, sub_43, lt_14, matmul_24, matmul_25, b_3, unsqueeze_7, sub_44, lt_15, or__48, any_9], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19.run(buf157, buf160, buf163, buf166, buf169, buf170, buf171, 24576, 30, stream=raw_stream0)
            del buf160
            del buf163
            del buf166
            del buf169
            assert_size_stride(arg13_1, (8, ), (1, ), 'input')
            arg13_1 = copy_if_misaligned(arg13_1)
            buf173 = buf120; del buf120  # reuse
            buf185 = buf173; del buf173  # reuse
            buf191 = buf185; del buf185  # reuse
            buf197 = buf191; del buf191  # reuse
            buf203 = buf197; del buf197  # reuse
            buf209 = buf203; del buf203  # reuse
            buf215 = buf209; del buf209  # reuse
            buf221 = buf215; del buf215  # reuse
            buf223 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf224 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf225 = buf224; del buf224  # reuse
            buf222 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [and__360, invert_236, and__361, and__336, invert_218, and__337, and__314, invert_204, and__315, and__292, invert_190, and__293, and__270, invert_176, and__271, and__248, invert_162, and__249, and__226, invert_148, and__227, and__204, invert_134, and__205, invert_122, and__186, and__187, invert_123, and__188, inside_1, invert_117, squeeze_1, reentry_1, getitem_187, invalid_8, invert_127, and__194, invert_128, or__50, working_8, invert_118, crossing_1, getitem_191, hit_8, or__51, failed_9, invert_135, and__206, getitem_195, le_14, live_9, and__197, getitem_192, invert_129, leaving_8, invert_132, and__201, and__202, invert_133, and__203, entry_8, invert_136, and__208, invert_124, and__190, and__191, invert_125, and__192, getitem_189, invert_126, departing_update_8, invert_119, touching_1, getitem_193, invert_130, and__199, or__52, invert_131, and__200, departing_8, and__209, invert_137, and__210, getitem_197, invalid_9, invert_141, and__216, invert_142, or__55, working_9, getitem_201, hit_9, or__56, failed_10, invert_149, and__228, getitem_205, le_15, live_10, and__219, getitem_202, invert_143, leaving_9, invert_146, and__223, and__224, invert_147, and__225, entry_9, invert_150, and__230, invert_138, and__212, and__213, invert_139, and__214, getitem_199, invert_140, departing_update_9, getitem_203, invert_144, and__221, or__57, invert_145, and__222, departing_9, and__231, invert_151, and__232, getitem_207, invalid_10, invert_155, and__238, invert_156, or__60, working_10, getitem_211, hit_10, or__61, failed_11, invert_163, and__250, getitem_215, le_16, live_11, and__241, getitem_212, invert_157, leaving_10, invert_160, and__245, and__246, invert_161, and__247, entry_10, invert_164, and__252, invert_152, and__234, and__235, invert_153, and__236, getitem_209, invert_154, departing_update_10, getitem_213, invert_158, and__243, or__62, invert_159, and__244, departing_10, and__253, invert_165, and__254, getitem_217, invalid_11, invert_169, and__260, invert_170, or__65, working_11, getitem_221, hit_11, or__66, failed_12, invert_177, and__272, getitem_225, le_17, live_12, and__263, getitem_222, invert_171, leaving_11, invert_174, and__267, and__268, invert_175, and__269, entry_11, invert_178, and__274, invert_166, and__256, and__257, invert_167, and__258, getitem_219, invert_168, departing_update_11, getitem_223, invert_172, and__265, or__67, invert_173, and__266, departing_11, and__275, invert_179, and__276, getitem_227, invalid_12, invert_183, and__282, invert_184, or__70, working_12, getitem_231, hit_12, or__71, failed_13, invert_191, and__294, getitem_235, le_18, live_13, and__285, getitem_232, invert_185, leaving_12, invert_188, and__289, and__290, invert_189, and__291, entry_12, invert_192, and__296, invert_180, and__278, and__279, invert_181, and__280, getitem_229, invert_182, departing_update_12, getitem_233, invert_186, and__287, or__72, invert_187, and__288, departing_12, and__297, invert_193, and__298, getitem_237, invalid_13, invert_197, and__304, invert_198, or__75, working_13, getitem_241, hit_13, or__76, failed_14, invert_205, and__316, getitem_245, le_19, live_14, and__307, getitem_242, invert_199, leaving_13, invert_202, and__311, and__312, invert_203, and__313, entry_13, invert_206, and__318, invert_194, and__300, and__301, invert_195, and__302, getitem_239, invert_196, departing_update_13, getitem_243, invert_200, and__309, or__77, invert_201, and__310, departing_13, and__319, invert_207, and__320, getitem_247, invalid_14, invert_211, and__326, invert_212, or__80, working_14, getitem_251, hit_14, or__81, failed_15, invert_219, and__338, getitem_255, le_20, live_15, and__329, getitem_252, invert_213, leaving_14, invert_216, and__333, and__334, invert_217, and__335, entry_14, invert_220, and__340, invert_208, and__322, and__323, invert_209, and__324, getitem_249, invert_210, departing_update_14, getitem_253, invert_214, and__331, or__82, invert_215, and__332, departing_14, and__341, invert_221, and__342, getitem_257, invalid_15, invert_225, and__348, invert_226, or__85, working_15, getitem_261, hit_15, or__86, failed_16, invert_237, and__362, getitem_312, le_23, live_16, and__351, getitem_262, invert_227, leaving_15, invert_230, and__355, and__356, invert_231, and__357, entry_15, invert_222, and__344, and__345, invert_223, and__346, getitem_259, invert_224, departing_update_15, getitem_263, invert_228, and__353, or__87, invert_229, and__354, departing_15], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22.run(buf221, buf225, buf121, buf122, buf124, buf130, buf171, buf135, buf155, buf181, arg5_1, buf10, buf12, arg12_1, buf11, arg13_1, buf223, buf222, 1024, stream=raw_stream0)
            del arg12_1
            del buf121
            del buf122
            del buf124
            del buf130
            del buf171
            del buf181
            buf226 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf227 = buf226; del buf226  # reuse
            buf239 = buf138; del buf138  # reuse
            buf237 = reinterpret_tensor(buf239, (1024, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf228 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf229 = buf228; del buf228  # reuse
            buf238 = reinterpret_tensor(buf239, (1024, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind_12, neg_34, stack_26, neg_35, neg_36, neg_37, reshape_6, local_4, unbind_13, unbind_14, neg_38, stack_28, neg_39, neg_40, neg_41, reshape_7, local_5, unbind_15, delta, sub, add, remainder, dy, getitem_270, getitem_271, sub_49, getitem_266, truediv_13, previous_2, mul_30, add_38, getitem_274, c_4, mul_31, s_4, mul_32, sub_50, stack_27, mul_33, mul_34, add_39, getitem_267, getitem_268, getitem_269, mul_29, add_37, getitem_277, last_2, getitem_281, getitem_282, getitem_265, truediv_12, fraction_2, mul_36, add_42, getitem_285, c_5, mul_37, s_5, mul_38, sub_51, stack_29, mul_39, mul_40, add_43, getitem_278, getitem_279, getitem_280, mul_35, add_41, getitem_288, current_2, hull_2], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.sub, aten.add, aten.remainder, aten.unsqueeze, aten.clamp_max, aten.mul, aten.cos, aten.sin, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3.run(buf227, buf229, arg1_1, arg0_1, arg13_1, buf11, buf6, arg3_1, arg2_1, buf7, buf237, buf238, 65536, stream=raw_stream0)
            del buf6
            del buf7
            buf230 = reinterpret_tensor(buf155, (1024, 8), (8, 1), 0); del buf155  # reuse
            buf231 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_292, amin_22, sub_56, gt_3, getitem_294, amin_23, getitem_295, le_21, front_6, getitem_296, getitem_297, sub_57, lt_20, front_7, getitem_298, amin_24, getitem_299, neg_43, sub_58, ge_2, getitem_300, amax_18, getitem_301, add_45, le_22, and__359, front_8], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21.run(buf231, buf227, buf229, arg2_1, arg3_1, arg4_1, 8192, stream=raw_stream0)
            buf232 = empty_strided_cuda((1024, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_8, p_edge_4, getitem_289, roll_9, q_edge_4, expand_11, edges_4, getitem_290, neg_42, axes_8, getitem_291], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5.run(buf229, buf20, buf232, 131072, stream=raw_stream0)
            buf233 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_8, m_t_28], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf229, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf232, (8192, 2, 8), (16, 1, 2), 0), out=buf233)
            buf234 = buf227; del buf227  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_289, q_4], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6.run(buf20, buf234, 65536, stream=raw_stream0)
            buf235 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_289, q_4, m_t_29], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf234, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf232, (8192, 2, 8), (16, 1, 2), 0), out=buf235)
            del buf232
            del buf234
            buf236 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [p_8, amax_16, q_4, amin_20, sub_54, lt_18, amax_17, amin_21, sub_55, lt_19, gap_5, any_13], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7.run(buf233, buf235, buf236, 8192, 8, stream=raw_stream0)
            del buf233
            del buf235
            buf243 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf246 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf249 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf252 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_25, getitem_304, matmul_31, amax_19, getitem_305, matmul_32, matmul_33, matmul_34], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten.amax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8.run(buf20, buf243, buf246, buf249, buf252, 16384, stream=raw_stream0)
            buf240 = buf139; del buf139  # reuse
            buf244 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf247 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf250 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf253 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf260 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf263 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf266 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf269 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [index_select_4, index_select_5, edge_2, getitem_302, neg_44, axes_9, getitem_303, eye_2, basis_2, axes_10, clamp_min_11, clamp_max_14, clamp_min_12, clamp_max_15, clamp_min_13, clamp_max_16, clamp_min_14, clamp_max_17], Original ATen: [aten.index_select, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9.run(arg8_1, buf239, arg9_1, buf240, buf244, buf247, buf250, buf253, buf260, buf263, buf266, buf269, 491520, stream=raw_stream0)
            del buf237
            del buf238
            buf245 = reinterpret_tensor(buf170, (8192, 1, 30), (30, 30, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_25, getitem_304, matmul_31, clamp_min_11, m_t_31], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf243, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf244, (8192, 2, 30), (60, 1, 2), 0), out=buf245)
            del buf243
            del buf244
            buf248 = reinterpret_tensor(buf157, (8192, 1, 30), (30, 30, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_19, getitem_305, matmul_32, clamp_max_14, m_t_32], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf246, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf247, (8192, 2, 30), (60, 1, 2), 0), out=buf248)
            del buf246
            del buf247
            buf251 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_19, getitem_305, matmul_33, clamp_min_12, m_t_33], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf249, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf250, (8192, 2, 30), (60, 1, 2), 0), out=buf251)
            del buf249
            del buf250
            buf254 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_25, getitem_304, matmul_34, clamp_max_15, m_t_34], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf252, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf253, (8192, 2, 30), (60, 1, 2), 0), out=buf254)
            del buf252
            del buf253
            buf241 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_9, m_t_30], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf239, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf240, (8192, 2, 30), (60, 1, 2), 0), out=buf241)
            buf242 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            buf255 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_9, amax_20, amin_26], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf241, buf242, buf255, 245760, 8, stream=raw_stream0)
            del buf241
            buf256 = empty_strided_cuda((1024, 8, 1), (8, 1, 8192), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze_8, matmul_31, matmul_32, a_4, sub_60, lt_21, matmul_33, matmul_34, b_4, unsqueeze_9, sub_61, lt_22, or__91, any_14], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11.run(buf242, buf245, buf248, buf251, buf254, buf255, buf256, 8192, 30, stream=raw_stream0)
            del buf242
            del buf245
            del buf248
            del buf251
            buf278 = empty_strided_cuda((1024, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_308, p_11], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_12.run(buf229, buf278, 196608, stream=raw_stream0)
            buf277 = empty_strided_cuda((1024, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_308, roll_10, p_edge_5, expand_13, getitem_309, roll_11, q_edge_5, expand_14, edges_5, getitem_310, neg_45, axes_11, getitem_311], Original ATen: [aten.view, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15.run(buf229, buf74, buf277, 393216, stream=raw_stream0)
            del buf229
            buf279 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_308, p_11, m_t_40], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf278, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf277, (24576, 2, 8), (16, 1, 2), 0), out=buf279)
            buf280 = buf278; del buf278  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_309, q_5], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_16.run(buf74, buf280, 196608, stream=raw_stream0)
            buf281 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_309, q_5, m_t_41], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf280, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf277, (24576, 2, 8), (16, 1, 2), 0), out=buf281)
            del buf277
            del buf280
            buf282 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [p_11, amax_22, q_5, amin_28, sub_66, lt_25, amax_23, amin_29, sub_67, lt_26, gap_6, any_17], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17.run(buf279, buf281, buf282, 24576, 8, stream=raw_stream0)
            del buf279
            del buf281
            buf259 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf268 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf262 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf265 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_306, matmul_36, getitem_307, matmul_37, matmul_38, matmul_39], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18.run(buf0, arg0_1, arg1_1, buf11, buf1, buf259, buf268, buf262, buf265, 49152, stream=raw_stream0)
            buf261 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_306, matmul_36, clamp_min_13, m_t_36], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf259, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf260, (8192, 2, 30), (60, 1, 2), 0), out=buf261)
            del buf259
            del buf260
            buf264 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_307, matmul_37, clamp_max_16, m_t_37], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf262, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf263, (8192, 2, 30), (60, 1, 2), 0), out=buf264)
            del buf262
            del buf263
            buf267 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_307, matmul_38, clamp_min_14, m_t_38], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf265, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf266, (8192, 2, 30), (60, 1, 2), 0), out=buf267)
            del buf265
            del buf266
            buf270 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_306, matmul_39, clamp_max_17, m_t_39], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf268, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf269, (8192, 2, 30), (60, 1, 2), 0), out=buf270)
            del buf268
            del buf269
            buf257 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_10, m_t_35], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf239, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf240, (8192, 2, 30), (60, 1, 2), 0), out=buf257)
            buf258 = buf255; del buf255  # reuse
            buf271 = reinterpret_tensor(buf254, (1024, 8, 30), (240, 30, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [p_10, amax_21, amin_27], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf257, buf258, buf271, 245760, 8, stream=raw_stream0)
            del buf257
            buf272 = empty_strided_cuda((1024, 8, 3), (24, 3, 1), torch.bool)
            # Topologically Sorted Source Nodes: [unsqueeze_10, matmul_36, matmul_37, a_5, sub_62, lt_23, matmul_38, matmul_39, b_5, unsqueeze_11, sub_63, lt_24, or__93, any_15], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19.run(buf258, buf261, buf264, buf267, buf270, buf271, buf272, 24576, 30, stream=raw_stream0)
            del buf261
            del buf264
            del buf267
            del buf270
            assert_size_stride(arg14_1, (8, ), (1, ), 'input')
            arg14_1 = copy_if_misaligned(arg14_1)
            buf274 = buf221; del buf221  # reuse
            buf286 = buf274; del buf274  # reuse
            buf292 = buf286; del buf286  # reuse
            buf298 = buf292; del buf292  # reuse
            buf304 = buf298; del buf298  # reuse
            buf310 = buf304; del buf304  # reuse
            buf316 = buf310; del buf310  # reuse
            buf322 = buf316; del buf316  # reuse
            buf324 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf325 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            buf326 = buf325; del buf325  # reuse
            buf323 = empty_strided_cuda((1024, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [and__538, invert_352, and__539, and__514, invert_334, and__515, and__492, invert_320, and__493, and__470, invert_306, and__471, and__448, invert_292, and__449, and__426, invert_278, and__427, and__404, invert_264, and__405, and__382, invert_250, and__383, invert_238, and__364, and__365, invert_239, and__366, inside_2, invert_233, squeeze_2, reentry_2, getitem_314, invalid_16, invert_243, and__372, invert_244, or__95, working_16, invert_234, crossing_2, getitem_318, hit_16, or__96, failed_17, invert_251, and__384, getitem_322, le_24, live_17, and__375, getitem_319, invert_245, leaving_16, invert_248, and__379, and__380, invert_249, and__381, entry_16, invert_252, and__386, invert_240, and__368, and__369, invert_241, and__370, getitem_316, invert_242, departing_update_16, invert_235, touching_2, getitem_320, invert_246, and__377, or__97, invert_247, and__378, departing_16, and__387, invert_253, and__388, getitem_324, invalid_17, invert_257, and__394, invert_258, or__100, working_17, getitem_328, hit_17, or__101, failed_18, invert_265, and__406, getitem_332, le_25, live_18, and__397, getitem_329, invert_259, leaving_17, invert_262, and__401, and__402, invert_263, and__403, entry_17, invert_266, and__408, invert_254, and__390, and__391, invert_255, and__392, getitem_326, invert_256, departing_update_17, getitem_330, invert_260, and__399, or__102, invert_261, and__400, departing_17, and__409, invert_267, and__410, getitem_334, invalid_18, invert_271, and__416, invert_272, or__105, working_18, getitem_338, hit_18, or__106, failed_19, invert_279, and__428, getitem_342, le_26, live_19, and__419, getitem_339, invert_273, leaving_18, invert_276, and__423, and__424, invert_277, and__425, entry_18, invert_280, and__430, invert_268, and__412, and__413, invert_269, and__414, getitem_336, invert_270, departing_update_18, getitem_340, invert_274, and__421, or__107, invert_275, and__422, departing_18, and__431, invert_281, and__432, getitem_344, invalid_19, invert_285, and__438, invert_286, or__110, working_19, getitem_348, hit_19, or__111, failed_20, invert_293, and__450, getitem_352, le_27, live_20, and__441, getitem_349, invert_287, leaving_19, invert_290, and__445, and__446, invert_291, and__447, entry_19, invert_294, and__452, invert_282, and__434, and__435, invert_283, and__436, getitem_346, invert_284, departing_update_19, getitem_350, invert_288, and__443, or__112, invert_289, and__444, departing_19, and__453, invert_295, and__454, getitem_354, invalid_20, invert_299, and__460, invert_300, or__115, working_20, getitem_358, hit_20, or__116, failed_21, invert_307, and__472, getitem_362, le_28, live_21, and__463, getitem_359, invert_301, leaving_20, invert_304, and__467, and__468, invert_305, and__469, entry_20, invert_308, and__474, invert_296, and__456, and__457, invert_297, and__458, getitem_356, invert_298, departing_update_20, getitem_360, invert_302, and__465, or__117, invert_303, and__466, departing_20, and__475, invert_309, and__476, getitem_364, invalid_21, invert_313, and__482, invert_314, or__120, working_21, getitem_368, hit_21, or__121, failed_22, invert_321, and__494, getitem_372, le_29, live_22, and__485, getitem_369, invert_315, leaving_21, invert_318, and__489, and__490, invert_319, and__491, entry_21, invert_322, and__496, invert_310, and__478, and__479, invert_311, and__480, getitem_366, invert_312, departing_update_21, getitem_370, invert_316, and__487, or__122, invert_317, and__488, departing_21, and__497, invert_323, and__498, getitem_374, invalid_22, invert_327, and__504, invert_328, or__125, working_22, getitem_378, hit_22, or__126, failed_23, invert_335, and__516, getitem_382, le_30, live_23, and__507, getitem_379, invert_329, leaving_22, invert_332, and__511, and__512, invert_333, and__513, entry_22, invert_336, and__518, invert_324, and__500, and__501, invert_325, and__502, getitem_376, invert_326, departing_update_22, getitem_380, invert_330, and__509, or__127, invert_331, and__510, departing_22, and__519, invert_337, and__520, getitem_384, invalid_23, invert_341, and__526, invert_342, or__130, working_23, getitem_388, hit_23, or__131, failed_24, invert_353, and__540, getitem_439, le_33, live_24, and__529, getitem_389, invert_343, leaving_23, invert_346, and__533, and__534, invert_347, and__535, entry_23, invert_338, and__522, and__523, invert_339, and__524, getitem_386, invert_340, departing_update_23, getitem_390, invert_344, and__531, or__132, invert_345, and__532, departing_23], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22.run(buf322, buf326, buf222, buf223, buf225, buf231, buf272, buf236, buf256, buf282, arg5_1, buf10, buf12, arg13_1, buf11, arg14_1, buf324, buf323, 1024, stream=raw_stream0)
            del arg13_1
            del buf222
            buf327 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf328 = buf327; del buf327  # reuse
            buf340 = buf239; del buf239  # reuse
            buf338 = reinterpret_tensor(buf340, (1024, 8, 4, 2), (128, 16, 2, 1), 0)  # alias
            buf329 = empty_strided_cuda((1024, 8, 4, 2), (64, 8, 2, 1), torch.float64)
            buf330 = buf329; del buf329  # reuse
            buf339 = reinterpret_tensor(buf340, (1024, 8, 4, 2), (128, 16, 2, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind_16, neg_46, stack_33, neg_47, neg_48, neg_49, reshape_8, local_6, unbind_17, unbind_18, neg_50, stack_35, neg_51, neg_52, neg_53, reshape_9, local_7, unbind_19, delta, sub, add, remainder, dy, getitem_397, getitem_398, sub_68, getitem_393, truediv_17, previous_3, mul_42, add_51, getitem_401, c_6, mul_43, s_6, mul_44, sub_69, stack_34, mul_45, mul_46, add_52, getitem_394, getitem_395, getitem_396, mul_41, add_50, getitem_404, last_3, getitem_408, getitem_409, getitem_392, truediv_16, fraction_3, mul_48, add_55, getitem_412, c_7, mul_49, s_7, mul_50, sub_70, stack_36, mul_51, mul_52, add_56, getitem_405, getitem_406, getitem_407, mul_47, add_54, getitem_415, current_3, hull_3], Original ATen: [aten.unbind, aten.neg, aten.stack, aten.view, aten.div, aten.sub, aten.add, aten.remainder, aten.unsqueeze, aten.clamp_max, aten.mul, aten.cos, aten.sin, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3.run(buf328, buf330, arg1_1, arg0_1, arg14_1, buf11, buf8, arg3_1, arg2_1, buf9, buf338, buf339, 65536, stream=raw_stream0)
            del buf8
            del buf9
            buf331 = reinterpret_tensor(buf256, (1024, 8), (8, 1), 0); del buf256  # reuse
            buf332 = buf331; del buf331  # reuse
            # Topologically Sorted Source Nodes: [tip, half, getitem_419, amin_32, sub_75, gt_4, getitem_421, amin_33, getitem_422, le_31, front_9, getitem_423, getitem_424, sub_76, lt_29, front_10, getitem_425, amin_34, getitem_426, neg_55, sub_77, ge_3, getitem_427, amax_26, getitem_428, add_58, le_32, and__537, front_11], Original ATen: [aten.new_full, aten.div, aten.select, aten.amin, aten.sub, aten.gt, aten.unsqueeze, aten.le, aten.bitwise_and, aten.lt, aten.neg, aten.ge, aten.amax, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21.run(buf332, buf328, buf330, arg2_1, arg3_1, arg4_1, 8192, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            buf333 = empty_strided_cuda((1024, 8, 8, 2), (128, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, roll_12, p_edge_6, getitem_416, roll_13, q_edge_6, expand_16, edges_6, getitem_417, neg_54, axes_12, getitem_418], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.roll, aten.unsqueeze, aten.expand, aten.cat, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_5.run(buf330, buf20, buf333, 131072, stream=raw_stream0)
            buf334 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_12, m_t_42], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf330, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf333, (8192, 2, 8), (16, 1, 2), 0), out=buf334)
            buf335 = buf328; del buf328  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_416, q_6], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_6.run(buf20, buf335, 65536, stream=raw_stream0)
            buf336 = empty_strided_cuda((8192, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, getitem_416, q_6, m_t_43], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf335, (8192, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf333, (8192, 2, 8), (16, 1, 2), 0), out=buf336)
            del buf333
            del buf335
            buf337 = buf236; del buf236  # reuse
            # Topologically Sorted Source Nodes: [p_12, amax_24, q_6, amin_30, sub_73, lt_27, amax_25, amin_31, sub_74, lt_28, gap_7, any_19], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_7.run(buf334, buf336, buf337, 8192, 8, stream=raw_stream0)
            del buf334
            del buf336
            buf344 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf347 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf350 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            buf353 = empty_strided_cuda((1024, 8, 1, 2), (16, 2, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_35, getitem_431, matmul_45, amax_27, getitem_432, matmul_46, matmul_47, matmul_48], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten.amax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_amax_amin_clamp_min_clone_div_expand_neg_new_full_stack_sub_unbind_unsqueeze_view_8.run(buf20, buf344, buf347, buf350, buf353, 16384, stream=raw_stream0)
            del buf20
            buf341 = buf240; del buf240  # reuse
            buf345 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf348 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf351 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf354 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf361 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf364 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf367 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            buf370 = empty_strided_cuda((1024, 8, 30, 2), (480, 60, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [index_select_6, index_select_7, edge_3, getitem_429, neg_56, axes_13, getitem_430, eye_3, basis_3, axes_14, clamp_min_15, clamp_max_20, clamp_min_16, clamp_max_21, clamp_min_17, clamp_max_22, clamp_min_18, clamp_max_23], Original ATen: [aten.index_select, aten.sub, aten.select, aten.neg, aten.stack, aten.eye, aten.expand, aten.cat, aten.clamp_min, aten.clamp_max]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9.run(arg8_1, buf340, arg9_1, buf341, buf345, buf348, buf351, buf354, buf361, buf364, buf367, buf370, 491520, stream=raw_stream0)
            del arg8_1
            del arg9_1
            del buf338
            del buf339
            buf346 = reinterpret_tensor(buf271, (8192, 1, 30), (30, 30, 1), 0); del buf271  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_35, getitem_431, matmul_45, clamp_min_15, m_t_45], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf344, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf345, (8192, 2, 30), (60, 1, 2), 0), out=buf346)
            del buf344
            del buf345
            buf349 = reinterpret_tensor(buf258, (8192, 1, 30), (30, 30, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_27, getitem_432, matmul_46, clamp_max_20, m_t_46], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf347, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf348, (8192, 2, 30), (60, 1, 2), 0), out=buf349)
            del buf347
            del buf348
            buf352 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amax_27, getitem_432, matmul_47, clamp_min_16, m_t_47], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amax, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf350, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf351, (8192, 2, 30), (60, 1, 2), 0), out=buf352)
            del buf350
            del buf351
            buf355 = empty_strided_cuda((8192, 1, 30), (30, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, stack_8, half, cavity_half, neg_9, unbind, stack_9, sub_6, add_7, unbind_1, stack_10, gap, amin_35, getitem_431, matmul_48, clamp_max_21, m_t_48], Original ATen: [aten.new_full, aten.stack, aten.div, aten.clamp_min, aten.neg, aten.unbind, aten.sub, aten.add, aten.view, aten.amin, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf353, (8192, 1, 2), (2, 0, 1), 0), reinterpret_tensor(buf354, (8192, 2, 30), (60, 1, 2), 0), out=buf355)
            del buf353
            del buf354
            buf342 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_13, m_t_44], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf340, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf341, (8192, 2, 30), (60, 1, 2), 0), out=buf342)
            buf343 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            buf356 = empty_strided_cuda((1024, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_13, amax_28, amin_36], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf342, buf343, buf356, 245760, 8, stream=raw_stream0)
            del buf342
            buf357 = reinterpret_tensor(buf231, (1024, 8, 1), (8, 1, 8192), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_12, matmul_45, matmul_46, a_6, sub_79, lt_30, matmul_47, matmul_48, b_6, unsqueeze_13, sub_80, lt_31, or__136, any_20], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_11.run(buf343, buf346, buf349, buf352, buf355, buf356, buf357, 8192, 30, stream=raw_stream0)
            del buf343
            del buf346
            del buf349
            del buf352
            buf379 = empty_strided_cuda((1024, 8, 3, 4, 2), (192, 24, 8, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_435, p_15], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_12.run(buf330, buf379, 196608, stream=raw_stream0)
            buf378 = empty_strided_cuda((1024, 8, 3, 8, 2), (384, 48, 16, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_435, roll_14, p_edge_7, expand_18, getitem_436, roll_15, q_edge_7, expand_19, edges_7, getitem_437, neg_57, axes_15, getitem_438], Original ATen: [aten.view, aten.unsqueeze, aten.roll, aten.sub, aten.expand, aten.cat, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_neg_roll_select_stack_sub_unsqueeze_view_15.run(buf330, buf74, buf378, 393216, stream=raw_stream0)
            del buf330
            buf380 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_435, p_15, m_t_54], Original ATen: [aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf379, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf378, (24576, 2, 8), (16, 1, 2), 0), out=buf380)
            buf381 = buf379; del buf379  # reuse
            # Topologically Sorted Source Nodes: [obstacles, getitem_436, q_7], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_view_16.run(buf74, buf381, 196608, stream=raw_stream0)
            del buf74
            buf382 = empty_strided_cuda((24576, 4, 8), (32, 8, 1), torch.float64)
            # Topologically Sorted Source Nodes: [obstacles, getitem_436, q_7, m_t_55], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf381, (24576, 4, 2), (8, 2, 1), 0), reinterpret_tensor(buf378, (24576, 2, 8), (16, 1, 2), 0), out=buf382)
            del buf378
            del buf381
            buf383 = buf282; del buf282  # reuse
            # Topologically Sorted Source Nodes: [p_15, amax_30, q_7, amin_38, sub_85, lt_34, amax_31, amin_39, sub_86, lt_35, gap_8, any_23], Original ATen: [aten.view, aten.amax, aten.amin, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_any_bitwise_or_lt_sub_view_17.run(buf380, buf382, buf383, 24576, 8, stream=raw_stream0)
            del buf380
            del buf382
            buf360 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf369 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf363 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            buf366 = empty_strided_cuda((1024, 8, 3, 2), (48, 6, 2, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_10, add_10, padded_high, getitem_433, matmul_50, getitem_434, matmul_51, matmul_52, matmul_53], Original ATen: [aten.new_full, aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_18.run(buf0, arg0_1, arg1_1, buf11, buf1, buf360, buf369, buf363, buf366, 49152, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del buf0
            del buf1
            buf362 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_433, matmul_50, clamp_min_17, m_t_50], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf360, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf361, (8192, 2, 30), (60, 1, 2), 0), out=buf362)
            del buf360
            del buf361
            buf365 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_434, matmul_51, clamp_max_22, m_t_51], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf363, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf364, (8192, 2, 30), (60, 1, 2), 0), out=buf365)
            del buf363
            del buf364
            buf368 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [tip, half, stack_4, add_5, stack_5, neg_6, stack_6, add_6, high, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_10, add_10, padded_high, getitem_434, matmul_52, clamp_min_18, m_t_52], Original ATen: [aten.new_full, aten.div, aten.stack, aten.add, aten.neg, aten.sub, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_min, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf366, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf367, (8192, 2, 30), (60, 1, 2), 0), out=buf368)
            del buf366
            del buf367
            buf371 = empty_strided_cuda((8192, 3, 30), (90, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [half, stack, stack_1, neg_3, sub_3, stack_2, neg_5, sub_5, low, sub, add, remainder, dy, abs_2, mul_3, truediv_3, cos, sub_8, sag, getitem_9, sub_9, padded_low, getitem_433, matmul_53, clamp_max_23, m_t_53], Original ATen: [aten.div, aten.stack, aten.neg, aten.sub, aten.add, aten.remainder, aten.abs, aten.mul, aten.cos, aten.rsub, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.clamp_max, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf369, (8192, 3, 2), (6, 2, 1), 0), reinterpret_tensor(buf370, (8192, 2, 30), (60, 1, 2), 0), out=buf371)
            del buf369
            del buf370
            buf358 = empty_strided_cuda((8192, 8, 30), (240, 30, 1), torch.float64)
            # Topologically Sorted Source Nodes: [p_14, m_t_49], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf340, (8192, 8, 2), (16, 2, 1), 0), reinterpret_tensor(buf341, (8192, 2, 30), (60, 1, 2), 0), out=buf358)
            del buf340
            del buf341
            buf359 = buf356; del buf356  # reuse
            buf372 = reinterpret_tensor(buf355, (1024, 8, 30), (240, 30, 1), 0); del buf355  # reuse
            # Topologically Sorted Source Nodes: [p_14, amax_29, amin_37], Original ATen: [aten.view, aten.amax, aten.amin]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_amax_amin_view_10.run(buf358, buf359, buf372, 245760, 8, stream=raw_stream0)
            del buf358
            buf373 = buf272; del buf272  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_14, matmul_50, matmul_51, a_7, sub_81, lt_32, matmul_52, matmul_53, b_7, unsqueeze_15, sub_82, lt_33, or__138, any_21], Original ATen: [aten.unsqueeze, aten.view, aten.add, aten.sub, aten.lt, aten.bitwise_or, aten.any]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_any_bitwise_or_lt_sub_unsqueeze_view_19.run(buf359, buf362, buf365, buf368, buf371, buf372, buf373, 24576, 30, stream=raw_stream0)
            del buf359
            del buf362
            del buf365
            del buf368
            del buf371
            del buf372
            buf375 = buf322; del buf322  # reuse
            buf387 = buf375; del buf375  # reuse
            buf393 = buf387; del buf387  # reuse
            buf399 = buf393; del buf393  # reuse
            buf405 = buf399; del buf399  # reuse
            buf411 = buf405; del buf405  # reuse
            buf417 = buf411; del buf411  # reuse
            buf424 = buf225; del buf225  # reuse
            buf423 = buf223; del buf223  # reuse
            buf425 = buf424; del buf424  # reuse
            buf426 = buf417; del buf417  # reuse
            # Topologically Sorted Source Nodes: [and__692, invert_450, and__693, and__670, invert_436, and__671, and__648, invert_422, and__649, and__626, invert_408, and__627, and__604, invert_394, and__605, and__582, invert_380, and__583, and__560, invert_366, and__561, invert_354, and__542, and__543, invert_355, and__544, inside_3, invert_349, squeeze_3, reentry_3, getitem_441, invalid_24, invert_359, and__550, invert_360, or__140, working_24, invert_350, crossing_3, getitem_445, hit_24, or__141, failed_25, invert_367, and__562, getitem_449, le_34, live_25, and__553, getitem_446, invert_361, leaving_24, invert_364, and__557, and__558, invert_365, and__559, entry_24, invert_368, and__564, invert_356, and__546, and__547, invert_357, and__548, getitem_443, invert_358, departing_update_24, invert_351, touching_3, getitem_447, invert_362, and__555, or__142, invert_363, and__556, departing_24, and__565, invert_369, and__566, getitem_451, invalid_25, invert_373, and__572, invert_374, or__145, working_25, getitem_455, hit_25, or__146, failed_26, invert_381, and__584, getitem_459, le_35, live_26, and__575, getitem_456, invert_375, leaving_25, invert_378, and__579, and__580, invert_379, and__581, entry_25, invert_382, and__586, invert_370, and__568, and__569, invert_371, and__570, getitem_453, invert_372, departing_update_25, getitem_457, invert_376, and__577, or__147, invert_377, and__578, departing_25, and__587, invert_383, and__588, getitem_461, invalid_26, invert_387, and__594, invert_388, or__150, working_26, getitem_465, hit_26, or__151, failed_27, invert_395, and__606, getitem_469, le_36, live_27, and__597, getitem_466, invert_389, leaving_26, invert_392, and__601, and__602, invert_393, and__603, entry_26, invert_396, and__608, invert_384, and__590, and__591, invert_385, and__592, getitem_463, invert_386, departing_update_26, getitem_467, invert_390, and__599, or__152, invert_391, and__600, departing_26, and__609, invert_397, and__610, getitem_471, invalid_27, invert_401, and__616, invert_402, or__155, working_27, getitem_475, hit_27, or__156, failed_28, invert_409, and__628, getitem_479, le_37, live_28, and__619, getitem_476, invert_403, leaving_27, invert_406, and__623, and__624, invert_407, and__625, entry_27, invert_410, and__630, invert_398, and__612, and__613, invert_399, and__614, getitem_473, invert_400, departing_update_27, getitem_477, invert_404, and__621, or__157, invert_405, and__622, departing_27, and__631, invert_411, and__632, getitem_481, invalid_28, invert_415, and__638, invert_416, or__160, working_28, getitem_485, hit_28, or__161, failed_29, invert_423, and__650, getitem_489, le_38, live_29, and__641, getitem_486, invert_417, leaving_28, invert_420, and__645, and__646, invert_421, and__647, entry_28, invert_424, and__652, invert_412, and__634, and__635, invert_413, and__636, getitem_483, invert_414, departing_update_28, getitem_487, invert_418, and__643, or__162, invert_419, and__644, departing_28, and__653, invert_425, and__654, getitem_491, invalid_29, invert_429, and__660, invert_430, or__165, working_29, getitem_495, hit_29, or__166, failed_30, invert_437, and__672, getitem_499, le_39, live_30, and__663, getitem_496, invert_431, leaving_29, invert_434, and__667, and__668, invert_435, and__669, entry_29, invert_438, and__674, invert_426, and__656, and__657, invert_427, and__658, getitem_493, invert_428, departing_update_29, getitem_497, invert_432, and__665, or__167, invert_433, and__666, departing_29, and__675, invert_439, and__676, getitem_501, invalid_30, invert_443, and__682, invert_444, or__170, working_30, getitem_505, hit_30, or__171, failed_31, invert_451, and__694, getitem_509, le_40, live_31, and__685, getitem_506, invert_445, leaving_30, invert_448, and__689, and__690, invert_449, and__691, entry_30, and__707, getitem_516, invert_459, leaving_31, invert_462, and__711, invert_457, and__704, invert_440, and__678, and__679, invert_441, and__680, getitem_503, invert_442, departing_update_30, getitem_507, invert_446, and__687, or__172, invert_447, and__688, departing_30, invert_458, or__175, working_31, and__712, getitem_515, hit_31, invert_463, and__713, entry_31, invert_465, or__181, entry_32, invert_454, and__700, and__701, invert_455, and__702, getitem_513, invert_456, departing_update_31, getitem_517, invert_460, and__709, or__177, invert_461, and__710, departing_31, invert_464, or__180, departing_32, invert_452, and__696, and__697, invert_453, and__698, getitem_511, invalid_31, or__176, failed_32], Original ATen: [aten.bitwise_and, aten.bitwise_not, aten.select, aten.squeeze, aten.bitwise_or, aten.any, aten.le]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_any_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_23.run(buf426, buf425, buf323, buf324, buf326, buf332, buf373, buf337, buf357, buf383, arg5_1, buf10, buf12, arg14_1, buf11, buf423, 1024, stream=raw_stream0)
            del arg14_1
            del arg5_1
            del buf10
            del buf11
            del buf323
            del buf324
            del buf326
            del buf332
            del buf337
            del buf357
            del buf373
            del buf383
        return (buf423, buf425, buf426, buf12, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    _shared_storage_8 = rand_strided((56,), (1,), device='cuda:0', dtype=torch.int64)
    arg0_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((1024, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((1024, 2), (2, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg6_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg7_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg8_1 = torch.as_strided(_shared_storage_8, (28, ), (1, ))
    arg9_1 = torch.as_strided(_shared_storage_8, (28, ), (1, ))
    arg10_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg11_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg12_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg13_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg14_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.int64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
