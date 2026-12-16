
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i1', 'in_ptr12': '*i1', 'out_ptr0': '*i1', 'out_ptr31': '*i1', 'out_ptr32': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_gt_le_lt_select_squeeze_sub_unsqueeze_zeros_like_21', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 87, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22528}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_gt_le_lt_select_squeeze_sub_unsqueeze_zeros_like_21(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr31, out_ptr32, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x0), xmask)
    tmp14 = tl.load(in_ptr3 + (x0), xmask).to(tl.int1)
    tmp16 = tl.load(in_ptr4 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp22 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp24 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr7 + (2*x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr8 + (2*x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr9 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp41 = tl.load(in_ptr10 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp45 = tl.load(in_ptr10 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp50 = tl.load(in_ptr10 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp59 = tl.load(in_ptr11 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp68 = tl.load(in_ptr12 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp72 = tl.load(in_ptr12 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp77 = tl.load(in_ptr12 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr9 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp102 = tl.load(in_ptr4 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp104 = tl.load(in_ptr11 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp119 = tl.load(in_ptr10 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp123 = tl.load(in_ptr10 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp128 = tl.load(in_ptr10 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp137 = tl.load(in_ptr12 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp141 = tl.load(in_ptr12 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr12 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp167 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp169 = tl.load(in_ptr9 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp173 = tl.load(in_ptr4 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp175 = tl.load(in_ptr11 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp190 = tl.load(in_ptr10 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp194 = tl.load(in_ptr10 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp199 = tl.load(in_ptr10 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp208 = tl.load(in_ptr12 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp212 = tl.load(in_ptr12 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp217 = tl.load(in_ptr12 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp238 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp240 = tl.load(in_ptr9 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp244 = tl.load(in_ptr4 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr11 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp261 = tl.load(in_ptr10 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp265 = tl.load(in_ptr10 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr10 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp279 = tl.load(in_ptr12 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp283 = tl.load(in_ptr12 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr12 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp309 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp311 = tl.load(in_ptr9 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr4 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp317 = tl.load(in_ptr11 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp332 = tl.load(in_ptr10 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp336 = tl.load(in_ptr10 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp341 = tl.load(in_ptr10 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp350 = tl.load(in_ptr12 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr12 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp359 = tl.load(in_ptr12 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp380 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp382 = tl.load(in_ptr9 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp386 = tl.load(in_ptr4 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp388 = tl.load(in_ptr11 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp403 = tl.load(in_ptr10 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp407 = tl.load(in_ptr10 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp412 = tl.load(in_ptr10 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp421 = tl.load(in_ptr12 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp425 = tl.load(in_ptr12 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp430 = tl.load(in_ptr12 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp451 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp453 = tl.load(in_ptr9 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp457 = tl.load(in_ptr4 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp459 = tl.load(in_ptr11 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp474 = tl.load(in_ptr10 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp478 = tl.load(in_ptr10 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp483 = tl.load(in_ptr10 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp492 = tl.load(in_ptr12 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp496 = tl.load(in_ptr12 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp501 = tl.load(in_ptr12 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp522 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp524 = tl.load(in_ptr9 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp528 = tl.load(in_ptr4 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp530 = tl.load(in_ptr11 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp545 = tl.load(in_ptr10 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp549 = tl.load(in_ptr10 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp554 = tl.load(in_ptr10 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp563 = tl.load(in_ptr12 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp567 = tl.load(in_ptr12 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp572 = tl.load(in_ptr12 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp0 & tmp1
    tmp4 = tl.full([1], 32.0, tl.float64)
    tmp5 = tmp3 > tmp4
    tmp6 = tmp2 & tmp5
    tmp7 = tmp6 == 0
    tmp8 = tmp2 & tmp7
    tmp9 = tl.full([1], True, tl.int1)
    tmp10 = tmp8 & tmp9
    tmp11 = tl.full([1], 1.0, tl.float64)
    tmp12 = tmp11 <= tmp3
    tmp13 = tmp10 & tmp12
    tmp15 = tmp13 & tmp14
    tmp17 = tmp16 == 0
    tmp18 = tmp17 == 0
    tmp19 = tmp15 & tmp18
    tmp20 = tmp14 == 0
    tmp21 = tmp13 & tmp20
    tmp23 = tmp21 & tmp22
    tmp27 = tl.full([1], 1e-10, tl.float64)
    tmp28 = tmp26 - tmp27
    tmp29 = tmp25 < tmp28
    tmp30 = tmp24 & tmp29
    tmp32 = tmp30 & tmp31
    tmp33 = tmp32 == 0
    tmp34 = tmp23 & tmp33
    tmp35 = tmp22 == 0
    tmp36 = tmp35 | tmp32
    tmp37 = tmp21 & tmp36
    tmp38 = tmp19 == 0
    tmp39 = tmp14 & tmp38
    tmp40 = tmp37 & tmp32
    tmp42 = tmp41 == 0
    tmp43 = tmp42.to(tl.int64)
    tmp44 = (tmp43 != 0)
    tmp46 = tmp45 == 0
    tmp47 = tmp46.to(tl.int64)
    tmp48 = (tmp47 != 0)
    tmp49 = tmp44 | tmp48
    tmp51 = tmp50 == 0
    tmp52 = tmp51.to(tl.int64)
    tmp53 = (tmp52 != 0)
    tmp54 = tmp49 | tmp53
    tmp55 = tmp37 & tmp54
    tmp56 = tmp55 == 0
    tmp57 = tmp40 & tmp56
    tmp58 = tmp39 | tmp57
    tmp60 = tmp59 == 0
    tmp61 = tmp17 | tmp60
    tmp62 = tmp34 & tmp61
    tmp63 = tmp62 | tmp55
    tmp64 = tl.full([1], False, tl.int1)
    tmp65 = tmp64 | tmp63
    tmp66 = tmp61 == 0
    tmp67 = tmp34 & tmp66
    tmp69 = tmp68 == 0
    tmp70 = tmp69.to(tl.int64)
    tmp71 = (tmp70 != 0)
    tmp73 = tmp72 == 0
    tmp74 = tmp73.to(tl.int64)
    tmp75 = (tmp74 != 0)
    tmp76 = tmp71 | tmp75
    tmp78 = tmp77 == 0
    tmp79 = tmp78.to(tl.int64)
    tmp80 = (tmp79 != 0)
    tmp81 = tmp76 | tmp80
    tmp82 = tmp81 == 0
    tmp83 = tmp67 & tmp82
    tmp84 = tmp37 | tmp83
    tmp85 = tmp84 == 0
    tmp86 = tmp22 & tmp85
    tmp87 = tmp86 | tmp19
    tmp88 = tmp65 == 0
    tmp89 = tmp8 & tmp88
    tmp90 = tl.full([1], 2.0, tl.float64)
    tmp91 = tmp90 <= tmp3
    tmp92 = tmp89 & tmp91
    tmp93 = tmp58 == 0
    tmp94 = tmp92 & tmp93
    tmp95 = tmp94 & tmp87
    tmp97 = tmp96 & tmp29
    tmp99 = tmp97 & tmp98
    tmp100 = tmp99 == 0
    tmp101 = tmp95 & tmp100
    tmp103 = tmp102 == 0
    tmp105 = tmp104 == 0
    tmp106 = tmp103 | tmp105
    tmp107 = tmp101 & tmp106
    tmp108 = tmp106 == 0
    tmp109 = tmp101 & tmp108
    tmp110 = tmp87 == 0
    tmp111 = tmp110 | tmp99
    tmp112 = tmp94 & tmp111
    tmp113 = tmp92 & tmp58
    tmp114 = tmp103 == 0
    tmp115 = tmp113 & tmp114
    tmp116 = tmp115 == 0
    tmp117 = tmp58 & tmp116
    tmp118 = tmp112 & tmp99
    tmp120 = tmp119 == 0
    tmp121 = tmp120.to(tl.int64)
    tmp122 = (tmp121 != 0)
    tmp124 = tmp123 == 0
    tmp125 = tmp124.to(tl.int64)
    tmp126 = (tmp125 != 0)
    tmp127 = tmp122 | tmp126
    tmp129 = tmp128 == 0
    tmp130 = tmp129.to(tl.int64)
    tmp131 = (tmp130 != 0)
    tmp132 = tmp127 | tmp131
    tmp133 = tmp112 & tmp132
    tmp134 = tmp133 == 0
    tmp135 = tmp118 & tmp134
    tmp136 = tmp117 | tmp135
    tmp138 = tmp137 == 0
    tmp139 = tmp138.to(tl.int64)
    tmp140 = (tmp139 != 0)
    tmp142 = tmp141 == 0
    tmp143 = tmp142.to(tl.int64)
    tmp144 = (tmp143 != 0)
    tmp145 = tmp140 | tmp144
    tmp147 = tmp146 == 0
    tmp148 = tmp147.to(tl.int64)
    tmp149 = (tmp148 != 0)
    tmp150 = tmp145 | tmp149
    tmp151 = tmp150 == 0
    tmp152 = tmp109 & tmp151
    tmp153 = tmp112 | tmp152
    tmp154 = tmp153 == 0
    tmp155 = tmp87 & tmp154
    tmp156 = tmp155 | tmp115
    tmp157 = tmp107 | tmp133
    tmp158 = tmp65 | tmp157
    tmp159 = tmp158 == 0
    tmp160 = tmp8 & tmp159
    tmp161 = tl.full([1], 3.0, tl.float64)
    tmp162 = tmp161 <= tmp3
    tmp163 = tmp160 & tmp162
    tmp164 = tmp136 == 0
    tmp165 = tmp163 & tmp164
    tmp166 = tmp165 & tmp156
    tmp168 = tmp167 & tmp29
    tmp170 = tmp168 & tmp169
    tmp171 = tmp170 == 0
    tmp172 = tmp166 & tmp171
    tmp174 = tmp173 == 0
    tmp176 = tmp175 == 0
    tmp177 = tmp174 | tmp176
    tmp178 = tmp172 & tmp177
    tmp179 = tmp177 == 0
    tmp180 = tmp172 & tmp179
    tmp181 = tmp156 == 0
    tmp182 = tmp181 | tmp170
    tmp183 = tmp165 & tmp182
    tmp184 = tmp163 & tmp136
    tmp185 = tmp174 == 0
    tmp186 = tmp184 & tmp185
    tmp187 = tmp186 == 0
    tmp188 = tmp136 & tmp187
    tmp189 = tmp183 & tmp170
    tmp191 = tmp190 == 0
    tmp192 = tmp191.to(tl.int64)
    tmp193 = (tmp192 != 0)
    tmp195 = tmp194 == 0
    tmp196 = tmp195.to(tl.int64)
    tmp197 = (tmp196 != 0)
    tmp198 = tmp193 | tmp197
    tmp200 = tmp199 == 0
    tmp201 = tmp200.to(tl.int64)
    tmp202 = (tmp201 != 0)
    tmp203 = tmp198 | tmp202
    tmp204 = tmp183 & tmp203
    tmp205 = tmp204 == 0
    tmp206 = tmp189 & tmp205
    tmp207 = tmp188 | tmp206
    tmp209 = tmp208 == 0
    tmp210 = tmp209.to(tl.int64)
    tmp211 = (tmp210 != 0)
    tmp213 = tmp212 == 0
    tmp214 = tmp213.to(tl.int64)
    tmp215 = (tmp214 != 0)
    tmp216 = tmp211 | tmp215
    tmp218 = tmp217 == 0
    tmp219 = tmp218.to(tl.int64)
    tmp220 = (tmp219 != 0)
    tmp221 = tmp216 | tmp220
    tmp222 = tmp221 == 0
    tmp223 = tmp180 & tmp222
    tmp224 = tmp183 | tmp223
    tmp225 = tmp224 == 0
    tmp226 = tmp156 & tmp225
    tmp227 = tmp226 | tmp186
    tmp228 = tmp178 | tmp204
    tmp229 = tmp158 | tmp228
    tmp230 = tmp229 == 0
    tmp231 = tmp8 & tmp230
    tmp232 = tl.full([1], 4.0, tl.float64)
    tmp233 = tmp232 <= tmp3
    tmp234 = tmp231 & tmp233
    tmp235 = tmp207 == 0
    tmp236 = tmp234 & tmp235
    tmp237 = tmp236 & tmp227
    tmp239 = tmp238 & tmp29
    tmp241 = tmp239 & tmp240
    tmp242 = tmp241 == 0
    tmp243 = tmp237 & tmp242
    tmp245 = tmp244 == 0
    tmp247 = tmp246 == 0
    tmp248 = tmp245 | tmp247
    tmp249 = tmp243 & tmp248
    tmp250 = tmp248 == 0
    tmp251 = tmp243 & tmp250
    tmp252 = tmp227 == 0
    tmp253 = tmp252 | tmp241
    tmp254 = tmp236 & tmp253
    tmp255 = tmp234 & tmp207
    tmp256 = tmp245 == 0
    tmp257 = tmp255 & tmp256
    tmp258 = tmp257 == 0
    tmp259 = tmp207 & tmp258
    tmp260 = tmp254 & tmp241
    tmp262 = tmp261 == 0
    tmp263 = tmp262.to(tl.int64)
    tmp264 = (tmp263 != 0)
    tmp266 = tmp265 == 0
    tmp267 = tmp266.to(tl.int64)
    tmp268 = (tmp267 != 0)
    tmp269 = tmp264 | tmp268
    tmp271 = tmp270 == 0
    tmp272 = tmp271.to(tl.int64)
    tmp273 = (tmp272 != 0)
    tmp274 = tmp269 | tmp273
    tmp275 = tmp254 & tmp274
    tmp276 = tmp275 == 0
    tmp277 = tmp260 & tmp276
    tmp278 = tmp259 | tmp277
    tmp280 = tmp279 == 0
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp284 = tmp283 == 0
    tmp285 = tmp284.to(tl.int64)
    tmp286 = (tmp285 != 0)
    tmp287 = tmp282 | tmp286
    tmp289 = tmp288 == 0
    tmp290 = tmp289.to(tl.int64)
    tmp291 = (tmp290 != 0)
    tmp292 = tmp287 | tmp291
    tmp293 = tmp292 == 0
    tmp294 = tmp251 & tmp293
    tmp295 = tmp254 | tmp294
    tmp296 = tmp295 == 0
    tmp297 = tmp227 & tmp296
    tmp298 = tmp297 | tmp257
    tmp299 = tmp249 | tmp275
    tmp300 = tmp229 | tmp299
    tmp301 = tmp300 == 0
    tmp302 = tmp8 & tmp301
    tmp303 = tl.full([1], 5.0, tl.float64)
    tmp304 = tmp303 <= tmp3
    tmp305 = tmp302 & tmp304
    tmp306 = tmp278 == 0
    tmp307 = tmp305 & tmp306
    tmp308 = tmp307 & tmp298
    tmp310 = tmp309 & tmp29
    tmp312 = tmp310 & tmp311
    tmp313 = tmp312 == 0
    tmp314 = tmp308 & tmp313
    tmp316 = tmp315 == 0
    tmp318 = tmp317 == 0
    tmp319 = tmp316 | tmp318
    tmp320 = tmp314 & tmp319
    tmp321 = tmp319 == 0
    tmp322 = tmp314 & tmp321
    tmp323 = tmp298 == 0
    tmp324 = tmp323 | tmp312
    tmp325 = tmp307 & tmp324
    tmp326 = tmp305 & tmp278
    tmp327 = tmp316 == 0
    tmp328 = tmp326 & tmp327
    tmp329 = tmp328 == 0
    tmp330 = tmp278 & tmp329
    tmp331 = tmp325 & tmp312
    tmp333 = tmp332 == 0
    tmp334 = tmp333.to(tl.int64)
    tmp335 = (tmp334 != 0)
    tmp337 = tmp336 == 0
    tmp338 = tmp337.to(tl.int64)
    tmp339 = (tmp338 != 0)
    tmp340 = tmp335 | tmp339
    tmp342 = tmp341 == 0
    tmp343 = tmp342.to(tl.int64)
    tmp344 = (tmp343 != 0)
    tmp345 = tmp340 | tmp344
    tmp346 = tmp325 & tmp345
    tmp347 = tmp346 == 0
    tmp348 = tmp331 & tmp347
    tmp349 = tmp330 | tmp348
    tmp351 = tmp350 == 0
    tmp352 = tmp351.to(tl.int64)
    tmp353 = (tmp352 != 0)
    tmp355 = tmp354 == 0
    tmp356 = tmp355.to(tl.int64)
    tmp357 = (tmp356 != 0)
    tmp358 = tmp353 | tmp357
    tmp360 = tmp359 == 0
    tmp361 = tmp360.to(tl.int64)
    tmp362 = (tmp361 != 0)
    tmp363 = tmp358 | tmp362
    tmp364 = tmp363 == 0
    tmp365 = tmp322 & tmp364
    tmp366 = tmp325 | tmp365
    tmp367 = tmp366 == 0
    tmp368 = tmp298 & tmp367
    tmp369 = tmp368 | tmp328
    tmp370 = tmp320 | tmp346
    tmp371 = tmp300 | tmp370
    tmp372 = tmp371 == 0
    tmp373 = tmp8 & tmp372
    tmp374 = tl.full([1], 6.0, tl.float64)
    tmp375 = tmp374 <= tmp3
    tmp376 = tmp373 & tmp375
    tmp377 = tmp349 == 0
    tmp378 = tmp376 & tmp377
    tmp379 = tmp378 & tmp369
    tmp381 = tmp380 & tmp29
    tmp383 = tmp381 & tmp382
    tmp384 = tmp383 == 0
    tmp385 = tmp379 & tmp384
    tmp387 = tmp386 == 0
    tmp389 = tmp388 == 0
    tmp390 = tmp387 | tmp389
    tmp391 = tmp385 & tmp390
    tmp392 = tmp390 == 0
    tmp393 = tmp385 & tmp392
    tmp394 = tmp369 == 0
    tmp395 = tmp394 | tmp383
    tmp396 = tmp378 & tmp395
    tmp397 = tmp376 & tmp349
    tmp398 = tmp387 == 0
    tmp399 = tmp397 & tmp398
    tmp400 = tmp399 == 0
    tmp401 = tmp349 & tmp400
    tmp402 = tmp396 & tmp383
    tmp404 = tmp403 == 0
    tmp405 = tmp404.to(tl.int64)
    tmp406 = (tmp405 != 0)
    tmp408 = tmp407 == 0
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp406 | tmp410
    tmp413 = tmp412 == 0
    tmp414 = tmp413.to(tl.int64)
    tmp415 = (tmp414 != 0)
    tmp416 = tmp411 | tmp415
    tmp417 = tmp396 & tmp416
    tmp418 = tmp417 == 0
    tmp419 = tmp402 & tmp418
    tmp420 = tmp401 | tmp419
    tmp422 = tmp421 == 0
    tmp423 = tmp422.to(tl.int64)
    tmp424 = (tmp423 != 0)
    tmp426 = tmp425 == 0
    tmp427 = tmp426.to(tl.int64)
    tmp428 = (tmp427 != 0)
    tmp429 = tmp424 | tmp428
    tmp431 = tmp430 == 0
    tmp432 = tmp431.to(tl.int64)
    tmp433 = (tmp432 != 0)
    tmp434 = tmp429 | tmp433
    tmp435 = tmp434 == 0
    tmp436 = tmp393 & tmp435
    tmp437 = tmp396 | tmp436
    tmp438 = tmp437 == 0
    tmp439 = tmp369 & tmp438
    tmp440 = tmp439 | tmp399
    tmp441 = tmp391 | tmp417
    tmp442 = tmp371 | tmp441
    tmp443 = tmp442 == 0
    tmp444 = tmp8 & tmp443
    tmp445 = tl.full([1], 7.0, tl.float64)
    tmp446 = tmp445 <= tmp3
    tmp447 = tmp444 & tmp446
    tmp448 = tmp420 == 0
    tmp449 = tmp447 & tmp448
    tmp450 = tmp449 & tmp440
    tmp452 = tmp451 & tmp29
    tmp454 = tmp452 & tmp453
    tmp455 = tmp454 == 0
    tmp456 = tmp450 & tmp455
    tmp458 = tmp457 == 0
    tmp460 = tmp459 == 0
    tmp461 = tmp458 | tmp460
    tmp462 = tmp456 & tmp461
    tmp463 = tmp461 == 0
    tmp464 = tmp456 & tmp463
    tmp465 = tmp440 == 0
    tmp466 = tmp465 | tmp454
    tmp467 = tmp449 & tmp466
    tmp468 = tmp447 & tmp420
    tmp469 = tmp458 == 0
    tmp470 = tmp468 & tmp469
    tmp471 = tmp470 == 0
    tmp472 = tmp420 & tmp471
    tmp473 = tmp467 & tmp454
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
    tmp488 = tmp467 & tmp487
    tmp489 = tmp488 == 0
    tmp490 = tmp473 & tmp489
    tmp491 = tmp472 | tmp490
    tmp493 = tmp492 == 0
    tmp494 = tmp493.to(tl.int64)
    tmp495 = (tmp494 != 0)
    tmp497 = tmp496 == 0
    tmp498 = tmp497.to(tl.int64)
    tmp499 = (tmp498 != 0)
    tmp500 = tmp495 | tmp499
    tmp502 = tmp501 == 0
    tmp503 = tmp502.to(tl.int64)
    tmp504 = (tmp503 != 0)
    tmp505 = tmp500 | tmp504
    tmp506 = tmp505 == 0
    tmp507 = tmp464 & tmp506
    tmp508 = tmp467 | tmp507
    tmp509 = tmp508 == 0
    tmp510 = tmp440 & tmp509
    tmp511 = tmp510 | tmp470
    tmp512 = tmp462 | tmp488
    tmp513 = tmp442 | tmp512
    tmp514 = tmp513 == 0
    tmp515 = tmp8 & tmp514
    tmp516 = tl.full([1], 8.0, tl.float64)
    tmp517 = tmp516 <= tmp3
    tmp518 = tmp515 & tmp517
    tmp519 = tmp491 == 0
    tmp520 = tmp518 & tmp519
    tmp521 = tmp520 & tmp511
    tmp523 = tmp522 & tmp29
    tmp525 = tmp523 & tmp524
    tmp526 = tmp525 == 0
    tmp527 = tmp521 & tmp526
    tmp529 = tmp528 == 0
    tmp531 = tmp530 == 0
    tmp532 = tmp529 | tmp531
    tmp533 = tmp527 & tmp532
    tmp534 = tmp532 == 0
    tmp535 = tmp527 & tmp534
    tmp536 = tmp511 == 0
    tmp537 = tmp536 | tmp525
    tmp538 = tmp520 & tmp537
    tmp539 = tmp518 & tmp491
    tmp540 = tmp529 == 0
    tmp541 = tmp539 & tmp540
    tmp542 = tmp541 == 0
    tmp543 = tmp491 & tmp542
    tmp544 = tmp538 & tmp525
    tmp546 = tmp545 == 0
    tmp547 = tmp546.to(tl.int64)
    tmp548 = (tmp547 != 0)
    tmp550 = tmp549 == 0
    tmp551 = tmp550.to(tl.int64)
    tmp552 = (tmp551 != 0)
    tmp553 = tmp548 | tmp552
    tmp555 = tmp554 == 0
    tmp556 = tmp555.to(tl.int64)
    tmp557 = (tmp556 != 0)
    tmp558 = tmp553 | tmp557
    tmp559 = tmp538 & tmp558
    tmp560 = tmp559 == 0
    tmp561 = tmp544 & tmp560
    tmp562 = tmp543 | tmp561
    tmp564 = tmp563 == 0
    tmp565 = tmp564.to(tl.int64)
    tmp566 = (tmp565 != 0)
    tmp568 = tmp567 == 0
    tmp569 = tmp568.to(tl.int64)
    tmp570 = (tmp569 != 0)
    tmp571 = tmp566 | tmp570
    tmp573 = tmp572 == 0
    tmp574 = tmp573.to(tl.int64)
    tmp575 = (tmp574 != 0)
    tmp576 = tmp571 | tmp575
    tmp577 = tmp576 == 0
    tmp578 = tmp535 & tmp577
    tmp579 = tmp538 | tmp578
    tmp580 = tmp579 == 0
    tmp581 = tmp511 & tmp580
    tmp582 = tmp581 | tmp541
    tmp583 = tmp533 | tmp559
    tmp584 = tmp513 | tmp583
    tmp585 = tmp584 == 0
    tmp586 = tmp8 & tmp585
    tmp587 = tl.full([1], 9.0, tl.float64)
    tmp588 = tmp587 <= tmp3
    tmp589 = tmp586 & tmp588
    tl.store(out_ptr0 + (x0), tmp6, xmask)
    tl.store(out_ptr31 + (x0), tmp562, xmask)
    tl.store(in_out_ptr8 + (x0), tmp582, xmask)
    tl.store(in_out_ptr0 + (x0), tmp584, xmask)
    tl.store(out_ptr32 + (x0), tmp589, xmask)
