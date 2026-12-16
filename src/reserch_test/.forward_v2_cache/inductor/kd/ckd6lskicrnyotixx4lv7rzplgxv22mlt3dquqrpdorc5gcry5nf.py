
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i64', 'in_ptr12': '*fp64', 'in_ptr13': '*i64', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'out_ptr24': '*i1', 'out_ptr25': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17', 'mutated_arg_names': ['in_out_ptr1', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 87, 'num_store': 6, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 53248}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17(in_out_ptr1, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr2, out_ptr3, out_ptr24, out_ptr25, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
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
    tmp24 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp26 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp64 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp66 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr11 + (1))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp74 = tl.load(in_ptr12 + (x0), xmask)
    tmp80 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp83 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp86 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp90 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp100 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp116 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp120 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp125 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp138 = tl.load(in_ptr11 + (2))
    tmp139 = tl.broadcast_to(tmp138, [XBLOCK])
    tmp146 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp149 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp156 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp164 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp186 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp191 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp204 = tl.load(in_ptr11 + (3))
    tmp205 = tl.broadcast_to(tmp204, [XBLOCK])
    tmp212 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp215 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp218 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp222 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp230 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp232 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp248 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp252 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp257 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr11 + (4))
    tmp271 = tl.broadcast_to(tmp270, [XBLOCK])
    tmp278 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp281 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp284 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp296 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp298 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp314 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp318 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp323 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp336 = tl.load(in_ptr11 + (5))
    tmp337 = tl.broadcast_to(tmp336, [XBLOCK])
    tmp344 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp347 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp350 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp362 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp364 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp380 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp384 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp389 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp402 = tl.load(in_ptr11 + (6))
    tmp403 = tl.broadcast_to(tmp402, [XBLOCK])
    tmp410 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp413 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp416 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp420 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp428 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp430 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp446 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp450 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp455 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr11 + (7))
    tmp469 = tl.broadcast_to(tmp468, [XBLOCK])
    tmp476 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp479 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp482 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp486 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp494 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp496 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp512 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp516 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp521 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp534 = tl.load(in_ptr13 + (0))
    tmp535 = tl.broadcast_to(tmp534, [XBLOCK])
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
    tmp21 = tmp3 & tmp4
    tmp22 = tmp6 == 0
    tmp23 = tmp21 & tmp22
    tmp25 = tmp24 == 0
    tmp27 = tmp25 | tmp26
    tmp28 = tmp23 & tmp27
    tmp29 = tmp28 | tmp20
    tmp30 = tl.full([1], False, tl.int1)
    tmp31 = tmp30 | tmp29
    tmp32 = tmp0 & tmp1
    tmp33 = tmp25 == 0
    tmp34 = tmp32 & tmp33
    tmp35 = tmp34 == 0
    tmp36 = tmp1 & tmp35
    tmp37 = tmp8 & tmp6
    tmp38 = tmp20 == 0
    tmp39 = tmp37 & tmp38
    tmp40 = tmp36 | tmp39
    tmp41 = tmp27 == 0
    tmp42 = tmp23 & tmp41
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
    tmp73 = tmp72.to(tl.float64)
    tmp75 = tmp73 <= tmp74
    tmp76 = tmp70 & tmp75
    tmp77 = tmp40 == 0
    tmp78 = tmp76 & tmp77
    tmp79 = tmp62 == 0
    tmp81 = tmp79 | tmp80
    tmp82 = tmp78 & tmp81
    tmp84 = tmp83.to(tl.int64)
    tmp85 = (tmp84 != 0)
    tmp87 = tmp86.to(tl.int64)
    tmp88 = (tmp87 != 0)
    tmp89 = tmp85 | tmp88
    tmp91 = tmp90.to(tl.int64)
    tmp92 = (tmp91 != 0)
    tmp93 = tmp89 | tmp92
    tmp94 = tmp82 & tmp93
    tmp95 = tmp78 & tmp62
    tmp96 = tmp80 == 0
    tmp97 = tmp95 & tmp96
    tmp99 = tmp98 == 0
    tmp101 = tmp99 | tmp100
    tmp102 = tmp97 & tmp101
    tmp103 = tmp102 | tmp94
    tmp104 = tmp31 | tmp103
    tmp105 = tmp76 & tmp40
    tmp106 = tmp99 == 0
    tmp107 = tmp105 & tmp106
    tmp108 = tmp107 == 0
    tmp109 = tmp40 & tmp108
    tmp110 = tmp82 & tmp80
    tmp111 = tmp94 == 0
    tmp112 = tmp110 & tmp111
    tmp113 = tmp109 | tmp112
    tmp114 = tmp101 == 0
    tmp115 = tmp97 & tmp114
    tmp117 = tmp116 == 0
    tmp118 = tmp117.to(tl.int64)
    tmp119 = (tmp118 != 0)
    tmp121 = tmp120 == 0
    tmp122 = tmp121.to(tl.int64)
    tmp123 = (tmp122 != 0)
    tmp124 = tmp119 | tmp123
    tmp126 = tmp125 == 0
    tmp127 = tmp126.to(tl.int64)
    tmp128 = (tmp127 != 0)
    tmp129 = tmp124 | tmp128
    tmp130 = tmp129 == 0
    tmp131 = tmp115 & tmp130
    tmp132 = tmp82 | tmp131
    tmp133 = tmp132 == 0
    tmp134 = tmp62 & tmp133
    tmp135 = tmp134 | tmp107
    tmp136 = tmp104 == 0
    tmp137 = tmp68 & tmp136
    tmp140 = tmp139.to(tl.float64)
    tmp141 = tmp140 <= tmp74
    tmp142 = tmp137 & tmp141
    tmp143 = tmp113 == 0
    tmp144 = tmp142 & tmp143
    tmp145 = tmp135 == 0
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
    tmp161 = tmp144 & tmp135
    tmp162 = tmp146 == 0
    tmp163 = tmp161 & tmp162
    tmp165 = tmp164 == 0
    tmp167 = tmp165 | tmp166
    tmp168 = tmp163 & tmp167
    tmp169 = tmp168 | tmp160
    tmp170 = tmp104 | tmp169
    tmp171 = tmp142 & tmp113
    tmp172 = tmp165 == 0
    tmp173 = tmp171 & tmp172
    tmp174 = tmp173 == 0
    tmp175 = tmp113 & tmp174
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
    tmp200 = tmp135 & tmp199
    tmp201 = tmp200 | tmp173
    tmp202 = tmp170 == 0
    tmp203 = tmp68 & tmp202
    tmp206 = tmp205.to(tl.float64)
    tmp207 = tmp206 <= tmp74
    tmp208 = tmp203 & tmp207
    tmp209 = tmp179 == 0
    tmp210 = tmp208 & tmp209
    tmp211 = tmp201 == 0
    tmp213 = tmp211 | tmp212
    tmp214 = tmp210 & tmp213
    tmp216 = tmp215.to(tl.int64)
    tmp217 = (tmp216 != 0)
    tmp219 = tmp218.to(tl.int64)
    tmp220 = (tmp219 != 0)
    tmp221 = tmp217 | tmp220
    tmp223 = tmp222.to(tl.int64)
    tmp224 = (tmp223 != 0)
    tmp225 = tmp221 | tmp224
    tmp226 = tmp214 & tmp225
    tmp227 = tmp210 & tmp201
    tmp228 = tmp212 == 0
    tmp229 = tmp227 & tmp228
    tmp231 = tmp230 == 0
    tmp233 = tmp231 | tmp232
    tmp234 = tmp229 & tmp233
    tmp235 = tmp234 | tmp226
    tmp236 = tmp170 | tmp235
    tmp237 = tmp208 & tmp179
    tmp238 = tmp231 == 0
    tmp239 = tmp237 & tmp238
    tmp240 = tmp239 == 0
    tmp241 = tmp179 & tmp240
    tmp242 = tmp214 & tmp212
    tmp243 = tmp226 == 0
    tmp244 = tmp242 & tmp243
    tmp245 = tmp241 | tmp244
    tmp246 = tmp233 == 0
    tmp247 = tmp229 & tmp246
    tmp249 = tmp248 == 0
    tmp250 = tmp249.to(tl.int64)
    tmp251 = (tmp250 != 0)
    tmp253 = tmp252 == 0
    tmp254 = tmp253.to(tl.int64)
    tmp255 = (tmp254 != 0)
    tmp256 = tmp251 | tmp255
    tmp258 = tmp257 == 0
    tmp259 = tmp258.to(tl.int64)
    tmp260 = (tmp259 != 0)
    tmp261 = tmp256 | tmp260
    tmp262 = tmp261 == 0
    tmp263 = tmp247 & tmp262
    tmp264 = tmp214 | tmp263
    tmp265 = tmp264 == 0
    tmp266 = tmp201 & tmp265
    tmp267 = tmp266 | tmp239
    tmp268 = tmp236 == 0
    tmp269 = tmp68 & tmp268
    tmp272 = tmp271.to(tl.float64)
    tmp273 = tmp272 <= tmp74
    tmp274 = tmp269 & tmp273
    tmp275 = tmp245 == 0
    tmp276 = tmp274 & tmp275
    tmp277 = tmp267 == 0
    tmp279 = tmp277 | tmp278
    tmp280 = tmp276 & tmp279
    tmp282 = tmp281.to(tl.int64)
    tmp283 = (tmp282 != 0)
    tmp285 = tmp284.to(tl.int64)
    tmp286 = (tmp285 != 0)
    tmp287 = tmp283 | tmp286
    tmp289 = tmp288.to(tl.int64)
    tmp290 = (tmp289 != 0)
    tmp291 = tmp287 | tmp290
    tmp292 = tmp280 & tmp291
    tmp293 = tmp276 & tmp267
    tmp294 = tmp278 == 0
    tmp295 = tmp293 & tmp294
    tmp297 = tmp296 == 0
    tmp299 = tmp297 | tmp298
    tmp300 = tmp295 & tmp299
    tmp301 = tmp300 | tmp292
    tmp302 = tmp236 | tmp301
    tmp303 = tmp274 & tmp245
    tmp304 = tmp297 == 0
    tmp305 = tmp303 & tmp304
    tmp306 = tmp305 == 0
    tmp307 = tmp245 & tmp306
    tmp308 = tmp280 & tmp278
    tmp309 = tmp292 == 0
    tmp310 = tmp308 & tmp309
    tmp311 = tmp307 | tmp310
    tmp312 = tmp299 == 0
    tmp313 = tmp295 & tmp312
    tmp315 = tmp314 == 0
    tmp316 = tmp315.to(tl.int64)
    tmp317 = (tmp316 != 0)
    tmp319 = tmp318 == 0
    tmp320 = tmp319.to(tl.int64)
    tmp321 = (tmp320 != 0)
    tmp322 = tmp317 | tmp321
    tmp324 = tmp323 == 0
    tmp325 = tmp324.to(tl.int64)
    tmp326 = (tmp325 != 0)
    tmp327 = tmp322 | tmp326
    tmp328 = tmp327 == 0
    tmp329 = tmp313 & tmp328
    tmp330 = tmp280 | tmp329
    tmp331 = tmp330 == 0
    tmp332 = tmp267 & tmp331
    tmp333 = tmp332 | tmp305
    tmp334 = tmp302 == 0
    tmp335 = tmp68 & tmp334
    tmp338 = tmp337.to(tl.float64)
    tmp339 = tmp338 <= tmp74
    tmp340 = tmp335 & tmp339
    tmp341 = tmp311 == 0
    tmp342 = tmp340 & tmp341
    tmp343 = tmp333 == 0
    tmp345 = tmp343 | tmp344
    tmp346 = tmp342 & tmp345
    tmp348 = tmp347.to(tl.int64)
    tmp349 = (tmp348 != 0)
    tmp351 = tmp350.to(tl.int64)
    tmp352 = (tmp351 != 0)
    tmp353 = tmp349 | tmp352
    tmp355 = tmp354.to(tl.int64)
    tmp356 = (tmp355 != 0)
    tmp357 = tmp353 | tmp356
    tmp358 = tmp346 & tmp357
    tmp359 = tmp342 & tmp333
    tmp360 = tmp344 == 0
    tmp361 = tmp359 & tmp360
    tmp363 = tmp362 == 0
    tmp365 = tmp363 | tmp364
    tmp366 = tmp361 & tmp365
    tmp367 = tmp366 | tmp358
    tmp368 = tmp302 | tmp367
    tmp369 = tmp340 & tmp311
    tmp370 = tmp363 == 0
    tmp371 = tmp369 & tmp370
    tmp372 = tmp371 == 0
    tmp373 = tmp311 & tmp372
    tmp374 = tmp346 & tmp344
    tmp375 = tmp358 == 0
    tmp376 = tmp374 & tmp375
    tmp377 = tmp373 | tmp376
    tmp378 = tmp365 == 0
    tmp379 = tmp361 & tmp378
    tmp381 = tmp380 == 0
    tmp382 = tmp381.to(tl.int64)
    tmp383 = (tmp382 != 0)
    tmp385 = tmp384 == 0
    tmp386 = tmp385.to(tl.int64)
    tmp387 = (tmp386 != 0)
    tmp388 = tmp383 | tmp387
    tmp390 = tmp389 == 0
    tmp391 = tmp390.to(tl.int64)
    tmp392 = (tmp391 != 0)
    tmp393 = tmp388 | tmp392
    tmp394 = tmp393 == 0
    tmp395 = tmp379 & tmp394
    tmp396 = tmp346 | tmp395
    tmp397 = tmp396 == 0
    tmp398 = tmp333 & tmp397
    tmp399 = tmp398 | tmp371
    tmp400 = tmp368 == 0
    tmp401 = tmp68 & tmp400
    tmp404 = tmp403.to(tl.float64)
    tmp405 = tmp404 <= tmp74
    tmp406 = tmp401 & tmp405
    tmp407 = tmp377 == 0
    tmp408 = tmp406 & tmp407
    tmp409 = tmp399 == 0
    tmp411 = tmp409 | tmp410
    tmp412 = tmp408 & tmp411
    tmp414 = tmp413.to(tl.int64)
    tmp415 = (tmp414 != 0)
    tmp417 = tmp416.to(tl.int64)
    tmp418 = (tmp417 != 0)
    tmp419 = tmp415 | tmp418
    tmp421 = tmp420.to(tl.int64)
    tmp422 = (tmp421 != 0)
    tmp423 = tmp419 | tmp422
    tmp424 = tmp412 & tmp423
    tmp425 = tmp408 & tmp399
    tmp426 = tmp410 == 0
    tmp427 = tmp425 & tmp426
    tmp429 = tmp428 == 0
    tmp431 = tmp429 | tmp430
    tmp432 = tmp427 & tmp431
    tmp433 = tmp432 | tmp424
    tmp434 = tmp368 | tmp433
    tmp435 = tmp406 & tmp377
    tmp436 = tmp429 == 0
    tmp437 = tmp435 & tmp436
    tmp438 = tmp437 == 0
    tmp439 = tmp377 & tmp438
    tmp440 = tmp412 & tmp410
    tmp441 = tmp424 == 0
    tmp442 = tmp440 & tmp441
    tmp443 = tmp439 | tmp442
    tmp444 = tmp431 == 0
    tmp445 = tmp427 & tmp444
    tmp447 = tmp446 == 0
    tmp448 = tmp447.to(tl.int64)
    tmp449 = (tmp448 != 0)
    tmp451 = tmp450 == 0
    tmp452 = tmp451.to(tl.int64)
    tmp453 = (tmp452 != 0)
    tmp454 = tmp449 | tmp453
    tmp456 = tmp455 == 0
    tmp457 = tmp456.to(tl.int64)
    tmp458 = (tmp457 != 0)
    tmp459 = tmp454 | tmp458
    tmp460 = tmp459 == 0
    tmp461 = tmp445 & tmp460
    tmp462 = tmp412 | tmp461
    tmp463 = tmp462 == 0
    tmp464 = tmp399 & tmp463
    tmp465 = tmp464 | tmp437
    tmp466 = tmp434 == 0
    tmp467 = tmp68 & tmp466
    tmp470 = tmp469.to(tl.float64)
    tmp471 = tmp470 <= tmp74
    tmp472 = tmp467 & tmp471
    tmp473 = tmp443 == 0
    tmp474 = tmp472 & tmp473
    tmp475 = tmp465 == 0
    tmp477 = tmp475 | tmp476
    tmp478 = tmp474 & tmp477
    tmp480 = tmp479.to(tl.int64)
    tmp481 = (tmp480 != 0)
    tmp483 = tmp482.to(tl.int64)
    tmp484 = (tmp483 != 0)
    tmp485 = tmp481 | tmp484
    tmp487 = tmp486.to(tl.int64)
    tmp488 = (tmp487 != 0)
    tmp489 = tmp485 | tmp488
    tmp490 = tmp478 & tmp489
    tmp491 = tmp474 & tmp465
    tmp492 = tmp476 == 0
    tmp493 = tmp491 & tmp492
    tmp495 = tmp494 == 0
    tmp497 = tmp495 | tmp496
    tmp498 = tmp493 & tmp497
    tmp499 = tmp498 | tmp490
    tmp500 = tmp434 | tmp499
    tmp501 = tmp472 & tmp443
    tmp502 = tmp495 == 0
    tmp503 = tmp501 & tmp502
    tmp504 = tmp503 == 0
    tmp505 = tmp443 & tmp504
    tmp506 = tmp478 & tmp476
    tmp507 = tmp490 == 0
    tmp508 = tmp506 & tmp507
    tmp509 = tmp505 | tmp508
    tmp510 = tmp497 == 0
    tmp511 = tmp493 & tmp510
    tmp513 = tmp512 == 0
    tmp514 = tmp513.to(tl.int64)
    tmp515 = (tmp514 != 0)
    tmp517 = tmp516 == 0
    tmp518 = tmp517.to(tl.int64)
    tmp519 = (tmp518 != 0)
    tmp520 = tmp515 | tmp519
    tmp522 = tmp521 == 0
    tmp523 = tmp522.to(tl.int64)
    tmp524 = (tmp523 != 0)
    tmp525 = tmp520 | tmp524
    tmp526 = tmp525 == 0
    tmp527 = tmp511 & tmp526
    tmp528 = tmp478 | tmp527
    tmp529 = tmp528 == 0
    tmp530 = tmp465 & tmp529
    tmp531 = tmp530 | tmp503
    tmp532 = tmp500 == 0
    tmp533 = tmp68 & tmp532
    tmp536 = tmp535.to(tl.float64)
    tmp537 = tmp536 <= tmp74
    tmp538 = tmp533 & tmp537
    tl.store(out_ptr2 + (x0), tmp68, xmask)
    tl.store(out_ptr3 + (x0), tmp68, xmask)
    tl.store(in_out_ptr1 + (x0), tmp500, xmask)
    tl.store(out_ptr24 + (x0), tmp509, xmask)
    tl.store(in_out_ptr8 + (x0), tmp531, xmask)
    tl.store(out_ptr25 + (x0), tmp538, xmask)
