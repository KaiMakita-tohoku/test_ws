
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 55, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 4096, 'r0_': 1048576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_amax_amin_any_bitwise_and_bitwise_not_bitwise_or_div_eq_ge_hypot_le_lt_mul_mv_ne_permute_rsub_slice_sub_sum_unbind_view_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2048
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
    tmp32 = tl.load(in_ptr2 + (0))
    tmp33 = tl.broadcast_to(tmp32, [1, 1])
    tmp34 = tl.load(in_ptr3 + (0))
    tmp35 = tl.broadcast_to(tmp34, [1, 1])
    tmp36 = tl.load(in_ptr4 + (3 + 6*x0), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr2 + (1))
    tmp48 = tl.broadcast_to(tmp47, [1, 1])
    tmp49 = tl.load(in_ptr3 + (1))
    tmp50 = tl.broadcast_to(tmp49, [1, 1])
    tmp51 = tl.load(in_ptr4 + (4 + 6*x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr2 + (2))
    tmp63 = tl.broadcast_to(tmp62, [1, 1])
    tmp64 = tl.load(in_ptr3 + (2))
    tmp65 = tl.broadcast_to(tmp64, [1, 1])
    tmp66 = tl.load(in_ptr4 + (5 + 6*x0), xmask, eviction_policy='evict_last')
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
    tmp129 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp133 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr8 + (2*x0), xmask, eviction_policy='evict_last')
    tmp149 = tl.load(in_ptr8 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp157 = tl.load(in_ptr9 + (5*x0), xmask, eviction_policy='evict_last')
    tmp158 = tl.load(in_ptr10 + (0))
    tmp159 = tl.broadcast_to(tmp158, [1, 1])
    tmp166 = tl.load(in_ptr9 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp167 = tl.load(in_ptr10 + (1))
    tmp168 = tl.broadcast_to(tmp167, [1, 1])
    tmp175 = tl.load(in_ptr9 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp176 = tl.load(in_ptr10 + (2))
    tmp177 = tl.broadcast_to(tmp176, [1, 1])
    tmp184 = tl.load(in_ptr9 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp185 = tl.load(in_ptr10 + (3))
    tmp186 = tl.broadcast_to(tmp185, [1, 1])
    tmp193 = tl.load(in_ptr9 + (4 + 5*x0), xmask, eviction_policy='evict_last')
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
    tmp241 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp242 = tl.load(in_ptr13 + (0))
    tmp243 = tl.broadcast_to(tmp242, [1, 1])
    tmp245 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp246 = tl.load(in_ptr13 + (1))
    tmp247 = tl.broadcast_to(tmp246, [1, 1])
    tmp250 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp251 = tl.load(in_ptr13 + (2))
    tmp252 = tl.broadcast_to(tmp251, [1, 1])
    tmp262 = tl.load(in_ptr14 + (6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr14 + (1 + 6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp267 = tl.load(in_ptr14 + (2 + 6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr14 + (3 + 6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr14 + (4 + 6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr14 + (5 + 6*x0), xmask, eviction_policy='evict_last').to(tl.int1)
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
    tl.store(in_out_ptr0 + (x0), tmp283, xmask)
