
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*i1', 'in_ptr21': '*i64', 'in_ptr22': '*i64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'in_ptr25': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*i1', 'out_ptr10': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_ptr20', 'out_ptr1', 'out_ptr10'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 64, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 264}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, in_ptr25, out_ptr0, out_ptr1, out_ptr6, out_ptr7, out_ptr8, out_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4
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
    tmp124 = tl.load(in_ptr7 + (x0), xmask).to(tl.int1)
    tmp125 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp127 = tl.load(in_ptr9 + (x0), xmask)
    tmp128 = tl.load(in_ptr10 + (x0), xmask)
    tmp130 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp131 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp143 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp145 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp154 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp155 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp156 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp165 = tl.load(in_ptr14 + (x0), xmask)
    tmp166 = tl.load(in_ptr15 + (5*x0), xmask, eviction_policy='evict_last')
    tmp167 = tl.load(in_ptr16 + (0))
    tmp168 = tl.broadcast_to(tmp167, [XBLOCK])
    tmp174 = tl.load(in_ptr15 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp175 = tl.load(in_ptr16 + (1))
    tmp176 = tl.broadcast_to(tmp175, [XBLOCK])
    tmp183 = tl.load(in_ptr15 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp184 = tl.load(in_ptr16 + (2))
    tmp185 = tl.broadcast_to(tmp184, [XBLOCK])
    tmp192 = tl.load(in_ptr15 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp193 = tl.load(in_ptr16 + (3))
    tmp194 = tl.broadcast_to(tmp193, [XBLOCK])
    tmp201 = tl.load(in_ptr15 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp202 = tl.load(in_ptr16 + (4))
    tmp203 = tl.broadcast_to(tmp202, [XBLOCK])
    tmp210 = tl.load(in_ptr17 + (0))
    tmp211 = tl.broadcast_to(tmp210, [XBLOCK])
    tmp217 = tl.load(in_ptr17 + (1))
    tmp218 = tl.broadcast_to(tmp217, [XBLOCK])
    tmp225 = tl.load(in_ptr17 + (2))
    tmp226 = tl.broadcast_to(tmp225, [XBLOCK])
    tmp233 = tl.load(in_ptr17 + (3))
    tmp234 = tl.broadcast_to(tmp233, [XBLOCK])
    tmp241 = tl.load(in_ptr17 + (4))
    tmp242 = tl.broadcast_to(tmp241, [XBLOCK])
    tmp249 = tl.load(in_ptr18 + (5*x0), xmask, eviction_policy='evict_last')
    tmp258 = tl.load(in_ptr18 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp267 = tl.load(in_ptr18 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp276 = tl.load(in_ptr18 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp285 = tl.load(in_ptr18 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp294 = tl.load(in_ptr19 + (5*x0), xmask, eviction_policy='evict_last')
    tmp303 = tl.load(in_ptr19 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp312 = tl.load(in_ptr19 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp321 = tl.load(in_ptr19 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp330 = tl.load(in_ptr19 + (4 + 5*x0), xmask, eviction_policy='evict_last')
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
    tmp126 = tmp124 & tmp125
    tmp129 = tl.where(tmp126, tmp127, tmp128)
    tmp133 = tmp131 - tmp132
    tmp134 = tl.full([1], 1e-12, tl.float64)
    tmp135 = tl.maximum(tmp127, tmp134, tl.PropagateNan.ALL)
    tmp136 = (tmp133 / tmp135)
    tmp137 = tmp130 - tmp136
    tmp138 = tl_math.abs(tmp137)
    tmp139 = tl.full([1], 1e-09, tl.float64)
    tmp140 = tmp138 > tmp139
    tmp141 = tmp140.to(tl.int64)
    tmp142 = (tmp141 != 0)
    tmp146 = tmp144 - tmp145
    tmp147 = (tmp146 / tmp135)
    tmp148 = tmp143 - tmp147
    tmp149 = tl_math.abs(tmp148)
    tmp150 = tmp149 > tmp139
    tmp151 = tmp150.to(tl.int64)
    tmp152 = (tmp151 != 0)
    tmp153 = tmp142 | tmp152
    tmp157 = tmp155 - tmp156
    tmp158 = (tmp157 / tmp135)
    tmp159 = tmp154 - tmp158
    tmp160 = tl_math.abs(tmp159)
    tmp161 = tmp160 > tmp139
    tmp162 = tmp161.to(tl.int64)
    tmp163 = (tmp162 != 0)
    tmp164 = tmp153 | tmp163
    tmp169 = tmp168 - tmp139
    tmp170 = tmp166 >= tmp169
    tmp171 = tmp170 == 0
    tmp172 = tmp171.to(tl.int64)
    tmp173 = (tmp172 != 0)
    tmp177 = tmp176 - tmp139
    tmp178 = tmp174 >= tmp177
    tmp179 = tmp178 == 0
    tmp180 = tmp179.to(tl.int64)
    tmp181 = (tmp180 != 0)
    tmp182 = tmp173 | tmp181
    tmp186 = tmp185 - tmp139
    tmp187 = tmp183 >= tmp186
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp182 | tmp190
    tmp195 = tmp194 - tmp139
    tmp196 = tmp192 >= tmp195
    tmp197 = tmp196 == 0
    tmp198 = tmp197.to(tl.int64)
    tmp199 = (tmp198 != 0)
    tmp200 = tmp191 | tmp199
    tmp204 = tmp203 - tmp139
    tmp205 = tmp201 >= tmp204
    tmp206 = tmp205 == 0
    tmp207 = tmp206.to(tl.int64)
    tmp208 = (tmp207 != 0)
    tmp209 = tmp200 | tmp208
    tmp212 = tmp211 + tmp139
    tmp213 = tmp166 <= tmp212
    tmp214 = tmp213 == 0
    tmp215 = tmp214.to(tl.int64)
    tmp216 = (tmp215 != 0)
    tmp219 = tmp218 + tmp139
    tmp220 = tmp174 <= tmp219
    tmp221 = tmp220 == 0
    tmp222 = tmp221.to(tl.int64)
    tmp223 = (tmp222 != 0)
    tmp224 = tmp216 | tmp223
    tmp227 = tmp226 + tmp139
    tmp228 = tmp183 <= tmp227
    tmp229 = tmp228 == 0
    tmp230 = tmp229.to(tl.int64)
    tmp231 = (tmp230 != 0)
    tmp232 = tmp224 | tmp231
    tmp235 = tmp234 + tmp139
    tmp236 = tmp192 <= tmp235
    tmp237 = tmp236 == 0
    tmp238 = tmp237.to(tl.int64)
    tmp239 = (tmp238 != 0)
    tmp240 = tmp232 | tmp239
    tmp243 = tmp242 + tmp139
    tmp244 = tmp201 <= tmp243
    tmp245 = tmp244 == 0
    tmp246 = tmp245.to(tl.int64)
    tmp247 = (tmp246 != 0)
    tmp248 = tmp240 | tmp247
    tmp250 = tmp166 - tmp249
    tmp251 = (tmp250 / tmp165)
    tmp252 = tl_math.abs(tmp251)
    tmp253 = tl.full([1], 2.000000001, tl.float64)
    tmp254 = tmp252 <= tmp253
    tmp255 = tmp254 == 0
    tmp256 = tmp255.to(tl.int64)
    tmp257 = (tmp256 != 0)
    tmp259 = tmp174 - tmp258
    tmp260 = (tmp259 / tmp165)
    tmp261 = tl_math.abs(tmp260)
    tmp262 = tmp261 <= tmp253
    tmp263 = tmp262 == 0
    tmp264 = tmp263.to(tl.int64)
    tmp265 = (tmp264 != 0)
    tmp266 = tmp257 | tmp265
    tmp268 = tmp183 - tmp267
    tmp269 = (tmp268 / tmp165)
    tmp270 = tl_math.abs(tmp269)
    tmp271 = tmp270 <= tmp253
    tmp272 = tmp271 == 0
    tmp273 = tmp272.to(tl.int64)
    tmp274 = (tmp273 != 0)
    tmp275 = tmp266 | tmp274
    tmp277 = tmp192 - tmp276
    tmp278 = (tmp277 / tmp165)
    tmp279 = tl_math.abs(tmp278)
    tmp280 = tmp279 <= tmp253
    tmp281 = tmp280 == 0
    tmp282 = tmp281.to(tl.int64)
    tmp283 = (tmp282 != 0)
    tmp284 = tmp275 | tmp283
    tmp286 = tmp201 - tmp285
    tmp287 = (tmp286 / tmp165)
    tmp288 = tl_math.abs(tmp287)
    tmp289 = tmp288 <= tmp253
    tmp290 = tmp289 == 0
    tmp291 = tmp290.to(tl.int64)
    tmp292 = (tmp291 != 0)
    tmp293 = tmp284 | tmp292
    tmp295 = tmp251 - tmp294
    tmp296 = (tmp295 / tmp165)
    tmp297 = tl_math.abs(tmp296)
    tmp298 = tl.full([1], 4.00000001, tl.float64)
    tmp299 = tmp297 <= tmp298
    tmp300 = tmp299 == 0
    tmp301 = tmp300.to(tl.int64)
    tmp302 = (tmp301 != 0)
    tmp304 = tmp260 - tmp303
    tmp305 = (tmp304 / tmp165)
    tmp306 = tl_math.abs(tmp305)
    tmp307 = tmp306 <= tmp298
    tmp308 = tmp307 == 0
    tmp309 = tmp308.to(tl.int64)
    tmp310 = (tmp309 != 0)
    tmp311 = tmp302 | tmp310
    tmp313 = tmp269 - tmp312
    tmp314 = (tmp313 / tmp165)
    tmp315 = tl_math.abs(tmp314)
    tmp316 = tmp315 <= tmp298
    tmp317 = tmp316 == 0
    tmp318 = tmp317.to(tl.int64)
    tmp319 = (tmp318 != 0)
    tmp320 = tmp311 | tmp319
    tmp322 = tmp278 - tmp321
    tmp323 = (tmp322 / tmp165)
    tmp324 = tl_math.abs(tmp323)
    tmp325 = tmp324 <= tmp298
    tmp326 = tmp325 == 0
    tmp327 = tmp326.to(tl.int64)
    tmp328 = (tmp327 != 0)
    tmp329 = tmp320 | tmp328
    tmp331 = tmp287 - tmp330
    tmp332 = (tmp331 / tmp165)
    tmp333 = tl_math.abs(tmp332)
    tmp334 = tmp333 <= tmp298
    tmp335 = tmp334 == 0
    tmp336 = tmp335.to(tl.int64)
    tmp337 = (tmp336 != 0)
    tmp338 = tmp329 | tmp337
    tmp339 = tmp126 == 0
    tmp340 = tmp124 & tmp339
    tmp342 = tmp340 & tmp341
    tmp343 = tmp209 == 0
    tmp344 = tmp123 & tmp343
    tmp345 = tmp248 == 0
    tmp346 = tmp344 & tmp345
    tmp347 = tmp342 & tmp346
    tmp348 = tmp293 == 0
    tmp349 = tmp347 & tmp348
    tmp350 = tmp338 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = (tl.full([XBLOCK], 4, tl.int32)).to(tl.int32)
    tmp354 = tmp352 + tmp353
    tmp355 = tmp352 < 0
    tmp356 = tl.where(tmp355, tmp354, tmp352)
    tl.device_assert(((0 <= tmp356) & (tmp356 < 4)) | ~(xmask), "index out of bounds: 0 <= tmp356 < 4")
    tmp359 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp360 = tmp358 + tmp359
    tmp361 = tmp358 < 0
    tmp362 = tl.where(tmp361, tmp360, tmp358)
    tl.device_assert(((0 <= tmp362) & (tmp362 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp362 < 9")
    tmp364 = tl.load(in_ptr23 + (tmp362 + 9*tmp356), xmask, eviction_policy='evict_last')
    tmp365 = tl.full([1], 2.0, tl.float64)
    tmp366 = tmp364 * tmp365
    tmp367 = tl.load(in_ptr9 + (tmp356), xmask, eviction_policy='evict_last')
    tmp368 = tl.maximum(tmp367, tmp134, tl.PropagateNan.ALL)
    tmp369 = tl.full([1], 4.0, tl.float64)
    tmp370 = tmp368 * tmp369
    tmp371 = (tmp366 / tmp370)
    tmp372 = libdevice.ceil(tmp371)
    tmp373 = tl.maximum(tmp372, tmp91, tl.PropagateNan.ALL)
    tmp374 = tl.full([1], 51.0, tl.float64)
    tmp375 = tl.minimum(tmp373, tmp374, tl.PropagateNan.ALL)
    tmp377 = tl.where(tmp126, tmp375, tmp376)
    tmp379 = tmp378 + tmp91
    tmp380 = tl.minimum(tmp379, tmp376, tl.PropagateNan.ALL)
    tmp381 = tl.where(tmp351, tmp380, tmp378)
    tmp382 = tl.full([1], 0.0, tl.float64)
    tmp383 = tl.where(tmp126, tmp382, tmp381)
    tmp384 = tl.full([1], 0, tl.int64)
    tmp385 = tmp358 != tmp384
    tmp386 = tmp164 | tmp385
    tmp387 = tmp126 & tmp386
    tmp388 = tmp387 | tmp351
    tmp389 = tmp126 | tmp351
    tmp390 = tmp389 == 0
    tmp391 = tmp124 & tmp390
    tmp392 = tmp341 | tmp126
    tl.store(out_ptr0 + (x0), tmp129, xmask)
    tl.store(out_ptr1 + (x0), tmp165, xmask)
    tl.store(in_out_ptr0 + (x0), tmp351, xmask)
    tl.store(out_ptr6 + (x0), tmp377, xmask)
    tl.store(out_ptr7 + (x0), tmp383, xmask)
    tl.store(in_out_ptr1 + (x0), tmp388, xmask)
    tl.store(out_ptr8 + (x0), tmp391, xmask)
    tl.store(out_ptr10 + (x0), tmp392, xmask)
