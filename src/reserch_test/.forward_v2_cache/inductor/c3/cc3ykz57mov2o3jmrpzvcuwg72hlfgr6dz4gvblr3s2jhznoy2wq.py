
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*i1', 'in_ptr14': '*i1', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*i1', 'in_ptr20': '*i64', 'in_ptr21': '*i64', 'in_ptr22': '*fp64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*i1', 'out_ptr9': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_unsqueeze_view_where_23', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_ptr19', 'out_ptr9'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 63, 'num_store': 7, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 110592}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_sub_sum_unbind_unsqueeze_view_where_23(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr9, xnumel, XBLOCK : tl.constexpr):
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
    tmp208 = tl.load(in_ptr10 + (5*x0), xmask, eviction_policy='evict_last')
    tmp210 = tl.load(in_ptr11 + (x0), xmask)
    tmp220 = tl.load(in_ptr10 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp229 = tl.load(in_ptr10 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp238 = tl.load(in_ptr10 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp247 = tl.load(in_ptr10 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp256 = tl.load(in_ptr12 + (5*x0), xmask, eviction_policy='evict_last')
    tmp265 = tl.load(in_ptr12 + (1 + 5*x0), xmask, eviction_policy='evict_last')
    tmp274 = tl.load(in_ptr12 + (2 + 5*x0), xmask, eviction_policy='evict_last')
    tmp283 = tl.load(in_ptr12 + (3 + 5*x0), xmask, eviction_policy='evict_last')
    tmp292 = tl.load(in_ptr12 + (4 + 5*x0), xmask, eviction_policy='evict_last')
    tmp301 = tl.load(in_ptr13 + (x0), xmask).to(tl.int1)
    tmp302 = tl.load(in_ptr14 + (x0), xmask).to(tl.int1)
    tmp304 = tl.load(in_ptr15 + (x0), xmask)
    tmp306 = tl.load(in_ptr16 + (3*x0), xmask, eviction_policy='evict_last')
    tmp307 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp308 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp316 = tl.load(in_ptr16 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp317 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp318 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp327 = tl.load(in_ptr16 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp328 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp329 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp340 = tl.load(in_ptr19 + (x0), xmask).to(tl.int1)
    tmp351 = tl.load(in_ptr20 + (x0), xmask)
    tmp357 = tl.load(in_ptr21 + (x0), xmask)
    tmp377 = tl.load(in_ptr23 + (x0), xmask)
    tmp379 = tl.load(in_ptr24 + (x0), xmask)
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
    tmp215 = tl.full([1], 2.000000001, tl.float64)
    tmp216 = tmp214 <= tmp215
    tmp217 = tmp216 == 0
    tmp218 = tmp217.to(tl.int64)
    tmp219 = (tmp218 != 0)
    tmp221 = tmp133 - tmp220
    tmp222 = (tmp221 / tmp212)
    tmp223 = tl_math.abs(tmp222)
    tmp224 = tmp223 <= tmp215
    tmp225 = tmp224 == 0
    tmp226 = tmp225.to(tl.int64)
    tmp227 = (tmp226 != 0)
    tmp228 = tmp219 | tmp227
    tmp230 = tmp142 - tmp229
    tmp231 = (tmp230 / tmp212)
    tmp232 = tl_math.abs(tmp231)
    tmp233 = tmp232 <= tmp215
    tmp234 = tmp233 == 0
    tmp235 = tmp234.to(tl.int64)
    tmp236 = (tmp235 != 0)
    tmp237 = tmp228 | tmp236
    tmp239 = tmp151 - tmp238
    tmp240 = (tmp239 / tmp212)
    tmp241 = tl_math.abs(tmp240)
    tmp242 = tmp241 <= tmp215
    tmp243 = tmp242 == 0
    tmp244 = tmp243.to(tl.int64)
    tmp245 = (tmp244 != 0)
    tmp246 = tmp237 | tmp245
    tmp248 = tmp160 - tmp247
    tmp249 = (tmp248 / tmp212)
    tmp250 = tl_math.abs(tmp249)
    tmp251 = tmp250 <= tmp215
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp246 | tmp254
    tmp257 = tmp213 - tmp256
    tmp258 = (tmp257 / tmp212)
    tmp259 = tl_math.abs(tmp258)
    tmp260 = tl.full([1], 4.00000001, tl.float64)
    tmp261 = tmp259 <= tmp260
    tmp262 = tmp261 == 0
    tmp263 = tmp262.to(tl.int64)
    tmp264 = (tmp263 != 0)
    tmp266 = tmp222 - tmp265
    tmp267 = (tmp266 / tmp212)
    tmp268 = tl_math.abs(tmp267)
    tmp269 = tmp268 <= tmp260
    tmp270 = tmp269 == 0
    tmp271 = tmp270.to(tl.int64)
    tmp272 = (tmp271 != 0)
    tmp273 = tmp264 | tmp272
    tmp275 = tmp231 - tmp274
    tmp276 = (tmp275 / tmp212)
    tmp277 = tl_math.abs(tmp276)
    tmp278 = tmp277 <= tmp260
    tmp279 = tmp278 == 0
    tmp280 = tmp279.to(tl.int64)
    tmp281 = (tmp280 != 0)
    tmp282 = tmp273 | tmp281
    tmp284 = tmp240 - tmp283
    tmp285 = (tmp284 / tmp212)
    tmp286 = tl_math.abs(tmp285)
    tmp287 = tmp286 <= tmp260
    tmp288 = tmp287 == 0
    tmp289 = tmp288.to(tl.int64)
    tmp290 = (tmp289 != 0)
    tmp291 = tmp282 | tmp290
    tmp293 = tmp249 - tmp292
    tmp294 = (tmp293 / tmp212)
    tmp295 = tl_math.abs(tmp294)
    tmp296 = tmp295 <= tmp260
    tmp297 = tmp296 == 0
    tmp298 = tmp297.to(tl.int64)
    tmp299 = (tmp298 != 0)
    tmp300 = tmp291 | tmp299
    tmp303 = tmp301 & tmp302
    tmp305 = tl.where(tmp303, tmp210, tmp304)
    tmp309 = tmp307 - tmp308
    tmp310 = (tmp309 / tmp212)
    tmp311 = tmp306 - tmp310
    tmp312 = tl_math.abs(tmp311)
    tmp313 = tmp312 > tmp127
    tmp314 = tmp313.to(tl.int64)
    tmp315 = (tmp314 != 0)
    tmp319 = tmp317 - tmp318
    tmp320 = (tmp319 / tmp212)
    tmp321 = tmp316 - tmp320
    tmp322 = tl_math.abs(tmp321)
    tmp323 = tmp322 > tmp127
    tmp324 = tmp323.to(tl.int64)
    tmp325 = (tmp324 != 0)
    tmp326 = tmp315 | tmp325
    tmp330 = tmp328 - tmp329
    tmp331 = (tmp330 / tmp212)
    tmp332 = tmp327 - tmp331
    tmp333 = tl_math.abs(tmp332)
    tmp334 = tmp333 > tmp127
    tmp335 = tmp334.to(tl.int64)
    tmp336 = (tmp335 != 0)
    tmp337 = tmp326 | tmp336
    tmp338 = tmp303 == 0
    tmp339 = tmp301 & tmp338
    tmp341 = tmp339 & tmp340
    tmp342 = tmp168 == 0
    tmp343 = tmp123 & tmp342
    tmp344 = tmp207 == 0
    tmp345 = tmp343 & tmp344
    tmp346 = tmp341 & tmp345
    tmp347 = tmp255 == 0
    tmp348 = tmp346 & tmp347
    tmp349 = tmp300 == 0
    tmp350 = tmp348 & tmp349
    tmp352 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp353 = tmp351 + tmp352
    tmp354 = tmp351 < 0
    tmp355 = tl.where(tmp354, tmp353, tmp351)
    tl.device_assert(((0 <= tmp355) & (tmp355 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp355 < 1024")
    tmp358 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp359 = tmp357 + tmp358
    tmp360 = tmp357 < 0
    tmp361 = tl.where(tmp360, tmp359, tmp357)
    tl.device_assert(((0 <= tmp361) & (tmp361 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp361 < 9")
    tmp363 = tl.load(in_ptr22 + (tmp361 + 9*tmp355), xmask, eviction_policy='evict_last')
    tmp364 = tl.full([1], 2.0, tl.float64)
    tmp365 = tmp363 * tmp364
    tmp366 = tl.load(in_ptr11 + (tmp355), xmask, eviction_policy='evict_last')
    tmp367 = tl.maximum(tmp366, tmp211, tl.PropagateNan.ALL)
    tmp368 = tl.full([1], 4.0, tl.float64)
    tmp369 = tmp367 * tmp368
    tmp370 = (tmp365 / tmp369)
    tmp371 = tl.full([1], 1e-08, tl.float64)
    tmp372 = tmp370 - tmp371
    tmp373 = libdevice.ceil(tmp372)
    tmp374 = tl.maximum(tmp373, tmp91, tl.PropagateNan.ALL)
    tmp375 = tl.full([1], 51.0, tl.float64)
    tmp376 = tl.minimum(tmp374, tmp375, tl.PropagateNan.ALL)
    tmp378 = tl.where(tmp303, tmp376, tmp377)
    tmp380 = tmp379 + tmp91
    tmp381 = tl.minimum(tmp380, tmp377, tl.PropagateNan.ALL)
    tmp382 = tl.where(tmp350, tmp381, tmp379)
    tmp383 = tl.full([1], 0.0, tl.float64)
    tmp384 = tl.where(tmp303, tmp383, tmp382)
    tmp385 = tl.full([1], 0, tl.int64)
    tmp386 = tmp357 != tmp385
    tmp387 = tmp337 | tmp386
    tmp388 = tmp303 & tmp387
    tmp389 = tmp388 | tmp350
    tmp390 = tmp303 | tmp350
    tmp391 = tmp390 == 0
    tmp392 = tmp301 & tmp391
    tmp393 = tmp340 | tmp303
    tl.store(out_ptr4 + (x0), tmp305, xmask)
    tl.store(in_out_ptr0 + (x0), tmp350, xmask)
    tl.store(out_ptr5 + (x0), tmp378, xmask)
    tl.store(out_ptr6 + (x0), tmp384, xmask)
    tl.store(in_out_ptr1 + (x0), tmp389, xmask)
    tl.store(out_ptr7 + (x0), tmp392, xmask)
    tl.store(out_ptr9 + (x0), tmp393, xmask)
