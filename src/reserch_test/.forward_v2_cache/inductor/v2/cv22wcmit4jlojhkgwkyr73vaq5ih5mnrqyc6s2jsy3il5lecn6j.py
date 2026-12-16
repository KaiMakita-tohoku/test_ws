
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*i1', 'in_ptr14': '*i1', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*i1', 'in_ptr21': '*i64', 'in_ptr22': '*i64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'in_ptr25': '*fp64', 'out_ptr0': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*i1', 'out_ptr10': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_ptr20', 'out_ptr0', 'out_ptr10'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 64, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 270336}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_all_any_bitwise_and_bitwise_not_bitwise_or_ceil_clamp_clamp_min_copy__div_eq_ge_gt_hypot_index_le_minimum_mul_mv_ne_permute_rsub_scalar_tensor_squeeze_sub_sum_unbind_unsqueeze_view_where_22(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, in_ptr25, out_ptr0, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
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
    tmp353 = (tl.full([XBLOCK], 2048, tl.int32)).to(tl.int32)
    tmp354 = tmp352 + tmp353
    tmp355 = tmp352 < 0
    tmp356 = tl.where(tmp355, tmp354, tmp352)
    tl.device_assert(((0 <= tmp356) & (tmp356 < 2048)) | ~(xmask), "index out of bounds: 0 <= tmp356 < 2048")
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
