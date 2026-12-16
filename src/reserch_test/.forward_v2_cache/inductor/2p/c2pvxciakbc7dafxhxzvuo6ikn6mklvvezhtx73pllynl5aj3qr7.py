
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 52, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 348160}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_abs_add_all_amax_bitwise_and_clamp_min_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18432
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
