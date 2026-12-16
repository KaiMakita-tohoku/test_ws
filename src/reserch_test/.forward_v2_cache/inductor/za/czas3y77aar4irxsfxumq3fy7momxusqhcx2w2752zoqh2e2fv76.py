
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_arange_bitwise_and_clamp_max_clamp_min_div_ge_gt_le_mul_neg_new_full_select_stack_sub_unbind_unsqueeze_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 26, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 45056}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_arange_bitwise_and_clamp_max_clamp_min_div_ge_gt_le_mul_neg_new_full_select_stack_sub_unbind_unsqueeze_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 8
    x0 = (xindex % 8)
    tmp0 = tl.load(in_ptr0 + (8*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (2*x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 8*x2), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (4 + 8*x2), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (6 + 8*x2), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr4 + (8*x2), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (2 + 8*x2), xmask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr4 + (4 + 8*x2), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (6 + 8*x2), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr4 + (1 + 8*x2), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr1 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr2 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr4 + (3 + 8*x2), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr4 + (5 + 8*x2), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr4 + (7 + 8*x2), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp2 - tmp1
    tmp5 = (x0).to(tl.float64)
    tmp6 = (tmp5).to(tl.float64)
    tmp7 = (tmp6 / tmp4)
    tmp8 = tl.full([1], 1.0, tl.float64)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tmp3 * tmp9
    tmp11 = tmp1 + tmp10
    tmp12 = tmp0 + tmp11
    tmp14 = tmp13 + tmp11
    tmp15 = tl.minimum(tmp12, tmp14, tl.PropagateNan.ALL)
    tmp17 = tmp16 + tmp11
    tmp18 = tl.minimum(tmp15, tmp17, tl.PropagateNan.ALL)
    tmp20 = tmp19 + tmp11
    tmp21 = tl.minimum(tmp18, tmp20, tl.PropagateNan.ALL)
    tmp22 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp23 = tmp21 > tmp22
    tmp25 = (1 + x0).to(tl.float64)
    tmp26 = (tmp25).to(tl.float64)
    tmp27 = (tmp26 / tmp4)
    tmp28 = tl.minimum(tmp27, tmp8, tl.PropagateNan.ALL)
    tmp29 = tmp3 * tmp28
    tmp30 = tmp1 + tmp29
    tmp31 = tmp24 + tmp30
    tmp33 = tmp32 + tmp30
    tmp34 = tl.minimum(tmp31, tmp33, tl.PropagateNan.ALL)
    tmp36 = tmp35 + tmp30
    tmp37 = tl.minimum(tmp34, tmp36, tl.PropagateNan.ALL)
    tmp39 = tmp38 + tmp30
    tmp40 = tl.minimum(tmp37, tmp39, tl.PropagateNan.ALL)
    tmp41 = tl.full([1], 0.035, tl.float64)
    tmp42 = tmp40 <= tmp41
    tmp43 = tmp23 & tmp42
    tmp47 = tmp46 - tmp45
    tmp48 = tmp47 * tmp28
    tmp49 = tmp45 + tmp48
    tmp50 = tmp44 + tmp49
    tmp52 = tmp51 + tmp49
    tmp53 = tl.minimum(tmp50, tmp52, tl.PropagateNan.ALL)
    tmp55 = tmp54 + tmp49
    tmp56 = tl.minimum(tmp53, tmp55, tl.PropagateNan.ALL)
    tmp58 = tmp57 + tmp49
    tmp59 = tl.minimum(tmp56, tmp58, tl.PropagateNan.ALL)
    tmp61 = tl.full([1], 0.5, tl.float64)
    tmp62 = tmp60 * tmp61
    tmp63 = -tmp62
    tmp64 = tl.full([1], 1e-09, tl.float64)
    tmp65 = tmp63 - tmp64
    tmp66 = tmp59 >= tmp65
    tmp67 = tl.maximum(tmp50, tmp52, tl.PropagateNan.ALL)
    tmp68 = tl.maximum(tmp67, tmp55, tl.PropagateNan.ALL)
    tmp69 = tl.maximum(tmp68, tmp58, tl.PropagateNan.ALL)
    tmp70 = tmp62 + tmp64
    tmp71 = tmp69 <= tmp70
    tmp72 = tmp66 & tmp71
    tmp73 = (x0).to(tl.int32)
    tmp74 = tl.full([1], 0, tl.int64)
    tmp75 = tmp73 >= tmp74
    tmp76 = (x0).to(tl.int64)
    tmp77 = (tmp76).to(tl.int64)
    tmp78 = tl.full([1], 1, tl.int64)
    tmp79 = tmp77 < tmp78
    tmp80 = tl.full([1], 0, tl.int64)
    tmp81 = tmp80 >= tmp80
    tmp82 = tl.full([1], 1, tl.int64)
    tmp83 = tmp80 < tmp82
    tmp84 = tmp83 & tmp79
    tmp85 = tl.full([1], -0.035, tl.float64)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp84, tmp85, tmp86)
    tmp88 = tmp80 >= tmp82
    tmp89 = tl.full([1], 2, tl.int64)
    tmp90 = tmp80 < tmp89
    tmp91 = tmp88 & tmp79
    tmp92 = tl.load(in_ptr5 + (x1), tmp91 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp103 = tmp77 >= tmp78
    tmp104 = tl.full([1], 2, tl.int64)
    tmp105 = tmp77 < tmp104
    tmp106 = tmp103 & tmp105
    tmp107 = tl.full([1], 1, tl.int64)
    tmp108 = tl.full([1], 0, tl.int64)
    tmp109 = tmp107 >= tmp108
    tmp110 = tmp107 < tmp107
    tmp111 = tmp110 & tmp106
    tmp112 = tl.full([1], -0.035, tl.float64)
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp111, tmp112, tmp113)
    tmp115 = tmp107 >= tmp107
    tmp116 = tl.full([1], 2, tl.int64)
    tmp117 = tmp107 < tmp116
    tmp118 = tmp115 & tmp106
    tmp119 = tl.load(in_ptr5 + (x1), tmp118 & xmask, eviction_policy='evict_last', other=0.0)
    tmp120 = tl.full([1], 0.5, tl.float64)
    tmp121 = tmp119 * tmp120
    tmp122 = tl.full([1], 1e-09, tl.float64)
    tmp123 = tl.maximum(tmp121, tmp122, tl.PropagateNan.ALL)
    tmp124 = -tmp123
    tmp125 = tl.full(tmp124.shape, 0.0, tmp124.dtype)
    tmp126 = tl.where(tmp118, tmp124, tmp125)
    tmp127 = tl.where(tmp110, tmp114, tmp126)
    tmp128 = tl.full(tmp127.shape, 0.0, tmp127.dtype)
    tmp129 = tl.where(tmp106, tmp127, tmp128)
    tmp130 = tmp77 >= tmp104
    tmp131 = tl.full([1], 3, tl.int64)
    tmp132 = tmp77 < tmp131
    tmp133 = tmp130 & tmp132
    tmp134 = tl.full([1], 0, tl.int64)
    tmp135 = tmp134 >= tmp134
    tmp136 = tl.full([1], 1, tl.int64)
    tmp137 = tmp134 < tmp136
    tmp138 = tmp137 & tmp133
    tmp139 = tl.full([1], -0.035, tl.float64)
    tmp140 = tl.full(tmp139.shape, 0.0, tmp139.dtype)
    tmp141 = tl.where(tmp138, tmp139, tmp140)
    tmp142 = tmp134 >= tmp136
    tmp143 = tl.full([1], 2, tl.int64)
    tmp144 = tmp134 < tmp143
    tmp145 = tmp142 & tmp133
    tmp146 = tl.load(in_ptr5 + (x1), tmp145 & xmask, eviction_policy='evict_last', other=0.0)
    tmp147 = tl.full([1], 0.5, tl.float64)
    tmp148 = tmp146 * tmp147
    tmp149 = tl.full([1], 1e-09, tl.float64)
    tmp150 = tl.maximum(tmp148, tmp149, tl.PropagateNan.ALL)
    tmp151 = -tmp150
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp145, tmp151, tmp152)
    tmp154 = tl.where(tmp137, tmp141, tmp153)
    tmp155 = tl.full([1], 0.035, tl.float64)
    tmp156 = tl.full(tmp155.shape, 0.0, tmp155.dtype)
    tmp157 = tl.where(tmp138, tmp155, tmp156)
    tmp158 = tl.full(tmp150.shape, 0.0, tmp150.dtype)
    tmp159 = tl.where(tmp145, tmp150, tmp158)
    tmp160 = tl.where(tmp137, tmp157, tmp159)
    tmp161 = tmp160 - tmp154
    tmp162 = tmp154 + tmp161
    tmp163 = tl.full(tmp162.shape, 0.0, tmp162.dtype)
    tmp164 = tl.where(tmp133, tmp162, tmp163)
    tmp165 = tmp77 >= tmp131
    tmp166 = tl.full([1], 4, tl.int64)
    tmp167 = tmp77 < tmp166
    tmp168 = tmp165 & tmp167
    tmp169 = tl.full([1], 1, tl.int64)
    tmp170 = tl.full([1], 0, tl.int64)
    tmp171 = tmp169 >= tmp170
    tmp172 = tmp169 < tmp169
    tmp173 = tmp172 & tmp168
    tmp174 = tl.full([1], -0.035, tl.float64)
    tmp175 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp176 = tl.where(tmp173, tmp174, tmp175)
    tmp177 = tmp169 >= tmp169
    tmp178 = tl.full([1], 2, tl.int64)
    tmp179 = tmp169 < tmp178
    tmp180 = tmp177 & tmp168
    tmp181 = tl.load(in_ptr5 + (x1), tmp180 & xmask, eviction_policy='evict_last', other=0.0)
    tmp182 = tl.full([1], 0.5, tl.float64)
    tmp183 = tmp181 * tmp182
    tmp184 = tl.full([1], 1e-09, tl.float64)
    tmp185 = tl.maximum(tmp183, tmp184, tl.PropagateNan.ALL)
    tmp186 = -tmp185
    tmp187 = tl.full(tmp186.shape, 0.0, tmp186.dtype)
    tmp188 = tl.where(tmp180, tmp186, tmp187)
    tmp189 = tl.where(tmp172, tmp176, tmp188)
    tmp190 = tl.full(tmp189.shape, 0.0, tmp189.dtype)
    tmp191 = tl.where(tmp168, tmp189, tmp190)
    tmp192 = tmp77 >= tmp166
    tmp193 = tl.full([1], 5, tl.int64)
    tmp194 = tmp77 < tmp193
    tmp195 = tmp192 & tmp194
    tmp196 = tl.full([1], 0, tl.int64)
    tmp197 = tmp196 >= tmp196
    tmp198 = tl.full([1], 1, tl.int64)
    tmp199 = tmp196 < tmp198
    tmp200 = tmp199 & tmp195
    tmp201 = tl.full([1], -0.035, tl.float64)
    tmp202 = tl.full(tmp201.shape, 0.0, tmp201.dtype)
    tmp203 = tl.where(tmp200, tmp201, tmp202)
    tmp204 = tmp196 >= tmp198
    tmp205 = tl.full([1], 2, tl.int64)
    tmp206 = tmp196 < tmp205
    tmp207 = tmp204 & tmp195
    tmp208 = tl.load(in_ptr5 + (x1), tmp207 & xmask, eviction_policy='evict_last', other=0.0)
    tmp209 = tl.full([1], 0.5, tl.float64)
    tmp210 = tmp208 * tmp209
    tmp211 = tl.full([1], 1e-09, tl.float64)
    tmp212 = tl.maximum(tmp210, tmp211, tl.PropagateNan.ALL)
    tmp213 = -tmp212
    tmp214 = tl.full(tmp213.shape, 0.0, tmp213.dtype)
    tmp215 = tl.where(tmp207, tmp213, tmp214)
    tmp216 = tl.where(tmp199, tmp203, tmp215)
    tmp217 = tl.full([1], 0.035, tl.float64)
    tmp218 = tl.full(tmp217.shape, 0.0, tmp217.dtype)
    tmp219 = tl.where(tmp200, tmp217, tmp218)
    tmp220 = tl.full(tmp212.shape, 0.0, tmp212.dtype)
    tmp221 = tl.where(tmp207, tmp212, tmp220)
    tmp222 = tl.where(tmp199, tmp219, tmp221)
    tmp223 = tmp222 - tmp216
    tmp224 = tmp216 + tmp223
    tmp225 = tl.full(tmp224.shape, 0.0, tmp224.dtype)
    tmp226 = tl.where(tmp195, tmp224, tmp225)
    tmp227 = tmp77 >= tmp193
    tmp228 = tl.full([1], 6, tl.int64)
    tmp229 = tmp77 < tmp228
    tmp230 = tmp227 & tmp229
    tmp231 = tl.full([1], 1, tl.int64)
    tmp232 = tl.full([1], 0, tl.int64)
    tmp233 = tmp231 >= tmp232
    tmp234 = tmp231 < tmp231
    tmp235 = tmp234 & tmp230
    tmp236 = tl.full([1], -0.035, tl.float64)
    tmp237 = tl.full(tmp236.shape, 0.0, tmp236.dtype)
    tmp238 = tl.where(tmp235, tmp236, tmp237)
    tmp239 = tmp231 >= tmp231
    tmp240 = tl.full([1], 2, tl.int64)
    tmp241 = tmp231 < tmp240
    tmp242 = tmp239 & tmp230
    tmp243 = tl.load(in_ptr5 + (x1), tmp242 & xmask, eviction_policy='evict_last', other=0.0)
    tmp244 = tl.full([1], 0.5, tl.float64)
    tmp245 = tmp243 * tmp244
    tmp246 = tl.full([1], 1e-09, tl.float64)
    tmp247 = tl.maximum(tmp245, tmp246, tl.PropagateNan.ALL)
    tmp248 = -tmp247
    tmp249 = tl.full(tmp248.shape, 0.0, tmp248.dtype)
    tmp250 = tl.where(tmp242, tmp248, tmp249)
    tmp251 = tl.where(tmp234, tmp238, tmp250)
    tmp252 = tl.full([1], 0.035, tl.float64)
    tmp253 = tl.full(tmp252.shape, 0.0, tmp252.dtype)
    tmp254 = tl.where(tmp235, tmp252, tmp253)
    tmp255 = tl.full(tmp247.shape, 0.0, tmp247.dtype)
    tmp256 = tl.where(tmp242, tmp247, tmp255)
    tmp257 = tl.where(tmp234, tmp254, tmp256)
    tmp258 = tmp257 - tmp251
    tmp259 = tmp251 + tmp258
    tmp260 = tl.full(tmp259.shape, 0.0, tmp259.dtype)
    tmp261 = tl.where(tmp230, tmp259, tmp260)
    tmp262 = tmp77 >= tmp228
    tmp263 = tl.full([1], 7, tl.int64)
    tmp264 = tmp77 < tmp263
    tmp265 = tmp262 & tmp264
    tmp266 = tl.full([1], 0, tl.int64)
    tmp267 = tmp266 >= tmp266
    tmp268 = tl.full([1], 1, tl.int64)
    tmp269 = tmp266 < tmp268
    tmp270 = tmp269 & tmp265
    tmp271 = tl.full([1], -0.035, tl.float64)
    tmp272 = tl.full(tmp271.shape, 0.0, tmp271.dtype)
    tmp273 = tl.where(tmp270, tmp271, tmp272)
    tmp274 = tmp266 >= tmp268
    tmp275 = tl.full([1], 2, tl.int64)
    tmp276 = tmp266 < tmp275
    tmp277 = tmp274 & tmp265
    tmp278 = tl.load(in_ptr5 + (x1), tmp277 & xmask, eviction_policy='evict_last', other=0.0)
    tmp279 = tl.full([1], 0.5, tl.float64)
    tmp280 = tmp278 * tmp279
    tmp281 = tl.full([1], 1e-09, tl.float64)
    tmp282 = tl.maximum(tmp280, tmp281, tl.PropagateNan.ALL)
    tmp283 = -tmp282
    tmp284 = tl.full(tmp283.shape, 0.0, tmp283.dtype)
    tmp285 = tl.where(tmp277, tmp283, tmp284)
    tmp286 = tl.where(tmp269, tmp273, tmp285)
    tmp287 = tl.full(tmp286.shape, 0.0, tmp286.dtype)
    tmp288 = tl.where(tmp265, tmp286, tmp287)
    tmp289 = tmp73 >= tmp263
    tmp290 = tl.full([1], 8, tl.int64)
    tmp291 = tmp73 < tmp290
    tmp292 = tl.full([1], 1, tl.int64)
    tmp293 = tl.full([1], 0, tl.int64)
    tmp294 = tmp292 >= tmp293
    tmp295 = tmp292 < tmp292
    tmp296 = tmp295 & tmp289
    tmp297 = tl.full([1], -0.035, tl.float64)
    tmp298 = tl.full(tmp297.shape, 0.0, tmp297.dtype)
    tmp299 = tl.where(tmp296, tmp297, tmp298)
    tmp300 = tmp292 >= tmp292
    tmp301 = tl.full([1], 2, tl.int64)
    tmp302 = tmp292 < tmp301
    tmp303 = tmp300 & tmp289
    tmp304 = tl.load(in_ptr5 + (x1), tmp303 & xmask, eviction_policy='evict_last', other=0.0)
    tmp305 = tl.full([1], 0.5, tl.float64)
    tmp306 = tmp304 * tmp305
    tmp307 = tl.full([1], 1e-09, tl.float64)
    tmp308 = tl.maximum(tmp306, tmp307, tl.PropagateNan.ALL)
    tmp309 = -tmp308
    tmp310 = tl.full(tmp309.shape, 0.0, tmp309.dtype)
    tmp311 = tl.where(tmp303, tmp309, tmp310)
    tmp312 = tl.where(tmp295, tmp299, tmp311)
    tmp313 = tl.full([1], 0.035, tl.float64)
    tmp314 = tl.full(tmp313.shape, 0.0, tmp313.dtype)
    tmp315 = tl.where(tmp296, tmp313, tmp314)
    tmp316 = tl.full(tmp308.shape, 0.0, tmp308.dtype)
    tmp317 = tl.where(tmp303, tmp308, tmp316)
    tmp318 = tl.where(tmp295, tmp315, tmp317)
    tmp319 = tmp318 - tmp312
    tmp320 = tmp312 + tmp319
    tmp321 = tl.full(tmp320.shape, 0.0, tmp320.dtype)
    tmp322 = tl.where(tmp289, tmp320, tmp321)
    tmp323 = tl.where(tmp265, tmp288, tmp322)
    tmp324 = tl.where(tmp230, tmp261, tmp323)
    tmp325 = tl.where(tmp195, tmp226, tmp324)
    tmp326 = tl.where(tmp168, tmp191, tmp325)
    tmp327 = tl.where(tmp133, tmp164, tmp326)
    tmp328 = tl.where(tmp106, tmp129, tmp327)
    tmp329 = tl.where(tmp79, tmp102, tmp328)
    tl.store(out_ptr0 + (x2), tmp43, xmask)
    tl.store(out_ptr1 + (x2), tmp72, xmask)
    tl.store(out_ptr2 + (x2), tmp329, xmask)
