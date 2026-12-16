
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
