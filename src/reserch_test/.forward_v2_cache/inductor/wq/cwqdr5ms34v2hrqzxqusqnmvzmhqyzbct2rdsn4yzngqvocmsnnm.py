
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*i64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*i64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*i64', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'out_ptr1': '*fp64', 'out_ptr3': '*fp64', 'out_ptr5': '*fp64', 'out_ptr7': '*fp64', 'out_ptr9': '*fp64', 'out_ptr11': '*fp64', 'out_ptr13': '*fp64', 'out_ptr15': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 53, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 132224}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, out_ptr13, out_ptr15, xnumel, XBLOCK : tl.constexpr):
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
    tmp81 = tl.load(in_ptr5 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr6 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp84 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp87 = tl.load(in_ptr3 + (x3), xmask, eviction_policy='evict_last')
    tmp162 = tl.load(in_ptr8 + (x2), xmask, eviction_policy='evict_last')
    tmp238 = tl.load(in_ptr11 + (x2), xmask, eviction_policy='evict_last')
    tmp314 = tl.load(in_ptr14 + (x2), xmask, eviction_policy='evict_last')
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
    tmp23 = tl.load(in_ptr2 + (x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.full([1], 1, tl.int64)
    tmp25 = tmp23 - tmp24
    tmp26 = tmp25.to(tl.float64)
    tmp27 = tl.load(in_ptr3 + (x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = (tmp26 / tmp27)
    tmp29 = tl.full([1], 1.0, tl.float64)
    tmp30 = tl.minimum(tmp28, tmp29, tl.PropagateNan.ALL)
    tmp31 = tmp22 * tmp30
    tmp32 = tmp7 + tmp31
    tmp33 = libdevice.cos(tmp32)
    tmp34 = tl.load(in_ptr4 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = libdevice.sin(tmp32)
    tmp37 = tl.load(in_ptr4 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp35 - tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp6, tmp39, tmp40)
    tmp42 = tmp0 >= tmp5
    tmp43 = tl.full([1], 2, tl.int64)
    tmp44 = tmp0 < tmp43
    tmp45 = tl.load(in_ptr0 + (x3), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr1 + (x3), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp61 = tl.load(in_ptr2 + (x2), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp62 = tl.full([1], 1, tl.int64)
    tmp63 = tmp61 - tmp62
    tmp64 = tmp63.to(tl.float64)
    tmp65 = tl.load(in_ptr3 + (x3), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp66 = (tmp64 / tmp65)
    tmp67 = tl.full([1], 1.0, tl.float64)
    tmp68 = tl.minimum(tmp66, tmp67, tl.PropagateNan.ALL)
    tmp69 = tmp60 * tmp68
    tmp70 = tmp45 + tmp69
    tmp71 = libdevice.sin(tmp70)
    tmp72 = tl.load(in_ptr4 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp73 = tmp71 * tmp72
    tmp74 = libdevice.cos(tmp70)
    tmp75 = tl.load(in_ptr4 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp100 = tl.load(in_ptr7 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp101 = tmp99 * tmp100
    tmp102 = libdevice.sin(tmp98)
    tmp103 = tl.load(in_ptr7 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp114 = tl.load(in_ptr7 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp115 = tmp113 * tmp114
    tmp116 = libdevice.cos(tmp112)
    tmp117 = tl.load(in_ptr7 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp129 = tl.load(in_ptr8 + (x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp130 = tmp129 - tmp24
    tmp131 = tmp130.to(tl.float64)
    tmp132 = (tmp131 / tmp27)
    tmp133 = tl.minimum(tmp132, tmp29, tl.PropagateNan.ALL)
    tmp134 = tmp22 * tmp133
    tmp135 = tmp7 + tmp134
    tmp136 = libdevice.cos(tmp135)
    tmp137 = tl.load(in_ptr9 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp138 = tmp136 * tmp137
    tmp139 = libdevice.sin(tmp135)
    tmp140 = tl.load(in_ptr9 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp141 = tmp139 * tmp140
    tmp142 = tmp138 - tmp141
    tmp143 = tl.full(tmp142.shape, 0.0, tmp142.dtype)
    tmp144 = tl.where(tmp6, tmp142, tmp143)
    tmp145 = tl.load(in_ptr8 + (x2), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp146 = tmp145 - tmp62
    tmp147 = tmp146.to(tl.float64)
    tmp148 = (tmp147 / tmp65)
    tmp149 = tl.minimum(tmp148, tmp67, tl.PropagateNan.ALL)
    tmp150 = tmp60 * tmp149
    tmp151 = tmp45 + tmp150
    tmp152 = libdevice.sin(tmp151)
    tmp153 = tl.load(in_ptr9 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp154 = tmp152 * tmp153
    tmp155 = libdevice.cos(tmp151)
    tmp156 = tl.load(in_ptr9 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp157 = tmp155 * tmp156
    tmp158 = tmp154 + tmp157
    tmp159 = tl.full(tmp158.shape, 0.0, tmp158.dtype)
    tmp160 = tl.where(tmp42, tmp158, tmp159)
    tmp161 = tl.where(tmp6, tmp144, tmp160)
    tmp163 = tmp162 - tmp5
    tmp164 = tmp163.to(tl.float64)
    tmp165 = (tmp164 / tmp87)
    tmp166 = tl.minimum(tmp165, tmp89, tl.PropagateNan.ALL)
    tmp167 = tmp83 * tmp166
    tmp168 = tmp81 + tmp167
    tmp169 = tmp161 + tmp168
    tmp170 = tmp129.to(tl.float64)
    tmp171 = (tmp170 / tmp27)
    tmp172 = tl.minimum(tmp171, tmp29, tl.PropagateNan.ALL)
    tmp173 = tmp22 * tmp172
    tmp174 = tmp7 + tmp173
    tmp175 = libdevice.cos(tmp174)
    tmp176 = tl.load(in_ptr10 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp177 = tmp175 * tmp176
    tmp178 = libdevice.sin(tmp174)
    tmp179 = tl.load(in_ptr10 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp180 = tmp178 * tmp179
    tmp181 = tmp177 - tmp180
    tmp182 = tl.full(tmp181.shape, 0.0, tmp181.dtype)
    tmp183 = tl.where(tmp6, tmp181, tmp182)
    tmp184 = tmp145.to(tl.float64)
    tmp185 = (tmp184 / tmp65)
    tmp186 = tl.minimum(tmp185, tmp67, tl.PropagateNan.ALL)
    tmp187 = tmp60 * tmp186
    tmp188 = tmp45 + tmp187
    tmp189 = libdevice.sin(tmp188)
    tmp190 = tl.load(in_ptr10 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp191 = tmp189 * tmp190
    tmp192 = libdevice.cos(tmp188)
    tmp193 = tl.load(in_ptr10 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp194 = tmp192 * tmp193
    tmp195 = tmp191 + tmp194
    tmp196 = tl.full(tmp195.shape, 0.0, tmp195.dtype)
    tmp197 = tl.where(tmp42, tmp195, tmp196)
    tmp198 = tl.where(tmp6, tmp183, tmp197)
    tmp199 = tmp162.to(tl.float64)
    tmp200 = (tmp199 / tmp87)
    tmp201 = tl.minimum(tmp200, tmp89, tl.PropagateNan.ALL)
    tmp202 = tmp83 * tmp201
    tmp203 = tmp81 + tmp202
    tmp204 = tmp198 + tmp203
    tmp205 = tl.load(in_ptr11 + (x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp206 = tmp205 - tmp24
    tmp207 = tmp206.to(tl.float64)
    tmp208 = (tmp207 / tmp27)
    tmp209 = tl.minimum(tmp208, tmp29, tl.PropagateNan.ALL)
    tmp210 = tmp22 * tmp209
    tmp211 = tmp7 + tmp210
    tmp212 = libdevice.cos(tmp211)
    tmp213 = tl.load(in_ptr12 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp214 = tmp212 * tmp213
    tmp215 = libdevice.sin(tmp211)
    tmp216 = tl.load(in_ptr12 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp217 = tmp215 * tmp216
    tmp218 = tmp214 - tmp217
    tmp219 = tl.full(tmp218.shape, 0.0, tmp218.dtype)
    tmp220 = tl.where(tmp6, tmp218, tmp219)
    tmp221 = tl.load(in_ptr11 + (x2), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp222 = tmp221 - tmp62
    tmp223 = tmp222.to(tl.float64)
    tmp224 = (tmp223 / tmp65)
    tmp225 = tl.minimum(tmp224, tmp67, tl.PropagateNan.ALL)
    tmp226 = tmp60 * tmp225
    tmp227 = tmp45 + tmp226
    tmp228 = libdevice.sin(tmp227)
    tmp229 = tl.load(in_ptr12 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp230 = tmp228 * tmp229
    tmp231 = libdevice.cos(tmp227)
    tmp232 = tl.load(in_ptr12 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp233 = tmp231 * tmp232
    tmp234 = tmp230 + tmp233
    tmp235 = tl.full(tmp234.shape, 0.0, tmp234.dtype)
    tmp236 = tl.where(tmp42, tmp234, tmp235)
    tmp237 = tl.where(tmp6, tmp220, tmp236)
    tmp239 = tmp238 - tmp5
    tmp240 = tmp239.to(tl.float64)
    tmp241 = (tmp240 / tmp87)
    tmp242 = tl.minimum(tmp241, tmp89, tl.PropagateNan.ALL)
    tmp243 = tmp83 * tmp242
    tmp244 = tmp81 + tmp243
    tmp245 = tmp237 + tmp244
    tmp246 = tmp205.to(tl.float64)
    tmp247 = (tmp246 / tmp27)
    tmp248 = tl.minimum(tmp247, tmp29, tl.PropagateNan.ALL)
    tmp249 = tmp22 * tmp248
    tmp250 = tmp7 + tmp249
    tmp251 = libdevice.cos(tmp250)
    tmp252 = tl.load(in_ptr13 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp253 = tmp251 * tmp252
    tmp254 = libdevice.sin(tmp250)
    tmp255 = tl.load(in_ptr13 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp256 = tmp254 * tmp255
    tmp257 = tmp253 - tmp256
    tmp258 = tl.full(tmp257.shape, 0.0, tmp257.dtype)
    tmp259 = tl.where(tmp6, tmp257, tmp258)
    tmp260 = tmp221.to(tl.float64)
    tmp261 = (tmp260 / tmp65)
    tmp262 = tl.minimum(tmp261, tmp67, tl.PropagateNan.ALL)
    tmp263 = tmp60 * tmp262
    tmp264 = tmp45 + tmp263
    tmp265 = libdevice.sin(tmp264)
    tmp266 = tl.load(in_ptr13 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp267 = tmp265 * tmp266
    tmp268 = libdevice.cos(tmp264)
    tmp269 = tl.load(in_ptr13 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp270 = tmp268 * tmp269
    tmp271 = tmp267 + tmp270
    tmp272 = tl.full(tmp271.shape, 0.0, tmp271.dtype)
    tmp273 = tl.where(tmp42, tmp271, tmp272)
    tmp274 = tl.where(tmp6, tmp259, tmp273)
    tmp275 = tmp238.to(tl.float64)
    tmp276 = (tmp275 / tmp87)
    tmp277 = tl.minimum(tmp276, tmp89, tl.PropagateNan.ALL)
    tmp278 = tmp83 * tmp277
    tmp279 = tmp81 + tmp278
    tmp280 = tmp274 + tmp279
    tmp281 = tl.load(in_ptr14 + (x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp282 = tmp281 - tmp24
    tmp283 = tmp282.to(tl.float64)
    tmp284 = (tmp283 / tmp27)
    tmp285 = tl.minimum(tmp284, tmp29, tl.PropagateNan.ALL)
    tmp286 = tmp22 * tmp285
    tmp287 = tmp7 + tmp286
    tmp288 = libdevice.cos(tmp287)
    tmp289 = tl.load(in_ptr15 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp290 = tmp288 * tmp289
    tmp291 = libdevice.sin(tmp287)
    tmp292 = tl.load(in_ptr15 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp293 = tmp291 * tmp292
    tmp294 = tmp290 - tmp293
    tmp295 = tl.full(tmp294.shape, 0.0, tmp294.dtype)
    tmp296 = tl.where(tmp6, tmp294, tmp295)
    tmp297 = tl.load(in_ptr14 + (x2), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp298 = tmp297 - tmp62
    tmp299 = tmp298.to(tl.float64)
    tmp300 = (tmp299 / tmp65)
    tmp301 = tl.minimum(tmp300, tmp67, tl.PropagateNan.ALL)
    tmp302 = tmp60 * tmp301
    tmp303 = tmp45 + tmp302
    tmp304 = libdevice.sin(tmp303)
    tmp305 = tl.load(in_ptr15 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp306 = tmp304 * tmp305
    tmp307 = libdevice.cos(tmp303)
    tmp308 = tl.load(in_ptr15 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp309 = tmp307 * tmp308
    tmp310 = tmp306 + tmp309
    tmp311 = tl.full(tmp310.shape, 0.0, tmp310.dtype)
    tmp312 = tl.where(tmp42, tmp310, tmp311)
    tmp313 = tl.where(tmp6, tmp296, tmp312)
    tmp315 = tmp314 - tmp5
    tmp316 = tmp315.to(tl.float64)
    tmp317 = (tmp316 / tmp87)
    tmp318 = tl.minimum(tmp317, tmp89, tl.PropagateNan.ALL)
    tmp319 = tmp83 * tmp318
    tmp320 = tmp81 + tmp319
    tmp321 = tmp313 + tmp320
    tmp322 = tmp281.to(tl.float64)
    tmp323 = (tmp322 / tmp27)
    tmp324 = tl.minimum(tmp323, tmp29, tl.PropagateNan.ALL)
    tmp325 = tmp22 * tmp324
    tmp326 = tmp7 + tmp325
    tmp327 = libdevice.cos(tmp326)
    tmp328 = tl.load(in_ptr16 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp329 = tmp327 * tmp328
    tmp330 = libdevice.sin(tmp326)
    tmp331 = tl.load(in_ptr16 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp332 = tmp330 * tmp331
    tmp333 = tmp329 - tmp332
    tmp334 = tl.full(tmp333.shape, 0.0, tmp333.dtype)
    tmp335 = tl.where(tmp6, tmp333, tmp334)
    tmp336 = tmp297.to(tl.float64)
    tmp337 = (tmp336 / tmp65)
    tmp338 = tl.minimum(tmp337, tmp67, tl.PropagateNan.ALL)
    tmp339 = tmp60 * tmp338
    tmp340 = tmp45 + tmp339
    tmp341 = libdevice.sin(tmp340)
    tmp342 = tl.load(in_ptr16 + (2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp343 = tmp341 * tmp342
    tmp344 = libdevice.cos(tmp340)
    tmp345 = tl.load(in_ptr16 + (1 + 2*x1), tmp42 & xmask, eviction_policy='evict_last', other=0.0)
    tmp346 = tmp344 * tmp345
    tmp347 = tmp343 + tmp346
    tmp348 = tl.full(tmp347.shape, 0.0, tmp347.dtype)
    tmp349 = tl.where(tmp42, tmp347, tmp348)
    tmp350 = tl.where(tmp6, tmp335, tmp349)
    tmp351 = tmp314.to(tl.float64)
    tmp352 = (tmp351 / tmp87)
    tmp353 = tl.minimum(tmp352, tmp89, tl.PropagateNan.ALL)
    tmp354 = tmp83 * tmp353
    tmp355 = tmp81 + tmp354
    tmp356 = tmp350 + tmp355
    tl.store(out_ptr1 + (x7 + 16*x4), tmp93, xmask)
    tl.store(out_ptr3 + (x7 + 16*x4), tmp128, xmask)
    tl.store(out_ptr5 + (x7 + 16*x4), tmp169, xmask)
    tl.store(out_ptr7 + (x7 + 16*x4), tmp204, xmask)
    tl.store(out_ptr9 + (x7 + 16*x4), tmp245, xmask)
    tl.store(out_ptr11 + (x7 + 16*x4), tmp280, xmask)
    tl.store(out_ptr13 + (x7 + 16*x4), tmp321, xmask)
    tl.store(out_ptr15 + (x7 + 16*x4), tmp356, xmask)
