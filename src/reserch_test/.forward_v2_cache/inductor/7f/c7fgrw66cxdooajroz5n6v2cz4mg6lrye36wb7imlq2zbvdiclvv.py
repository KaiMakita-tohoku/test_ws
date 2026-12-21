
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 38912}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_clamp_min_div_ge_gt_le_lt_neg_new_full_select_stack_sub_unbind_unsqueeze_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 8
    x0 = (xindex % 8)
    tmp0 = tl.load(in_ptr0 + (8*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 8*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 8*x2), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 8*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (8*x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 8*x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 8*x2), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 8*x2), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (1 + 8*x2), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + 8*x2), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (5 + 8*x2), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr1 + (7 + 8*x2), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp8 = tmp6 > tmp7
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp13, tmp14, tl.PropagateNan.ALL)
    tmp16 = tl.full([1], 0.035, tl.float64)
    tmp17 = tmp15 <= tmp16
    tmp18 = tmp8 & tmp17
    tmp21 = tl.full([1], 1e-10, tl.float64)
    tmp22 = tmp20 - tmp21
    tmp23 = tmp19 < tmp22
    tmp24 = tmp18 & tmp23
    tmp27 = tl.minimum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp29 = tl.minimum(tmp27, tmp28, tl.PropagateNan.ALL)
    tmp31 = tl.minimum(tmp29, tmp30, tl.PropagateNan.ALL)
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = -tmp34
    tmp36 = tl.full([1], 1e-09, tl.float64)
    tmp37 = tmp35 - tmp36
    tmp38 = tmp31 >= tmp37
    tmp39 = tl.maximum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp40 = tl.maximum(tmp39, tmp28, tl.PropagateNan.ALL)
    tmp41 = tl.maximum(tmp40, tmp30, tl.PropagateNan.ALL)
    tmp42 = tmp34 + tmp36
    tmp43 = tmp41 <= tmp42
    tmp44 = tmp38 & tmp43
    tmp45 = tmp24 & tmp44
    tmp46 = (x0).to(tl.int32)
    tmp47 = tl.full([1], 0, tl.int64)
    tmp48 = tmp46 >= tmp47
    tmp49 = (x0).to(tl.int64)
    tmp50 = (tmp49).to(tl.int64)
    tmp51 = tl.full([1], 1, tl.int64)
    tmp52 = tmp50 < tmp51
    tmp53 = tl.full([1], 0, tl.int64)
    tmp54 = tmp53 >= tmp53
    tmp55 = tl.full([1], 1, tl.int64)
    tmp56 = tmp53 < tmp55
    tmp57 = tmp56 & tmp52
    tmp58 = tl.full([1], -0.035, tl.float64)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp57, tmp58, tmp59)
    tmp61 = tmp53 >= tmp55
    tmp62 = tl.full([1], 2, tl.int64)
    tmp63 = tmp53 < tmp62
    tmp64 = tmp61 & tmp52
    tmp65 = tl.load(in_ptr4 + (x1), tmp64 & xmask, eviction_policy='evict_last', other=0.0)
    tmp66 = tl.full([1], 0.5, tl.float64)
    tmp67 = tmp65 * tmp66
    tmp68 = tl.full([1], 1e-09, tl.float64)
    tmp69 = tl.maximum(tmp67, tmp68, tl.PropagateNan.ALL)
    tmp70 = -tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp64, tmp70, tmp71)
    tmp73 = tl.where(tmp56, tmp60, tmp72)
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp52, tmp73, tmp74)
    tmp76 = tmp50 >= tmp51
    tmp77 = tl.full([1], 2, tl.int64)
    tmp78 = tmp50 < tmp77
    tmp79 = tmp76 & tmp78
    tmp80 = tl.full([1], 1, tl.int64)
    tmp81 = tl.full([1], 0, tl.int64)
    tmp82 = tmp80 >= tmp81
    tmp83 = tmp80 < tmp80
    tmp84 = tmp83 & tmp79
    tmp85 = tl.full([1], -0.035, tl.float64)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp84, tmp85, tmp86)
    tmp88 = tmp80 >= tmp80
    tmp89 = tl.full([1], 2, tl.int64)
    tmp90 = tmp80 < tmp89
    tmp91 = tmp88 & tmp79
    tmp92 = tl.load(in_ptr4 + (x1), tmp91 & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp103 = tmp50 >= tmp77
    tmp104 = tl.full([1], 3, tl.int64)
    tmp105 = tmp50 < tmp104
    tmp106 = tmp103 & tmp105
    tmp107 = tl.full([1], 0, tl.int64)
    tmp108 = tmp107 >= tmp107
    tmp109 = tl.full([1], 1, tl.int64)
    tmp110 = tmp107 < tmp109
    tmp111 = tmp110 & tmp106
    tmp112 = tl.full([1], -0.035, tl.float64)
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp111, tmp112, tmp113)
    tmp115 = tmp107 >= tmp109
    tmp116 = tl.full([1], 2, tl.int64)
    tmp117 = tmp107 < tmp116
    tmp118 = tmp115 & tmp106
    tmp119 = tl.load(in_ptr4 + (x1), tmp118 & xmask, eviction_policy='evict_last', other=0.0)
    tmp120 = tl.full([1], 0.5, tl.float64)
    tmp121 = tmp119 * tmp120
    tmp122 = tl.full([1], 1e-09, tl.float64)
    tmp123 = tl.maximum(tmp121, tmp122, tl.PropagateNan.ALL)
    tmp124 = -tmp123
    tmp125 = tl.full(tmp124.shape, 0.0, tmp124.dtype)
    tmp126 = tl.where(tmp118, tmp124, tmp125)
    tmp127 = tl.where(tmp110, tmp114, tmp126)
    tmp128 = tl.full([1], 0.035, tl.float64)
    tmp129 = tl.full(tmp128.shape, 0.0, tmp128.dtype)
    tmp130 = tl.where(tmp111, tmp128, tmp129)
    tmp131 = tl.full(tmp123.shape, 0.0, tmp123.dtype)
    tmp132 = tl.where(tmp118, tmp123, tmp131)
    tmp133 = tl.where(tmp110, tmp130, tmp132)
    tmp134 = tmp133 - tmp127
    tmp135 = tmp127 + tmp134
    tmp136 = tl.full(tmp135.shape, 0.0, tmp135.dtype)
    tmp137 = tl.where(tmp106, tmp135, tmp136)
    tmp138 = tmp50 >= tmp104
    tmp139 = tl.full([1], 4, tl.int64)
    tmp140 = tmp50 < tmp139
    tmp141 = tmp138 & tmp140
    tmp142 = tl.full([1], 1, tl.int64)
    tmp143 = tl.full([1], 0, tl.int64)
    tmp144 = tmp142 >= tmp143
    tmp145 = tmp142 < tmp142
    tmp146 = tmp145 & tmp141
    tmp147 = tl.full([1], -0.035, tl.float64)
    tmp148 = tl.full(tmp147.shape, 0.0, tmp147.dtype)
    tmp149 = tl.where(tmp146, tmp147, tmp148)
    tmp150 = tmp142 >= tmp142
    tmp151 = tl.full([1], 2, tl.int64)
    tmp152 = tmp142 < tmp151
    tmp153 = tmp150 & tmp141
    tmp154 = tl.load(in_ptr4 + (x1), tmp153 & xmask, eviction_policy='evict_last', other=0.0)
    tmp155 = tl.full([1], 0.5, tl.float64)
    tmp156 = tmp154 * tmp155
    tmp157 = tl.full([1], 1e-09, tl.float64)
    tmp158 = tl.maximum(tmp156, tmp157, tl.PropagateNan.ALL)
    tmp159 = -tmp158
    tmp160 = tl.full(tmp159.shape, 0.0, tmp159.dtype)
    tmp161 = tl.where(tmp153, tmp159, tmp160)
    tmp162 = tl.where(tmp145, tmp149, tmp161)
    tmp163 = tl.full(tmp162.shape, 0.0, tmp162.dtype)
    tmp164 = tl.where(tmp141, tmp162, tmp163)
    tmp165 = tmp50 >= tmp139
    tmp166 = tl.full([1], 5, tl.int64)
    tmp167 = tmp50 < tmp166
    tmp168 = tmp165 & tmp167
    tmp169 = tl.full([1], 0, tl.int64)
    tmp170 = tmp169 >= tmp169
    tmp171 = tl.full([1], 1, tl.int64)
    tmp172 = tmp169 < tmp171
    tmp173 = tmp172 & tmp168
    tmp174 = tl.full([1], -0.035, tl.float64)
    tmp175 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp176 = tl.where(tmp173, tmp174, tmp175)
    tmp177 = tmp169 >= tmp171
    tmp178 = tl.full([1], 2, tl.int64)
    tmp179 = tmp169 < tmp178
    tmp180 = tmp177 & tmp168
    tmp181 = tl.load(in_ptr4 + (x1), tmp180 & xmask, eviction_policy='evict_last', other=0.0)
    tmp182 = tl.full([1], 0.5, tl.float64)
    tmp183 = tmp181 * tmp182
    tmp184 = tl.full([1], 1e-09, tl.float64)
    tmp185 = tl.maximum(tmp183, tmp184, tl.PropagateNan.ALL)
    tmp186 = -tmp185
    tmp187 = tl.full(tmp186.shape, 0.0, tmp186.dtype)
    tmp188 = tl.where(tmp180, tmp186, tmp187)
    tmp189 = tl.where(tmp172, tmp176, tmp188)
    tmp190 = tl.full([1], 0.035, tl.float64)
    tmp191 = tl.full(tmp190.shape, 0.0, tmp190.dtype)
    tmp192 = tl.where(tmp173, tmp190, tmp191)
    tmp193 = tl.full(tmp185.shape, 0.0, tmp185.dtype)
    tmp194 = tl.where(tmp180, tmp185, tmp193)
    tmp195 = tl.where(tmp172, tmp192, tmp194)
    tmp196 = tmp195 - tmp189
    tmp197 = tmp189 + tmp196
    tmp198 = tl.full(tmp197.shape, 0.0, tmp197.dtype)
    tmp199 = tl.where(tmp168, tmp197, tmp198)
    tmp200 = tmp50 >= tmp166
    tmp201 = tl.full([1], 6, tl.int64)
    tmp202 = tmp50 < tmp201
    tmp203 = tmp200 & tmp202
    tmp204 = tl.full([1], 1, tl.int64)
    tmp205 = tl.full([1], 0, tl.int64)
    tmp206 = tmp204 >= tmp205
    tmp207 = tmp204 < tmp204
    tmp208 = tmp207 & tmp203
    tmp209 = tl.full([1], -0.035, tl.float64)
    tmp210 = tl.full(tmp209.shape, 0.0, tmp209.dtype)
    tmp211 = tl.where(tmp208, tmp209, tmp210)
    tmp212 = tmp204 >= tmp204
    tmp213 = tl.full([1], 2, tl.int64)
    tmp214 = tmp204 < tmp213
    tmp215 = tmp212 & tmp203
    tmp216 = tl.load(in_ptr4 + (x1), tmp215 & xmask, eviction_policy='evict_last', other=0.0)
    tmp217 = tl.full([1], 0.5, tl.float64)
    tmp218 = tmp216 * tmp217
    tmp219 = tl.full([1], 1e-09, tl.float64)
    tmp220 = tl.maximum(tmp218, tmp219, tl.PropagateNan.ALL)
    tmp221 = -tmp220
    tmp222 = tl.full(tmp221.shape, 0.0, tmp221.dtype)
    tmp223 = tl.where(tmp215, tmp221, tmp222)
    tmp224 = tl.where(tmp207, tmp211, tmp223)
    tmp225 = tl.full([1], 0.035, tl.float64)
    tmp226 = tl.full(tmp225.shape, 0.0, tmp225.dtype)
    tmp227 = tl.where(tmp208, tmp225, tmp226)
    tmp228 = tl.full(tmp220.shape, 0.0, tmp220.dtype)
    tmp229 = tl.where(tmp215, tmp220, tmp228)
    tmp230 = tl.where(tmp207, tmp227, tmp229)
    tmp231 = tmp230 - tmp224
    tmp232 = tmp224 + tmp231
    tmp233 = tl.full(tmp232.shape, 0.0, tmp232.dtype)
    tmp234 = tl.where(tmp203, tmp232, tmp233)
    tmp235 = tmp50 >= tmp201
    tmp236 = tl.full([1], 7, tl.int64)
    tmp237 = tmp50 < tmp236
    tmp238 = tmp235 & tmp237
    tmp239 = tl.full([1], 0, tl.int64)
    tmp240 = tmp239 >= tmp239
    tmp241 = tl.full([1], 1, tl.int64)
    tmp242 = tmp239 < tmp241
    tmp243 = tmp242 & tmp238
    tmp244 = tl.full([1], -0.035, tl.float64)
    tmp245 = tl.full(tmp244.shape, 0.0, tmp244.dtype)
    tmp246 = tl.where(tmp243, tmp244, tmp245)
    tmp247 = tmp239 >= tmp241
    tmp248 = tl.full([1], 2, tl.int64)
    tmp249 = tmp239 < tmp248
    tmp250 = tmp247 & tmp238
    tmp251 = tl.load(in_ptr4 + (x1), tmp250 & xmask, eviction_policy='evict_last', other=0.0)
    tmp252 = tl.full([1], 0.5, tl.float64)
    tmp253 = tmp251 * tmp252
    tmp254 = tl.full([1], 1e-09, tl.float64)
    tmp255 = tl.maximum(tmp253, tmp254, tl.PropagateNan.ALL)
    tmp256 = -tmp255
    tmp257 = tl.full(tmp256.shape, 0.0, tmp256.dtype)
    tmp258 = tl.where(tmp250, tmp256, tmp257)
    tmp259 = tl.where(tmp242, tmp246, tmp258)
    tmp260 = tl.full(tmp259.shape, 0.0, tmp259.dtype)
    tmp261 = tl.where(tmp238, tmp259, tmp260)
    tmp262 = tmp46 >= tmp236
    tmp263 = tl.full([1], 8, tl.int64)
    tmp264 = tmp46 < tmp263
    tmp265 = tl.full([1], 1, tl.int64)
    tmp266 = tl.full([1], 0, tl.int64)
    tmp267 = tmp265 >= tmp266
    tmp268 = tmp265 < tmp265
    tmp269 = tmp268 & tmp262
    tmp270 = tl.full([1], -0.035, tl.float64)
    tmp271 = tl.full(tmp270.shape, 0.0, tmp270.dtype)
    tmp272 = tl.where(tmp269, tmp270, tmp271)
    tmp273 = tmp265 >= tmp265
    tmp274 = tl.full([1], 2, tl.int64)
    tmp275 = tmp265 < tmp274
    tmp276 = tmp273 & tmp262
    tmp277 = tl.load(in_ptr4 + (x1), tmp276 & xmask, eviction_policy='evict_last', other=0.0)
    tmp278 = tl.full([1], 0.5, tl.float64)
    tmp279 = tmp277 * tmp278
    tmp280 = tl.full([1], 1e-09, tl.float64)
    tmp281 = tl.maximum(tmp279, tmp280, tl.PropagateNan.ALL)
    tmp282 = -tmp281
    tmp283 = tl.full(tmp282.shape, 0.0, tmp282.dtype)
    tmp284 = tl.where(tmp276, tmp282, tmp283)
    tmp285 = tl.where(tmp268, tmp272, tmp284)
    tmp286 = tl.full([1], 0.035, tl.float64)
    tmp287 = tl.full(tmp286.shape, 0.0, tmp286.dtype)
    tmp288 = tl.where(tmp269, tmp286, tmp287)
    tmp289 = tl.full(tmp281.shape, 0.0, tmp281.dtype)
    tmp290 = tl.where(tmp276, tmp281, tmp289)
    tmp291 = tl.where(tmp268, tmp288, tmp290)
    tmp292 = tmp291 - tmp285
    tmp293 = tmp285 + tmp292
    tmp294 = tl.full(tmp293.shape, 0.0, tmp293.dtype)
    tmp295 = tl.where(tmp262, tmp293, tmp294)
    tmp296 = tl.where(tmp238, tmp261, tmp295)
    tmp297 = tl.where(tmp203, tmp234, tmp296)
    tmp298 = tl.where(tmp168, tmp199, tmp297)
    tmp299 = tl.where(tmp141, tmp164, tmp298)
    tmp300 = tl.where(tmp106, tmp137, tmp299)
    tmp301 = tl.where(tmp79, tmp102, tmp300)
    tmp302 = tl.where(tmp52, tmp75, tmp301)
    tl.store(in_out_ptr0 + (x2), tmp45, xmask)
    tl.store(out_ptr0 + (x2), tmp302, xmask)
