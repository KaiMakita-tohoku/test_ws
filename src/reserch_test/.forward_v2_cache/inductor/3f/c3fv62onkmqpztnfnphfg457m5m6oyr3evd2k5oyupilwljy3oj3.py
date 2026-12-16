
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'out_ptr25': '*i1', 'out_ptr26': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 78, 'num_store': 6, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 400}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_amax_amin_any_arange_bitwise_and_bitwise_not_bitwise_or_clamp_min_cos_div_le_mul_neg_new_full_remainder_rsub_select_squeeze_stack_sub_unbind_unsqueeze_view_zeros_like_17(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr0, out_ptr1, out_ptr25, out_ptr26, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp8 = tl.load(in_ptr3 + (x0), xmask)
    tmp12 = tl.load(in_ptr4 + (x0), xmask).to(tl.int1)
    tmp14 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr6 + (x0), xmask).to(tl.int1)
    tmp22 = tl.load(in_ptr7 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr8 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp33 = tl.load(in_ptr9 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp36 = tl.load(in_ptr9 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp40 = tl.load(in_ptr9 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp59 = tl.load(in_ptr10 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr10 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp68 = tl.load(in_ptr10 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp82 = tl.load(in_ptr7 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp85 = tl.load(in_ptr9 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr9 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp92 = tl.load(in_ptr9 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp100 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp102 = tl.load(in_ptr8 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr10 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp122 = tl.load(in_ptr10 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp127 = tl.load(in_ptr10 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp146 = tl.load(in_ptr7 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp149 = tl.load(in_ptr9 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr9 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp156 = tl.load(in_ptr9 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp164 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp166 = tl.load(in_ptr8 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr10 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp186 = tl.load(in_ptr10 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp191 = tl.load(in_ptr10 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp210 = tl.load(in_ptr7 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp213 = tl.load(in_ptr9 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr9 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp220 = tl.load(in_ptr9 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp228 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp230 = tl.load(in_ptr8 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr10 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp250 = tl.load(in_ptr10 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp255 = tl.load(in_ptr10 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp274 = tl.load(in_ptr7 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp277 = tl.load(in_ptr9 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr9 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp284 = tl.load(in_ptr9 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp292 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp294 = tl.load(in_ptr8 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr10 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp314 = tl.load(in_ptr10 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp319 = tl.load(in_ptr10 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp338 = tl.load(in_ptr7 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp341 = tl.load(in_ptr9 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr9 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp348 = tl.load(in_ptr9 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp356 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp358 = tl.load(in_ptr8 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr10 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp378 = tl.load(in_ptr10 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp383 = tl.load(in_ptr10 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp402 = tl.load(in_ptr7 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp405 = tl.load(in_ptr9 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr9 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp412 = tl.load(in_ptr9 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp420 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp422 = tl.load(in_ptr8 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr10 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp442 = tl.load(in_ptr10 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp447 = tl.load(in_ptr10 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp466 = tl.load(in_ptr7 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp469 = tl.load(in_ptr9 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr9 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp476 = tl.load(in_ptr9 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp484 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp486 = tl.load(in_ptr8 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp502 = tl.load(in_ptr10 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp506 = tl.load(in_ptr10 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp511 = tl.load(in_ptr10 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp0 & tmp1
    tmp4 = tmp3 == 0
    tmp5 = tmp2 & tmp4
    tmp6 = tl.full([1], True, tl.int1)
    tmp7 = tmp5 & tmp6
    tmp9 = tl.full([1], 1.0, tl.float64)
    tmp10 = tmp9 <= tmp8
    tmp11 = tmp7 & tmp10
    tmp13 = tmp11 & tmp12
    tmp15 = tmp14 == 0
    tmp16 = tmp15 == 0
    tmp17 = tmp13 & tmp16
    tmp18 = tmp12 == 0
    tmp19 = tmp11 & tmp18
    tmp21 = tmp19 & tmp20
    tmp23 = tmp22 == 0
    tmp24 = tmp21 & tmp23
    tmp26 = tmp15 | tmp25
    tmp27 = tmp24 & tmp26
    tmp28 = tmp26 == 0
    tmp29 = tmp24 & tmp28
    tmp30 = tmp20 == 0
    tmp31 = tmp30 | tmp22
    tmp32 = tmp19 & tmp31
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp37 = tmp36.to(tl.int64)
    tmp38 = (tmp37 != 0)
    tmp39 = tmp35 | tmp38
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp39 | tmp42
    tmp44 = tmp32 & tmp43
    tmp45 = tmp27 | tmp44
    tmp46 = tl.full([1], False, tl.int1)
    tmp47 = tmp46 | tmp45
    tmp48 = tmp17 == 0
    tmp49 = tmp12 & tmp48
    tmp50 = tmp32 & tmp22
    tmp51 = tmp44 == 0
    tmp52 = tmp50 & tmp51
    tmp53 = tmp49 | tmp52
    tmp54 = tmp47 == 0
    tmp55 = tmp5 & tmp54
    tmp56 = tl.full([1], 2.0, tl.float64)
    tmp57 = tmp56 <= tmp8
    tmp58 = tmp55 & tmp57
    tmp60 = tmp59 == 0
    tmp61 = tmp60.to(tl.int64)
    tmp62 = (tmp61 != 0)
    tmp64 = tmp63 == 0
    tmp65 = tmp64.to(tl.int64)
    tmp66 = (tmp65 != 0)
    tmp67 = tmp62 | tmp66
    tmp69 = tmp68 == 0
    tmp70 = tmp69.to(tl.int64)
    tmp71 = (tmp70 != 0)
    tmp72 = tmp67 | tmp71
    tmp73 = tmp72 == 0
    tmp74 = tmp29 & tmp73
    tmp75 = tmp32 | tmp74
    tmp76 = tmp75 == 0
    tmp77 = tmp20 & tmp76
    tmp78 = tmp77 | tmp17
    tmp79 = tmp53 == 0
    tmp80 = tmp58 & tmp79
    tmp81 = tmp78 == 0
    tmp83 = tmp81 | tmp82
    tmp84 = tmp80 & tmp83
    tmp86 = tmp85.to(tl.int64)
    tmp87 = (tmp86 != 0)
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp91 | tmp94
    tmp96 = tmp84 & tmp95
    tmp97 = tmp80 & tmp78
    tmp98 = tmp82 == 0
    tmp99 = tmp97 & tmp98
    tmp101 = tmp100 == 0
    tmp103 = tmp101 | tmp102
    tmp104 = tmp99 & tmp103
    tmp105 = tmp104 | tmp96
    tmp106 = tmp47 | tmp105
    tmp107 = tmp58 & tmp53
    tmp108 = tmp101 == 0
    tmp109 = tmp107 & tmp108
    tmp110 = tmp109 == 0
    tmp111 = tmp53 & tmp110
    tmp112 = tmp84 & tmp82
    tmp113 = tmp96 == 0
    tmp114 = tmp112 & tmp113
    tmp115 = tmp111 | tmp114
    tmp116 = tmp103 == 0
    tmp117 = tmp99 & tmp116
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp123 = tmp122 == 0
    tmp124 = tmp123.to(tl.int64)
    tmp125 = (tmp124 != 0)
    tmp126 = tmp121 | tmp125
    tmp128 = tmp127 == 0
    tmp129 = tmp128.to(tl.int64)
    tmp130 = (tmp129 != 0)
    tmp131 = tmp126 | tmp130
    tmp132 = tmp131 == 0
    tmp133 = tmp117 & tmp132
    tmp134 = tmp84 | tmp133
    tmp135 = tmp134 == 0
    tmp136 = tmp78 & tmp135
    tmp137 = tmp136 | tmp109
    tmp138 = tmp106 == 0
    tmp139 = tmp5 & tmp138
    tmp140 = tl.full([1], 3.0, tl.float64)
    tmp141 = tmp140 <= tmp8
    tmp142 = tmp139 & tmp141
    tmp143 = tmp115 == 0
    tmp144 = tmp142 & tmp143
    tmp145 = tmp137 == 0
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
    tmp161 = tmp144 & tmp137
    tmp162 = tmp146 == 0
    tmp163 = tmp161 & tmp162
    tmp165 = tmp164 == 0
    tmp167 = tmp165 | tmp166
    tmp168 = tmp163 & tmp167
    tmp169 = tmp168 | tmp160
    tmp170 = tmp106 | tmp169
    tmp171 = tmp142 & tmp115
    tmp172 = tmp165 == 0
    tmp173 = tmp171 & tmp172
    tmp174 = tmp173 == 0
    tmp175 = tmp115 & tmp174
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
    tmp200 = tmp137 & tmp199
    tmp201 = tmp200 | tmp173
    tmp202 = tmp170 == 0
    tmp203 = tmp5 & tmp202
    tmp204 = tl.full([1], 4.0, tl.float64)
    tmp205 = tmp204 <= tmp8
    tmp206 = tmp203 & tmp205
    tmp207 = tmp179 == 0
    tmp208 = tmp206 & tmp207
    tmp209 = tmp201 == 0
    tmp211 = tmp209 | tmp210
    tmp212 = tmp208 & tmp211
    tmp214 = tmp213.to(tl.int64)
    tmp215 = (tmp214 != 0)
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp221 = tmp220.to(tl.int64)
    tmp222 = (tmp221 != 0)
    tmp223 = tmp219 | tmp222
    tmp224 = tmp212 & tmp223
    tmp225 = tmp208 & tmp201
    tmp226 = tmp210 == 0
    tmp227 = tmp225 & tmp226
    tmp229 = tmp228 == 0
    tmp231 = tmp229 | tmp230
    tmp232 = tmp227 & tmp231
    tmp233 = tmp232 | tmp224
    tmp234 = tmp170 | tmp233
    tmp235 = tmp206 & tmp179
    tmp236 = tmp229 == 0
    tmp237 = tmp235 & tmp236
    tmp238 = tmp237 == 0
    tmp239 = tmp179 & tmp238
    tmp240 = tmp212 & tmp210
    tmp241 = tmp224 == 0
    tmp242 = tmp240 & tmp241
    tmp243 = tmp239 | tmp242
    tmp244 = tmp231 == 0
    tmp245 = tmp227 & tmp244
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp251 = tmp250 == 0
    tmp252 = tmp251.to(tl.int64)
    tmp253 = (tmp252 != 0)
    tmp254 = tmp249 | tmp253
    tmp256 = tmp255 == 0
    tmp257 = tmp256.to(tl.int64)
    tmp258 = (tmp257 != 0)
    tmp259 = tmp254 | tmp258
    tmp260 = tmp259 == 0
    tmp261 = tmp245 & tmp260
    tmp262 = tmp212 | tmp261
    tmp263 = tmp262 == 0
    tmp264 = tmp201 & tmp263
    tmp265 = tmp264 | tmp237
    tmp266 = tmp234 == 0
    tmp267 = tmp5 & tmp266
    tmp268 = tl.full([1], 5.0, tl.float64)
    tmp269 = tmp268 <= tmp8
    tmp270 = tmp267 & tmp269
    tmp271 = tmp243 == 0
    tmp272 = tmp270 & tmp271
    tmp273 = tmp265 == 0
    tmp275 = tmp273 | tmp274
    tmp276 = tmp272 & tmp275
    tmp278 = tmp277.to(tl.int64)
    tmp279 = (tmp278 != 0)
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp285 = tmp284.to(tl.int64)
    tmp286 = (tmp285 != 0)
    tmp287 = tmp283 | tmp286
    tmp288 = tmp276 & tmp287
    tmp289 = tmp272 & tmp265
    tmp290 = tmp274 == 0
    tmp291 = tmp289 & tmp290
    tmp293 = tmp292 == 0
    tmp295 = tmp293 | tmp294
    tmp296 = tmp291 & tmp295
    tmp297 = tmp296 | tmp288
    tmp298 = tmp234 | tmp297
    tmp299 = tmp270 & tmp243
    tmp300 = tmp293 == 0
    tmp301 = tmp299 & tmp300
    tmp302 = tmp301 == 0
    tmp303 = tmp243 & tmp302
    tmp304 = tmp276 & tmp274
    tmp305 = tmp288 == 0
    tmp306 = tmp304 & tmp305
    tmp307 = tmp303 | tmp306
    tmp308 = tmp295 == 0
    tmp309 = tmp291 & tmp308
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp315 = tmp314 == 0
    tmp316 = tmp315.to(tl.int64)
    tmp317 = (tmp316 != 0)
    tmp318 = tmp313 | tmp317
    tmp320 = tmp319 == 0
    tmp321 = tmp320.to(tl.int64)
    tmp322 = (tmp321 != 0)
    tmp323 = tmp318 | tmp322
    tmp324 = tmp323 == 0
    tmp325 = tmp309 & tmp324
    tmp326 = tmp276 | tmp325
    tmp327 = tmp326 == 0
    tmp328 = tmp265 & tmp327
    tmp329 = tmp328 | tmp301
    tmp330 = tmp298 == 0
    tmp331 = tmp5 & tmp330
    tmp332 = tl.full([1], 6.0, tl.float64)
    tmp333 = tmp332 <= tmp8
    tmp334 = tmp331 & tmp333
    tmp335 = tmp307 == 0
    tmp336 = tmp334 & tmp335
    tmp337 = tmp329 == 0
    tmp339 = tmp337 | tmp338
    tmp340 = tmp336 & tmp339
    tmp342 = tmp341.to(tl.int64)
    tmp343 = (tmp342 != 0)
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp349 = tmp348.to(tl.int64)
    tmp350 = (tmp349 != 0)
    tmp351 = tmp347 | tmp350
    tmp352 = tmp340 & tmp351
    tmp353 = tmp336 & tmp329
    tmp354 = tmp338 == 0
    tmp355 = tmp353 & tmp354
    tmp357 = tmp356 == 0
    tmp359 = tmp357 | tmp358
    tmp360 = tmp355 & tmp359
    tmp361 = tmp360 | tmp352
    tmp362 = tmp298 | tmp361
    tmp363 = tmp334 & tmp307
    tmp364 = tmp357 == 0
    tmp365 = tmp363 & tmp364
    tmp366 = tmp365 == 0
    tmp367 = tmp307 & tmp366
    tmp368 = tmp340 & tmp338
    tmp369 = tmp352 == 0
    tmp370 = tmp368 & tmp369
    tmp371 = tmp367 | tmp370
    tmp372 = tmp359 == 0
    tmp373 = tmp355 & tmp372
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp379 = tmp378 == 0
    tmp380 = tmp379.to(tl.int64)
    tmp381 = (tmp380 != 0)
    tmp382 = tmp377 | tmp381
    tmp384 = tmp383 == 0
    tmp385 = tmp384.to(tl.int64)
    tmp386 = (tmp385 != 0)
    tmp387 = tmp382 | tmp386
    tmp388 = tmp387 == 0
    tmp389 = tmp373 & tmp388
    tmp390 = tmp340 | tmp389
    tmp391 = tmp390 == 0
    tmp392 = tmp329 & tmp391
    tmp393 = tmp392 | tmp365
    tmp394 = tmp362 == 0
    tmp395 = tmp5 & tmp394
    tmp396 = tl.full([1], 7.0, tl.float64)
    tmp397 = tmp396 <= tmp8
    tmp398 = tmp395 & tmp397
    tmp399 = tmp371 == 0
    tmp400 = tmp398 & tmp399
    tmp401 = tmp393 == 0
    tmp403 = tmp401 | tmp402
    tmp404 = tmp400 & tmp403
    tmp406 = tmp405.to(tl.int64)
    tmp407 = (tmp406 != 0)
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp413 = tmp412.to(tl.int64)
    tmp414 = (tmp413 != 0)
    tmp415 = tmp411 | tmp414
    tmp416 = tmp404 & tmp415
    tmp417 = tmp400 & tmp393
    tmp418 = tmp402 == 0
    tmp419 = tmp417 & tmp418
    tmp421 = tmp420 == 0
    tmp423 = tmp421 | tmp422
    tmp424 = tmp419 & tmp423
    tmp425 = tmp424 | tmp416
    tmp426 = tmp362 | tmp425
    tmp427 = tmp398 & tmp371
    tmp428 = tmp421 == 0
    tmp429 = tmp427 & tmp428
    tmp430 = tmp429 == 0
    tmp431 = tmp371 & tmp430
    tmp432 = tmp404 & tmp402
    tmp433 = tmp416 == 0
    tmp434 = tmp432 & tmp433
    tmp435 = tmp431 | tmp434
    tmp436 = tmp423 == 0
    tmp437 = tmp419 & tmp436
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp443 = tmp442 == 0
    tmp444 = tmp443.to(tl.int64)
    tmp445 = (tmp444 != 0)
    tmp446 = tmp441 | tmp445
    tmp448 = tmp447 == 0
    tmp449 = tmp448.to(tl.int64)
    tmp450 = (tmp449 != 0)
    tmp451 = tmp446 | tmp450
    tmp452 = tmp451 == 0
    tmp453 = tmp437 & tmp452
    tmp454 = tmp404 | tmp453
    tmp455 = tmp454 == 0
    tmp456 = tmp393 & tmp455
    tmp457 = tmp456 | tmp429
    tmp458 = tmp426 == 0
    tmp459 = tmp5 & tmp458
    tmp460 = tl.full([1], 8.0, tl.float64)
    tmp461 = tmp460 <= tmp8
    tmp462 = tmp459 & tmp461
    tmp463 = tmp435 == 0
    tmp464 = tmp462 & tmp463
    tmp465 = tmp457 == 0
    tmp467 = tmp465 | tmp466
    tmp468 = tmp464 & tmp467
    tmp470 = tmp469.to(tl.int64)
    tmp471 = (tmp470 != 0)
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp477 = tmp476.to(tl.int64)
    tmp478 = (tmp477 != 0)
    tmp479 = tmp475 | tmp478
    tmp480 = tmp468 & tmp479
    tmp481 = tmp464 & tmp457
    tmp482 = tmp466 == 0
    tmp483 = tmp481 & tmp482
    tmp485 = tmp484 == 0
    tmp487 = tmp485 | tmp486
    tmp488 = tmp483 & tmp487
    tmp489 = tmp488 | tmp480
    tmp490 = tmp426 | tmp489
    tmp491 = tmp462 & tmp435
    tmp492 = tmp485 == 0
    tmp493 = tmp491 & tmp492
    tmp494 = tmp493 == 0
    tmp495 = tmp435 & tmp494
    tmp496 = tmp468 & tmp466
    tmp497 = tmp480 == 0
    tmp498 = tmp496 & tmp497
    tmp499 = tmp495 | tmp498
    tmp500 = tmp487 == 0
    tmp501 = tmp483 & tmp500
    tmp503 = tmp502 == 0
    tmp504 = tmp503.to(tl.int64)
    tmp505 = (tmp504 != 0)
    tmp507 = tmp506 == 0
    tmp508 = tmp507.to(tl.int64)
    tmp509 = (tmp508 != 0)
    tmp510 = tmp505 | tmp509
    tmp512 = tmp511 == 0
    tmp513 = tmp512.to(tl.int64)
    tmp514 = (tmp513 != 0)
    tmp515 = tmp510 | tmp514
    tmp516 = tmp515 == 0
    tmp517 = tmp501 & tmp516
    tmp518 = tmp468 | tmp517
    tmp519 = tmp518 == 0
    tmp520 = tmp457 & tmp519
    tmp521 = tmp520 | tmp493
    tmp522 = tmp490 == 0
    tmp523 = tmp5 & tmp522
    tmp524 = tl.full([1], 9.0, tl.float64)
    tmp525 = tmp524 <= tmp8
    tmp526 = tmp523 & tmp525
    tl.store(out_ptr0 + (x0), tmp5, xmask)
    tl.store(out_ptr1 + (x0), tmp5, xmask)
    tl.store(in_out_ptr0 + (x0), tmp490, xmask)
    tl.store(out_ptr25 + (x0), tmp499, xmask)
    tl.store(in_out_ptr8 + (x0), tmp521, xmask)
    tl.store(out_ptr26 + (x0), tmp526, xmask)
