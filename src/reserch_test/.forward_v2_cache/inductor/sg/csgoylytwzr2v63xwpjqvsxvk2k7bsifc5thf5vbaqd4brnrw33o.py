
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*fp64', 'out_ptr22': '*i1', 'out_ptr23': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 80, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 368}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_select_squeeze_22(in_out_ptr0, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.load(in_ptr4 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp12 = tl.load(in_ptr4 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp16 = tl.load(in_ptr4 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp21 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp27 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr7 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp47 = tl.load(in_ptr7 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr7 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp63 = tl.load(in_ptr8 + (x0), xmask).to(tl.int1)
    tmp64 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp66 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr11 + (x0), xmask)
    tmp78 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp81 = tl.load(in_ptr4 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr4 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr4 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr5 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp114 = tl.load(in_ptr7 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp118 = tl.load(in_ptr7 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp123 = tl.load(in_ptr7 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp142 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp145 = tl.load(in_ptr4 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp148 = tl.load(in_ptr4 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp152 = tl.load(in_ptr4 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp160 = tl.load(in_ptr5 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp162 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp178 = tl.load(in_ptr7 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp182 = tl.load(in_ptr7 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp187 = tl.load(in_ptr7 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp206 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp209 = tl.load(in_ptr4 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp212 = tl.load(in_ptr4 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp216 = tl.load(in_ptr4 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp224 = tl.load(in_ptr5 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp226 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp242 = tl.load(in_ptr7 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp246 = tl.load(in_ptr7 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp251 = tl.load(in_ptr7 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp270 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr4 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp276 = tl.load(in_ptr4 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp280 = tl.load(in_ptr4 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp288 = tl.load(in_ptr5 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp290 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp306 = tl.load(in_ptr7 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp310 = tl.load(in_ptr7 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp315 = tl.load(in_ptr7 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp334 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp337 = tl.load(in_ptr4 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp340 = tl.load(in_ptr4 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr4 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp352 = tl.load(in_ptr5 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp354 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp370 = tl.load(in_ptr7 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr7 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp379 = tl.load(in_ptr7 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp398 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp401 = tl.load(in_ptr4 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp404 = tl.load(in_ptr4 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp408 = tl.load(in_ptr4 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp416 = tl.load(in_ptr5 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp418 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp434 = tl.load(in_ptr7 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp438 = tl.load(in_ptr7 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp443 = tl.load(in_ptr7 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp462 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp465 = tl.load(in_ptr4 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr4 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr4 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp480 = tl.load(in_ptr5 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp482 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp498 = tl.load(in_ptr7 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp502 = tl.load(in_ptr7 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp507 = tl.load(in_ptr7 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp7 = tmp5 | tmp6
    tmp8 = tmp3 & tmp7
    tmp10 = tmp9.to(tl.int64)
    tmp11 = (tmp10 != 0)
    tmp13 = tmp12.to(tl.int64)
    tmp14 = (tmp13 != 0)
    tmp15 = tmp11 | tmp14
    tmp17 = tmp16.to(tl.int64)
    tmp18 = (tmp17 != 0)
    tmp19 = tmp15 | tmp18
    tmp20 = tmp8 & tmp19
    tmp22 = tmp3 & tmp4
    tmp23 = tmp6 == 0
    tmp24 = tmp22 & tmp23
    tmp26 = tmp25 == 0
    tmp28 = tmp26 | tmp27
    tmp29 = tmp24 & tmp28
    tmp30 = tmp29 | tmp20
    tmp31 = tmp21 | tmp30
    tmp32 = tmp0 & tmp1
    tmp33 = tmp26 == 0
    tmp34 = tmp32 & tmp33
    tmp35 = tmp34 == 0
    tmp36 = tmp1 & tmp35
    tmp37 = tmp8 & tmp6
    tmp38 = tmp20 == 0
    tmp39 = tmp37 & tmp38
    tmp40 = tmp36 | tmp39
    tmp41 = tmp28 == 0
    tmp42 = tmp24 & tmp41
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp48 = tmp47 == 0
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp51 = tmp46 | tmp50
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp51 | tmp55
    tmp57 = tmp56 == 0
    tmp58 = tmp42 & tmp57
    tmp59 = tmp8 | tmp58
    tmp60 = tmp59 == 0
    tmp61 = tmp4 & tmp60
    tmp62 = tmp61 | tmp34
    tmp65 = tmp63 & tmp64
    tmp67 = tmp66 == 0
    tmp68 = tmp65 & tmp67
    tmp69 = tmp31 == 0
    tmp70 = tmp68 & tmp69
    tmp72 = tl.full([1], 18.0, tl.float64)
    tmp73 = tmp72 <= tmp71
    tmp74 = tmp70 & tmp73
    tmp75 = tmp40 == 0
    tmp76 = tmp74 & tmp75
    tmp77 = tmp62 == 0
    tmp79 = tmp77 | tmp78
    tmp80 = tmp76 & tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp89 = tmp88.to(tl.int64)
    tmp90 = (tmp89 != 0)
    tmp91 = tmp87 | tmp90
    tmp92 = tmp80 & tmp91
    tmp93 = tmp76 & tmp62
    tmp94 = tmp78 == 0
    tmp95 = tmp93 & tmp94
    tmp97 = tmp96 == 0
    tmp99 = tmp97 | tmp98
    tmp100 = tmp95 & tmp99
    tmp101 = tmp100 | tmp92
    tmp102 = tmp31 | tmp101
    tmp103 = tmp74 & tmp40
    tmp104 = tmp97 == 0
    tmp105 = tmp103 & tmp104
    tmp106 = tmp105 == 0
    tmp107 = tmp40 & tmp106
    tmp108 = tmp80 & tmp78
    tmp109 = tmp92 == 0
    tmp110 = tmp108 & tmp109
    tmp111 = tmp107 | tmp110
    tmp112 = tmp99 == 0
    tmp113 = tmp95 & tmp112
    tmp115 = tmp114 == 0
    tmp116 = tmp115.to(tl.int64)
    tmp117 = (tmp116 != 0)
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp122 = tmp117 | tmp121
    tmp124 = tmp123 == 0
    tmp125 = tmp124.to(tl.int64)
    tmp126 = (tmp125 != 0)
    tmp127 = tmp122 | tmp126
    tmp128 = tmp127 == 0
    tmp129 = tmp113 & tmp128
    tmp130 = tmp80 | tmp129
    tmp131 = tmp130 == 0
    tmp132 = tmp62 & tmp131
    tmp133 = tmp132 | tmp105
    tmp134 = tmp102 == 0
    tmp135 = tmp68 & tmp134
    tmp136 = tl.full([1], 19.0, tl.float64)
    tmp137 = tmp136 <= tmp71
    tmp138 = tmp135 & tmp137
    tmp139 = tmp111 == 0
    tmp140 = tmp138 & tmp139
    tmp141 = tmp133 == 0
    tmp143 = tmp141 | tmp142
    tmp144 = tmp140 & tmp143
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp147 | tmp150
    tmp153 = tmp152.to(tl.int64)
    tmp154 = (tmp153 != 0)
    tmp155 = tmp151 | tmp154
    tmp156 = tmp144 & tmp155
    tmp157 = tmp140 & tmp133
    tmp158 = tmp142 == 0
    tmp159 = tmp157 & tmp158
    tmp161 = tmp160 == 0
    tmp163 = tmp161 | tmp162
    tmp164 = tmp159 & tmp163
    tmp165 = tmp164 | tmp156
    tmp166 = tmp102 | tmp165
    tmp167 = tmp138 & tmp111
    tmp168 = tmp161 == 0
    tmp169 = tmp167 & tmp168
    tmp170 = tmp169 == 0
    tmp171 = tmp111 & tmp170
    tmp172 = tmp144 & tmp142
    tmp173 = tmp156 == 0
    tmp174 = tmp172 & tmp173
    tmp175 = tmp171 | tmp174
    tmp176 = tmp163 == 0
    tmp177 = tmp159 & tmp176
    tmp179 = tmp178 == 0
    tmp180 = tmp179.to(tl.int64)
    tmp181 = (tmp180 != 0)
    tmp183 = tmp182 == 0
    tmp184 = tmp183.to(tl.int64)
    tmp185 = (tmp184 != 0)
    tmp186 = tmp181 | tmp185
    tmp188 = tmp187 == 0
    tmp189 = tmp188.to(tl.int64)
    tmp190 = (tmp189 != 0)
    tmp191 = tmp186 | tmp190
    tmp192 = tmp191 == 0
    tmp193 = tmp177 & tmp192
    tmp194 = tmp144 | tmp193
    tmp195 = tmp194 == 0
    tmp196 = tmp133 & tmp195
    tmp197 = tmp196 | tmp169
    tmp198 = tmp166 == 0
    tmp199 = tmp68 & tmp198
    tmp200 = tl.full([1], 20.0, tl.float64)
    tmp201 = tmp200 <= tmp71
    tmp202 = tmp199 & tmp201
    tmp203 = tmp175 == 0
    tmp204 = tmp202 & tmp203
    tmp205 = tmp197 == 0
    tmp207 = tmp205 | tmp206
    tmp208 = tmp204 & tmp207
    tmp210 = tmp209.to(tl.int64)
    tmp211 = (tmp210 != 0)
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tmp211 | tmp214
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp219 = tmp215 | tmp218
    tmp220 = tmp208 & tmp219
    tmp221 = tmp204 & tmp197
    tmp222 = tmp206 == 0
    tmp223 = tmp221 & tmp222
    tmp225 = tmp224 == 0
    tmp227 = tmp225 | tmp226
    tmp228 = tmp223 & tmp227
    tmp229 = tmp228 | tmp220
    tmp230 = tmp166 | tmp229
    tmp231 = tmp202 & tmp175
    tmp232 = tmp225 == 0
    tmp233 = tmp231 & tmp232
    tmp234 = tmp233 == 0
    tmp235 = tmp175 & tmp234
    tmp236 = tmp208 & tmp206
    tmp237 = tmp220 == 0
    tmp238 = tmp236 & tmp237
    tmp239 = tmp235 | tmp238
    tmp240 = tmp227 == 0
    tmp241 = tmp223 & tmp240
    tmp243 = tmp242 == 0
    tmp244 = tmp243.to(tl.int64)
    tmp245 = (tmp244 != 0)
    tmp247 = tmp246 == 0
    tmp248 = tmp247.to(tl.int64)
    tmp249 = (tmp248 != 0)
    tmp250 = tmp245 | tmp249
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp250 | tmp254
    tmp256 = tmp255 == 0
    tmp257 = tmp241 & tmp256
    tmp258 = tmp208 | tmp257
    tmp259 = tmp258 == 0
    tmp260 = tmp197 & tmp259
    tmp261 = tmp260 | tmp233
    tmp262 = tmp230 == 0
    tmp263 = tmp68 & tmp262
    tmp264 = tl.full([1], 21.0, tl.float64)
    tmp265 = tmp264 <= tmp71
    tmp266 = tmp263 & tmp265
    tmp267 = tmp239 == 0
    tmp268 = tmp266 & tmp267
    tmp269 = tmp261 == 0
    tmp271 = tmp269 | tmp270
    tmp272 = tmp268 & tmp271
    tmp274 = tmp273.to(tl.int64)
    tmp275 = (tmp274 != 0)
    tmp277 = tmp276.to(tl.int64)
    tmp278 = (tmp277 != 0)
    tmp279 = tmp275 | tmp278
    tmp281 = tmp280.to(tl.int64)
    tmp282 = (tmp281 != 0)
    tmp283 = tmp279 | tmp282
    tmp284 = tmp272 & tmp283
    tmp285 = tmp268 & tmp261
    tmp286 = tmp270 == 0
    tmp287 = tmp285 & tmp286
    tmp289 = tmp288 == 0
    tmp291 = tmp289 | tmp290
    tmp292 = tmp287 & tmp291
    tmp293 = tmp292 | tmp284
    tmp294 = tmp230 | tmp293
    tmp295 = tmp266 & tmp239
    tmp296 = tmp289 == 0
    tmp297 = tmp295 & tmp296
    tmp298 = tmp297 == 0
    tmp299 = tmp239 & tmp298
    tmp300 = tmp272 & tmp270
    tmp301 = tmp284 == 0
    tmp302 = tmp300 & tmp301
    tmp303 = tmp299 | tmp302
    tmp304 = tmp291 == 0
    tmp305 = tmp287 & tmp304
    tmp307 = tmp306 == 0
    tmp308 = tmp307.to(tl.int64)
    tmp309 = (tmp308 != 0)
    tmp311 = tmp310 == 0
    tmp312 = tmp311.to(tl.int64)
    tmp313 = (tmp312 != 0)
    tmp314 = tmp309 | tmp313
    tmp316 = tmp315 == 0
    tmp317 = tmp316.to(tl.int64)
    tmp318 = (tmp317 != 0)
    tmp319 = tmp314 | tmp318
    tmp320 = tmp319 == 0
    tmp321 = tmp305 & tmp320
    tmp322 = tmp272 | tmp321
    tmp323 = tmp322 == 0
    tmp324 = tmp261 & tmp323
    tmp325 = tmp324 | tmp297
    tmp326 = tmp294 == 0
    tmp327 = tmp68 & tmp326
    tmp328 = tl.full([1], 22.0, tl.float64)
    tmp329 = tmp328 <= tmp71
    tmp330 = tmp327 & tmp329
    tmp331 = tmp303 == 0
    tmp332 = tmp330 & tmp331
    tmp333 = tmp325 == 0
    tmp335 = tmp333 | tmp334
    tmp336 = tmp332 & tmp335
    tmp338 = tmp337.to(tl.int64)
    tmp339 = (tmp338 != 0)
    tmp341 = tmp340.to(tl.int64)
    tmp342 = (tmp341 != 0)
    tmp343 = tmp339 | tmp342
    tmp345 = tmp344.to(tl.int64)
    tmp346 = (tmp345 != 0)
    tmp347 = tmp343 | tmp346
    tmp348 = tmp336 & tmp347
    tmp349 = tmp332 & tmp325
    tmp350 = tmp334 == 0
    tmp351 = tmp349 & tmp350
    tmp353 = tmp352 == 0
    tmp355 = tmp353 | tmp354
    tmp356 = tmp351 & tmp355
    tmp357 = tmp356 | tmp348
    tmp358 = tmp294 | tmp357
    tmp359 = tmp330 & tmp303
    tmp360 = tmp353 == 0
    tmp361 = tmp359 & tmp360
    tmp362 = tmp361 == 0
    tmp363 = tmp303 & tmp362
    tmp364 = tmp336 & tmp334
    tmp365 = tmp348 == 0
    tmp366 = tmp364 & tmp365
    tmp367 = tmp363 | tmp366
    tmp368 = tmp355 == 0
    tmp369 = tmp351 & tmp368
    tmp371 = tmp370 == 0
    tmp372 = tmp371.to(tl.int64)
    tmp373 = (tmp372 != 0)
    tmp375 = tmp374 == 0
    tmp376 = tmp375.to(tl.int64)
    tmp377 = (tmp376 != 0)
    tmp378 = tmp373 | tmp377
    tmp380 = tmp379 == 0
    tmp381 = tmp380.to(tl.int64)
    tmp382 = (tmp381 != 0)
    tmp383 = tmp378 | tmp382
    tmp384 = tmp383 == 0
    tmp385 = tmp369 & tmp384
    tmp386 = tmp336 | tmp385
    tmp387 = tmp386 == 0
    tmp388 = tmp325 & tmp387
    tmp389 = tmp388 | tmp361
    tmp390 = tmp358 == 0
    tmp391 = tmp68 & tmp390
    tmp392 = tl.full([1], 23.0, tl.float64)
    tmp393 = tmp392 <= tmp71
    tmp394 = tmp391 & tmp393
    tmp395 = tmp367 == 0
    tmp396 = tmp394 & tmp395
    tmp397 = tmp389 == 0
    tmp399 = tmp397 | tmp398
    tmp400 = tmp396 & tmp399
    tmp402 = tmp401.to(tl.int64)
    tmp403 = (tmp402 != 0)
    tmp405 = tmp404.to(tl.int64)
    tmp406 = (tmp405 != 0)
    tmp407 = tmp403 | tmp406
    tmp409 = tmp408.to(tl.int64)
    tmp410 = (tmp409 != 0)
    tmp411 = tmp407 | tmp410
    tmp412 = tmp400 & tmp411
    tmp413 = tmp396 & tmp389
    tmp414 = tmp398 == 0
    tmp415 = tmp413 & tmp414
    tmp417 = tmp416 == 0
    tmp419 = tmp417 | tmp418
    tmp420 = tmp415 & tmp419
    tmp421 = tmp420 | tmp412
    tmp422 = tmp358 | tmp421
    tmp423 = tmp394 & tmp367
    tmp424 = tmp417 == 0
    tmp425 = tmp423 & tmp424
    tmp426 = tmp425 == 0
    tmp427 = tmp367 & tmp426
    tmp428 = tmp400 & tmp398
    tmp429 = tmp412 == 0
    tmp430 = tmp428 & tmp429
    tmp431 = tmp427 | tmp430
    tmp432 = tmp419 == 0
    tmp433 = tmp415 & tmp432
    tmp435 = tmp434 == 0
    tmp436 = tmp435.to(tl.int64)
    tmp437 = (tmp436 != 0)
    tmp439 = tmp438 == 0
    tmp440 = tmp439.to(tl.int64)
    tmp441 = (tmp440 != 0)
    tmp442 = tmp437 | tmp441
    tmp444 = tmp443 == 0
    tmp445 = tmp444.to(tl.int64)
    tmp446 = (tmp445 != 0)
    tmp447 = tmp442 | tmp446
    tmp448 = tmp447 == 0
    tmp449 = tmp433 & tmp448
    tmp450 = tmp400 | tmp449
    tmp451 = tmp450 == 0
    tmp452 = tmp389 & tmp451
    tmp453 = tmp452 | tmp425
    tmp454 = tmp422 == 0
    tmp455 = tmp68 & tmp454
    tmp456 = tl.full([1], 24.0, tl.float64)
    tmp457 = tmp456 <= tmp71
    tmp458 = tmp455 & tmp457
    tmp459 = tmp431 == 0
    tmp460 = tmp458 & tmp459
    tmp461 = tmp453 == 0
    tmp463 = tmp461 | tmp462
    tmp464 = tmp460 & tmp463
    tmp466 = tmp465.to(tl.int64)
    tmp467 = (tmp466 != 0)
    tmp469 = tmp468.to(tl.int64)
    tmp470 = (tmp469 != 0)
    tmp471 = tmp467 | tmp470
    tmp473 = tmp472.to(tl.int64)
    tmp474 = (tmp473 != 0)
    tmp475 = tmp471 | tmp474
    tmp476 = tmp464 & tmp475
    tmp477 = tmp460 & tmp453
    tmp478 = tmp462 == 0
    tmp479 = tmp477 & tmp478
    tmp481 = tmp480 == 0
    tmp483 = tmp481 | tmp482
    tmp484 = tmp479 & tmp483
    tmp485 = tmp484 | tmp476
    tmp486 = tmp422 | tmp485
    tmp487 = tmp458 & tmp431
    tmp488 = tmp481 == 0
    tmp489 = tmp487 & tmp488
    tmp490 = tmp489 == 0
    tmp491 = tmp431 & tmp490
    tmp492 = tmp464 & tmp462
    tmp493 = tmp476 == 0
    tmp494 = tmp492 & tmp493
    tmp495 = tmp491 | tmp494
    tmp496 = tmp483 == 0
    tmp497 = tmp479 & tmp496
    tmp499 = tmp498 == 0
    tmp500 = tmp499.to(tl.int64)
    tmp501 = (tmp500 != 0)
    tmp503 = tmp502 == 0
    tmp504 = tmp503.to(tl.int64)
    tmp505 = (tmp504 != 0)
    tmp506 = tmp501 | tmp505
    tmp508 = tmp507 == 0
    tmp509 = tmp508.to(tl.int64)
    tmp510 = (tmp509 != 0)
    tmp511 = tmp506 | tmp510
    tmp512 = tmp511 == 0
    tmp513 = tmp497 & tmp512
    tmp514 = tmp464 | tmp513
    tmp515 = tmp514 == 0
    tmp516 = tmp453 & tmp515
    tmp517 = tmp516 | tmp489
    tmp518 = tmp486 == 0
    tmp519 = tmp68 & tmp518
    tmp520 = tl.full([1], 25.0, tl.float64)
    tmp521 = tmp520 <= tmp71
    tmp522 = tmp519 & tmp521
    tl.store(in_out_ptr0 + (x0), tmp486, xmask)
    tl.store(out_ptr22 + (x0), tmp495, xmask)
    tl.store(in_out_ptr8 + (x0), tmp517, xmask)
    tl.store(out_ptr23 + (x0), tmp522, xmask)
