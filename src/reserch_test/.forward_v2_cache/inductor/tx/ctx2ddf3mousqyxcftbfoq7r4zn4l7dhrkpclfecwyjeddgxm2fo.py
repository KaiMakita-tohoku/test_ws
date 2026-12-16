
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*i1', 'in_out_ptr8': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*i1', 'in_ptr7': '*i1', 'in_ptr8': '*i1', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*i1', 'in_ptr12': '*i1', 'in_ptr13': '*i1', 'in_ptr14': '*fp64', 'out_ptr30': '*i1', 'out_ptr31': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_lt_select_squeeze_sub_unsqueeze_29', 'mutated_arg_names': ['in_out_ptr1', 'in_out_ptr8'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 90, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 23552}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_any_arange_bitwise_and_bitwise_not_bitwise_or_le_lt_select_squeeze_sub_unsqueeze_29(in_out_ptr1, in_out_ptr8, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr30, out_ptr31, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp6 = tl.load(in_ptr3 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp7 = tl.load(in_ptr4 + (2*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr5 + (2*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr6 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp17 = tl.load(in_ptr7 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp19 = tl.load(in_ptr8 + (8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp34 = tl.load(in_ptr9 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp38 = tl.load(in_ptr9 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp43 = tl.load(in_ptr9 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp52 = tl.load(in_ptr10 + (24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp56 = tl.load(in_ptr10 + (1 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp61 = tl.load(in_ptr10 + (2 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp72 = tl.load(in_out_ptr1 + (x0), xmask).to(tl.int1)
    tmp75 = tl.load(in_ptr11 + (x0), xmask).to(tl.int1)
    tmp76 = tl.load(in_ptr12 + (x0), xmask).to(tl.int1)
    tmp78 = tl.load(in_ptr13 + (x0), xmask).to(tl.int1)
    tmp83 = tl.load(in_ptr14 + (x0), xmask)
    tmp90 = tl.load(in_ptr3 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp92 = tl.load(in_ptr6 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp96 = tl.load(in_ptr7 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp98 = tl.load(in_ptr8 + (1 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp113 = tl.load(in_ptr9 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp117 = tl.load(in_ptr9 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp122 = tl.load(in_ptr9 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp131 = tl.load(in_ptr10 + (3 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp135 = tl.load(in_ptr10 + (4 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp140 = tl.load(in_ptr10 + (5 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp161 = tl.load(in_ptr3 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp163 = tl.load(in_ptr6 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp167 = tl.load(in_ptr7 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp169 = tl.load(in_ptr8 + (2 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp184 = tl.load(in_ptr9 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp188 = tl.load(in_ptr9 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp193 = tl.load(in_ptr9 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp202 = tl.load(in_ptr10 + (6 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp206 = tl.load(in_ptr10 + (7 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp211 = tl.load(in_ptr10 + (8 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp232 = tl.load(in_ptr3 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp234 = tl.load(in_ptr6 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp238 = tl.load(in_ptr7 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp240 = tl.load(in_ptr8 + (3 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp255 = tl.load(in_ptr9 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp259 = tl.load(in_ptr9 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp264 = tl.load(in_ptr9 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp273 = tl.load(in_ptr10 + (9 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp277 = tl.load(in_ptr10 + (10 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp282 = tl.load(in_ptr10 + (11 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp303 = tl.load(in_ptr3 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp305 = tl.load(in_ptr6 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp309 = tl.load(in_ptr7 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp311 = tl.load(in_ptr8 + (4 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp326 = tl.load(in_ptr9 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp330 = tl.load(in_ptr9 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp335 = tl.load(in_ptr9 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp344 = tl.load(in_ptr10 + (12 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp348 = tl.load(in_ptr10 + (13 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp353 = tl.load(in_ptr10 + (14 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp374 = tl.load(in_ptr3 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp376 = tl.load(in_ptr6 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp380 = tl.load(in_ptr7 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp382 = tl.load(in_ptr8 + (5 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp397 = tl.load(in_ptr9 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp401 = tl.load(in_ptr9 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp406 = tl.load(in_ptr9 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp415 = tl.load(in_ptr10 + (15 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp419 = tl.load(in_ptr10 + (16 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp424 = tl.load(in_ptr10 + (17 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp445 = tl.load(in_ptr3 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp447 = tl.load(in_ptr6 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp451 = tl.load(in_ptr7 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp453 = tl.load(in_ptr8 + (6 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp468 = tl.load(in_ptr9 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp472 = tl.load(in_ptr9 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp477 = tl.load(in_ptr9 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp486 = tl.load(in_ptr10 + (18 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp490 = tl.load(in_ptr10 + (19 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp495 = tl.load(in_ptr10 + (20 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp516 = tl.load(in_ptr3 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp518 = tl.load(in_ptr6 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp522 = tl.load(in_ptr7 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp524 = tl.load(in_ptr8 + (7 + 8*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp539 = tl.load(in_ptr9 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp543 = tl.load(in_ptr9 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp548 = tl.load(in_ptr9 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp557 = tl.load(in_ptr10 + (21 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp561 = tl.load(in_ptr10 + (22 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp566 = tl.load(in_ptr10 + (23 + 24*x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp3 & tmp4
    tmp9 = tl.full([1], 1e-10, tl.float64)
    tmp10 = tmp8 - tmp9
    tmp11 = tmp7 < tmp10
    tmp12 = tmp6 & tmp11
    tmp14 = tmp12 & tmp13
    tmp15 = tmp14 == 0
    tmp16 = tmp5 & tmp15
    tmp18 = tmp17 == 0
    tmp20 = tmp19 == 0
    tmp21 = tmp18 | tmp20
    tmp22 = tmp16 & tmp21
    tmp23 = tmp21 == 0
    tmp24 = tmp16 & tmp23
    tmp25 = tmp4 == 0
    tmp26 = tmp25 | tmp14
    tmp27 = tmp3 & tmp26
    tmp28 = tmp0 & tmp1
    tmp29 = tmp18 == 0
    tmp30 = tmp28 & tmp29
    tmp31 = tmp30 == 0
    tmp32 = tmp1 & tmp31
    tmp33 = tmp27 & tmp14
    tmp35 = tmp34 == 0
    tmp36 = tmp35.to(tl.int64)
    tmp37 = (tmp36 != 0)
    tmp39 = tmp38 == 0
    tmp40 = tmp39.to(tl.int64)
    tmp41 = (tmp40 != 0)
    tmp42 = tmp37 | tmp41
    tmp44 = tmp43 == 0
    tmp45 = tmp44.to(tl.int64)
    tmp46 = (tmp45 != 0)
    tmp47 = tmp42 | tmp46
    tmp48 = tmp27 & tmp47
    tmp49 = tmp48 == 0
    tmp50 = tmp33 & tmp49
    tmp51 = tmp32 | tmp50
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp57 = tmp56 == 0
    tmp58 = tmp57.to(tl.int64)
    tmp59 = (tmp58 != 0)
    tmp60 = tmp55 | tmp59
    tmp62 = tmp61 == 0
    tmp63 = tmp62.to(tl.int64)
    tmp64 = (tmp63 != 0)
    tmp65 = tmp60 | tmp64
    tmp66 = tmp65 == 0
    tmp67 = tmp24 & tmp66
    tmp68 = tmp27 | tmp67
    tmp69 = tmp68 == 0
    tmp70 = tmp4 & tmp69
    tmp71 = tmp70 | tmp30
    tmp73 = tmp22 | tmp48
    tmp74 = tmp72 | tmp73
    tmp77 = tmp75 & tmp76
    tmp79 = tmp78 == 0
    tmp80 = tmp77 & tmp79
    tmp81 = tmp74 == 0
    tmp82 = tmp80 & tmp81
    tmp84 = tl.full([1], 18.0, tl.float64)
    tmp85 = tmp84 <= tmp83
    tmp86 = tmp82 & tmp85
    tmp87 = tmp51 == 0
    tmp88 = tmp86 & tmp87
    tmp89 = tmp88 & tmp71
    tmp91 = tmp90 & tmp11
    tmp93 = tmp91 & tmp92
    tmp94 = tmp93 == 0
    tmp95 = tmp89 & tmp94
    tmp97 = tmp96 == 0
    tmp99 = tmp98 == 0
    tmp100 = tmp97 | tmp99
    tmp101 = tmp95 & tmp100
    tmp102 = tmp100 == 0
    tmp103 = tmp95 & tmp102
    tmp104 = tmp71 == 0
    tmp105 = tmp104 | tmp93
    tmp106 = tmp88 & tmp105
    tmp107 = tmp86 & tmp51
    tmp108 = tmp97 == 0
    tmp109 = tmp107 & tmp108
    tmp110 = tmp109 == 0
    tmp111 = tmp51 & tmp110
    tmp112 = tmp106 & tmp93
    tmp114 = tmp113 == 0
    tmp115 = tmp114.to(tl.int64)
    tmp116 = (tmp115 != 0)
    tmp118 = tmp117 == 0
    tmp119 = tmp118.to(tl.int64)
    tmp120 = (tmp119 != 0)
    tmp121 = tmp116 | tmp120
    tmp123 = tmp122 == 0
    tmp124 = tmp123.to(tl.int64)
    tmp125 = (tmp124 != 0)
    tmp126 = tmp121 | tmp125
    tmp127 = tmp106 & tmp126
    tmp128 = tmp127 == 0
    tmp129 = tmp112 & tmp128
    tmp130 = tmp111 | tmp129
    tmp132 = tmp131 == 0
    tmp133 = tmp132.to(tl.int64)
    tmp134 = (tmp133 != 0)
    tmp136 = tmp135 == 0
    tmp137 = tmp136.to(tl.int64)
    tmp138 = (tmp137 != 0)
    tmp139 = tmp134 | tmp138
    tmp141 = tmp140 == 0
    tmp142 = tmp141.to(tl.int64)
    tmp143 = (tmp142 != 0)
    tmp144 = tmp139 | tmp143
    tmp145 = tmp144 == 0
    tmp146 = tmp103 & tmp145
    tmp147 = tmp106 | tmp146
    tmp148 = tmp147 == 0
    tmp149 = tmp71 & tmp148
    tmp150 = tmp149 | tmp109
    tmp151 = tmp101 | tmp127
    tmp152 = tmp74 | tmp151
    tmp153 = tmp152 == 0
    tmp154 = tmp80 & tmp153
    tmp155 = tl.full([1], 19.0, tl.float64)
    tmp156 = tmp155 <= tmp83
    tmp157 = tmp154 & tmp156
    tmp158 = tmp130 == 0
    tmp159 = tmp157 & tmp158
    tmp160 = tmp159 & tmp150
    tmp162 = tmp161 & tmp11
    tmp164 = tmp162 & tmp163
    tmp165 = tmp164 == 0
    tmp166 = tmp160 & tmp165
    tmp168 = tmp167 == 0
    tmp170 = tmp169 == 0
    tmp171 = tmp168 | tmp170
    tmp172 = tmp166 & tmp171
    tmp173 = tmp171 == 0
    tmp174 = tmp166 & tmp173
    tmp175 = tmp150 == 0
    tmp176 = tmp175 | tmp164
    tmp177 = tmp159 & tmp176
    tmp178 = tmp157 & tmp130
    tmp179 = tmp168 == 0
    tmp180 = tmp178 & tmp179
    tmp181 = tmp180 == 0
    tmp182 = tmp130 & tmp181
    tmp183 = tmp177 & tmp164
    tmp185 = tmp184 == 0
    tmp186 = tmp185.to(tl.int64)
    tmp187 = (tmp186 != 0)
    tmp189 = tmp188 == 0
    tmp190 = tmp189.to(tl.int64)
    tmp191 = (tmp190 != 0)
    tmp192 = tmp187 | tmp191
    tmp194 = tmp193 == 0
    tmp195 = tmp194.to(tl.int64)
    tmp196 = (tmp195 != 0)
    tmp197 = tmp192 | tmp196
    tmp198 = tmp177 & tmp197
    tmp199 = tmp198 == 0
    tmp200 = tmp183 & tmp199
    tmp201 = tmp182 | tmp200
    tmp203 = tmp202 == 0
    tmp204 = tmp203.to(tl.int64)
    tmp205 = (tmp204 != 0)
    tmp207 = tmp206 == 0
    tmp208 = tmp207.to(tl.int64)
    tmp209 = (tmp208 != 0)
    tmp210 = tmp205 | tmp209
    tmp212 = tmp211 == 0
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tmp210 | tmp214
    tmp216 = tmp215 == 0
    tmp217 = tmp174 & tmp216
    tmp218 = tmp177 | tmp217
    tmp219 = tmp218 == 0
    tmp220 = tmp150 & tmp219
    tmp221 = tmp220 | tmp180
    tmp222 = tmp172 | tmp198
    tmp223 = tmp152 | tmp222
    tmp224 = tmp223 == 0
    tmp225 = tmp80 & tmp224
    tmp226 = tl.full([1], 20.0, tl.float64)
    tmp227 = tmp226 <= tmp83
    tmp228 = tmp225 & tmp227
    tmp229 = tmp201 == 0
    tmp230 = tmp228 & tmp229
    tmp231 = tmp230 & tmp221
    tmp233 = tmp232 & tmp11
    tmp235 = tmp233 & tmp234
    tmp236 = tmp235 == 0
    tmp237 = tmp231 & tmp236
    tmp239 = tmp238 == 0
    tmp241 = tmp240 == 0
    tmp242 = tmp239 | tmp241
    tmp243 = tmp237 & tmp242
    tmp244 = tmp242 == 0
    tmp245 = tmp237 & tmp244
    tmp246 = tmp221 == 0
    tmp247 = tmp246 | tmp235
    tmp248 = tmp230 & tmp247
    tmp249 = tmp228 & tmp201
    tmp250 = tmp239 == 0
    tmp251 = tmp249 & tmp250
    tmp252 = tmp251 == 0
    tmp253 = tmp201 & tmp252
    tmp254 = tmp248 & tmp235
    tmp256 = tmp255 == 0
    tmp257 = tmp256.to(tl.int64)
    tmp258 = (tmp257 != 0)
    tmp260 = tmp259 == 0
    tmp261 = tmp260.to(tl.int64)
    tmp262 = (tmp261 != 0)
    tmp263 = tmp258 | tmp262
    tmp265 = tmp264 == 0
    tmp266 = tmp265.to(tl.int64)
    tmp267 = (tmp266 != 0)
    tmp268 = tmp263 | tmp267
    tmp269 = tmp248 & tmp268
    tmp270 = tmp269 == 0
    tmp271 = tmp254 & tmp270
    tmp272 = tmp253 | tmp271
    tmp274 = tmp273 == 0
    tmp275 = tmp274.to(tl.int64)
    tmp276 = (tmp275 != 0)
    tmp278 = tmp277 == 0
    tmp279 = tmp278.to(tl.int64)
    tmp280 = (tmp279 != 0)
    tmp281 = tmp276 | tmp280
    tmp283 = tmp282 == 0
    tmp284 = tmp283.to(tl.int64)
    tmp285 = (tmp284 != 0)
    tmp286 = tmp281 | tmp285
    tmp287 = tmp286 == 0
    tmp288 = tmp245 & tmp287
    tmp289 = tmp248 | tmp288
    tmp290 = tmp289 == 0
    tmp291 = tmp221 & tmp290
    tmp292 = tmp291 | tmp251
    tmp293 = tmp243 | tmp269
    tmp294 = tmp223 | tmp293
    tmp295 = tmp294 == 0
    tmp296 = tmp80 & tmp295
    tmp297 = tl.full([1], 21.0, tl.float64)
    tmp298 = tmp297 <= tmp83
    tmp299 = tmp296 & tmp298
    tmp300 = tmp272 == 0
    tmp301 = tmp299 & tmp300
    tmp302 = tmp301 & tmp292
    tmp304 = tmp303 & tmp11
    tmp306 = tmp304 & tmp305
    tmp307 = tmp306 == 0
    tmp308 = tmp302 & tmp307
    tmp310 = tmp309 == 0
    tmp312 = tmp311 == 0
    tmp313 = tmp310 | tmp312
    tmp314 = tmp308 & tmp313
    tmp315 = tmp313 == 0
    tmp316 = tmp308 & tmp315
    tmp317 = tmp292 == 0
    tmp318 = tmp317 | tmp306
    tmp319 = tmp301 & tmp318
    tmp320 = tmp299 & tmp272
    tmp321 = tmp310 == 0
    tmp322 = tmp320 & tmp321
    tmp323 = tmp322 == 0
    tmp324 = tmp272 & tmp323
    tmp325 = tmp319 & tmp306
    tmp327 = tmp326 == 0
    tmp328 = tmp327.to(tl.int64)
    tmp329 = (tmp328 != 0)
    tmp331 = tmp330 == 0
    tmp332 = tmp331.to(tl.int64)
    tmp333 = (tmp332 != 0)
    tmp334 = tmp329 | tmp333
    tmp336 = tmp335 == 0
    tmp337 = tmp336.to(tl.int64)
    tmp338 = (tmp337 != 0)
    tmp339 = tmp334 | tmp338
    tmp340 = tmp319 & tmp339
    tmp341 = tmp340 == 0
    tmp342 = tmp325 & tmp341
    tmp343 = tmp324 | tmp342
    tmp345 = tmp344 == 0
    tmp346 = tmp345.to(tl.int64)
    tmp347 = (tmp346 != 0)
    tmp349 = tmp348 == 0
    tmp350 = tmp349.to(tl.int64)
    tmp351 = (tmp350 != 0)
    tmp352 = tmp347 | tmp351
    tmp354 = tmp353 == 0
    tmp355 = tmp354.to(tl.int64)
    tmp356 = (tmp355 != 0)
    tmp357 = tmp352 | tmp356
    tmp358 = tmp357 == 0
    tmp359 = tmp316 & tmp358
    tmp360 = tmp319 | tmp359
    tmp361 = tmp360 == 0
    tmp362 = tmp292 & tmp361
    tmp363 = tmp362 | tmp322
    tmp364 = tmp314 | tmp340
    tmp365 = tmp294 | tmp364
    tmp366 = tmp365 == 0
    tmp367 = tmp80 & tmp366
    tmp368 = tl.full([1], 22.0, tl.float64)
    tmp369 = tmp368 <= tmp83
    tmp370 = tmp367 & tmp369
    tmp371 = tmp343 == 0
    tmp372 = tmp370 & tmp371
    tmp373 = tmp372 & tmp363
    tmp375 = tmp374 & tmp11
    tmp377 = tmp375 & tmp376
    tmp378 = tmp377 == 0
    tmp379 = tmp373 & tmp378
    tmp381 = tmp380 == 0
    tmp383 = tmp382 == 0
    tmp384 = tmp381 | tmp383
    tmp385 = tmp379 & tmp384
    tmp386 = tmp384 == 0
    tmp387 = tmp379 & tmp386
    tmp388 = tmp363 == 0
    tmp389 = tmp388 | tmp377
    tmp390 = tmp372 & tmp389
    tmp391 = tmp370 & tmp343
    tmp392 = tmp381 == 0
    tmp393 = tmp391 & tmp392
    tmp394 = tmp393 == 0
    tmp395 = tmp343 & tmp394
    tmp396 = tmp390 & tmp377
    tmp398 = tmp397 == 0
    tmp399 = tmp398.to(tl.int64)
    tmp400 = (tmp399 != 0)
    tmp402 = tmp401 == 0
    tmp403 = tmp402.to(tl.int64)
    tmp404 = (tmp403 != 0)
    tmp405 = tmp400 | tmp404
    tmp407 = tmp406 == 0
    tmp408 = tmp407.to(tl.int64)
    tmp409 = (tmp408 != 0)
    tmp410 = tmp405 | tmp409
    tmp411 = tmp390 & tmp410
    tmp412 = tmp411 == 0
    tmp413 = tmp396 & tmp412
    tmp414 = tmp395 | tmp413
    tmp416 = tmp415 == 0
    tmp417 = tmp416.to(tl.int64)
    tmp418 = (tmp417 != 0)
    tmp420 = tmp419 == 0
    tmp421 = tmp420.to(tl.int64)
    tmp422 = (tmp421 != 0)
    tmp423 = tmp418 | tmp422
    tmp425 = tmp424 == 0
    tmp426 = tmp425.to(tl.int64)
    tmp427 = (tmp426 != 0)
    tmp428 = tmp423 | tmp427
    tmp429 = tmp428 == 0
    tmp430 = tmp387 & tmp429
    tmp431 = tmp390 | tmp430
    tmp432 = tmp431 == 0
    tmp433 = tmp363 & tmp432
    tmp434 = tmp433 | tmp393
    tmp435 = tmp385 | tmp411
    tmp436 = tmp365 | tmp435
    tmp437 = tmp436 == 0
    tmp438 = tmp80 & tmp437
    tmp439 = tl.full([1], 23.0, tl.float64)
    tmp440 = tmp439 <= tmp83
    tmp441 = tmp438 & tmp440
    tmp442 = tmp414 == 0
    tmp443 = tmp441 & tmp442
    tmp444 = tmp443 & tmp434
    tmp446 = tmp445 & tmp11
    tmp448 = tmp446 & tmp447
    tmp449 = tmp448 == 0
    tmp450 = tmp444 & tmp449
    tmp452 = tmp451 == 0
    tmp454 = tmp453 == 0
    tmp455 = tmp452 | tmp454
    tmp456 = tmp450 & tmp455
    tmp457 = tmp455 == 0
    tmp458 = tmp450 & tmp457
    tmp459 = tmp434 == 0
    tmp460 = tmp459 | tmp448
    tmp461 = tmp443 & tmp460
    tmp462 = tmp441 & tmp414
    tmp463 = tmp452 == 0
    tmp464 = tmp462 & tmp463
    tmp465 = tmp464 == 0
    tmp466 = tmp414 & tmp465
    tmp467 = tmp461 & tmp448
    tmp469 = tmp468 == 0
    tmp470 = tmp469.to(tl.int64)
    tmp471 = (tmp470 != 0)
    tmp473 = tmp472 == 0
    tmp474 = tmp473.to(tl.int64)
    tmp475 = (tmp474 != 0)
    tmp476 = tmp471 | tmp475
    tmp478 = tmp477 == 0
    tmp479 = tmp478.to(tl.int64)
    tmp480 = (tmp479 != 0)
    tmp481 = tmp476 | tmp480
    tmp482 = tmp461 & tmp481
    tmp483 = tmp482 == 0
    tmp484 = tmp467 & tmp483
    tmp485 = tmp466 | tmp484
    tmp487 = tmp486 == 0
    tmp488 = tmp487.to(tl.int64)
    tmp489 = (tmp488 != 0)
    tmp491 = tmp490 == 0
    tmp492 = tmp491.to(tl.int64)
    tmp493 = (tmp492 != 0)
    tmp494 = tmp489 | tmp493
    tmp496 = tmp495 == 0
    tmp497 = tmp496.to(tl.int64)
    tmp498 = (tmp497 != 0)
    tmp499 = tmp494 | tmp498
    tmp500 = tmp499 == 0
    tmp501 = tmp458 & tmp500
    tmp502 = tmp461 | tmp501
    tmp503 = tmp502 == 0
    tmp504 = tmp434 & tmp503
    tmp505 = tmp504 | tmp464
    tmp506 = tmp456 | tmp482
    tmp507 = tmp436 | tmp506
    tmp508 = tmp507 == 0
    tmp509 = tmp80 & tmp508
    tmp510 = tl.full([1], 24.0, tl.float64)
    tmp511 = tmp510 <= tmp83
    tmp512 = tmp509 & tmp511
    tmp513 = tmp485 == 0
    tmp514 = tmp512 & tmp513
    tmp515 = tmp514 & tmp505
    tmp517 = tmp516 & tmp11
    tmp519 = tmp517 & tmp518
    tmp520 = tmp519 == 0
    tmp521 = tmp515 & tmp520
    tmp523 = tmp522 == 0
    tmp525 = tmp524 == 0
    tmp526 = tmp523 | tmp525
    tmp527 = tmp521 & tmp526
    tmp528 = tmp526 == 0
    tmp529 = tmp521 & tmp528
    tmp530 = tmp505 == 0
    tmp531 = tmp530 | tmp519
    tmp532 = tmp514 & tmp531
    tmp533 = tmp512 & tmp485
    tmp534 = tmp523 == 0
    tmp535 = tmp533 & tmp534
    tmp536 = tmp535 == 0
    tmp537 = tmp485 & tmp536
    tmp538 = tmp532 & tmp519
    tmp540 = tmp539 == 0
    tmp541 = tmp540.to(tl.int64)
    tmp542 = (tmp541 != 0)
    tmp544 = tmp543 == 0
    tmp545 = tmp544.to(tl.int64)
    tmp546 = (tmp545 != 0)
    tmp547 = tmp542 | tmp546
    tmp549 = tmp548 == 0
    tmp550 = tmp549.to(tl.int64)
    tmp551 = (tmp550 != 0)
    tmp552 = tmp547 | tmp551
    tmp553 = tmp532 & tmp552
    tmp554 = tmp553 == 0
    tmp555 = tmp538 & tmp554
    tmp556 = tmp537 | tmp555
    tmp558 = tmp557 == 0
    tmp559 = tmp558.to(tl.int64)
    tmp560 = (tmp559 != 0)
    tmp562 = tmp561 == 0
    tmp563 = tmp562.to(tl.int64)
    tmp564 = (tmp563 != 0)
    tmp565 = tmp560 | tmp564
    tmp567 = tmp566 == 0
    tmp568 = tmp567.to(tl.int64)
    tmp569 = (tmp568 != 0)
    tmp570 = tmp565 | tmp569
    tmp571 = tmp570 == 0
    tmp572 = tmp529 & tmp571
    tmp573 = tmp532 | tmp572
    tmp574 = tmp573 == 0
    tmp575 = tmp505 & tmp574
    tmp576 = tmp575 | tmp535
    tmp577 = tmp527 | tmp553
    tmp578 = tmp507 | tmp577
    tmp579 = tmp578 == 0
    tmp580 = tmp80 & tmp579
    tmp581 = tl.full([1], 25.0, tl.float64)
    tmp582 = tmp581 <= tmp83
    tmp583 = tmp580 & tmp582
    tl.store(out_ptr30 + (x0), tmp556, xmask)
    tl.store(in_out_ptr8 + (x0), tmp576, xmask)
    tl.store(in_out_ptr1 + (x0), tmp578, xmask)
    tl.store(out_ptr31 + (x0), tmp583, xmask)
