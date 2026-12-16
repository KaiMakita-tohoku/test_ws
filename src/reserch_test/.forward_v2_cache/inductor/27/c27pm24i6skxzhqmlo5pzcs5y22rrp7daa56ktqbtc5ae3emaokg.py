
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16384, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'out_ptr4': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 38, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 18432, 'r0_': 0}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_unsqueeze_view_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 9216
    r0_numel = 51
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    x3 = xindex
    r0_2 = r0_index
    x0 = (xindex % 9)
    x1 = xindex // 9
    tmp0 = tl.load(in_ptr0 + (3*x3), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.load(in_ptr0 + (1 + 3*x3), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (1 + 3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.load(in_ptr0 + (2 + 3*x3), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (2 + 3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr2 + (0))
    tmp34 = tl.broadcast_to(tmp33, [1, 1])
    tmp41 = tl.load(in_ptr2 + (1))
    tmp42 = tl.broadcast_to(tmp41, [1, 1])
    tmp49 = tl.load(in_ptr2 + (2))
    tmp50 = tl.broadcast_to(tmp49, [1, 1])
    tmp57 = tl.load(in_ptr3 + (0))
    tmp58 = tl.broadcast_to(tmp57, [1, 1])
    tmp64 = tl.load(in_ptr3 + (1))
    tmp65 = tl.broadcast_to(tmp64, [1, 1])
    tmp72 = tl.load(in_ptr3 + (2))
    tmp73 = tl.broadcast_to(tmp72, [1, 1])
    tmp85 = tl.load(in_ptr4 + (3*r0_2 + 153*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp88 = tl.load(in_ptr4 + (1 + 3*r0_2 + 153*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp89 = tl.load(in_ptr4 + (2 + 3*r0_2 + 153*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tl.load(in_ptr5 + (2*r0_2 + 102*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp105 = tl.load(in_ptr5 + (1 + 2*r0_2 + 102*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp113 = tl.load(in_ptr6 + (5*r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp114 = tl.load(in_ptr7 + (0))
    tmp115 = tl.broadcast_to(tmp114, [1, 1])
    tmp122 = tl.load(in_ptr6 + (1 + 5*r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp123 = tl.load(in_ptr7 + (1))
    tmp124 = tl.broadcast_to(tmp123, [1, 1])
    tmp131 = tl.load(in_ptr6 + (2 + 5*r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp132 = tl.load(in_ptr7 + (2))
    tmp133 = tl.broadcast_to(tmp132, [1, 1])
    tmp140 = tl.load(in_ptr6 + (3 + 5*r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp141 = tl.load(in_ptr7 + (3))
    tmp142 = tl.broadcast_to(tmp141, [1, 1])
    tmp149 = tl.load(in_ptr6 + (4 + 5*r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp150 = tl.load(in_ptr7 + (4))
    tmp151 = tl.broadcast_to(tmp150, [1, 1])
    tmp158 = tl.load(in_ptr8 + (0))
    tmp159 = tl.broadcast_to(tmp158, [1, 1])
    tmp165 = tl.load(in_ptr8 + (1))
    tmp166 = tl.broadcast_to(tmp165, [1, 1])
    tmp173 = tl.load(in_ptr8 + (2))
    tmp174 = tl.broadcast_to(tmp173, [1, 1])
    tmp181 = tl.load(in_ptr8 + (3))
    tmp182 = tl.broadcast_to(tmp181, [1, 1])
    tmp189 = tl.load(in_ptr8 + (4))
    tmp190 = tl.broadcast_to(tmp189, [1, 1])
    tmp197 = tl.load(in_ptr9 + (3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp198 = tl.load(in_ptr10 + (0))
    tmp199 = tl.broadcast_to(tmp198, [1, 1])
    tmp201 = tl.load(in_ptr9 + (1 + 3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp202 = tl.load(in_ptr10 + (1))
    tmp203 = tl.broadcast_to(tmp202, [1, 1])
    tmp206 = tl.load(in_ptr9 + (2 + 3*r0_2 + 153*x0 + 1392*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp207 = tl.load(in_ptr10 + (2))
    tmp208 = tl.broadcast_to(tmp207, [1, 1])
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1, 1], float("inf"), tl.float64)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tmp8.to(tl.int64)
    tmp10 = (tmp9 != 0)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp13 == tmp13
    tmp15 = tl_math.abs(tmp13)
    tmp16 = tmp15 != tmp5
    tmp17 = tmp14 & tmp16
    tmp18 = tmp17 == 0
    tmp19 = tmp18.to(tl.int64)
    tmp20 = (tmp19 != 0)
    tmp21 = tmp10 | tmp20
    tmp24 = tmp22 + tmp23
    tmp25 = tmp24 == tmp24
    tmp26 = tl_math.abs(tmp24)
    tmp27 = tmp26 != tmp5
    tmp28 = tmp25 & tmp27
    tmp29 = tmp28 == 0
    tmp30 = tmp29.to(tl.int64)
    tmp31 = (tmp30 != 0)
    tmp32 = tmp21 | tmp31
    tmp35 = tl.full([1, 1], 1e-10, tl.float64)
    tmp36 = tmp34 - tmp35
    tmp37 = tmp2 >= tmp36
    tmp38 = tmp37 == 0
    tmp39 = tmp38.to(tl.int64)
    tmp40 = (tmp39 != 0)
    tmp43 = tmp42 - tmp35
    tmp44 = tmp13 >= tmp43
    tmp45 = tmp44 == 0
    tmp46 = tmp45.to(tl.int64)
    tmp47 = (tmp46 != 0)
    tmp48 = tmp40 | tmp47
    tmp51 = tmp50 - tmp35
    tmp52 = tmp24 >= tmp51
    tmp53 = tmp52 == 0
    tmp54 = tmp53.to(tl.int64)
    tmp55 = (tmp54 != 0)
    tmp56 = tmp48 | tmp55
    tmp59 = tmp58 + tmp35
    tmp60 = tmp2 <= tmp59
    tmp61 = tmp60 == 0
    tmp62 = tmp61.to(tl.int64)
    tmp63 = (tmp62 != 0)
    tmp66 = tmp65 + tmp35
    tmp67 = tmp13 <= tmp66
    tmp68 = tmp67 == 0
    tmp69 = tmp68.to(tl.int64)
    tmp70 = (tmp69 != 0)
    tmp71 = tmp63 | tmp70
    tmp74 = tmp73 + tmp35
    tmp75 = tmp24 <= tmp74
    tmp76 = tmp75 == 0
    tmp77 = tmp76.to(tl.int64)
    tmp78 = (tmp77 != 0)
    tmp79 = tmp71 | tmp78
    tmp80 = tmp32 == 0
    tmp81 = tmp56 == 0
    tmp82 = tmp80 & tmp81
    tmp83 = tmp79 == 0
    tmp84 = tmp82 & tmp83
    tmp86 = tl.full([1, 1], 0.795, tl.float64)
    tmp87 = tmp86 - tmp85
    tmp90 = libdevice.hypot(tmp88, tmp89)
    tmp91 = (tmp87 / tmp90)
    tmp92 = tmp91 == tmp91
    tmp93 = tl_math.abs(tmp91)
    tmp94 = tmp93 != tmp5
    tmp95 = tmp92 & tmp94
    tmp96 = tmp84 & tmp95
    tmp97 = tl.full([1, 1], 1.0, tl.float64)
    tmp98 = tmp93 <= tmp97
    tmp99 = tmp96 & tmp98
    tmp101 = tl_math.abs(tmp100)
    tmp102 = tl.full([1, 1], 1.5707963257948965, tl.float64)
    tmp103 = tmp101 <= tmp102
    tmp104 = tmp103.to(tl.int64)
    tmp106 = tl_math.abs(tmp105)
    tmp107 = tmp106 <= tmp102
    tmp108 = tmp107.to(tl.int64)
    tmp109 = tmp104 + tmp108
    tmp110 = tl.full([1, 1], 1, tl.int64)
    tmp111 = tmp109 == tmp110
    tmp112 = tmp99 & tmp111
    tmp116 = tl.full([1, 1], 1e-09, tl.float64)
    tmp117 = tmp115 - tmp116
    tmp118 = tmp113 >= tmp117
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp125 = tmp124 - tmp116
    tmp126 = tmp122 >= tmp125
    tmp127 = tmp126 == 0
    tmp128 = tmp127.to(tl.int64)
    tmp129 = (tmp128 != 0)
    tmp130 = tmp121 | tmp129
    tmp134 = tmp133 - tmp116
    tmp135 = tmp131 >= tmp134
    tmp136 = tmp135 == 0
    tmp137 = tmp136.to(tl.int64)
    tmp138 = (tmp137 != 0)
    tmp139 = tmp130 | tmp138
    tmp143 = tmp142 - tmp116
    tmp144 = tmp140 >= tmp143
    tmp145 = tmp144 == 0
    tmp146 = tmp145.to(tl.int64)
    tmp147 = (tmp146 != 0)
    tmp148 = tmp139 | tmp147
    tmp152 = tmp151 - tmp116
    tmp153 = tmp149 >= tmp152
    tmp154 = tmp153 == 0
    tmp155 = tmp154.to(tl.int64)
    tmp156 = (tmp155 != 0)
    tmp157 = tmp148 | tmp156
    tmp160 = tmp159 + tmp116
    tmp161 = tmp113 <= tmp160
    tmp162 = tmp161 == 0
    tmp163 = tmp162.to(tl.int64)
    tmp164 = (tmp163 != 0)
    tmp167 = tmp166 + tmp116
    tmp168 = tmp122 <= tmp167
    tmp169 = tmp168 == 0
    tmp170 = tmp169.to(tl.int64)
    tmp171 = (tmp170 != 0)
    tmp172 = tmp164 | tmp171
    tmp175 = tmp174 + tmp116
    tmp176 = tmp131 <= tmp175
    tmp177 = tmp176 == 0
    tmp178 = tmp177.to(tl.int64)
    tmp179 = (tmp178 != 0)
    tmp180 = tmp172 | tmp179
    tmp183 = tmp182 + tmp116
    tmp184 = tmp140 <= tmp183
    tmp185 = tmp184 == 0
    tmp186 = tmp185.to(tl.int64)
    tmp187 = (tmp186 != 0)
    tmp188 = tmp180 | tmp187
    tmp191 = tmp190 + tmp116
    tmp192 = tmp149 <= tmp191
    tmp193 = tmp192 == 0
    tmp194 = tmp193.to(tl.int64)
    tmp195 = (tmp194 != 0)
    tmp196 = tmp188 | tmp195
    tmp200 = tmp197 * tmp199
    tmp204 = tmp201 * tmp203
    tmp205 = tmp200 + tmp204
    tmp209 = tmp206 * tmp208
    tmp210 = tmp205 + tmp209
    tmp211 = tl.full([1, 1], 0.7949999999, tl.float64)
    tmp212 = tmp210 >= tmp211
    tmp213 = tmp112 & tmp212
    tmp214 = tmp157 == 0
    tmp215 = tmp213 & tmp214
    tmp216 = tmp196 == 0
    tmp217 = tmp215 & tmp216
    tmp218 = tmp217 == 0
    tmp219 = tmp218.to(tl.int64)
    tmp220 = (tmp219 != 0)
    tmp221 = tl.broadcast_to(tmp220, [XBLOCK, R0_BLOCK])
    tmp223 = tl.where(r0_mask & xmask, tmp221, False)
    tmp224 = triton_helpers.any(tmp223, 1)[:, None].to(tl.int1)
    tl.store(out_ptr4 + (x3), tmp224, xmask)
