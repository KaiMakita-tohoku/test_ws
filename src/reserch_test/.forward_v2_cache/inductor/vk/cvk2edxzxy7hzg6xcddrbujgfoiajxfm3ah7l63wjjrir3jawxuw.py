
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 35, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1152, 'r0_': 58752}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_abs_add_all_bitwise_and_div_eq_ge_hypot_le_mul_mv_ne_permute_rsub_sub_sum_unbind_view_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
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
    r0_1 = r0_index
    x0 = xindex
    x2 = (xindex % 9)
    x3 = xindex // 9
    tmp0 = tl.load(in_ptr0 + (3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr0 + (1 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr0 + (2 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr1 + (0))
    tmp29 = tl.broadcast_to(tmp28, [1, 1])
    tmp36 = tl.load(in_ptr1 + (1))
    tmp37 = tl.broadcast_to(tmp36, [1, 1])
    tmp44 = tl.load(in_ptr1 + (2))
    tmp45 = tl.broadcast_to(tmp44, [1, 1])
    tmp54 = tl.load(in_ptr2 + (0))
    tmp55 = tl.broadcast_to(tmp54, [1, 1])
    tmp61 = tl.load(in_ptr2 + (1))
    tmp62 = tl.broadcast_to(tmp61, [1, 1])
    tmp69 = tl.load(in_ptr2 + (2))
    tmp70 = tl.broadcast_to(tmp69, [1, 1])
    tmp79 = tl.load(in_ptr3 + (3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp82 = tl.load(in_ptr3 + (1 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp83 = tl.load(in_ptr3 + (2 + 3*r0_1 + 153*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp94 = tl.load(in_ptr4 + (2*r0_1 + 102*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tl.load(in_ptr4 + (1 + 2*r0_1 + 102*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp107 = tl.load(in_ptr5 + (3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp108 = tl.load(in_ptr6 + (0))
    tmp109 = tl.broadcast_to(tmp108, [1, 1])
    tmp111 = tl.load(in_ptr5 + (1 + 3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp112 = tl.load(in_ptr6 + (1))
    tmp113 = tl.broadcast_to(tmp112, [1, 1])
    tmp116 = tl.load(in_ptr5 + (2 + 3*r0_1 + 153*x2 + 1392*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp117 = tl.load(in_ptr6 + (2))
    tmp118 = tl.broadcast_to(tmp117, [1, 1])
    tmp124 = tl.load(in_ptr7 + (5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp125 = tl.load(in_ptr8 + (0))
    tmp126 = tl.broadcast_to(tmp125, [1, 1])
    tmp133 = tl.load(in_ptr7 + (1 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp134 = tl.load(in_ptr8 + (1))
    tmp135 = tl.broadcast_to(tmp134, [1, 1])
    tmp142 = tl.load(in_ptr7 + (2 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp143 = tl.load(in_ptr8 + (2))
    tmp144 = tl.broadcast_to(tmp143, [1, 1])
    tmp151 = tl.load(in_ptr7 + (3 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp152 = tl.load(in_ptr8 + (3))
    tmp153 = tl.broadcast_to(tmp152, [1, 1])
    tmp160 = tl.load(in_ptr7 + (4 + 5*r0_1 + 255*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp161 = tl.load(in_ptr8 + (4))
    tmp162 = tl.broadcast_to(tmp161, [1, 1])
    tmp169 = tl.load(in_ptr9 + (0))
    tmp170 = tl.broadcast_to(tmp169, [1, 1])
    tmp176 = tl.load(in_ptr9 + (1))
    tmp177 = tl.broadcast_to(tmp176, [1, 1])
    tmp184 = tl.load(in_ptr9 + (2))
    tmp185 = tl.broadcast_to(tmp184, [1, 1])
    tmp192 = tl.load(in_ptr9 + (3))
    tmp193 = tl.broadcast_to(tmp192, [1, 1])
    tmp200 = tl.load(in_ptr9 + (4))
    tmp201 = tl.broadcast_to(tmp200, [1, 1])
    tmp1 = tmp0 == tmp0
    tmp2 = tl_math.abs(tmp0)
    tmp3 = tl.full([1, 1], float("inf"), tl.float64)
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
    tmp30 = tl.full([1, 1], 1e-10, tl.float64)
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
    tmp80 = tl.full([1, 1], 0.795, tl.float64)
    tmp81 = tmp80 - tmp79
    tmp84 = libdevice.hypot(tmp82, tmp83)
    tmp85 = (tmp81 / tmp84)
    tmp86 = tmp85 == tmp85
    tmp87 = tl_math.abs(tmp85)
    tmp88 = tmp87 != tmp3
    tmp89 = tmp86 & tmp88
    tmp90 = tmp78 & tmp89
    tmp91 = tl.full([1, 1], 1.0, tl.float64)
    tmp92 = tmp87 <= tmp91
    tmp93 = tmp90 & tmp92
    tmp95 = tl_math.abs(tmp94)
    tmp96 = tl.full([1, 1], 1.5707963257948965, tl.float64)
    tmp97 = tmp95 <= tmp96
    tmp98 = tmp97.to(tl.int64)
    tmp100 = tl_math.abs(tmp99)
    tmp101 = tmp100 <= tmp96
    tmp102 = tmp101.to(tl.int64)
    tmp103 = tmp98 + tmp102
    tmp104 = tl.full([1, 1], 1, tl.int64)
    tmp105 = tmp103 == tmp104
    tmp106 = tmp93 & tmp105
    tmp110 = tmp107 * tmp109
    tmp114 = tmp111 * tmp113
    tmp115 = tmp110 + tmp114
    tmp119 = tmp116 * tmp118
    tmp120 = tmp115 + tmp119
    tmp121 = tl.full([1, 1], 0.7949999999, tl.float64)
    tmp122 = tmp120 >= tmp121
    tmp123 = tmp106 & tmp122
    tmp127 = tl.full([1, 1], 1e-09, tl.float64)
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
    tmp208 = tmp168 == 0
    tmp209 = tmp123 & tmp208
    tmp210 = tmp207 == 0
    tmp211 = tmp209 & tmp210
    tmp212 = tmp211 == 0
    tmp213 = tmp212.to(tl.int64)
    tmp214 = (tmp213 != 0)
    tmp215 = tl.broadcast_to(tmp214, [XBLOCK, R0_BLOCK])
    tmp217 = tl.where(r0_mask & xmask, tmp215, False)
    tmp218 = triton_helpers.any(tmp217, 1)[:, None].to(tl.int1)
    tl.store(in_out_ptr0 + (r0_1 + 51*x0), tmp211, r0_mask & xmask)
    tl.store(out_ptr2 + (x0), tmp218, xmask)
