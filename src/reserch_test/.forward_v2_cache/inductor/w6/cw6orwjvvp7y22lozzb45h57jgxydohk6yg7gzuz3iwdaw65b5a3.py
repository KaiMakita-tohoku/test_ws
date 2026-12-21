
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 34816}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_neg_new_full_stack_sub_unbind_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 8)
    x1 = xindex // 8
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 0, tl.int64)
    tmp8 = tmp7 >= tmp7
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp7 < tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.full([1], -0.035, tl.float64)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = tmp7 >= tmp9
    tmp16 = tl.full([1], 2, tl.int64)
    tmp17 = tmp7 < tmp16
    tmp18 = tmp15 & tmp6
    tmp19 = tl.load(in_ptr0 + (x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.full([1], 0.5, tl.float64)
    tmp21 = tmp19 * tmp20
    tmp22 = tl.full([1], 1e-09, tl.float64)
    tmp23 = tl.maximum(tmp21, tmp22, tl.PropagateNan.ALL)
    tmp24 = -tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp18, tmp24, tmp25)
    tmp27 = tl.where(tmp10, tmp14, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp6, tmp27, tmp28)
    tmp30 = tmp4 >= tmp5
    tmp31 = tl.full([1], 2, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = tl.full([1], 1, tl.int64)
    tmp35 = tl.full([1], 0, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = tmp34 < tmp34
    tmp38 = tmp37 & tmp33
    tmp39 = tl.full([1], -0.035, tl.float64)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp38, tmp39, tmp40)
    tmp42 = tmp34 >= tmp34
    tmp43 = tl.full([1], 2, tl.int64)
    tmp44 = tmp34 < tmp43
    tmp45 = tmp42 & tmp33
    tmp46 = tl.load(in_ptr0 + (x1), tmp45 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.full([1], 0.5, tl.float64)
    tmp48 = tmp46 * tmp47
    tmp49 = tl.full([1], 1e-09, tl.float64)
    tmp50 = tl.maximum(tmp48, tmp49, tl.PropagateNan.ALL)
    tmp51 = -tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp45, tmp51, tmp52)
    tmp54 = tl.where(tmp37, tmp41, tmp53)
    tmp55 = tl.full(tmp54.shape, 0.0, tmp54.dtype)
    tmp56 = tl.where(tmp33, tmp54, tmp55)
    tmp57 = tmp4 >= tmp31
    tmp58 = tl.full([1], 3, tl.int64)
    tmp59 = tmp4 < tmp58
    tmp60 = tmp57 & tmp59
    tmp61 = tl.full([1], 0, tl.int64)
    tmp62 = tmp61 >= tmp61
    tmp63 = tl.full([1], 1, tl.int64)
    tmp64 = tmp61 < tmp63
    tmp65 = tmp64 & tmp60
    tmp66 = tl.full([1], -0.035, tl.float64)
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp65, tmp66, tmp67)
    tmp69 = tmp61 >= tmp63
    tmp70 = tl.full([1], 2, tl.int64)
    tmp71 = tmp61 < tmp70
    tmp72 = tmp69 & tmp60
    tmp73 = tl.load(in_ptr0 + (x1), tmp72 & xmask, eviction_policy='evict_last', other=0.0)
    tmp74 = tl.full([1], 0.5, tl.float64)
    tmp75 = tmp73 * tmp74
    tmp76 = tl.full([1], 1e-09, tl.float64)
    tmp77 = tl.maximum(tmp75, tmp76, tl.PropagateNan.ALL)
    tmp78 = -tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp72, tmp78, tmp79)
    tmp81 = tl.where(tmp64, tmp68, tmp80)
    tmp82 = tl.full([1], 0.035, tl.float64)
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp65, tmp82, tmp83)
    tmp85 = tl.full(tmp77.shape, 0.0, tmp77.dtype)
    tmp86 = tl.where(tmp72, tmp77, tmp85)
    tmp87 = tl.where(tmp64, tmp84, tmp86)
    tmp88 = tmp87 - tmp81
    tmp89 = tmp81 + tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp60, tmp89, tmp90)
    tmp92 = tmp4 >= tmp58
    tmp93 = tl.full([1], 4, tl.int64)
    tmp94 = tmp4 < tmp93
    tmp95 = tmp92 & tmp94
    tmp96 = tl.full([1], 1, tl.int64)
    tmp97 = tl.full([1], 0, tl.int64)
    tmp98 = tmp96 >= tmp97
    tmp99 = tmp96 < tmp96
    tmp100 = tmp99 & tmp95
    tmp101 = tl.full([1], -0.035, tl.float64)
    tmp102 = tl.full(tmp101.shape, 0.0, tmp101.dtype)
    tmp103 = tl.where(tmp100, tmp101, tmp102)
    tmp104 = tmp96 >= tmp96
    tmp105 = tl.full([1], 2, tl.int64)
    tmp106 = tmp96 < tmp105
    tmp107 = tmp104 & tmp95
    tmp108 = tl.load(in_ptr0 + (x1), tmp107 & xmask, eviction_policy='evict_last', other=0.0)
    tmp109 = tl.full([1], 0.5, tl.float64)
    tmp110 = tmp108 * tmp109
    tmp111 = tl.full([1], 1e-09, tl.float64)
    tmp112 = tl.maximum(tmp110, tmp111, tl.PropagateNan.ALL)
    tmp113 = -tmp112
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp107, tmp113, tmp114)
    tmp116 = tl.where(tmp99, tmp103, tmp115)
    tmp117 = tl.full(tmp116.shape, 0.0, tmp116.dtype)
    tmp118 = tl.where(tmp95, tmp116, tmp117)
    tmp119 = tmp4 >= tmp93
    tmp120 = tl.full([1], 5, tl.int64)
    tmp121 = tmp4 < tmp120
    tmp122 = tmp119 & tmp121
    tmp123 = tl.full([1], 0, tl.int64)
    tmp124 = tmp123 >= tmp123
    tmp125 = tl.full([1], 1, tl.int64)
    tmp126 = tmp123 < tmp125
    tmp127 = tmp126 & tmp122
    tmp128 = tl.full([1], -0.035, tl.float64)
    tmp129 = tl.full(tmp128.shape, 0.0, tmp128.dtype)
    tmp130 = tl.where(tmp127, tmp128, tmp129)
    tmp131 = tmp123 >= tmp125
    tmp132 = tl.full([1], 2, tl.int64)
    tmp133 = tmp123 < tmp132
    tmp134 = tmp131 & tmp122
    tmp135 = tl.load(in_ptr0 + (x1), tmp134 & xmask, eviction_policy='evict_last', other=0.0)
    tmp136 = tl.full([1], 0.5, tl.float64)
    tmp137 = tmp135 * tmp136
    tmp138 = tl.full([1], 1e-09, tl.float64)
    tmp139 = tl.maximum(tmp137, tmp138, tl.PropagateNan.ALL)
    tmp140 = -tmp139
    tmp141 = tl.full(tmp140.shape, 0.0, tmp140.dtype)
    tmp142 = tl.where(tmp134, tmp140, tmp141)
    tmp143 = tl.where(tmp126, tmp130, tmp142)
    tmp144 = tl.full([1], 0.035, tl.float64)
    tmp145 = tl.full(tmp144.shape, 0.0, tmp144.dtype)
    tmp146 = tl.where(tmp127, tmp144, tmp145)
    tmp147 = tl.full(tmp139.shape, 0.0, tmp139.dtype)
    tmp148 = tl.where(tmp134, tmp139, tmp147)
    tmp149 = tl.where(tmp126, tmp146, tmp148)
    tmp150 = tmp149 - tmp143
    tmp151 = tmp143 + tmp150
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp122, tmp151, tmp152)
    tmp154 = tmp4 >= tmp120
    tmp155 = tl.full([1], 6, tl.int64)
    tmp156 = tmp4 < tmp155
    tmp157 = tmp154 & tmp156
    tmp158 = tl.full([1], 1, tl.int64)
    tmp159 = tl.full([1], 0, tl.int64)
    tmp160 = tmp158 >= tmp159
    tmp161 = tmp158 < tmp158
    tmp162 = tmp161 & tmp157
    tmp163 = tl.full([1], -0.035, tl.float64)
    tmp164 = tl.full(tmp163.shape, 0.0, tmp163.dtype)
    tmp165 = tl.where(tmp162, tmp163, tmp164)
    tmp166 = tmp158 >= tmp158
    tmp167 = tl.full([1], 2, tl.int64)
    tmp168 = tmp158 < tmp167
    tmp169 = tmp166 & tmp157
    tmp170 = tl.load(in_ptr0 + (x1), tmp169 & xmask, eviction_policy='evict_last', other=0.0)
    tmp171 = tl.full([1], 0.5, tl.float64)
    tmp172 = tmp170 * tmp171
    tmp173 = tl.full([1], 1e-09, tl.float64)
    tmp174 = tl.maximum(tmp172, tmp173, tl.PropagateNan.ALL)
    tmp175 = -tmp174
    tmp176 = tl.full(tmp175.shape, 0.0, tmp175.dtype)
    tmp177 = tl.where(tmp169, tmp175, tmp176)
    tmp178 = tl.where(tmp161, tmp165, tmp177)
    tmp179 = tl.full([1], 0.035, tl.float64)
    tmp180 = tl.full(tmp179.shape, 0.0, tmp179.dtype)
    tmp181 = tl.where(tmp162, tmp179, tmp180)
    tmp182 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp183 = tl.where(tmp169, tmp174, tmp182)
    tmp184 = tl.where(tmp161, tmp181, tmp183)
    tmp185 = tmp184 - tmp178
    tmp186 = tmp178 + tmp185
    tmp187 = tl.full(tmp186.shape, 0.0, tmp186.dtype)
    tmp188 = tl.where(tmp157, tmp186, tmp187)
    tmp189 = tmp4 >= tmp155
    tmp190 = tl.full([1], 7, tl.int64)
    tmp191 = tmp4 < tmp190
    tmp192 = tmp189 & tmp191
    tmp193 = tl.full([1], 0, tl.int64)
    tmp194 = tmp193 >= tmp193
    tmp195 = tl.full([1], 1, tl.int64)
    tmp196 = tmp193 < tmp195
    tmp197 = tmp196 & tmp192
    tmp198 = tl.full([1], -0.035, tl.float64)
    tmp199 = tl.full(tmp198.shape, 0.0, tmp198.dtype)
    tmp200 = tl.where(tmp197, tmp198, tmp199)
    tmp201 = tmp193 >= tmp195
    tmp202 = tl.full([1], 2, tl.int64)
    tmp203 = tmp193 < tmp202
    tmp204 = tmp201 & tmp192
    tmp205 = tl.load(in_ptr0 + (x1), tmp204 & xmask, eviction_policy='evict_last', other=0.0)
    tmp206 = tl.full([1], 0.5, tl.float64)
    tmp207 = tmp205 * tmp206
    tmp208 = tl.full([1], 1e-09, tl.float64)
    tmp209 = tl.maximum(tmp207, tmp208, tl.PropagateNan.ALL)
    tmp210 = -tmp209
    tmp211 = tl.full(tmp210.shape, 0.0, tmp210.dtype)
    tmp212 = tl.where(tmp204, tmp210, tmp211)
    tmp213 = tl.where(tmp196, tmp200, tmp212)
    tmp214 = tl.full(tmp213.shape, 0.0, tmp213.dtype)
    tmp215 = tl.where(tmp192, tmp213, tmp214)
    tmp216 = tmp0 >= tmp190
    tmp217 = tl.full([1], 8, tl.int64)
    tmp218 = tmp0 < tmp217
    tmp219 = tl.full([1], 1, tl.int64)
    tmp220 = tl.full([1], 0, tl.int64)
    tmp221 = tmp219 >= tmp220
    tmp222 = tmp219 < tmp219
    tmp223 = tmp222 & tmp216
    tmp224 = tl.full([1], -0.035, tl.float64)
    tmp225 = tl.full(tmp224.shape, 0.0, tmp224.dtype)
    tmp226 = tl.where(tmp223, tmp224, tmp225)
    tmp227 = tmp219 >= tmp219
    tmp228 = tl.full([1], 2, tl.int64)
    tmp229 = tmp219 < tmp228
    tmp230 = tmp227 & tmp216
    tmp231 = tl.load(in_ptr0 + (x1), tmp230 & xmask, eviction_policy='evict_last', other=0.0)
    tmp232 = tl.full([1], 0.5, tl.float64)
    tmp233 = tmp231 * tmp232
    tmp234 = tl.full([1], 1e-09, tl.float64)
    tmp235 = tl.maximum(tmp233, tmp234, tl.PropagateNan.ALL)
    tmp236 = -tmp235
    tmp237 = tl.full(tmp236.shape, 0.0, tmp236.dtype)
    tmp238 = tl.where(tmp230, tmp236, tmp237)
    tmp239 = tl.where(tmp222, tmp226, tmp238)
    tmp240 = tl.full([1], 0.035, tl.float64)
    tmp241 = tl.full(tmp240.shape, 0.0, tmp240.dtype)
    tmp242 = tl.where(tmp223, tmp240, tmp241)
    tmp243 = tl.full(tmp235.shape, 0.0, tmp235.dtype)
    tmp244 = tl.where(tmp230, tmp235, tmp243)
    tmp245 = tl.where(tmp222, tmp242, tmp244)
    tmp246 = tmp245 - tmp239
    tmp247 = tmp239 + tmp246
    tmp248 = tl.full(tmp247.shape, 0.0, tmp247.dtype)
    tmp249 = tl.where(tmp216, tmp247, tmp248)
    tmp250 = tl.where(tmp192, tmp215, tmp249)
    tmp251 = tl.where(tmp157, tmp188, tmp250)
    tmp252 = tl.where(tmp122, tmp153, tmp251)
    tmp253 = tl.where(tmp95, tmp118, tmp252)
    tmp254 = tl.where(tmp60, tmp91, tmp253)
    tmp255 = tl.where(tmp33, tmp56, tmp254)
    tmp256 = tl.where(tmp6, tmp29, tmp255)
    tl.store(out_ptr0 + (x2), tmp256, xmask)
