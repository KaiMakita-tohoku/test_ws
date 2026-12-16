
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 10, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1114112}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_bitwise_and_bitwise_not_cos_div_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 6)
    x1 = xindex // 6
    x2 = xindex
    tmp120 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp121 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp137 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.full([1], -0.035, tl.float64)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tmp7 >= tmp12
    tmp19 = tl.full([1], 2, tl.int64)
    tmp20 = tmp7 < tmp19
    tmp21 = tmp18 & tmp6
    tmp22 = tl.load(in_ptr0 + (x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.full([1], 0.5, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp21, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp17, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp6, tmp27, tmp28)
    tmp30 = tmp4 >= tmp5
    tmp31 = tl.full([1], 4, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = ((-2) + x0).to(tl.int32)
    tmp35 = tl.full([1], 0, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = ((-2) + x0).to(tl.int64)
    tmp38 = (tmp37).to(tl.int64)
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 < tmp39
    tmp41 = tmp40 & tmp33
    tmp42 = tl.full([1], -0.035, tl.float64)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp41, tmp42, tmp43)
    tmp45 = tmp34 >= tmp39
    tmp46 = tl.full([1], 2, tl.int64)
    tmp47 = tmp34 < tmp46
    tmp48 = tmp45 & tmp33
    tmp49 = tl.load(in_ptr0 + (x1), tmp48 & xmask, eviction_policy='evict_last', other=0.0)
    tmp50 = tl.full([1], 0.5, tl.float64)
    tmp51 = tmp49 * tmp50
    tmp52 = -tmp51
    tmp53 = tl.full([1], 0.005, tl.float64)
    tmp54 = tmp52 - tmp53
    tmp55 = tl.full(tmp54.shape, 0.0, tmp54.dtype)
    tmp56 = tl.where(tmp48, tmp54, tmp55)
    tmp57 = tl.where(tmp40, tmp44, tmp56)
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp33, tmp57, tmp58)
    tmp60 = tmp0 >= tmp31
    tmp61 = tl.full([1], 6, tl.int64)
    tmp62 = tmp0 < tmp61
    tmp63 = ((-4) + x0).to(tl.int32)
    tmp64 = tl.full([1], 0, tl.int64)
    tmp65 = tmp63 >= tmp64
    tmp66 = ((-4) + x0).to(tl.int64)
    tmp67 = (tmp66).to(tl.int64)
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 < tmp68
    tmp70 = tmp69 & tmp60
    tmp71 = tl.full([1], -0.04, tl.float64)
    tmp72 = tl.full(tmp71.shape, 0.0, tmp71.dtype)
    tmp73 = tl.where(tmp70, tmp71, tmp72)
    tmp74 = tmp63 >= tmp68
    tmp75 = tl.full([1], 2, tl.int64)
    tmp76 = tmp63 < tmp75
    tmp77 = tmp74 & tmp60
    tmp78 = tl.load(in_ptr0 + (x1), tmp77 & xmask, eviction_policy='evict_last', other=0.0)
    tmp79 = tl.full([1], 0.5, tl.float64)
    tmp80 = tmp78 * tmp79
    tmp81 = -tmp80
    tmp82 = tl.full([1], 0.005, tl.float64)
    tmp83 = tmp81 - tmp82
    tmp84 = tl.full(tmp83.shape, 0.0, tmp83.dtype)
    tmp85 = tl.where(tmp77, tmp83, tmp84)
    tmp86 = tl.where(tmp69, tmp73, tmp85)
    tmp87 = tl.full(tmp86.shape, 0.0, tmp86.dtype)
    tmp88 = tl.where(tmp60, tmp86, tmp87)
    tmp89 = tl.where(tmp33, tmp59, tmp88)
    tmp90 = tl.where(tmp6, tmp29, tmp89)
    tmp91 = tl.full([1], 0.035, tl.float64)
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp14, tmp91, tmp92)
    tmp94 = tl.full([1], 0.005, tl.float64)
    tmp95 = tmp24 + tmp94
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp21, tmp95, tmp96)
    tmp98 = tl.where(tmp13, tmp93, tmp97)
    tmp99 = tl.full(tmp98.shape, 0.0, tmp98.dtype)
    tmp100 = tl.where(tmp6, tmp98, tmp99)
    tmp101 = tl.full([1], 0.035, tl.float64)
    tmp102 = tl.full(tmp101.shape, 0.0, tmp101.dtype)
    tmp103 = tl.where(tmp41, tmp101, tmp102)
    tmp104 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp105 = tl.where(tmp48, tmp52, tmp104)
    tmp106 = tl.where(tmp40, tmp103, tmp105)
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp33, tmp106, tmp107)
    tmp109 = tl.full([1], -0.035, tl.float64)
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp70, tmp109, tmp110)
    tmp112 = tmp80 + tmp82
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp77, tmp112, tmp113)
    tmp115 = tl.where(tmp69, tmp111, tmp114)
    tmp116 = tl.full(tmp115.shape, 0.0, tmp115.dtype)
    tmp117 = tl.where(tmp60, tmp115, tmp116)
    tmp118 = tl.where(tmp33, tmp108, tmp117)
    tmp119 = tl.where(tmp6, tmp100, tmp118)
    tmp122 = tmp120 - tmp121
    tmp123 = tl.full([1], 3.141592653589793, tl.float64)
    tmp124 = tmp122 + tmp123
    tmp125 = tl.full([1], 6.283185307179586, tl.float64)
    tmp126 = (tmp124 % tmp125)
    tmp127 = tl.full([1], 0, tl.int32)
    tmp128 = tmp126 != tmp127
    tmp129 = (libdevice.signbit(tmp126) != 0) if (tmp126).dtype is tl.float32 or (tmp126).dtype is tl.float64 else tmp126 < 0
    tmp130 = (libdevice.signbit(tmp125) != 0) if (tmp125).dtype is tl.float32 or (tmp125).dtype is tl.float64 else tmp125 < 0
    tmp131 = tmp129 != tmp130
    tmp132 = tmp128 & tmp131
    tmp133 = tmp126 + tmp125
    tmp134 = tl.where(tmp132, tmp133, tmp126)
    tmp135 = tmp134 - tmp123
    tmp136 = tl_math.abs(tmp135)
    tmp138 = tl.full([1], 2.0, tl.float64)
    tmp139 = tmp137 * tmp138
    tmp140 = (tmp136 / tmp139)
    tmp141 = libdevice.cos(tmp140)
    tmp142 = tl.full([1], 1.0, tl.float64)
    tmp143 = tmp142 - tmp141
    tmp144 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp145 = tmp143 * tmp144
    tmp146 = tmp90 - tmp145
    tmp147 = tl.full([1], 1e-09, tl.float64)
    tmp148 = tmp146 + tmp147
    tmp149 = tmp119 + tmp145
    tmp150 = tmp149 - tmp147
    tl.store(out_ptr0 + (x2), tmp90, xmask)
    tl.store(out_ptr1 + (x2), tmp119, xmask)
    tl.store(out_ptr2 + (x2), tmp148, xmask)
    tl.store(out_ptr3 + (x2), tmp148, xmask)
    tl.store(out_ptr4 + (x2), tmp148, xmask)
    tl.store(out_ptr5 + (x2), tmp148, xmask)
    tl.store(out_ptr6 + (x2), tmp150, xmask)
    tl.store(out_ptr7 + (x2), tmp150, xmask)
    tl.store(out_ptr8 + (x2), tmp150, xmask)
    tl.store(out_ptr9 + (x2), tmp150, xmask)
