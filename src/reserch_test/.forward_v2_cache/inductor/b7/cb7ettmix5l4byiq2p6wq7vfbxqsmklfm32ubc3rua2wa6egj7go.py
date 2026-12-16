
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 82816}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_30(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x3 = xindex // 64
    x2 = ((xindex // 8) % 8)
    x1 = ((xindex // 2) % 4)
    x6 = xindex
    x4 = (xindex % 8)
    x5 = xindex // 8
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
    tmp24 = (25 + x2).to(tl.float64)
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
    tmp60 = (25 + x2).to(tl.float64)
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
    tmp81 = (25 + x2).to(tl.float64)
    tmp82 = (tmp81).to(tl.float64)
    tmp83 = (tmp82 / tmp80)
    tmp84 = tl.full([1], 1.0, tl.float64)
    tmp85 = tl.minimum(tmp83, tmp84, tl.PropagateNan.ALL)
    tmp86 = tmp79 * tmp85
    tmp87 = tmp77 + tmp86
    tmp88 = tmp76 + tmp87
    tmp89 = (24 + x2).to(tl.float64)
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
    tmp104 = (24 + x2).to(tl.float64)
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
    tmp120 = (24 + x2).to(tl.float64)
    tmp121 = (tmp120).to(tl.float64)
    tmp122 = (tmp121 / tmp80)
    tmp123 = tl.minimum(tmp122, tmp84, tl.PropagateNan.ALL)
    tmp124 = tmp79 * tmp123
    tmp125 = tmp77 + tmp124
    tmp126 = tmp119 + tmp125
    tl.store(out_ptr0 + (x6), tmp76, xmask)
    tl.store(out_ptr1 + (x6), tmp88, xmask)
    tl.store(out_ptr2 + (x4 + 16*x5), tmp88, xmask)
    tl.store(out_ptr3 + (x6), tmp119, xmask)
    tl.store(out_ptr4 + (x4 + 16*x5), tmp126, xmask)
