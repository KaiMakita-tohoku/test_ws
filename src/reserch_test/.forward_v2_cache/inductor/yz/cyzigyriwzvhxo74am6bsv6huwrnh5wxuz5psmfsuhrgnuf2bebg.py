
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 20, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 66496}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_max_cos_div_mul_neg_remainder_sin_stack_sub_unbind_unsqueeze_view_3(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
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
    tmp81 = tl.load(in_ptr5 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr6 + (x0 + 2*x3), xmask, eviction_policy='evict_last')
    tmp84 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp87 = tl.load(in_ptr3 + (x3), xmask, eviction_policy='evict_last')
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
    tl.store(in_out_ptr0 + (x6), tmp93, xmask)
    tl.store(out_ptr0 + (x4 + 16*x5), tmp93, xmask)
    tl.store(in_out_ptr1 + (x6), tmp128, xmask)
    tl.store(out_ptr1 + (x4 + 16*x5), tmp128, xmask)
