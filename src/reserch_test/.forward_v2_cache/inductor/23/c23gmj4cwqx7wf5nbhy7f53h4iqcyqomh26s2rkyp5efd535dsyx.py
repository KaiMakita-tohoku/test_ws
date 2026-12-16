
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'out_ptr4': '*i1', 'out_ptr5': '*i1', 'out_ptr6': '*i1', 'out_ptr7': '*i1', 'out_ptr8': '*i1', 'out_ptr9': '*i1', 'out_ptr10': '*i1', 'out_ptr11': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_select_stack_sub_sum_unbind_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 12, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 31}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_amax_amin_bitwise_and_bitwise_not_ceil_clamp_clamp_min_cos_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_rsub_select_stack_sub_sum_unbind_unsqueeze_view_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, out_ptr11, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (x0), xmask)
    tmp11 = tl.load(in_ptr3 + (x0), xmask)
    tmp53 = tl.load(in_ptr4 + (x0), xmask)
    tmp62 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp12 = tmp10 - tmp11
    tmp13 = tl.full([1], 3.141592653589793, tl.float64)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 6.283185307179586, tl.float64)
    tmp16 = (tmp14 % tmp15)
    tmp17 = tl.full([1], 0, tl.int32)
    tmp18 = tmp16 != tmp17
    tmp19 = (libdevice.signbit(tmp16) != 0) if (tmp16).dtype is tl.float32 or (tmp16).dtype is tl.float64 else tmp16 < 0
    tmp20 = (libdevice.signbit(tmp15) != 0) if (tmp15).dtype is tl.float32 or (tmp15).dtype is tl.float64 else tmp15 < 0
    tmp21 = tmp19 != tmp20
    tmp22 = tmp18 & tmp21
    tmp23 = tmp16 + tmp15
    tmp24 = tl.where(tmp22, tmp23, tmp16)
    tmp25 = tmp24 - tmp13
    tmp26 = tl_math.abs(tmp25)
    tmp27 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 + tmp28
    tmp30 = tl.full([1], 500.0, tl.float64)
    tmp31 = tmp29 * tmp30
    tmp32 = libdevice.ceil(tmp31)
    tmp33 = tl.full([1], 1.0, tl.float64)
    tmp34 = tl.maximum(tmp32, tmp33, tl.PropagateNan.ALL)
    tmp35 = tmp1 * tmp2
    tmp36 = tmp5 * tmp6
    tmp37 = tmp35 + tmp36
    tmp38 = -tmp37
    tmp39 = tl.full([1], 1e-30, tl.float64)
    tmp40 = tl.maximum(tmp8, tmp39, tl.PropagateNan.ALL)
    tmp41 = (tmp38 / tmp40)
    tmp42 = tl.full([1], 0.0, tl.float64)
    tmp43 = tl.maximum(tmp41, tmp42, tl.PropagateNan.ALL)
    tmp44 = tl.minimum(tmp43, tmp33, tl.PropagateNan.ALL)
    tmp45 = tmp44 * tmp2
    tmp46 = tmp1 + tmp45
    tmp47 = tmp46 * tmp46
    tmp48 = tmp44 * tmp6
    tmp49 = tmp5 + tmp48
    tmp50 = tmp49 * tmp49
    tmp51 = tmp47 + tmp50
    tmp52 = libdevice.sqrt(tmp51)
    tmp54 = tl.full([1], 0.5, tl.float64)
    tmp55 = tmp53 * tmp54
    tmp56 = tl.full([1], 0.005, tl.float64)
    tmp57 = tmp55 + tmp56
    tmp58 = tl.full([1], 0.04, tl.float64)
    tmp59 = libdevice.hypot(tmp57, tmp58)
    tmp60 = tmp59 + tmp27
    tmp61 = tmp52 <= tmp60
    tmp63 = tmp62 & tmp61
    tmp64 = tl.full([1], 32.0, tl.float64)
    tmp65 = tmp34 > tmp64
    tmp66 = tmp63 & tmp65
    tmp67 = tmp66 == 0
    tmp68 = tmp63 & tmp67
    tmp69 = tl.full([1], True, tl.int1)
    tmp70 = tmp68 & tmp69
    tmp73 = tmp72.to(tl.float64)
    tmp74 = tmp73 <= tmp34
    tmp75 = tmp70 & tmp74
    tl.store(out_ptr0 + (x0), tmp34, xmask)
    tl.store(out_ptr1 + (x0), tmp61, xmask)
    tl.store(out_ptr2 + (x0), tmp66, xmask)
    tl.store(out_ptr3 + (x0), tmp75, xmask)
    tl.store(out_ptr4 + (x0), tmp68, xmask)
    tl.store(out_ptr5 + (x0), tmp68, xmask)
    tl.store(out_ptr6 + (x0), tmp68, xmask)
    tl.store(out_ptr7 + (x0), tmp68, xmask)
    tl.store(out_ptr8 + (x0), tmp68, xmask)
    tl.store(out_ptr9 + (x0), tmp68, xmask)
    tl.store(out_ptr10 + (x0), tmp68, xmask)
    tl.store(out_ptr11 + (x0), tmp68, xmask)
