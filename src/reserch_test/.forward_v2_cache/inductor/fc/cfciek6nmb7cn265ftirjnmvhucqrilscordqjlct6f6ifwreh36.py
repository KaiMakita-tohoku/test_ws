
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*i1', 'out_ptr1': '*fp64', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 48128}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_bitwise_and_bitwise_not_ceil_clamp_clamp_min_div_gt_hypot_le_linalg_vector_norm_mul_neg_new_full_pow_remainder_select_sub_sum_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x0), xmask)
    tmp39 = tl.load(in_ptr3 + (x0), xmask)
    tmp40 = tl.load(in_ptr4 + (x0), xmask)
    tmp62 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp2 = tmp1 - tmp0
    tmp3 = tmp0 * tmp2
    tmp6 = tmp5 - tmp4
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = -tmp8
    tmp10 = tmp2 * tmp2
    tmp11 = tmp6 * tmp6
    tmp12 = tmp10 + tmp11
    tmp13 = tl.full([1], 1e-30, tl.float64)
    tmp14 = tl.maximum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = (tmp9 / tmp14)
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.maximum(tmp15, tmp16, tl.PropagateNan.ALL)
    tmp18 = tl.full([1], 1.0, tl.float64)
    tmp19 = tl.minimum(tmp17, tmp18, tl.PropagateNan.ALL)
    tmp20 = tmp19 * tmp2
    tmp21 = tmp0 + tmp20
    tmp22 = tmp21 * tmp21
    tmp23 = tmp19 * tmp6
    tmp24 = tmp4 + tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = libdevice.sqrt(tmp26)
    tmp29 = tl.full([1], 0.5, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full([1], 0.005, tl.float64)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.full([1], 0.04, tl.float64)
    tmp34 = libdevice.hypot(tmp32, tmp33)
    tmp35 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp36 = tmp34 + tmp35
    tmp37 = tmp27 <= tmp36
    tmp38 = libdevice.sqrt(tmp12)
    tmp41 = tmp39 - tmp40
    tmp42 = tl.full([1], 3.141592653589793, tl.float64)
    tmp43 = tmp41 + tmp42
    tmp44 = tl.full([1], 6.283185307179586, tl.float64)
    tmp45 = (tmp43 % tmp44)
    tmp46 = tl.full([1], 0, tl.int32)
    tmp47 = tmp45 != tmp46
    tmp48 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp49 = (libdevice.signbit(tmp44) != 0) if (tmp44).dtype is tl.float32 or (tmp44).dtype is tl.float64 else tmp44 < 0
    tmp50 = tmp48 != tmp49
    tmp51 = tmp47 & tmp50
    tmp52 = tmp45 + tmp44
    tmp53 = tl.where(tmp51, tmp52, tmp45)
    tmp54 = tmp53 - tmp42
    tmp55 = tl_math.abs(tmp54)
    tmp56 = tmp55 * tmp35
    tmp57 = tmp38 + tmp56
    tmp58 = tl.full([1], 500.0, tl.float64)
    tmp59 = tmp57 * tmp58
    tmp60 = libdevice.ceil(tmp59)
    tmp61 = tl.maximum(tmp60, tmp18, tl.PropagateNan.ALL)
    tmp63 = tmp62 & tmp37
    tmp64 = tl.full([1], 32.0, tl.float64)
    tmp65 = tmp61 > tmp64
    tmp66 = tmp63 & tmp65
    tmp67 = tmp66 == 0
    tmp68 = tmp63 & tmp67
    tmp69 = tl.full([1], True, tl.int1)
    tmp70 = tmp68 & tmp69
    tmp73 = tmp72.to(tl.float64)
    tmp74 = tmp73 <= tmp61
    tmp75 = tmp70 & tmp74
    tl.store(out_ptr0 + (x0), tmp37, xmask)
    tl.store(out_ptr1 + (x0), tmp61, xmask)
    tl.store(out_ptr2 + (x0), tmp66, xmask)
    tl.store(out_ptr3 + (x0), tmp75, xmask)
