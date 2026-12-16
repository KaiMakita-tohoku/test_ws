
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_arange_bitwise_and_clamp_max_div_ge_gt_le_mul_neg_new_full_select_sub_unsqueeze_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 49152}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_arange_bitwise_and_clamp_max_div_ge_gt_le_mul_neg_new_full_select_sub_unsqueeze_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x1 = xindex // 8
    x0 = (xindex % 8)
    tmp0 = tl.load(in_ptr0 + (8*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (2*x1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (2*x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr4 + (8*x2), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr4 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr4 + (1 + 8*x2), None, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr1 + (1 + 2*x1), None, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr2 + (1 + 2*x1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr4 + (3 + 8*x2), None, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr4 + (5 + 8*x2), None, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr4 + (7 + 8*x2), None, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last')
    tmp3 = tmp2 - tmp1
    tmp5 = (16 + x0).to(tl.float64)
    tmp6 = (tmp5).to(tl.float64)
    tmp7 = (tmp6 / tmp4)
    tmp8 = tl.full([1], 1.0, tl.float64)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tmp3 * tmp9
    tmp11 = tmp1 + tmp10
    tmp12 = tmp0 + tmp11
    tmp14 = tmp13 + tmp11
    tmp15 = tl.minimum(tmp12, tmp14, tl.PropagateNan.ALL)
    tmp17 = tmp16 + tmp11
    tmp18 = tl.minimum(tmp15, tmp17, tl.PropagateNan.ALL)
    tmp20 = tmp19 + tmp11
    tmp21 = tl.minimum(tmp18, tmp20, tl.PropagateNan.ALL)
    tmp22 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp23 = tmp21 > tmp22
    tmp25 = (17 + x0).to(tl.float64)
    tmp26 = (tmp25).to(tl.float64)
    tmp27 = (tmp26 / tmp4)
    tmp28 = tl.minimum(tmp27, tmp8, tl.PropagateNan.ALL)
    tmp29 = tmp3 * tmp28
    tmp30 = tmp1 + tmp29
    tmp31 = tmp24 + tmp30
    tmp33 = tmp32 + tmp30
    tmp34 = tl.minimum(tmp31, tmp33, tl.PropagateNan.ALL)
    tmp36 = tmp35 + tmp30
    tmp37 = tl.minimum(tmp34, tmp36, tl.PropagateNan.ALL)
    tmp39 = tmp38 + tmp30
    tmp40 = tl.minimum(tmp37, tmp39, tl.PropagateNan.ALL)
    tmp41 = tl.full([1], 0.035, tl.float64)
    tmp42 = tmp40 <= tmp41
    tmp43 = tmp23 & tmp42
    tmp47 = tmp46 - tmp45
    tmp48 = tmp47 * tmp28
    tmp49 = tmp45 + tmp48
    tmp50 = tmp44 + tmp49
    tmp52 = tmp51 + tmp49
    tmp53 = tl.minimum(tmp50, tmp52, tl.PropagateNan.ALL)
    tmp55 = tmp54 + tmp49
    tmp56 = tl.minimum(tmp53, tmp55, tl.PropagateNan.ALL)
    tmp58 = tmp57 + tmp49
    tmp59 = tl.minimum(tmp56, tmp58, tl.PropagateNan.ALL)
    tmp61 = tl.full([1], 0.5, tl.float64)
    tmp62 = tmp60 * tmp61
    tmp63 = -tmp62
    tmp64 = tl.full([1], 1e-09, tl.float64)
    tmp65 = tmp63 - tmp64
    tmp66 = tmp59 >= tmp65
    tmp67 = tl.maximum(tmp50, tmp52, tl.PropagateNan.ALL)
    tmp68 = tl.maximum(tmp67, tmp55, tl.PropagateNan.ALL)
    tmp69 = tl.maximum(tmp68, tmp58, tl.PropagateNan.ALL)
    tmp70 = tmp62 + tmp64
    tmp71 = tmp69 <= tmp70
    tmp72 = tmp66 & tmp71
    tl.store(out_ptr0 + (x2), tmp43, None)
    tl.store(out_ptr1 + (x2), tmp72, None)
