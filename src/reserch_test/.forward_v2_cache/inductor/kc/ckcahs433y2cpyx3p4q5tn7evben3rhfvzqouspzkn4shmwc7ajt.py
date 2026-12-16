
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24576}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_div_ge_gt_le_lt_neg_new_full_select_sub_unsqueeze_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x1 = xindex // 8
    tmp0 = tl.load(in_ptr0 + (8*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (8*x2), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (2 + 8*x2), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (4 + 8*x2), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (6 + 8*x2), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2*x1), None, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (2*x1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (1 + 8*x2), None, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + 8*x2), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (5 + 8*x2), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr1 + (7 + 8*x2), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last')
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.034999999000000004, tl.float64)
    tmp8 = tmp6 > tmp7
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp13, tmp14, tl.PropagateNan.ALL)
    tmp16 = tl.full([1], 0.035, tl.float64)
    tmp17 = tmp15 <= tmp16
    tmp18 = tmp8 & tmp17
    tmp21 = tl.full([1], 1e-10, tl.float64)
    tmp22 = tmp20 - tmp21
    tmp23 = tmp19 < tmp22
    tmp24 = tmp18 & tmp23
    tmp27 = tl.minimum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp29 = tl.minimum(tmp27, tmp28, tl.PropagateNan.ALL)
    tmp31 = tl.minimum(tmp29, tmp30, tl.PropagateNan.ALL)
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = -tmp34
    tmp36 = tl.full([1], 1e-09, tl.float64)
    tmp37 = tmp35 - tmp36
    tmp38 = tmp31 >= tmp37
    tmp39 = tl.maximum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp40 = tl.maximum(tmp39, tmp28, tl.PropagateNan.ALL)
    tmp41 = tl.maximum(tmp40, tmp30, tl.PropagateNan.ALL)
    tmp42 = tmp34 + tmp36
    tmp43 = tmp41 <= tmp42
    tmp44 = tmp38 & tmp43
    tmp45 = tmp24 & tmp44
    tl.store(in_out_ptr0 + (x2), tmp45, None)
