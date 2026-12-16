
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_clamp_clamp_max_clamp_min_div_index_lift_fresh_maximum_minimum_mul_neg_pow_sqrt_sub_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 204848}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_clamp_max_clamp_min_div_index_lift_fresh_maximum_minimum_mul_neg_pow_sqrt_sub_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-12, tl.float64)
    tmp5 = tl.maximum(tmp3, tmp4, tl.PropagateNan.ALL)
    tmp6 = (tmp2 / tmp5)
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 < tmp8
    tmp10 = tl.full([1], 2, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.full([1], 3, tl.int64)
    tmp13 = tl.where(tmp11, tmp8, tmp12)
    tmp14 = tl.full([1], 0, tl.int64)
    tmp15 = tl.where(tmp9, tmp14, tmp13)
    tmp16 = tl.load(in_ptr3 + (tmp15 + 5*x1), xmask, eviction_policy='evict_last')
    tmp17 = tl.full([1], 4.0, tl.float64)
    tmp18 = tmp5 * tmp17
    tmp19 = tmp16 - tmp18
    tmp20 = tl.maximum(tmp6, tmp19, tl.PropagateNan.ALL)
    tmp21 = tl.full([1], -2.0, tl.float64)
    tmp22 = tl.maximum(tmp20, tmp21, tl.PropagateNan.ALL)
    tmp23 = tmp1 - tmp0
    tmp24 = tl.full([1], 0.0, tl.float64)
    tmp25 = tl.maximum(tmp23, tmp24, tl.PropagateNan.ALL)
    tmp26 = tl.full([1], 8.0, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp18 * tmp18
    tmp29 = tmp28 + tmp27
    tmp30 = libdevice.sqrt(tmp29)
    tmp31 = tmp30 + tmp18
    tmp32 = (tmp27 / tmp31)
    tmp33 = -tmp32
    tmp34 = tl.maximum(tmp22, tmp33, tl.PropagateNan.ALL)
    tmp36 = tmp35 - tmp1
    tmp37 = (tmp36 / tmp5)
    tmp38 = tmp16 + tmp18
    tmp39 = tl.minimum(tmp37, tmp38, tl.PropagateNan.ALL)
    tmp40 = tl.full([1], 2.0, tl.float64)
    tmp41 = tl.minimum(tmp39, tmp40, tl.PropagateNan.ALL)
    tmp42 = tl.maximum(tmp36, tmp24, tl.PropagateNan.ALL)
    tmp43 = tmp42 * tmp26
    tmp44 = tmp28 + tmp43
    tmp45 = libdevice.sqrt(tmp44)
    tmp46 = tmp45 + tmp18
    tmp47 = (tmp43 / tmp46)
    tmp48 = tl.minimum(tmp41, tmp47, tl.PropagateNan.ALL)
    tmp50 = tmp49 - tmp1
    tmp51 = (tmp50 / tmp5)
    tmp52 = tl.maximum(tmp51, tmp34, tl.PropagateNan.ALL)
    tmp53 = tl.minimum(tmp52, tmp48, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp34, xmask)
    tl.store(out_ptr1 + (x2), tmp48, xmask)
    tl.store(out_ptr2 + (x2), tmp53, xmask)
