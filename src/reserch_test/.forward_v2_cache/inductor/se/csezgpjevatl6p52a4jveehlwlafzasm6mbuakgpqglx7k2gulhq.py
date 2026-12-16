
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 458800}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-12, tl.float64)
    tmp5 = tl.maximum(tmp3, tmp4, tl.PropagateNan.ALL)
    tmp6 = (tmp2 / tmp5)
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 2, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr3 + (5*x1 + (x0)), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp7 >= tmp12
    tmp16 = tl.full([1], 3, tl.int64)
    tmp17 = tmp7 < tmp16
    tmp18 = tl.load(in_ptr3 + (3 + 5*x1), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tl.where(tmp13, tmp14, tmp18)
    tmp20 = tl.full([1], 4.0, tl.float64)
    tmp21 = tmp5 * tmp20
    tmp22 = tmp19 - tmp21
    tmp23 = tl.maximum(tmp6, tmp22, tl.PropagateNan.ALL)
    tmp24 = tl.full([1], -2.0, tl.float64)
    tmp25 = tl.maximum(tmp23, tmp24, tl.PropagateNan.ALL)
    tmp26 = tmp1 - tmp0
    tmp27 = tl.full([1], 0.0, tl.float64)
    tmp28 = tl.maximum(tmp26, tmp27, tl.PropagateNan.ALL)
    tmp29 = tl.full([1], 8.0, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp21 * tmp21
    tmp32 = tmp31 + tmp30
    tmp33 = libdevice.sqrt(tmp32)
    tmp34 = tmp33 + tmp21
    tmp35 = (tmp30 / tmp34)
    tmp36 = -tmp35
    tmp37 = tl.maximum(tmp25, tmp36, tl.PropagateNan.ALL)
    tmp39 = tmp38 - tmp1
    tmp40 = (tmp39 / tmp5)
    tmp41 = tmp19 + tmp21
    tmp42 = tl.minimum(tmp40, tmp41, tl.PropagateNan.ALL)
    tmp43 = tl.full([1], 2.0, tl.float64)
    tmp44 = tl.minimum(tmp42, tmp43, tl.PropagateNan.ALL)
    tmp45 = tl.maximum(tmp39, tmp27, tl.PropagateNan.ALL)
    tmp46 = tmp45 * tmp29
    tmp47 = tmp31 + tmp46
    tmp48 = libdevice.sqrt(tmp47)
    tmp49 = tmp48 + tmp21
    tmp50 = (tmp46 / tmp49)
    tmp51 = tl.minimum(tmp44, tmp50, tl.PropagateNan.ALL)
    tmp53 = tmp52 - tmp1
    tmp54 = (tmp53 / tmp5)
    tmp55 = tl.maximum(tmp54, tmp37, tl.PropagateNan.ALL)
    tmp56 = tl.minimum(tmp55, tmp51, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp37, xmask)
    tl.store(out_ptr1 + (x2), tmp51, xmask)
    tl.store(out_ptr2 + (x2), tmp56, xmask)
