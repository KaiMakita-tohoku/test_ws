
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 7, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 26672}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_clamp_max_clamp_min_div_maximum_minimum_mul_neg_pow_slice_sqrt_sub_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp13 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr2 + (x2), xmask)
    tmp16 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr5 + (x2), xmask)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (5*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 3, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (3 + 5*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.where(tmp6, tmp7, tmp11)
    tmp15 = tmp13 - tmp14
    tmp17 = (tmp15 / tmp16)
    tmp18 = tl.full([1], 4.0, tl.float64)
    tmp19 = tmp16 * tmp18
    tmp20 = tmp12 - tmp19
    tmp21 = tl.maximum(tmp17, tmp20, tl.PropagateNan.ALL)
    tmp22 = tl.full([1], -2.0, tl.float64)
    tmp23 = tl.maximum(tmp21, tmp22, tl.PropagateNan.ALL)
    tmp24 = tmp14 - tmp13
    tmp25 = tl.full([1], 0.0, tl.float64)
    tmp26 = tl.maximum(tmp24, tmp25, tl.PropagateNan.ALL)
    tmp27 = tl.full([1], 8.0, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp19 * tmp19
    tmp30 = tmp29 + tmp28
    tmp31 = libdevice.sqrt(tmp30)
    tmp32 = tmp31 + tmp19
    tmp33 = (tmp28 / tmp32)
    tmp34 = -tmp33
    tmp35 = tl.maximum(tmp23, tmp34, tl.PropagateNan.ALL)
    tmp37 = tmp36 - tmp14
    tmp38 = (tmp37 / tmp16)
    tmp39 = tmp12 + tmp19
    tmp40 = tl.minimum(tmp38, tmp39, tl.PropagateNan.ALL)
    tmp41 = tl.full([1], 2.0, tl.float64)
    tmp42 = tl.minimum(tmp40, tmp41, tl.PropagateNan.ALL)
    tmp43 = tl.maximum(tmp37, tmp25, tl.PropagateNan.ALL)
    tmp44 = tmp43 * tmp27
    tmp45 = tmp29 + tmp44
    tmp46 = libdevice.sqrt(tmp45)
    tmp47 = tmp46 + tmp19
    tmp48 = (tmp44 / tmp47)
    tmp49 = tl.minimum(tmp42, tmp48, tl.PropagateNan.ALL)
    tmp51 = tmp50 - tmp14
    tmp52 = (tmp51 / tmp16)
    tmp53 = tl.maximum(tmp52, tmp35, tl.PropagateNan.ALL)
    tmp54 = tl.minimum(tmp53, tmp49, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp12, xmask)
    tl.store(out_ptr1 + (x2), tmp35, xmask)
    tl.store(out_ptr2 + (x2), tmp49, xmask)
    tl.store(out_ptr3 + (x2), tmp33, xmask)
    tl.store(out_ptr4 + (x2), tmp48, xmask)
    tl.store(out_ptr5 + (x2), tmp52, xmask)
    tl.store(out_ptr6 + (x2), tmp54, xmask)
