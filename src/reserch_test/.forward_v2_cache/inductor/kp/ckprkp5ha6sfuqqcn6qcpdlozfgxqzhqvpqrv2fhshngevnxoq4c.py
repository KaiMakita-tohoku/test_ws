
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 131072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_atan2_cat_cos_div_mm_mul_pow_select_sin_slice_sub_sum_transpose_unbind_view_26(in_ptr0, in_ptr1, in_ptr2, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (6*x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 6*x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (2 + 6*x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (3 + 6*x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (4 + 6*x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (5 + 6*x0), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr1 + (4 + 16*x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (16*x0), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr2 + (2 + 4*x0), None, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (3 + 4*x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp11 = tmp0 * tmp0
    tmp12 = tmp3 * tmp3
    tmp13 = tmp11 + tmp12
    tmp14 = tmp7 * tmp7
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full([1], 0.002025, tl.float64)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp1 * tmp1
    tmp19 = tmp4 * tmp4
    tmp20 = tmp18 + tmp19
    tmp21 = tmp8 * tmp8
    tmp22 = tmp20 + tmp21
    tmp23 = tmp22 + tmp16
    tmp24 = tmp17 * tmp23
    tmp25 = tmp10 * tmp10
    tmp26 = tmp24 - tmp25
    tmp29 = libdevice.atan2(tmp27, tmp28)
    tmp30 = libdevice.cos(tmp29)
    tmp32 = tmp30 * tmp31
    tmp33 = libdevice.sin(tmp29)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 - tmp35
    tmp37 = tl.full([1], 0.04, tl.float64)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp23 * tmp38
    tmp40 = tmp33 * tmp31
    tmp41 = tmp30 * tmp34
    tmp42 = tmp40 + tmp41
    tmp43 = tmp42 * tmp37
    tmp44 = tmp10 * tmp43
    tmp45 = tmp39 - tmp44
    tmp46 = (tmp45 / tmp26)
    tmp47 = tmp17 * tmp43
    tmp48 = tmp10 * tmp38
    tmp49 = tmp47 - tmp48
    tmp50 = (tmp49 / tmp26)
    tl.store(out_ptr2 + (x0), tmp46, None)
    tl.store(out_ptr3 + (x0), tmp50, None)
