
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 90866144}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5640192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex // 1377
    x1 = ((xindex // 3) % 51)
    x5 = xindex // 153
    x0 = (xindex % 3)
    x2 = ((xindex // 153) % 9)
    x7 = (xindex % 1377)
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x5), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr3 + (x0 + 3*x3), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr4 + (x0 + 3*x3), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr5 + (x2), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr6 + (x0 + 3*x3), None, eviction_policy='evict_last')
    tmp1 = tl.full([1], 1e-12, tl.float64)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 2.0, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 4.0, tl.float64)
    tmp8 = tmp2 * tmp7
    tmp9 = (tmp6 / tmp8)
    tmp10 = libdevice.ceil(tmp9)
    tmp11 = tl.full([1], 1.0, tl.float64)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 51.0, tl.float64)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.minimum(tmp3, tmp14, tl.PropagateNan.ALL)
    tmp16 = tmp15 + tmp11
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 * tmp5
    tmp19 = (tmp17 / tmp18)
    tmp20 = tmp15 - tmp19
    tmp21 = tmp2 * tmp20
    tmp23 = tl.full([1], 0.0, tl.float64)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp26 = tl.minimum(tmp24, tmp25, tl.PropagateNan.ALL)
    tmp29 = tmp28 - tmp26
    tmp30 = tmp27 * tmp29
    tmp31 = tmp26 + tmp30
    tmp32 = tmp21 * tmp31
    tl.store(out_ptr0 + (x7 + 1392*x3), tmp32, None)
