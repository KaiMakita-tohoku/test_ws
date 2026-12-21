
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 22716896}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_ceil_clamp_clamp_min_div_minimum_mul_sub_unsqueeze_zeros_like_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1410048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 1377
    x1 = ((xindex // 3) % 51)
    x5 = xindex // 153
    x0 = (xindex % 3)
    x2 = ((xindex // 153) % 9)
    x7 = (xindex % 1377)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x5), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr3 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr4 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr5 + (x2), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr6 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 1e-12, tl.float64)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 2.0, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 4.0, tl.float64)
    tmp8 = tmp2 * tmp7
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1], 1e-08, tl.float64)
    tmp11 = tmp9 - tmp10
    tmp12 = libdevice.ceil(tmp11)
    tmp13 = tl.full([1], 1.0, tl.float64)
    tmp14 = tl.maximum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.full([1], 51.0, tl.float64)
    tmp16 = tl.minimum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = tl.minimum(tmp3, tmp16, tl.PropagateNan.ALL)
    tmp18 = tmp17 + tmp13
    tmp19 = tmp17 * tmp18
    tmp20 = tmp16 * tmp5
    tmp21 = (tmp19 / tmp20)
    tmp22 = tmp17 - tmp21
    tmp23 = tmp2 * tmp22
    tmp25 = tl.full([1], 0.0, tl.float64)
    tmp26 = tl.maximum(tmp25, tmp24, tl.PropagateNan.ALL)
    tmp28 = tl.minimum(tmp26, tmp27, tl.PropagateNan.ALL)
    tmp31 = tmp30 - tmp28
    tmp32 = tmp29 * tmp31
    tmp33 = tmp28 + tmp32
    tmp34 = tmp23 * tmp33
    tl.store(out_ptr0 + (x7 + 1392*x3), tmp34, xmask)
