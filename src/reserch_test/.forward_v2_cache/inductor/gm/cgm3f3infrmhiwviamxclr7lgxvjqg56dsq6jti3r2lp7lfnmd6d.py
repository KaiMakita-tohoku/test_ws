
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718712}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_eye_mul_nan_to_num_rsub_select_sin_unsqueeze_view_38(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 9
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x3 = (xindex % 9)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (4 + 5*x2), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr1 + (18 + x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (18 + x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last')
    tmp1 = tl.full([1], float("inf"), tl.float64)
    tmp2 = tmp0 == tmp1
    tmp3 = tl.full([1], float("-inf"), tl.float64)
    tmp4 = tmp0 == tmp3
    tmp5 = libdevice.isnan(tmp0).to(tl.int1)
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.where(tmp5, tmp6, tmp0)
    tmp8 = tl.full([1], -1.7976931348623157e+308, tl.float64)
    tmp9 = tl.where(tmp4, tmp8, tmp7)
    tmp10 = tl.full([1], 1.7976931348623157e+308, tl.float64)
    tmp11 = tl.where(tmp2, tmp10, tmp9)
    tmp12 = libdevice.cos(tmp11)
    tmp13 = (x1).to(tl.int16).to(tl.uint8)
    tmp14 = (tmp13).to(tl.uint8)
    tmp15 = (x0).to(tl.int16).to(tl.uint8)
    tmp16 = (tmp15).to(tl.uint8)
    tmp17 = tmp14 == tmp16
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp12 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp12
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp19 + tmp25
    tmp27 = libdevice.sin(tmp11)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr0 + (x5), tmp30, None)
