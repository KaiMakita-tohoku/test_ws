
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': 'fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 819232}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_div_maximum_mul_select_sinc_unbind_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + 2*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (2*x1), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr3 + (2 + 3*x1), None, eviction_policy='evict_last')
    tmp31 = in_ptr4
    tmp3 = tmp2.to(tl.float64)
    tmp5 = tl_math.abs(tmp4)
    tmp6 = tmp5 * tmp1
    tmp7 = tl.full([1], 100.0, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = libdevice.ceil(tmp8)
    tmp10 = tl_math.abs(tmp0)
    tmp11 = tmp10 * tmp1
    tmp12 = tmp11 * tmp7
    tmp13 = libdevice.ceil(tmp12)
    tmp14 = tl.maximum(tmp9, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = (tmp3 / tmp16)
    tmp18 = tl.minimum(tmp17, tmp15, tl.PropagateNan.ALL)
    tmp19 = tmp1 * tmp18
    tmp20 = tmp0 * tmp19
    tmp21 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.full([1], 3.141592653589793, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.full([1], 0.0, tl.float64)
    tmp26 = tmp24 == tmp25
    tmp27 = libdevice.sin(tmp24)
    tmp28 = (tmp27 / tmp24)
    tmp29 = tl.where(tmp26, tmp15, tmp28)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp20 * tmp33
    tmp35 = tmp32 + tmp34
    tmp36 = tmp30 + tmp20
    tl.store(out_ptr0 + (x2), tmp29, None)
    tl.store(out_ptr1 + (x2), tmp35, None)
    tl.store(out_ptr2 + (x2), tmp36, None)
