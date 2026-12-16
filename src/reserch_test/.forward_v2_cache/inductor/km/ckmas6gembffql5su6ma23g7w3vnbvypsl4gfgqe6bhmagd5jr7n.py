
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 15040512}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_acos_add_atan2_clamp_div_hypot_permute_remainder_rsub_stack_sub_unbind_view_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 940032
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr0 + (1 + 3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = libdevice.atan2(tmp7, tmp8)
    tmp10 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 0.795, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp13 = libdevice.hypot(tmp8, tmp7)
    tmp14 = (tmp12 / tmp13)
    tmp15 = tl.full([1], -1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.minimum(tmp16, tmp17, tl.PropagateNan.ALL)
    tmp19 = libdevice.acos(tmp18)
    tmp20 = tmp9 - tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr0 + (2 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = libdevice.atan2(tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (3*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 0.795, tl.float64)
    tmp31 = tmp30 - tmp29
    tmp32 = libdevice.hypot(tmp27, tmp26)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tl.full([1], -1.0, tl.float64)
    tmp35 = tl.maximum(tmp33, tmp34, tl.PropagateNan.ALL)
    tmp36 = tl.full([1], 1.0, tl.float64)
    tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
    tmp38 = libdevice.acos(tmp37)
    tmp39 = tmp28 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tmp43 = tl.full([1], 3.141592653589793, tl.float64)
    tmp44 = tmp42 + tmp43
    tmp45 = tl.full([1], 6.283185307179586, tl.float64)
    tmp46 = (tmp44 % tmp45)
    tmp47 = tl.full([1], 0, tl.int32)
    tmp48 = tmp46 != tmp47
    tmp49 = (libdevice.signbit(tmp46) != 0) if (tmp46).dtype is tl.float32 or (tmp46).dtype is tl.float64 else tmp46 < 0
    tmp50 = (libdevice.signbit(tmp45) != 0) if (tmp45).dtype is tl.float32 or (tmp45).dtype is tl.float64 else tmp45 < 0
    tmp51 = tmp49 != tmp50
    tmp52 = tmp48 & tmp51
    tmp53 = tmp46 + tmp45
    tmp54 = tl.where(tmp52, tmp53, tmp46)
    tmp55 = tmp54 - tmp43
    tl.store(out_ptr0 + (x2), tmp55, xmask)
