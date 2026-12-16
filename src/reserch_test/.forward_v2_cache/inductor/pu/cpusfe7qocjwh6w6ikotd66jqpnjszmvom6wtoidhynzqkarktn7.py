
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 63520}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_ceil_clamp_max_clamp_min_cos_div_maximum_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 8
    x1 = ((xindex // 2) % 4)
    x4 = xindex // 2
    x0 = (xindex % 2)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 2*x2), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (x4), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp3 = tmp2.to(tl.float64)
    tmp4 = tl_math.abs(tmp0)
    tmp5 = tmp4 * tmp1
    tmp6 = tl.full([1], 100.0, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = libdevice.ceil(tmp7)
    tmp10 = tl_math.abs(tmp9)
    tmp11 = tmp10 * tmp1
    tmp12 = tmp11 * tmp6
    tmp13 = libdevice.ceil(tmp12)
    tmp14 = tl.maximum(tmp8, tmp13, tl.PropagateNan.ALL)
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tmp17 = (tmp3 / tmp16)
    tmp18 = tl.minimum(tmp17, tmp15, tl.PropagateNan.ALL)
    tmp19 = tmp1 * tmp18
    tmp20 = tmp0 * tmp19
    tmp22 = tmp20 * tmp21
    tmp23 = (x0).to(tl.int32)
    tmp24 = tl.full([1], 0, tl.int64)
    tmp25 = tmp23 >= tmp24
    tmp26 = (x0).to(tl.int64)
    tmp27 = (tmp26).to(tl.int64)
    tmp28 = tl.full([1], 1, tl.int64)
    tmp29 = tmp27 < tmp28
    tmp30 = tl.load(in_ptr4 + (x4), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp29, tmp31, tmp32)
    tmp34 = tmp23 >= tmp28
    tmp35 = tl.full([1], 2, tl.int64)
    tmp36 = tmp23 < tmp35
    tmp37 = tl.load(in_ptr4 + (x4), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = libdevice.sin(tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp34, tmp38, tmp39)
    tmp41 = tl.where(tmp29, tmp33, tmp40)
    tmp42 = tmp22 * tmp41
    tmp44 = tl.load(in_ptr5 + (2 + 3*x2), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = libdevice.cos(tmp44)
    tmp46 = tl.load(in_ptr6 + (0))
    tmp47 = tl.broadcast_to(tmp46, [XBLOCK])
    tmp48 = tl.where(tmp29, tmp47, 0.0)
    tmp49 = tmp45 * tmp48
    tmp50 = libdevice.sin(tmp44)
    tmp51 = tl.load(in_ptr6 + (1))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp53 = tl.where(tmp29, tmp52, 0.0)
    tmp54 = tmp50 * tmp53
    tmp55 = tmp49 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp29, tmp55, tmp56)
    tmp58 = tl.load(in_ptr5 + (2 + 3*x2), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = libdevice.sin(tmp58)
    tmp60 = tl.load(in_ptr6 + (0))
    tmp61 = tl.broadcast_to(tmp60, [XBLOCK])
    tmp62 = tl.where(tmp34, tmp61, 0.0)
    tmp63 = tmp59 * tmp62
    tmp64 = libdevice.cos(tmp58)
    tmp65 = tl.load(in_ptr6 + (1))
    tmp66 = tl.broadcast_to(tmp65, [XBLOCK])
    tmp67 = tl.where(tmp34, tmp66, 0.0)
    tmp68 = tmp64 * tmp67
    tmp69 = tmp63 + tmp68
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp34, tmp69, tmp70)
    tmp72 = tl.where(tmp29, tmp57, tmp71)
    tmp73 = tmp43 + tmp72
    tmp74 = tmp73 + tmp42
    tmp75 = tl.load(in_ptr7 + (x4), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp76 = libdevice.cos(tmp75)
    tmp77 = tmp76 * tmp48
    tmp78 = libdevice.sin(tmp75)
    tmp79 = tmp78 * tmp53
    tmp80 = tmp77 - tmp79
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp29, tmp80, tmp81)
    tmp83 = tl.load(in_ptr7 + (x4), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp84 = libdevice.sin(tmp83)
    tmp85 = tmp84 * tmp62
    tmp86 = libdevice.cos(tmp83)
    tmp87 = tmp86 * tmp67
    tmp88 = tmp85 + tmp87
    tmp89 = tl.full(tmp88.shape, 0.0, tmp88.dtype)
    tmp90 = tl.where(tmp34, tmp88, tmp89)
    tmp91 = tl.where(tmp29, tmp82, tmp90)
    tmp92 = tmp74 - tmp91
    tl.store(in_out_ptr0 + (x5), tmp92, xmask)
