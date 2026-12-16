
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*i64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 105472}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_any_bitwise_and_cat_ceil_clamp_min_div_le_maximum_mul_select_unbind_unsqueeze_where_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr2 + (x2), xmask)
    tmp22 = tl.load(in_ptr5 + (2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (1 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp29 = tl.load(in_ptr6 + (0))
    tmp30 = tl.broadcast_to(tmp29, [XBLOCK])
    tmp32 = tl.load(in_ptr3 + (2*x1), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr3 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr5 + (6 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp54 = tl.load(in_ptr5 + (7 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp58 = tl.load(in_ptr6 + (1))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp66 = tl.load(in_ptr5 + (12 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp69 = tl.load(in_ptr5 + (13 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp73 = tl.load(in_ptr6 + (2))
    tmp74 = tl.broadcast_to(tmp73, [XBLOCK])
    tmp81 = tl.load(in_ptr5 + (18 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp84 = tl.load(in_ptr5 + (19 + 2*x0 + 24*x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp88 = tl.load(in_ptr6 + (3))
    tmp89 = tl.broadcast_to(tmp88, [XBLOCK])
    tmp1 = (x0).to(tl.int32)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = (x0).to(tl.int64)
    tmp5 = (tmp4).to(tl.int64)
    tmp6 = tl.full([1], 2, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = tl.load(in_ptr1 + (2*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp1 >= tmp6
    tmp10 = tl.full([1], 3, tl.int64)
    tmp11 = tmp1 < tmp10
    tmp12 = tl.load(in_ptr2 + (2 + 3*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (1 + 2*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.load(in_ptr4 + (x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp12 + tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp9, tmp16, tmp17)
    tmp19 = tl.where(tmp7, tmp8, tmp18)
    tmp21 = tl.where(tmp0, tmp19, tmp20)
    tmp23 = tmp22.to(tl.int64)
    tmp24 = (tmp23 != 0)
    tmp26 = tmp25.to(tl.int64)
    tmp27 = (tmp26 != 0)
    tmp28 = tmp24 | tmp27
    tmp31 = tmp30.to(tl.float64)
    tmp33 = tl_math.abs(tmp32)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.full([1], 100.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = libdevice.ceil(tmp37)
    tmp40 = tl_math.abs(tmp39)
    tmp41 = tmp40 * tmp34
    tmp42 = tmp41 * tmp36
    tmp43 = libdevice.ceil(tmp42)
    tmp44 = tl.maximum(tmp38, tmp43, tl.PropagateNan.ALL)
    tmp45 = tl.full([1], 1.0, tl.float64)
    tmp46 = tl.maximum(tmp44, tmp45, tl.PropagateNan.ALL)
    tmp47 = tmp31 <= tmp46
    tmp48 = tmp28 & tmp47
    tmp49 = tmp48.to(tl.int64)
    tmp50 = (tmp49 != 0)
    tmp52 = tmp51.to(tl.int64)
    tmp53 = (tmp52 != 0)
    tmp55 = tmp54.to(tl.int64)
    tmp56 = (tmp55 != 0)
    tmp57 = tmp53 | tmp56
    tmp60 = tmp59.to(tl.float64)
    tmp61 = tmp60 <= tmp46
    tmp62 = tmp57 & tmp61
    tmp63 = tmp62.to(tl.int64)
    tmp64 = (tmp63 != 0)
    tmp65 = tmp50 | tmp64
    tmp67 = tmp66.to(tl.int64)
    tmp68 = (tmp67 != 0)
    tmp70 = tmp69.to(tl.int64)
    tmp71 = (tmp70 != 0)
    tmp72 = tmp68 | tmp71
    tmp75 = tmp74.to(tl.float64)
    tmp76 = tmp75 <= tmp46
    tmp77 = tmp72 & tmp76
    tmp78 = tmp77.to(tl.int64)
    tmp79 = (tmp78 != 0)
    tmp80 = tmp65 | tmp79
    tmp82 = tmp81.to(tl.int64)
    tmp83 = (tmp82 != 0)
    tmp85 = tmp84.to(tl.int64)
    tmp86 = (tmp85 != 0)
    tmp87 = tmp83 | tmp86
    tmp90 = tmp89.to(tl.float64)
    tmp91 = tmp90 <= tmp46
    tmp92 = tmp87 & tmp91
    tmp93 = tmp92.to(tl.int64)
    tmp94 = (tmp93 != 0)
    tmp95 = tmp80 | tmp94
    tmp96 = tmp95 & tmp0
    tl.store(out_ptr0 + (x2), tmp21, xmask)
    tl.store(in_out_ptr0 + (x2), tmp96, xmask)
