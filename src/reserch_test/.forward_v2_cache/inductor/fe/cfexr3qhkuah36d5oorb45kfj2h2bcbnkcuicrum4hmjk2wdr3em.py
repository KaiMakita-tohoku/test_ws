
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24624}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_cos_mm_mul_select_sin_slice_stack_sub_unbind_view_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp61 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp64 = tl.load(in_ptr2 + (x0 + 6*x1), xmask)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (2))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp6, tmp11, 0.0)
    tmp13 = tl.load(in_ptr2 + (2 + 6*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = libdevice.cos(tmp15)
    tmp17 = tl.load(in_ptr3 + (3 + 16*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + (16*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tl.full([1], 0.11, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = tmp17 + tmp20
    tmp22 = tmp16 * tmp21
    tmp23 = libdevice.sin(tmp15)
    tmp24 = tl.load(in_ptr3 + (7 + 16*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr3 + (4 + 16*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp25 * tmp19
    tmp27 = tmp24 + tmp26
    tmp28 = tmp23 * tmp27
    tmp29 = tmp22 - tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp6, tmp29, tmp30)
    tmp32 = tmp0 >= tmp5
    tmp33 = tl.full([1], 2, tl.int64)
    tmp34 = tmp0 < tmp33
    tmp35 = tl.load(in_ptr0 + (2))
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK])
    tmp37 = tl.where(tmp32, tmp36, 0.0)
    tmp38 = tl.load(in_ptr1 + (2))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp40 = tl.where(tmp32, tmp39, 0.0)
    tmp41 = tl.load(in_ptr2 + (2 + 6*x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp37 + tmp42
    tmp44 = libdevice.sin(tmp43)
    tmp45 = tl.load(in_ptr3 + (3 + 16*x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr3 + (16*x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.full([1], 0.11, tl.float64)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp45 + tmp48
    tmp50 = tmp44 * tmp49
    tmp51 = libdevice.cos(tmp43)
    tmp52 = tl.load(in_ptr3 + (7 + 16*x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp53 = tl.load(in_ptr3 + (4 + 16*x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tmp53 * tmp47
    tmp55 = tmp52 + tmp54
    tmp56 = tmp51 * tmp55
    tmp57 = tmp50 + tmp56
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp32, tmp57, tmp58)
    tmp60 = tl.where(tmp6, tmp31, tmp59)
    tmp65 = tmp63 * tmp64
    tmp66 = tmp62 + tmp65
    tmp67 = tmp66 + tmp60
    tmp68 = tmp61 - tmp67
    tl.store(in_out_ptr0 + (x2), tmp68, xmask)
