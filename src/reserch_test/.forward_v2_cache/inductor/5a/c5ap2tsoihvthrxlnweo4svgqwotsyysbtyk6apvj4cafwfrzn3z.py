
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 104448}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_cos_mul_select_sin_slice_stack_sub_unbind_unsqueeze_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x2 = xindex // 24
    x1 = ((xindex // 2) % 12)
    x4 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.full([1], 2, tl.int64)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp7 < tmp7
    tmp11 = tmp10 & tmp6
    tmp12 = tl.load(in_ptr0 + (2*x2 + (2)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp7 >= tmp7
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp13 & tmp6
    tmp17 = tl.load(in_ptr1 + (x2), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.where(tmp10, tmp12, tmp17)
    tmp19 = libdevice.cos(tmp18)
    tmp20 = tl.load(in_ptr2 + (2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = libdevice.sin(tmp18)
    tmp23 = tl.load(in_ptr2 + (1 + 2*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 - tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tmp0 >= tmp5
    tmp29 = tl.full([1], 2, tl.int64)
    tmp30 = tmp0 < tmp29
    tmp31 = tl.full([1], 2, tl.int64)
    tmp32 = tl.full([1], 0, tl.int64)
    tmp33 = tmp31 >= tmp32
    tmp34 = tmp31 < tmp31
    tmp35 = tmp34 & tmp28
    tmp36 = tl.load(in_ptr0 + (2*x2 + (2)), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp31 >= tmp31
    tmp38 = tl.full([1], 3, tl.int64)
    tmp39 = tmp31 < tmp38
    tmp40 = tmp37 & tmp28
    tmp41 = tl.load(in_ptr1 + (x2), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp34, tmp36, tmp41)
    tmp43 = libdevice.sin(tmp42)
    tmp44 = tl.load(in_ptr2 + (2*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tmp43 * tmp44
    tmp46 = libdevice.cos(tmp42)
    tmp47 = tl.load(in_ptr2 + (1 + 2*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp45 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp28, tmp49, tmp50)
    tmp52 = tl.where(tmp6, tmp27, tmp51)
    tmp53 = tmp4 < tmp29
    tmp54 = tl.load(in_ptr0 + (2*x2 + (x0)), tmp53 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp0 >= tmp29
    tmp56 = tl.full([1], 3, tl.int64)
    tmp57 = tmp0 < tmp56
    tmp58 = tl.load(in_ptr1 + (x2), tmp55 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = tl.where(tmp53, tmp54, tmp58)
    tmp60 = tmp52 + tmp59
    tl.store(in_out_ptr0 + (x4), tmp60, xmask)
