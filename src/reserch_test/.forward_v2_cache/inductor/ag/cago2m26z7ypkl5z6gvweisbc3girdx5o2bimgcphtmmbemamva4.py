
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 200704}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_roll_select_sin_slice_stack_sub_unbind_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x3 = xindex // 24
    x1 = ((xindex // 2) % 4)
    x2 = ((xindex // 8) % 3)
    x4 = ((xindex // 2) % 12)
    x6 = xindex
    tmp31 = tl.load(in_ptr0 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2 + 3*x3), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = libdevice.cos(tmp7)
    tmp9 = tl.load(in_ptr1 + (2*(((1 + x1) % 4)) + 8*x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tmp8 * tmp9
    tmp11 = libdevice.sin(tmp7)
    tmp12 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4)) + 8*x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 - tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp6, tmp14, tmp15)
    tmp17 = tmp0 >= tmp5
    tmp18 = tl.full([1], 2, tl.int64)
    tmp19 = tmp0 < tmp18
    tmp20 = tl.load(in_ptr0 + (2 + 3*x3), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = libdevice.sin(tmp20)
    tmp22 = tl.load(in_ptr1 + (2*(((1 + x1) % 4)) + 8*x2), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp21 * tmp22
    tmp24 = libdevice.cos(tmp20)
    tmp25 = tl.load(in_ptr1 + (1 + 2*(((1 + x1) % 4)) + 8*x2), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp17, tmp27, tmp28)
    tmp30 = tl.where(tmp6, tmp16, tmp29)
    tmp32 = tmp30 + tmp31
    tmp33 = tl.load(in_ptr1 + (2*x4), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp8 * tmp33
    tmp35 = tl.load(in_ptr1 + (1 + 2*x4), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp11 * tmp35
    tmp37 = tmp34 - tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp6, tmp37, tmp38)
    tmp40 = tl.load(in_ptr1 + (2*x4), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp41 = tmp21 * tmp40
    tmp42 = tl.load(in_ptr1 + (1 + 2*x4), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp24 * tmp42
    tmp44 = tmp41 + tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp17, tmp44, tmp45)
    tmp47 = tl.where(tmp6, tmp39, tmp46)
    tmp48 = tmp47 + tmp31
    tmp49 = tmp32 - tmp48
    tl.store(out_ptr0 + (x6), tmp49, xmask)
    tl.store(out_ptr1 + (x6), tmp48, xmask)
