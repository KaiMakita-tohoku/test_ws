
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 124672}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_roll_slice_sub_unsqueeze_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 2) % 8)
    x0 = (xindex % 2)
    x5 = xindex // 32
    x4 = xindex // 96
    x2 = ((xindex // 16) % 2)
    x7 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 4, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 2*(((1 + (x1)) % 4)) + 8*x5), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = (x0).to(tl.int32)
    tmp9 = tl.full([1], 0, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = (x0).to(tl.int64)
    tmp12 = (tmp11).to(tl.int64)
    tmp13 = tl.full([1], 2, tl.int64)
    tmp14 = tmp12 < tmp13
    tmp15 = tmp14 & tmp6
    tmp16 = tl.load(in_ptr1 + (2*x4 + (x0)), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp8 >= tmp13
    tmp18 = tl.full([1], 3, tl.int64)
    tmp19 = tmp8 < tmp18
    tmp20 = tmp17 & tmp6
    tmp21 = tl.load(in_ptr2 + (x4), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp14, tmp16, tmp21)
    tmp23 = tmp7 + tmp22
    tmp24 = tl.load(in_ptr0 + (x0 + 2*(x1) + 8*x5), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp24 + tmp22
    tmp26 = tmp23 - tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp6, tmp26, tmp27)
    tmp29 = tmp0 >= tmp5
    tmp30 = tl.full([1], 8, tl.int64)
    tmp31 = tmp0 < tmp30
    tmp32 = tl.load(in_ptr3 + (x0 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x2), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr3 + (x0 + 2*((-4) + x1) + 8*x2), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp32 - tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp29, tmp34, tmp35)
    tmp37 = tl.where(tmp6, tmp28, tmp36)
    tl.store(out_ptr0 + (x7), tmp37, xmask)
