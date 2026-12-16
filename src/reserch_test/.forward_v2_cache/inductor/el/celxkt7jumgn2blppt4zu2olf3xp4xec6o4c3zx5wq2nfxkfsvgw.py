
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_bitwise_and_clamp_min_div_index_sub_unsqueeze_where_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 437248}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_and_clamp_min_div_index_sub_unsqueeze_where_23(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5120
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 5
    x0 = (xindex % 5)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp17 = tl.load(in_ptr6 + (x2), xmask)
    tmp18 = tl.load(in_ptr7 + (x2), xmask)
    tmp28 = tl.load(in_ptr8 + (x1), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr9 + (x2), xmask)
    tmp39 = tl.load(in_ptr10 + (x2), xmask)
    tmp2 = tmp0 & tmp1
    tmp4 = (tl.full([XBLOCK], 1024, tl.int32)).to(tl.int32)
    tmp5 = tmp3 + tmp4
    tmp6 = tmp3 < 0
    tmp7 = tl.where(tmp6, tmp5, tmp3)
    tl.device_assert(((0 <= tmp7) & (tmp7 < 1024)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 1024")
    tmp10 = (tl.full([XBLOCK], 9, tl.int32)).to(tl.int32)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp9 < 0
    tmp13 = tl.where(tmp12, tmp11, tmp9)
    tl.device_assert(((0 <= tmp13) & (tmp13 < 9)) | ~(xmask), "index out of bounds: 0 <= tmp13 < 9")
    tmp15 = tl.load(in_ptr4 + (x0 + 5*tmp13 + 45*tmp7), xmask)
    tmp19 = tl.where(tmp16, tmp17, tmp18)
    tmp20 = tl.where(tmp2, tmp15, tmp19)
    tmp21 = tl.load(in_ptr7 + (x0 + 5*tmp7), xmask)
    tmp22 = tmp15 - tmp21
    tmp23 = tl.load(in_ptr8 + (tmp7), xmask, eviction_policy='evict_last')
    tmp24 = tl.full([1], 1e-12, tl.float64)
    tmp25 = tl.maximum(tmp23, tmp24, tl.PropagateNan.ALL)
    tmp26 = (tmp22 / tmp25)
    tmp27 = tmp17 - tmp18
    tmp29 = tl.maximum(tmp28, tmp24, tl.PropagateNan.ALL)
    tmp30 = (tmp27 / tmp29)
    tmp32 = tl.where(tmp16, tmp30, tmp31)
    tmp33 = tl.where(tmp2, tmp26, tmp32)
    tmp34 = tl.load(in_ptr9 + (x0 + 5*tmp7), xmask)
    tmp35 = tmp26 - tmp34
    tmp36 = (tmp35 / tmp25)
    tmp37 = tmp30 - tmp31
    tmp38 = (tmp37 / tmp29)
    tmp40 = tl.where(tmp16, tmp38, tmp39)
    tmp41 = tl.where(tmp2, tmp36, tmp40)
    tl.store(out_ptr0 + (x2), tmp20, xmask)
    tl.store(out_ptr1 + (x2), tmp33, xmask)
    tl.store(out_ptr2 + (x2), tmp41, xmask)
