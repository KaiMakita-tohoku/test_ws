
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 9, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4424128}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clamp_max_clamp_min_expand_eye_index_select_neg_select_stack_sub_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 30720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 2) % 30)
    x0 = (xindex % 2)
    x2 = xindex // 60
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 28, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x1), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp15 < 0
    tmp19 = tl.where(tmp18, tmp17, tmp15)
    tl.device_assert(((0 <= tl.broadcast_to(tmp19, [XBLOCK])) & (tl.broadcast_to(tmp19, [XBLOCK]) < 8)) | ~(tmp14 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp19, [XBLOCK]) < 8")
    tmp21 = tl.load(in_ptr1 + (1 + 2*tmp19 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.load(in_ptr2 + (x1), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 + tmp16
    tmp24 = tmp22 < 0
    tmp25 = tl.where(tmp24, tmp23, tmp22)
    tl.device_assert(((0 <= tl.broadcast_to(tmp25, [XBLOCK])) & (tl.broadcast_to(tmp25, [XBLOCK]) < 8)) | ~(tmp14 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp25, [XBLOCK]) < 8")
    tmp27 = tl.load(in_ptr1 + (1 + 2*tmp25 + 16*x2), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp21 - tmp27
    tmp29 = -tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp14, tmp29, tmp30)
    tmp32 = tmp7 >= tmp12
    tmp33 = tl.full([1], 2, tl.int64)
    tmp34 = tmp7 < tmp33
    tmp35 = tmp32 & tmp6
    tmp36 = tl.load(in_ptr0 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = (tl.full([XBLOCK], 8, tl.int32)).to(tl.int32)
    tmp38 = tmp36 + tmp37
    tmp39 = tmp36 < 0
    tmp40 = tl.where(tmp39, tmp38, tmp36)
    tl.device_assert(((0 <= tl.broadcast_to(tmp40, [XBLOCK])) & (tl.broadcast_to(tmp40, [XBLOCK]) < 8)) | ~(tmp35 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp40, [XBLOCK]) < 8")
    tmp42 = tl.load(in_ptr1 + (2*tmp40 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr2 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp44 = tmp43 + tmp37
    tmp45 = tmp43 < 0
    tmp46 = tl.where(tmp45, tmp44, tmp43)
    tl.device_assert(((0 <= tl.broadcast_to(tmp46, [XBLOCK])) & (tl.broadcast_to(tmp46, [XBLOCK]) < 8)) | ~(tmp35 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp46, [XBLOCK]) < 8")
    tmp48 = tl.load(in_ptr1 + (2*tmp46 + 16*x2), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp49 = tmp42 - tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp35, tmp49, tmp50)
    tmp52 = tl.where(tmp13, tmp31, tmp51)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp6, tmp52, tmp53)
    tmp55 = tmp0 >= tmp5
    tmp56 = tl.full([1], 30, tl.int64)
    tmp57 = tmp0 < tmp56
    tmp58 = ((-28) + x1).to(tl.int16).to(tl.uint8)
    tmp59 = (tmp58).to(tl.uint8)
    tmp60 = (x0).to(tl.int16).to(tl.uint8)
    tmp61 = (tmp60).to(tl.uint8)
    tmp62 = tmp59 == tmp61
    tmp63 = tmp62.to(tl.float64)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp55, tmp63, tmp64)
    tmp66 = tl.where(tmp6, tmp54, tmp65)
    tmp67 = tl.full([1], 0.0, tl.float64)
    tmp68 = tl.maximum(tmp66, tmp67, tl.PropagateNan.ALL)
    tmp69 = tl.minimum(tmp66, tmp67, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x3), tmp66, xmask)
    tl.store(out_ptr1 + (x3), tmp68, xmask)
    tl.store(out_ptr2 + (x3), tmp69, xmask)
    tl.store(out_ptr3 + (x3), tmp68, xmask)
    tl.store(out_ptr4 + (x3), tmp69, xmask)
    tl.store(out_ptr5 + (x3), tmp68, xmask)
    tl.store(out_ptr6 + (x3), tmp69, xmask)
    tl.store(out_ptr7 + (x3), tmp68, xmask)
    tl.store(out_ptr8 + (x3), tmp69, xmask)
