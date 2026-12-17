
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 10, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 466512}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_cat_clamp_min_div_expand_le_minimum_rsub_select_stack_sub_unsqueeze_where_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x4 = xindex
    x3 = xindex // 45
    x2 = ((xindex // 5) % 9)
    tmp40 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr4 + (x0 + 5*x3), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr5 + (x3), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr6 + (x0 + 5*x3), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (3*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 2, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (1 + 3*x1), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1], 3, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr1 + (2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl_math.abs(tmp17)
    tmp19 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp20 = tmp18 <= tmp19
    tmp21 = tl.load(in_ptr1 + (1 + 2*x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp20, tmp17, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp16, tmp22, tmp23)
    tmp25 = tmp4 >= tmp14
    tmp26 = tl.full([1], 4, tl.int64)
    tmp27 = tmp4 < tmp26
    tmp28 = tmp25 & tmp27
    tmp29 = tl.load(in_ptr0 + (2 + 3*x1), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp0 >= tmp26
    tmp31 = tl.full([1], 5, tl.int64)
    tmp32 = tmp0 < tmp31
    tmp33 = tl.full([1], 0.0, tl.float64)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp30, tmp33, tmp34)
    tmp36 = tl.where(tmp28, tmp29, tmp35)
    tmp37 = tl.where(tmp16, tmp24, tmp36)
    tmp38 = tl.where(tmp11, tmp12, tmp37)
    tmp39 = tl.where(tmp6, tmp7, tmp38)
    tmp41 = tmp39 - tmp40
    tmp43 = tmp42 - tmp39
    tmp44 = tl.minimum(tmp41, tmp43, tl.PropagateNan.ALL)
    tmp46 = tmp39 - tmp45
    tmp48 = (tmp46 / tmp47)
    tmp50 = tmp48 - tmp49
    tmp51 = (tmp50 / tmp47)
    tmp52 = tl_math.abs(tmp48)
    tmp53 = tl.full([1], 2.0, tl.float64)
    tmp54 = tmp53 - tmp52
    tmp55 = tl_math.abs(tmp51)
    tmp56 = tl.full([1], 4.0, tl.float64)
    tmp57 = tmp56 - tmp55
    tl.store(out_ptr0 + (x4), tmp39, xmask)
    tl.store(out_ptr1 + (x4), tmp44, xmask)
    tl.store(out_ptr2 + (x4), tmp48, xmask)
    tl.store(out_ptr3 + (x4), tmp51, xmask)
    tl.store(out_ptr4 + (x4), tmp54, xmask)
    tl.store(out_ptr5 + (x4), tmp57, xmask)
    tl.store(out_ptr6 + (x0 + 265*x2 + 2400*x3), tmp39, xmask)
    tl.store(out_ptr7 + (x0 + 265*x2 + 2400*x3), tmp39, xmask)
    tl.store(out_ptr8 + (x0 + 265*x2 + 2400*x3), tmp45, xmask)
    tl.store(out_ptr9 + (x0 + 265*x2 + 2400*x3), tmp45, xmask)
