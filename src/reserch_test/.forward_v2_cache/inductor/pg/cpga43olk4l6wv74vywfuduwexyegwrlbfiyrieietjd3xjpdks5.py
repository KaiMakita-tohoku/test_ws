
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i1', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 466944}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_all_bitwise_and_cat_clamp_min_diagonal_div_mm_mul_scalar_tensor_select_slice_sub_unsqueeze_view_where_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex // 2
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 3)
    x2 = xindex // 6
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp10 = tl.load(in_ptr0 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp11 = tl.load(in_ptr1 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp14 = tl.load(in_ptr2 + (12288 + x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp22 = tl.load(in_ptr3 + (3 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr3 + (4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr3 + (196611 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr3 + (196608 + 4*x0 + 16*x3), None, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (4*x1 + 9*x2), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (4*x1 + 9*x2), None, eviction_policy='evict_last')
    tmp2 = tmp1 == 0
    tmp3 = tmp0 & tmp2
    tmp5 = tmp4 == 0
    tmp6 = tmp3 & tmp5
    tmp7 = tmp6 == 0
    tmp8 = tmp7.to(tl.int64)
    tmp9 = (tmp8 != 0)
    tmp12 = tmp11 == 0
    tmp13 = tmp10 & tmp12
    tmp15 = tmp14 == 0
    tmp16 = tmp13 & tmp15
    tmp17 = tmp16 == 0
    tmp18 = tmp17.to(tl.int64)
    tmp19 = (tmp18 != 0)
    tmp20 = tmp9 | tmp19
    tmp21 = tmp20 == 0
    tmp24 = tl.full([1], 0.11, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp29 = tmp28 * tmp24
    tmp30 = tmp27 + tmp29
    tmp31 = tmp26 - tmp30
    tmp34 = tmp32 - tmp33
    tmp35 = tl.full([1], 1e-12, tl.float64)
    tmp36 = tl.maximum(tmp34, tmp35, tl.PropagateNan.ALL)
    tmp37 = (tmp31 / tmp36)
    tmp38 = tl.full([1], 0.0, tl.float64)
    tmp39 = tl.where(tmp21, tmp37, tmp38)
    tl.store(out_ptr0 + (x4), tmp39, None)
