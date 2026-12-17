
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*i1', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2880, 'r0_': 9400320}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_abs_all_bitwise_and_clamp_min_div_le_rsub_slice_sub_unsqueeze_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
    r0_numel = 255
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 9)
    x1 = xindex // 9
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (10 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr2 + (10 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.load(in_ptr2 + (5 + r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.load(in_ptr2 + (r0_2 + 265*x0 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp30 = tl.load(in_ptr3 + (x3), xmask).to(tl.int1)
    tmp31 = tl.load(in_out_ptr0 + (x3), xmask).to(tl.int1)
    tmp34 = tl.load(in_ptr4 + (x3), xmask).to(tl.int1)
    tmp2 = tmp0 - tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tmp1 - tmp5
    tmp7 = (tmp6 / tmp3)
    tmp8 = tmp4 - tmp7
    tmp9 = (tmp8 / tmp3)
    tmp10 = tl_math.abs(tmp9)
    tmp11 = tl.full([1, 1], 4.0, tl.float64)
    tmp12 = tmp11 - tmp10
    tmp15 = tmp13 - tmp14
    tmp16 = (tmp15 / tmp3)
    tmp18 = tmp14 - tmp17
    tmp19 = (tmp18 / tmp3)
    tmp20 = tmp16 - tmp19
    tmp21 = (tmp20 / tmp3)
    tmp22 = tl_math.abs(tmp21)
    tmp23 = tl.full([1, 1], 4.00000001, tl.float64)
    tmp24 = tmp22 <= tmp23
    tmp25 = tmp24 == 0
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp28 = tl.where(r0_mask & xmask, tmp26, False)
    tmp29 = triton_helpers.any(tmp28, 1)[:, None].to(tl.int1)
    tmp32 = tmp31 == 0
    tmp33 = tmp30 & tmp32
    tmp35 = tmp34 == 0
    tmp36 = tmp33 & tmp35
    tmp37 = tmp29 == 0
    tmp38 = tmp36 & tmp37
    tl.store(out_ptr0 + (r0_2 + 255*x3), tmp12, r0_mask & xmask)
    tl.store(in_out_ptr0 + (x3), tmp38, xmask)
