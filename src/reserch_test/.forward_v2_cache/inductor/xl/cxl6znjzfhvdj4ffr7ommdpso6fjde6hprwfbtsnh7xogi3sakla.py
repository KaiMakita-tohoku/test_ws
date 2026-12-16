
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3268608}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_clone_cos_div_expand_mul_neg_new_full_remainder_rsub_stack_sub_unsqueeze_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 6)
    x2 = xindex // 48
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 6*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr3 + (x2), None, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x0 + 6*x2), None, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp4 = tl.full([1], 3.141592653589793, tl.float64)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 6.283185307179586, tl.float64)
    tmp7 = (tmp5 % tmp6)
    tmp8 = tl.full([1], 0, tl.int32)
    tmp9 = tmp7 != tmp8
    tmp10 = (libdevice.signbit(tmp7) != 0) if (tmp7).dtype is tl.float32 or (tmp7).dtype is tl.float64 else tmp7 < 0
    tmp11 = (libdevice.signbit(tmp6) != 0) if (tmp6).dtype is tl.float32 or (tmp6).dtype is tl.float64 else tmp6 < 0
    tmp12 = tmp10 != tmp11
    tmp13 = tmp9 & tmp12
    tmp14 = tmp7 + tmp6
    tmp15 = tl.where(tmp13, tmp14, tmp7)
    tmp16 = tmp15 - tmp4
    tmp17 = tl_math.abs(tmp16)
    tmp19 = tl.full([1], 2.0, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = (tmp17 / tmp20)
    tmp22 = libdevice.cos(tmp21)
    tmp23 = tl.full([1], 1.0, tl.float64)
    tmp24 = tmp23 - tmp22
    tmp25 = tl.full([1], 0.0282842712474619, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp0 - tmp26
    tmp28 = tl.full([1], 1e-09, tl.float64)
    tmp29 = tmp27 + tmp28
    tmp31 = tmp30 + tmp26
    tmp32 = tmp31 - tmp28
    tl.store(out_ptr0 + (x3), tmp29, None)
    tl.store(out_ptr1 + (x3), tmp29, None)
    tl.store(out_ptr2 + (x3), tmp32, None)
    tl.store(out_ptr3 + (x3), tmp32, None)
