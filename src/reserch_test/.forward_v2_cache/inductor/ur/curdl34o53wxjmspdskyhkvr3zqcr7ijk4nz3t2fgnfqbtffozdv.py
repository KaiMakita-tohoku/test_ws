
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1310720}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_amax_amin_bitwise_and_bitwise_not_clamp_min_div_neg_new_full_stack_sub_unbind_unsqueeze_view_6(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*x1), None)
    tmp1 = tl.load(in_ptr0 + (2 + x0 + 8*x1), None)
    tmp3 = tl.load(in_ptr0 + (4 + x0 + 8*x1), None)
    tmp5 = tl.load(in_ptr0 + (6 + x0 + 8*x1), None)
    tmp2 = tl.minimum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp8 = tl.maximum(tmp7, tmp3, tl.PropagateNan.ALL)
    tmp9 = tl.maximum(tmp8, tmp5, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp6, None)
    tl.store(out_ptr1 + (x2), tmp9, None)
    tl.store(out_ptr2 + (x2), tmp6, None)
    tl.store(out_ptr3 + (x2), tmp9, None)
    tl.store(out_ptr4 + (x2), tmp6, None)
    tl.store(out_ptr5 + (x2), tmp9, None)
    tl.store(out_ptr6 + (x2), tmp6, None)
    tl.store(out_ptr7 + (x2), tmp9, None)
