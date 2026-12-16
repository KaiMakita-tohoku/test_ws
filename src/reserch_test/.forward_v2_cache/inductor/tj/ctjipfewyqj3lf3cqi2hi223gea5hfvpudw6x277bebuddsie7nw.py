
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*fp64', 'out_ptr2': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 151552}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bitwise_and_bitwise_not_ge_gt_lt_scalar_tensor_unbind_where_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (3*x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (x0), None)
    tmp17 = tl.load(in_ptr3 + (x0), None)
    tmp2 = tl.full([1], -3.0, tl.float64)
    tmp3 = tmp1 > tmp2
    tmp4 = tl.full([1], 5.0, tl.float64)
    tmp5 = tmp1 < tmp4
    tmp6 = tmp3 & tmp5
    tmp8 = tl.full([1], -4.0, tl.float64)
    tmp9 = tmp7 > tmp8
    tmp10 = tmp6 & tmp9
    tmp11 = tl.full([1], 3.0, tl.float64)
    tmp12 = tmp7 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp0 & tmp14
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.where(tmp0, tmp17, tmp18)
    tmp20 = tmp16 + tmp19
    tmp21 = tl.full([1], 14.999999999, tl.float64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp0 & tmp22
    tl.store(out_ptr0 + (x0), tmp15, None)
    tl.store(out_ptr1 + (x0), tmp20, None)
    tl.store(out_ptr2 + (x0), tmp23, None)
