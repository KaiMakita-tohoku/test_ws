
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 65536}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_amin_bitwise_not_minimum_scalar_tensor_sqrt_where_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (3*x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (3*x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp10 = tl.load(in_ptr1 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (1 + 3*x0), None, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (2 + 3*x0), None, eviction_policy='evict_last').to(tl.int1)
    tmp18 = tl.load(in_ptr1 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2 + 3*x0), None, eviction_policy='evict_last')
    tmp1 = tmp0 == 0
    tmp4 = tl.minimum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = libdevice.sqrt(tmp4)
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.where(tmp1, tmp6, tmp5)
    tmp9 = tmp8 == 0
    tmp12 = tl.minimum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = libdevice.sqrt(tmp12)
    tmp14 = tl.where(tmp9, tmp6, tmp13)
    tmp15 = tl.minimum(tmp7, tmp14, tl.PropagateNan.ALL)
    tmp17 = tmp16 == 0
    tmp20 = tl.minimum(tmp18, tmp19, tl.PropagateNan.ALL)
    tmp21 = libdevice.sqrt(tmp20)
    tmp22 = tl.where(tmp17, tmp6, tmp21)
    tmp23 = tl.minimum(tmp15, tmp22, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x0), tmp23, None)
