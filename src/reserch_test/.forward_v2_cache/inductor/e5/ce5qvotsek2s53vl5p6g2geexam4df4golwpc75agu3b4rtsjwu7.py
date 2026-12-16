
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1475352}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_rsub_select_sin_unsqueeze_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 9
    x0 = (xindex % 9)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (18 + x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (18 + x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (1 + 5*x1), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr2 + (27 + x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (27 + x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (2 + 5*x1), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr2 + (36 + x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr3 + (36 + x0), xmask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr0 + (3 + 5*x1), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr2 + (45 + x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr3 + (45 + x0), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr0 + (4 + 5*x1), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr2 + (54 + x0), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr3 + (54 + x0), xmask, eviction_policy='evict_last')
    tmp1 = libdevice.cos(tmp0)
    tmp3 = tmp1 * tmp2
    tmp4 = tl.full([1], 1.0, tl.float64)
    tmp5 = tmp4 - tmp1
    tmp7 = tmp5 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = libdevice.sin(tmp0)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 + tmp11
    tmp14 = libdevice.cos(tmp13)
    tmp15 = tmp14 * tmp2
    tmp16 = tmp4 - tmp14
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = libdevice.sin(tmp13)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 + tmp22
    tmp25 = libdevice.cos(tmp24)
    tmp26 = tmp25 * tmp2
    tmp27 = tmp4 - tmp25
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tmp31 = libdevice.sin(tmp24)
    tmp33 = tmp31 * tmp32
    tmp34 = tmp30 + tmp33
    tmp36 = libdevice.cos(tmp35)
    tmp37 = tmp36 * tmp2
    tmp38 = tmp4 - tmp36
    tmp40 = tmp38 * tmp39
    tmp41 = tmp37 + tmp40
    tmp42 = libdevice.sin(tmp35)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp41 + tmp44
    tmp47 = libdevice.cos(tmp46)
    tmp48 = tmp47 * tmp2
    tmp49 = tmp4 - tmp47
    tmp51 = tmp49 * tmp50
    tmp52 = tmp48 + tmp51
    tmp53 = libdevice.sin(tmp46)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp52 + tmp55
    tl.store(out_ptr0 + (x2), tmp12, xmask)
    tl.store(out_ptr1 + (x2), tmp23, xmask)
    tl.store(out_ptr2 + (x2), tmp34, xmask)
    tl.store(out_ptr3 + (x2), tmp45, xmask)
    tl.store(out_ptr4 + (x2), tmp56, xmask)
