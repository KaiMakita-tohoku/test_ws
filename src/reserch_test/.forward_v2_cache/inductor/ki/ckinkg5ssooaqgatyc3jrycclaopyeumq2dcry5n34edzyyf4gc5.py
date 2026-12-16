
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_all_ge_le_sub_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 98304}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_ge_le_sub_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp9 = tl.load(in_ptr0 + (1 + 5*x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (1))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp18 = tl.load(in_ptr0 + (2 + 5*x0), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr1 + (2))
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK])
    tmp27 = tl.load(in_ptr0 + (3 + 5*x0), None, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (3))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp36 = tl.load(in_ptr0 + (4 + 5*x0), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr1 + (4))
    tmp38 = tl.broadcast_to(tmp37, [XBLOCK])
    tmp45 = tl.load(in_ptr2 + (0))
    tmp46 = tl.broadcast_to(tmp45, [XBLOCK])
    tmp52 = tl.load(in_ptr2 + (1))
    tmp53 = tl.broadcast_to(tmp52, [XBLOCK])
    tmp60 = tl.load(in_ptr2 + (2))
    tmp61 = tl.broadcast_to(tmp60, [XBLOCK])
    tmp68 = tl.load(in_ptr2 + (3))
    tmp69 = tl.broadcast_to(tmp68, [XBLOCK])
    tmp76 = tl.load(in_ptr2 + (4))
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK])
    tmp3 = tl.full([1], 1e-09, tl.float64)
    tmp4 = tmp2 - tmp3
    tmp5 = tmp0 >= tmp4
    tmp6 = tmp5 == 0
    tmp7 = tmp6.to(tl.int64)
    tmp8 = (tmp7 != 0)
    tmp12 = tmp11 - tmp3
    tmp13 = tmp9 >= tmp12
    tmp14 = tmp13 == 0
    tmp15 = tmp14.to(tl.int64)
    tmp16 = (tmp15 != 0)
    tmp17 = tmp8 | tmp16
    tmp21 = tmp20 - tmp3
    tmp22 = tmp18 >= tmp21
    tmp23 = tmp22 == 0
    tmp24 = tmp23.to(tl.int64)
    tmp25 = (tmp24 != 0)
    tmp26 = tmp17 | tmp25
    tmp30 = tmp29 - tmp3
    tmp31 = tmp27 >= tmp30
    tmp32 = tmp31 == 0
    tmp33 = tmp32.to(tl.int64)
    tmp34 = (tmp33 != 0)
    tmp35 = tmp26 | tmp34
    tmp39 = tmp38 - tmp3
    tmp40 = tmp36 >= tmp39
    tmp41 = tmp40 == 0
    tmp42 = tmp41.to(tl.int64)
    tmp43 = (tmp42 != 0)
    tmp44 = tmp35 | tmp43
    tmp47 = tmp46 + tmp3
    tmp48 = tmp0 <= tmp47
    tmp49 = tmp48 == 0
    tmp50 = tmp49.to(tl.int64)
    tmp51 = (tmp50 != 0)
    tmp54 = tmp53 + tmp3
    tmp55 = tmp9 <= tmp54
    tmp56 = tmp55 == 0
    tmp57 = tmp56.to(tl.int64)
    tmp58 = (tmp57 != 0)
    tmp59 = tmp51 | tmp58
    tmp62 = tmp61 + tmp3
    tmp63 = tmp18 <= tmp62
    tmp64 = tmp63 == 0
    tmp65 = tmp64.to(tl.int64)
    tmp66 = (tmp65 != 0)
    tmp67 = tmp59 | tmp66
    tmp70 = tmp69 + tmp3
    tmp71 = tmp27 <= tmp70
    tmp72 = tmp71 == 0
    tmp73 = tmp72.to(tl.int64)
    tmp74 = (tmp73 != 0)
    tmp75 = tmp67 | tmp74
    tmp78 = tmp77 + tmp3
    tmp79 = tmp36 <= tmp78
    tmp80 = tmp79 == 0
    tmp81 = tmp80.to(tl.int64)
    tmp82 = (tmp81 != 0)
    tmp83 = tmp75 | tmp82
    tl.store(out_ptr0 + (x0), tmp44, None)
    tl.store(out_ptr1 + (x0), tmp83, None)
