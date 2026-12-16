
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 5, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 94372632}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_mul_nan_to_num_rsub_select_sin_unsqueeze_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1179648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 9
    x0 = (xindex % 9)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x1), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr2 + (18 + x0), None, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (18 + x0), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (1 + 5*x1), None, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (27 + x0), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr3 + (27 + x0), None, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr0 + (2 + 5*x1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr2 + (36 + x0), None, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr3 + (36 + x0), None, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr0 + (3 + 5*x1), None, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr2 + (45 + x0), None, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr3 + (45 + x0), None, eviction_policy='evict_last')
    tmp75 = tl.load(in_ptr0 + (4 + 5*x1), None, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr2 + (54 + x0), None, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr3 + (54 + x0), None, eviction_policy='evict_last')
    tmp1 = tl.full([1], float("inf"), tl.float64)
    tmp2 = tmp0 == tmp1
    tmp3 = tl.full([1], float("-inf"), tl.float64)
    tmp4 = tmp0 == tmp3
    tmp5 = libdevice.isnan(tmp0).to(tl.int1)
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.where(tmp5, tmp6, tmp0)
    tmp8 = tl.full([1], -1.7976931348623157e+308, tl.float64)
    tmp9 = tl.where(tmp4, tmp8, tmp7)
    tmp10 = tl.full([1], 1.7976931348623157e+308, tl.float64)
    tmp11 = tl.where(tmp2, tmp10, tmp9)
    tmp12 = libdevice.cos(tmp11)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tmp15 - tmp12
    tmp18 = tmp16 * tmp17
    tmp19 = tmp14 + tmp18
    tmp20 = libdevice.sin(tmp11)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 + tmp22
    tmp25 = tmp24 == tmp1
    tmp26 = tmp24 == tmp3
    tmp27 = libdevice.isnan(tmp24).to(tl.int1)
    tmp28 = tl.where(tmp27, tmp6, tmp24)
    tmp29 = tl.where(tmp26, tmp8, tmp28)
    tmp30 = tl.where(tmp25, tmp10, tmp29)
    tmp31 = libdevice.cos(tmp30)
    tmp32 = tmp31 * tmp13
    tmp33 = tmp15 - tmp31
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 + tmp35
    tmp37 = libdevice.sin(tmp30)
    tmp39 = tmp37 * tmp38
    tmp40 = tmp36 + tmp39
    tmp42 = tmp41 == tmp1
    tmp43 = tmp41 == tmp3
    tmp44 = libdevice.isnan(tmp41).to(tl.int1)
    tmp45 = tl.where(tmp44, tmp6, tmp41)
    tmp46 = tl.where(tmp43, tmp8, tmp45)
    tmp47 = tl.where(tmp42, tmp10, tmp46)
    tmp48 = libdevice.cos(tmp47)
    tmp49 = tmp48 * tmp13
    tmp50 = tmp15 - tmp48
    tmp52 = tmp50 * tmp51
    tmp53 = tmp49 + tmp52
    tmp54 = libdevice.sin(tmp47)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp53 + tmp56
    tmp59 = tmp58 == tmp1
    tmp60 = tmp58 == tmp3
    tmp61 = libdevice.isnan(tmp58).to(tl.int1)
    tmp62 = tl.where(tmp61, tmp6, tmp58)
    tmp63 = tl.where(tmp60, tmp8, tmp62)
    tmp64 = tl.where(tmp59, tmp10, tmp63)
    tmp65 = libdevice.cos(tmp64)
    tmp66 = tmp65 * tmp13
    tmp67 = tmp15 - tmp65
    tmp69 = tmp67 * tmp68
    tmp70 = tmp66 + tmp69
    tmp71 = libdevice.sin(tmp64)
    tmp73 = tmp71 * tmp72
    tmp74 = tmp70 + tmp73
    tmp76 = tmp75 == tmp1
    tmp77 = tmp75 == tmp3
    tmp78 = libdevice.isnan(tmp75).to(tl.int1)
    tmp79 = tl.where(tmp78, tmp6, tmp75)
    tmp80 = tl.where(tmp77, tmp8, tmp79)
    tmp81 = tl.where(tmp76, tmp10, tmp80)
    tmp82 = libdevice.cos(tmp81)
    tmp83 = tmp82 * tmp13
    tmp84 = tmp15 - tmp82
    tmp86 = tmp84 * tmp85
    tmp87 = tmp83 + tmp86
    tmp88 = libdevice.sin(tmp81)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp87 + tmp90
    tl.store(out_ptr0 + (x2), tmp23, None)
    tl.store(out_ptr1 + (x2), tmp40, None)
    tl.store(out_ptr2 + (x2), tmp57, None)
    tl.store(out_ptr3 + (x2), tmp74, None)
    tl.store(out_ptr4 + (x2), tmp91, None)
