
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': 'fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 173072}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x2 = xindex
    x0 = (xindex % 2)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tl.load(in_ptr2 + (x2), xmask)
    tmp4 = tl.load(in_ptr1 + (2*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr4 + (x0 + 3*x1), xmask)
    tmp104 = tl.load(in_ptr7 + (x2), xmask)
    tmp120 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.where(tmp0, tmp1, tmp2)
    tmp6 = tmp4 * tmp5
    tmp8 = tmp7 * tmp5
    tmp9 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full([1], 3.141592653589793, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tmp12 == tmp13
    tmp15 = libdevice.sin(tmp12)
    tmp16 = (tmp15 / tmp12)
    tmp17 = tl.full([1], 1.0, tl.float64)
    tmp18 = tl.where(tmp14, tmp17, tmp16)
    tmp19 = tmp6 * tmp18
    tmp20 = (x0).to(tl.int32)
    tmp21 = tl.full([1], 0, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = (x0).to(tl.int64)
    tmp24 = (tmp23).to(tl.int64)
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 < tmp25
    tmp27 = tl.load(in_ptr4 + (2 + 3*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = in_ptr5
    tmp29 = tmp27 + tmp28
    tmp30 = tl.load(in_ptr1 + (1 + 2*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr3 + (x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp29 + tmp34
    tmp36 = libdevice.cos(tmp35)
    tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
    tmp38 = tl.where(tmp26, tmp36, tmp37)
    tmp39 = tmp20 >= tmp25
    tmp40 = tl.full([1], 2, tl.int64)
    tmp41 = tmp20 < tmp40
    tmp42 = tl.load(in_ptr4 + (2 + 3*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = in_ptr5
    tmp44 = tmp42 + tmp43
    tmp45 = tl.load(in_ptr1 + (1 + 2*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.load(in_ptr3 + (x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tmp45 * tmp46
    tmp48 = tl.full([1], 0.5, tl.float64)
    tmp49 = tmp47 * tmp48
    tmp50 = tmp44 + tmp49
    tmp51 = libdevice.sin(tmp50)
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp39, tmp51, tmp52)
    tmp54 = tl.where(tmp26, tmp38, tmp53)
    tmp55 = tmp19 * tmp54
    tmp57 = libdevice.cos(tmp27)
    tmp58 = tl.load(in_ptr6 + (0))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp60 = tl.where(tmp26, tmp59, 0.0)
    tmp61 = tmp57 * tmp60
    tmp62 = libdevice.sin(tmp27)
    tmp63 = tl.load(in_ptr6 + (1))
    tmp64 = tl.broadcast_to(tmp63, [XBLOCK])
    tmp65 = tl.where(tmp26, tmp64, 0.0)
    tmp66 = tmp62 * tmp65
    tmp67 = tmp61 - tmp66
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp26, tmp67, tmp68)
    tmp70 = libdevice.sin(tmp42)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp73 = tl.where(tmp39, tmp72, 0.0)
    tmp74 = tmp70 * tmp73
    tmp75 = libdevice.cos(tmp42)
    tmp76 = tl.load(in_ptr6 + (1))
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK])
    tmp78 = tl.where(tmp39, tmp77, 0.0)
    tmp79 = tmp75 * tmp78
    tmp80 = tmp74 + tmp79
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp39, tmp80, tmp81)
    tmp83 = tl.where(tmp26, tmp69, tmp82)
    tmp84 = tmp56 + tmp83
    tmp85 = tmp84 + tmp55
    tmp86 = tmp27 + tmp32
    tmp87 = libdevice.cos(tmp86)
    tmp88 = tmp87 * tmp60
    tmp89 = libdevice.sin(tmp86)
    tmp90 = tmp89 * tmp65
    tmp91 = tmp88 - tmp90
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp26, tmp91, tmp92)
    tmp94 = tmp42 + tmp47
    tmp95 = libdevice.sin(tmp94)
    tmp96 = tmp95 * tmp73
    tmp97 = libdevice.cos(tmp94)
    tmp98 = tmp97 * tmp78
    tmp99 = tmp96 + tmp98
    tmp100 = tl.full(tmp99.shape, 0.0, tmp99.dtype)
    tmp101 = tl.where(tmp39, tmp99, tmp100)
    tmp102 = tl.where(tmp26, tmp93, tmp101)
    tmp103 = tmp85 - tmp102
    tmp105 = tl.load(in_ptr1 + (2*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp106 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp107 = tmp30 * tmp106
    tmp108 = tmp107 * tmp33
    tmp109 = tmp105 - tmp108
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp26, tmp109, tmp110)
    tmp112 = tl.load(in_ptr1 + (2*x1), tmp39 & xmask, eviction_policy='evict_last', other=0.0)
    tmp113 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp114 = tmp45 * tmp113
    tmp115 = tmp114 * tmp48
    tmp116 = tmp112 + tmp115
    tmp117 = tl.full(tmp116.shape, 0.0, tmp116.dtype)
    tmp118 = tl.where(tmp39, tmp116, tmp117)
    tmp119 = tl.where(tmp26, tmp111, tmp118)
    tmp121 = tmp119 * tmp120
    tmp122 = tl.full([1], 10.0, tl.float64)
    tmp123 = tmp5 * tmp122
    tmp124 = tmp121 * tmp123
    tmp125 = tmp104 + tmp124
    tmp126 = tl.where(tmp0, tmp125, tmp104)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
    tl.store(in_out_ptr0 + (x2), tmp103, xmask)
    tl.store(out_ptr1 + (x2), tmp126, xmask)
