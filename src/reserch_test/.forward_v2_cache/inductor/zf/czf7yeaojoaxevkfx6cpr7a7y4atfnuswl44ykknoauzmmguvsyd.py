
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': 'fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 856}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cos_div_mul_select_sin_sinc_slice_stack_sub_unbind_unsqueeze_where_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x0 = (xindex % 2)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 2*x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr2 + (x0 + 3*x1), xmask)
    tmp100 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp101 = tl.load(in_ptr6 + (x2), xmask)
    tmp117 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = tmp3 * tmp1
    tmp5 = tl.full([1], 0.15915494309189535, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 3.141592653589793, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tmp8 == tmp9
    tmp11 = libdevice.sin(tmp8)
    tmp12 = (tmp11 / tmp8)
    tmp13 = tl.full([1], 1.0, tl.float64)
    tmp14 = tl.where(tmp10, tmp13, tmp12)
    tmp15 = tmp2 * tmp14
    tmp16 = (x0).to(tl.int32)
    tmp17 = tl.full([1], 0, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = (x0).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 1, tl.int64)
    tmp22 = tmp20 < tmp21
    tmp23 = tl.load(in_ptr2 + (2 + 3*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = in_ptr3
    tmp25 = tmp23 + tmp24
    tmp26 = tl.load(in_ptr0 + (1 + 2*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr1 + (x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 * tmp27
    tmp29 = tl.full([1], 0.5, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp25 + tmp30
    tmp32 = libdevice.cos(tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp22, tmp32, tmp33)
    tmp35 = tmp16 >= tmp21
    tmp36 = tl.full([1], 2, tl.int64)
    tmp37 = tmp16 < tmp36
    tmp38 = tl.load(in_ptr2 + (2 + 3*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = in_ptr3
    tmp40 = tmp38 + tmp39
    tmp41 = tl.load(in_ptr0 + (1 + 2*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.load(in_ptr1 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp41 * tmp42
    tmp44 = tl.full([1], 0.5, tl.float64)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp40 + tmp45
    tmp47 = libdevice.sin(tmp46)
    tmp48 = tl.full(tmp47.shape, 0.0, tmp47.dtype)
    tmp49 = tl.where(tmp35, tmp47, tmp48)
    tmp50 = tl.where(tmp22, tmp34, tmp49)
    tmp51 = tmp15 * tmp50
    tmp53 = libdevice.cos(tmp23)
    tmp54 = tl.load(in_ptr4 + (0))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp56 = tl.where(tmp22, tmp55, 0.0)
    tmp57 = tmp53 * tmp56
    tmp58 = libdevice.sin(tmp23)
    tmp59 = tl.load(in_ptr4 + (1))
    tmp60 = tl.broadcast_to(tmp59, [XBLOCK])
    tmp61 = tl.where(tmp22, tmp60, 0.0)
    tmp62 = tmp58 * tmp61
    tmp63 = tmp57 - tmp62
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp22, tmp63, tmp64)
    tmp66 = libdevice.sin(tmp38)
    tmp67 = tl.load(in_ptr4 + (0))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp69 = tl.where(tmp35, tmp68, 0.0)
    tmp70 = tmp66 * tmp69
    tmp71 = libdevice.cos(tmp38)
    tmp72 = tl.load(in_ptr4 + (1))
    tmp73 = tl.broadcast_to(tmp72, [XBLOCK])
    tmp74 = tl.where(tmp35, tmp73, 0.0)
    tmp75 = tmp71 * tmp74
    tmp76 = tmp70 + tmp75
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp35, tmp76, tmp77)
    tmp79 = tl.where(tmp22, tmp65, tmp78)
    tmp80 = tmp52 + tmp79
    tmp81 = tmp80 + tmp51
    tmp82 = tmp23 + tmp28
    tmp83 = libdevice.cos(tmp82)
    tmp84 = tmp83 * tmp56
    tmp85 = libdevice.sin(tmp82)
    tmp86 = tmp85 * tmp61
    tmp87 = tmp84 - tmp86
    tmp88 = tl.full(tmp87.shape, 0.0, tmp87.dtype)
    tmp89 = tl.where(tmp22, tmp87, tmp88)
    tmp90 = tmp38 + tmp43
    tmp91 = libdevice.sin(tmp90)
    tmp92 = tmp91 * tmp69
    tmp93 = libdevice.cos(tmp90)
    tmp94 = tmp93 * tmp74
    tmp95 = tmp92 + tmp94
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp35, tmp95, tmp96)
    tmp98 = tl.where(tmp22, tmp89, tmp97)
    tmp99 = tmp81 - tmp98
    tmp102 = tl.load(in_ptr0 + (2*x1), tmp22 & xmask, eviction_policy='evict_last', other=0.0)
    tmp103 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp104 = tmp26 * tmp103
    tmp105 = tmp104 * tmp29
    tmp106 = tmp102 - tmp105
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp22, tmp106, tmp107)
    tmp109 = tl.load(in_ptr0 + (2*x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp110 = tl.full([1], 0.5979999983012029, tl.float64)
    tmp111 = tmp41 * tmp110
    tmp112 = tmp111 * tmp44
    tmp113 = tmp109 + tmp112
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp35, tmp113, tmp114)
    tmp116 = tl.where(tmp22, tmp108, tmp115)
    tmp118 = tmp116 * tmp117
    tmp119 = tl.full([1], 10.0, tl.float64)
    tmp120 = tmp1 * tmp119
    tmp121 = tmp118 * tmp120
    tmp122 = tmp101 + tmp121
    tmp123 = tl.where(tmp100, tmp122, tmp101)
    tl.store(in_out_ptr0 + (x2), tmp99, xmask)
    tl.store(out_ptr0 + (x2), tmp123, xmask)
