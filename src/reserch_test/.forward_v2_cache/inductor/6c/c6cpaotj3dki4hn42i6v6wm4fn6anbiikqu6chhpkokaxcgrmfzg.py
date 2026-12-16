
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32768}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_clamp_min_div_expand_neg_new_full_roll_select_stack_sub_unbind_unsqueeze_view_19(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x4 = xindex // 16
    x3 = xindex // 128
    x5 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 4, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (1 + 2*(((1 + (x1)) % 4)) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr0 + (1 + 2*(x1) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp14, tmp17, tmp18)
    tmp20 = tmp7 >= tmp12
    tmp21 = tl.full([1], 8, tl.int64)
    tmp22 = tmp7 < tmp21
    tmp23 = tmp20 & tmp6
    tmp24 = tl.load(in_ptr1 + (1 + 2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (1 + 2*((-4) + x1) + 8*x3), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp24 - tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp23, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp19, tmp28)
    tmp30 = -tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp6, tmp30, tmp31)
    tmp33 = tmp0 >= tmp5
    tmp34 = tl.full([1], 2, tl.int64)
    tmp35 = tmp0 < tmp34
    tmp36 = (x1).to(tl.int32)
    tmp37 = tl.full([1], 0, tl.int64)
    tmp38 = tmp36 >= tmp37
    tmp39 = (x1).to(tl.int64)
    tmp40 = (tmp39).to(tl.int64)
    tmp41 = tl.full([1], 4, tl.int64)
    tmp42 = tmp40 < tmp41
    tmp43 = tmp42 & tmp33
    tmp44 = tl.load(in_ptr0 + (2*(((1 + (x1)) % 4)) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr0 + (2*(x1) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp43, tmp46, tmp47)
    tmp49 = tmp36 >= tmp41
    tmp50 = tl.full([1], 8, tl.int64)
    tmp51 = tmp36 < tmp50
    tmp52 = tmp49 & tmp33
    tmp53 = tl.load(in_ptr1 + (2*(tl.where((((1 + ((-4) + x1)) % 4)) < 0, 4 + (((1 + ((-4) + x1)) % 4)), ((1 + ((-4) + x1)) % 4))) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tl.load(in_ptr1 + (2*((-4) + x1) + 8*x3), tmp52 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tmp53 - tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.where(tmp42, tmp48, tmp57)
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp33, tmp58, tmp59)
    tmp61 = tl.where(tmp6, tmp32, tmp60)
    tmp62 = tl.load(in_ptr2 + (1 + 2*(((1 + (x1)) % 4)) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp63 = tl.load(in_ptr2 + (1 + 2*(x1) + 16*x4), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tmp62 - tmp63
    tmp65 = tl.full(tmp64.shape, 0.0, tmp64.dtype)
    tmp66 = tl.where(tmp14, tmp64, tmp65)
    tmp67 = tl.where(tmp13, tmp66, tmp28)
    tmp68 = -tmp67
    tmp69 = tl.full(tmp68.shape, 0.0, tmp68.dtype)
    tmp70 = tl.where(tmp6, tmp68, tmp69)
    tmp71 = tl.load(in_ptr2 + (2*(((1 + (x1)) % 4)) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = tl.load(in_ptr2 + (2*(x1) + 16*x4), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp73 = tmp71 - tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp43, tmp73, tmp74)
    tmp76 = tl.where(tmp42, tmp75, tmp57)
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp33, tmp76, tmp77)
    tmp79 = tl.where(tmp6, tmp70, tmp78)
    tl.store(out_ptr0 + (x5), tmp61, xmask)
    tl.store(out_ptr1 + (x5), tmp79, xmask)
