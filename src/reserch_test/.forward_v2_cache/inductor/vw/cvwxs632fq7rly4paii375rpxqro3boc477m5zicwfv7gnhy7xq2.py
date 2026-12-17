
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 163840}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_le_mul_select_slice_stack_where_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10240
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (0))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp9 = tl.where(tmp6, tmp8, 0.0)
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp6, tmp11, 0.0)
    tmp13 = tl.load(in_ptr2 + (3 + 6*x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp6, tmp15, tmp16)
    tmp18 = tmp4 >= tmp5
    tmp19 = tl.full([1], 2, tl.int64)
    tmp20 = tmp4 < tmp19
    tmp21 = tmp18 & tmp20
    tmp22 = tl.load(in_ptr0 + (1))
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK])
    tmp24 = tl.where(tmp21, tmp23, 0.0)
    tmp25 = tl.load(in_ptr1 + (1))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp27 = tl.where(tmp21, tmp26, 0.0)
    tmp28 = tl.load(in_ptr2 + (4 + 6*x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp21, tmp30, tmp31)
    tmp33 = tmp4 >= tmp19
    tmp34 = tl.full([1], 3, tl.int64)
    tmp35 = tmp4 < tmp34
    tmp36 = tmp33 & tmp35
    tmp37 = tl.load(in_ptr3 + (2*x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl_math.abs(tmp37)
    tmp39 = tl.full([1], 1.5707963257948965, tl.float64)
    tmp40 = tmp38 <= tmp39
    tmp41 = tl.load(in_ptr3 + (1 + 2*x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp40, tmp37, tmp41)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp36, tmp42, tmp43)
    tmp45 = tmp4 >= tmp34
    tmp46 = tl.full([1], 4, tl.int64)
    tmp47 = tmp4 < tmp46
    tmp48 = tmp45 & tmp47
    tmp49 = tl.load(in_ptr0 + (2))
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK])
    tmp51 = tl.where(tmp48, tmp50, 0.0)
    tmp52 = tl.load(in_ptr1 + (2))
    tmp53 = tl.broadcast_to(tmp52, [XBLOCK])
    tmp54 = tl.where(tmp48, tmp53, 0.0)
    tmp55 = tl.load(in_ptr2 + (5 + 6*x1), tmp48 & xmask, eviction_policy='evict_last', other=0.0)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp51 + tmp56
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp48, tmp57, tmp58)
    tmp60 = tmp0 >= tmp46
    tmp61 = tl.full([1], 5, tl.int64)
    tmp62 = tmp0 < tmp61
    tmp63 = tl.full([1], 0.0, tl.float64)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp60, tmp63, tmp64)
    tmp66 = tl.where(tmp48, tmp59, tmp65)
    tmp67 = tl.where(tmp36, tmp44, tmp66)
    tmp68 = tl.where(tmp21, tmp32, tmp67)
    tmp69 = tl.where(tmp6, tmp17, tmp68)
    tl.store(out_ptr0 + (x2), tmp69, xmask)
