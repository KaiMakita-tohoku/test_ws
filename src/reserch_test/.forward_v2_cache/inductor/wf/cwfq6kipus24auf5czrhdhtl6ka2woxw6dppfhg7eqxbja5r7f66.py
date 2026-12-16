
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_div_neg_stack_unbind_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 8, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_neg_stack_unbind_view_1(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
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
    tmp10 = -tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp6, tmp10, tmp11)
    tmp13 = tmp4 >= tmp5
    tmp14 = tl.full([1], 2, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr0 + (1))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.where(tmp16, tmp18, 0.0)
    tmp20 = -tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp16, tmp20, tmp21)
    tmp23 = tmp4 >= tmp14
    tmp24 = tl.full([1], 3, tl.int64)
    tmp25 = tmp4 < tmp24
    tmp26 = tmp23 & tmp25
    tmp27 = tl.load(in_ptr0 + (0))
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK])
    tmp29 = tl.where(tmp26, tmp28, 0.0)
    tmp30 = tmp4 >= tmp24
    tmp31 = tl.full([1], 4, tl.int64)
    tmp32 = tmp4 < tmp31
    tmp33 = tmp30 & tmp32
    tmp34 = tl.load(in_ptr0 + (1))
    tmp35 = tl.broadcast_to(tmp34, [XBLOCK])
    tmp36 = tl.where(tmp33, tmp35, 0.0)
    tmp37 = -tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp33, tmp37, tmp38)
    tmp40 = tmp4 >= tmp31
    tmp41 = tl.full([1], 5, tl.int64)
    tmp42 = tmp4 < tmp41
    tmp43 = tmp40 & tmp42
    tmp44 = tl.load(in_ptr0 + (0))
    tmp45 = tl.broadcast_to(tmp44, [XBLOCK])
    tmp46 = tl.where(tmp43, tmp45, 0.0)
    tmp47 = tmp4 >= tmp41
    tmp48 = tl.full([1], 6, tl.int64)
    tmp49 = tmp4 < tmp48
    tmp50 = tmp47 & tmp49
    tmp51 = tl.load(in_ptr0 + (1))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp53 = tl.where(tmp50, tmp52, 0.0)
    tmp54 = tmp4 >= tmp48
    tmp55 = tl.full([1], 7, tl.int64)
    tmp56 = tmp4 < tmp55
    tmp57 = tmp54 & tmp56
    tmp58 = tl.load(in_ptr0 + (0))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp60 = tl.where(tmp57, tmp59, 0.0)
    tmp61 = -tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp57, tmp61, tmp62)
    tmp64 = tmp0 >= tmp55
    tmp65 = tl.full([1], 8, tl.int64)
    tmp66 = tmp0 < tmp65
    tmp67 = tl.load(in_ptr0 + (1))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp69 = tl.where(tmp64, tmp68, 0.0)
    tmp70 = tl.where(tmp57, tmp63, tmp69)
    tmp71 = tl.where(tmp50, tmp53, tmp70)
    tmp72 = tl.where(tmp43, tmp46, tmp71)
    tmp73 = tl.where(tmp33, tmp39, tmp72)
    tmp74 = tl.where(tmp26, tmp29, tmp73)
    tmp75 = tl.where(tmp16, tmp22, tmp74)
    tmp76 = tl.where(tmp6, tmp12, tmp75)
    tmp77 = tl.full([1], 0.5, tl.float64)
    tmp78 = tmp76 * tmp77
    tl.store(out_ptr0 + (x0), tmp78, xmask)
    tl.store(out_ptr1 + (x0), tmp78, xmask)
    tl.store(out_ptr2 + (x0), tmp78, xmask)
    tl.store(out_ptr3 + (x0), tmp78, xmask)
    tl.store(out_ptr4 + (x0), tmp78, xmask)
    tl.store(out_ptr5 + (x0), tmp78, xmask)
    tl.store(out_ptr6 + (x0), tmp78, xmask)
    tl.store(out_ptr7 + (x0), tmp78, xmask)
