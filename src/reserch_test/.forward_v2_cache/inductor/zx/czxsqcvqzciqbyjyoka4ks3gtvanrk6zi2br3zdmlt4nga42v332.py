

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['pairs', 'tables', 'block'], 'kernel_name': 'quad_sat_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'P': '*fp64', 'Q': '*fp64', 'OUT': '*i1', 'pairs': 'constexpr', 'tables': 'constexpr', 'block': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'pairs': 49152, 'tables': 2, 'block': 64}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def quad_sat_kernel(P, Q, OUT, pairs: tl.constexpr, tables: tl.constexpr,
                    block: tl.constexpr):
    pair = tl.program_id(0)*block+tl.arange(0,block)
    left = pair//tables*8
    right = pair%tables*8
    separated = tl.full((block,),False,tl.int1)
    for axis in tl.static_range(8):
        if axis == 0:
            any_unresolved = True
        if axis == 4:
            any_unresolved = tl.sum(((pair<pairs)&~separated).to(tl.int32),0)>0
        if any_unresolved:
            edge = axis%4
            start = edge*2
            end = ((edge+1)%4)*2
            if axis >= 4:
                dx=tl.load(P+left+end,pair<pairs,0)-tl.load(P+left+start,pair<pairs,0)
                dy=tl.load(P+left+end+1,pair<pairs,0)-tl.load(P+left+start+1,pair<pairs,0)
            else:
                dx=tl.load(Q+right+end,pair<pairs,0)-tl.load(Q+right+start,pair<pairs,0)
                dy=tl.load(Q+right+end+1,pair<pairs,0)-tl.load(Q+right+start+1,pair<pairs,0)
            pmin=tl.full((block,),float('inf'),tl.float64)
            pmax=-pmin
            qmin=pmin
            qmax=-qmin
            for vertex in tl.static_range(4):
                x=vertex*2
                p=tl.load(P+left+x,pair<pairs,0)*(-dy)+tl.load(P+left+x+1,pair<pairs,0)*dx
                q=tl.load(Q+right+x,pair<pairs,0)*(-dy)+tl.load(Q+right+x+1,pair<pairs,0)*dx
                pmin=tl.minimum(pmin,p)
                pmax=tl.maximum(pmax,p)
                qmin=tl.minimum(qmin,q)
                qmax=tl.maximum(qmax,q)
            separated=separated|(pmax<qmin-1.e-12)|(qmax<pmin-1.e-12)
    tl.store(OUT+pair,~separated,pair<pairs)
