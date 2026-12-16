

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['ticks', 'boxes', 'axes', 'width'], 'kernel_name': 'swept_sat_kernel_1', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'HULL': '*fp64', 'AXES': '*fp64', 'LOW': '*fp64', 'HIGH': '*fp64', 'ACTIVE': '*i1', 'OUT': '*i1', 'ticks': 'constexpr', 'boxes': 'constexpr', 'axes': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'ticks': 8, 'boxes': 3, 'axes': 30, 'width': 32}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def swept_sat_kernel(HULL, AXES, LOW, HIGH, ACTIVE, OUT,
                     ticks: tl.constexpr, boxes: tl.constexpr,
                     axes: tl.constexpr, width: tl.constexpr):
    pair=tl.program_id(0)
    lane=pair//(ticks*boxes)
    hit=False
    if tl.load(ACTIVE+lane)!=0:
        hull=pair//boxes*16
        axis=tl.arange(0,width)
        offset=pair//boxes*axes*2+axis*2
        x=tl.load(AXES+offset,axis<axes,0.)
        y=tl.load(AXES+offset+1,axis<axes,0.)
        lo=lane*boxes*2+(pair%boxes)*2
        lx=tl.load(LOW+lo)
        ly=tl.load(LOW+lo+1)
        hx=tl.load(HIGH+lo)
        hy=tl.load(HIGH+lo+1)
        xp=tl.maximum(x,0.)
        xn=tl.minimum(x,0.)
        yp=tl.maximum(y,0.)
        yn=tl.minimum(y,0.)
        a=(lx*xp+ly*yp)+(hx*xn+hy*yn)
        b=(hx*xp+hy*yp)+(lx*xn+ly*yn)
        minimum=tl.full((width,),float('inf'),tl.float64)
        maximum=-minimum
        for k in tl.static_range(8):
            p=tl.load(HULL+hull+2*k)*x+tl.load(HULL+hull+2*k+1)*y
            minimum=tl.minimum(minimum,p)
            maximum=tl.maximum(maximum,p)
        sep=((maximum<a-1.e-12)|(b<minimum-1.e-12))&(axis<axes)
        hit=tl.max(sep.to(tl.int32),0)==0
    tl.store(OUT+pair,hit)
