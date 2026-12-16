

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['n', 'candidates', 'ticks', 'joints', 'speed', 'accel', 'width'], 'kernel_name': 'brake_certificate_kernel_0', 'backend_hash': 'DA8100DE22E305C74404C871C8CA8ECFA5E89406DDB4A82DCED06828669CEE59', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'FULL': '*fp64', 'FIRST': '*fp64', 'TAIL': '*fp64', 'VALID': '*i1', 'TIMESTEP': '*fp64', 'PREVALID': '*i1', 'OUT': '*i1', 'n': 'constexpr', 'candidates': 'constexpr', 'ticks': 'constexpr', 'joints': 'constexpr', 'speed': 'constexpr', 'accel': 'constexpr', 'width': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=64, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'n': 1024, 'candidates': 9, 'ticks': 51, 'joints': 5, 'speed': 2.0, 'accel': 4.0, 'width': 512}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'backend_options': {'enable_fp_fusion': False}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, PREVALID, OUT,
                             n: tl.constexpr, candidates: tl.constexpr,
                             ticks: tl.constexpr, joints: tl.constexpr,
                             speed: tl.constexpr, accel: tl.constexpr,
                             width: tl.constexpr):
    candidate=tl.program_id(0)
    prevalid=tl.load(PREVALID+candidate)
    if prevalid==0:
        tl.store(OUT+candidate,False)
    else:
        lane=candidate//candidates
        i=tl.arange(0,width)
        tick=i//joints
        joint=i%joints
        valid_tick=tick<=ticks
        start=tl.load(FULL+lane*joints+joint)
        first=tl.load(FIRST+candidate*joints+joint)
        offset=candidate*ticks*joints+joint
        q=tl.where(tick==0,first,tl.load(TAIL+offset+(tick-1)*joints,(tick>0)&valid_tick,0))
        previous=tl.where(tick==0,start,tl.where(tick==1,first,tl.load(
            TAIL+offset+(tick-2)*joints,(tick>1)&valid_tick,0)))
        older=tl.where(tick<=1,start,tl.where(tick==2,first,tl.load(
            TAIL+offset+(tick-3)*joints,(tick>2)&valid_tick,0)))
        h=tl.load(TIMESTEP+lane)
        # IEEE division keeps both differencing operations at FP64 precision.
        v=div64(q-previous,h)
        prev_v=div64(previous-older,h)
        a=div64(v-prev_v,h)
        valid_q=(tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)!=0)
        good=(~valid_tick)|(valid_q&(tl.abs(v)<=speed+1.e-9)&
                           ((tick==0)|(tl.abs(a)<=accel+1.e-8)))
        tl.store(OUT+candidate,tl.min(good.to(tl.int32),0)!=0)

@triton.jit
def div64(numerator,denominator):
    return tl.inline_asm_elementwise(
        'div.rn.f64 $0, $1, $2;', '=d,d,d', [numerator,denominator],
        dtype=tl.float64,is_pure=True,pack=1)
