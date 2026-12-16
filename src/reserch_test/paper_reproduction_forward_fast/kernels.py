"""Dedicated FP64 Triton kernels for quadrilateral SAT and braking checks."""

if triton is not None:
    @triton.jit
    def div64(numerator,denominator):
        return tl.inline_asm_elementwise(
            'div.rn.f64 $0, $1, $2;', '=d,d,d', [numerator,denominator],
            dtype=tl.float64,is_pure=True,pack=1)

    @triton.jit
    def quad_sat_kernel(P, Q, OUT, pairs: tl.constexpr, tables: tl.constexpr,
                        block: tl.constexpr):
        pair = tl.program_id(0)*block+tl.arange(0,block)
        left = pair//tables*8
        right = pair%tables*8
        separated = tl.full((block,),False,tl.int1)
        for axis in tl.static_range(8):
            edge = axis%4
            start = edge*2
            end = ((edge+1)%4)*2
            if axis < 4:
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

    @triton.jit
    def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, OUT,
                                 n: tl.constexpr, candidates: tl.constexpr,
                                 ticks: tl.constexpr, joints: tl.constexpr,
                                 speed: tl.constexpr, accel: tl.constexpr,
                                 width: tl.constexpr):
        candidate=tl.program_id(0)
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
        valid_q=tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)
        good=(~valid_tick)|(valid_q&(tl.abs(v)<=speed+1.e-9)&
                           ((tick==0)|(tl.abs(a)<=accel+1.e-8)))
        tl.store(OUT+candidate,tl.min(good.to(tl.int32),0)!=0)


def drive_sat(parts,tables):
    """Cartesian product of world-frame body parts and table polygons."""
    if parts.shape[-2:]!=(4,2) or tables.ndim!=3 or tables.shape[-2:]!=(4,2):
        return polygons_overlap(parts.unsqueeze(-3),tables)
    shape=(*parts.shape[:-2],len(tables))
    output=torch.empty(shape,device=parts.device,dtype=torch.bool)
    pairs=output.numel()
    quad_sat_kernel[(triton.cdiv(pairs,64),)](
        parts.contiguous(),tables.contiguous(),output,pairs,len(tables),64,
        enable_fp_fusion=False)
    return output


def certify_braking(full,first,tail,valid,h,speed,accel):
    """Reduce all intervals in the existing braking sequence without materializing rates."""
    n,candidates,ticks,joints=tail.shape
    output=torch.empty((n,candidates),dtype=torch.bool,device=tail.device)
    brake_certificate_kernel[(n*candidates,)](
        full.contiguous(),first.contiguous(),tail.contiguous(),valid.contiguous(),
        h.contiguous(),output,n,candidates,ticks,joints,speed,accel,
        triton.next_power_of_2((ticks+1)*joints),enable_fp_fusion=False)
    return output


if triton is not None:
    @triton.jit
    def swept_sat_kernel(HULL, AXES, LOW, HIGH, ACTIVE, OUT,
                         ticks: tl.constexpr, boxes: tl.constexpr,
                         axes: tl.constexpr, width: tl.constexpr):
        pair=tl.program_id(0)
        lane=pair//(ticks*boxes)
        hit=False
        if tl.load(ACTIVE+lane):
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


def swept_sat(hull,axes,low,high,active):
    n,ticks,axis_count,_=axes.shape
    boxes=low.shape[-2]
    result=torch.empty((n,ticks,boxes),device=hull.device,dtype=torch.bool)
    swept_sat_kernel[(result.numel(),)](
        hull.contiguous(),axes.contiguous(),low.contiguous(),high.contiguous(),
        active.contiguous(),result,ticks,boxes,axis_count,
        triton.next_power_of_2(axis_count),enable_fp_fusion=False)
    return result
