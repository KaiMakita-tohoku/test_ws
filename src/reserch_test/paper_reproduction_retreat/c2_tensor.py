"""Tensor extrema and masked continuous-interval certification candidate.

The pre-existing manifold checker uses conservative interval arithmetic.
This module is diagnostic until full CPU certification parity is established.
"""
import torch


def evaluate(coefficients, x):
    value = torch.zeros_like(x)
    for coefficient in reversed(coefficients.unbind(-1)):
        value = value*x + coefficient.unsqueeze(-1)
    return value


def derivative(coefficients):
    order = torch.arange(1,coefficients.shape[-1],dtype=coefficients.dtype,
                         device=coefficients.device)
    return coefficients[...,1:]*order


def unit_probes(coefficients):
    """Find sign-changing real roots using derivative-delimited monotone intervals.

    Include all derivative probes recursively. They cover repeated roots and
    are harmless extra candidates when bounding a polynomial on [0,1].
    """
    if coefficients.shape[-1] == 2:
        linear = coefficients[...,1]
        root = -coefficients[...,0] / linear
        return torch.where((root > 0)&(root < 1)&(linear != 0),root,1.).unsqueeze(-1)
    inner = unit_probes(derivative(coefficients))
    edge = torch.cat((torch.zeros_like(inner[...,:1]),inner,torch.ones_like(inner[...,:1])),dim=-1)
    edge = edge.sort(dim=-1).values
    lo,hi = edge[...,:-1],edge[...,1:]
    left,right = evaluate(coefficients,lo),evaluate(coefficients,hi)
    crosses = ((left < 0)&(right > 0))|((left > 0)&(right < 0))
    for _ in range(48):
        middle = (lo+hi)*.5
        value = evaluate(coefficients,middle)
        same_sign = ((left < 0)&(value < 0))|((left > 0)&(value > 0))
        lo = torch.where(same_sign,middle,lo)
        hi = torch.where(same_sign,hi,middle)
    return torch.cat((inner,torch.where(crosses,(lo+hi)*.5,1.)),dim=-1)


class PolynomialBounds:
    def __init__(self, coefficients, duration):
        """Quintic coefficients [N, 6, 3], normalized time convention."""
        self.orders = []
        coefficients = coefficients.transpose(-1,-2)
        for order in range(3):
            roots = unit_probes(derivative(coefficients))
            self.orders.append((coefficients,roots,duration[:,None,None]**order))
            coefficients = derivative(coefficients)

    def bounds(self, lo, hi):
        result=[]
        for coeff,roots,scale in self.orders:
            a,b = lo[:,None,None],hi[:,None,None]
            x = torch.cat((a.expand_as(roots[...,:1]),b.expand_as(roots[...,:1]),
                           roots.clamp(min=a,max=b)),dim=-1)
            values = evaluate(coeff,x)/scale
            result.append((values.amin(-1),values.amax(-1)))
        return result


def height_motion(u, velocity, acceleration, checker):
    """Dependent elbow and its first two derivatives on the chosen branch."""
    a,b=u[...,1],u[...,2]
    one,zero=torch.ones_like(a),torch.zeros_like(a)

    def basis(x):
        c,s=x.cos(),x.sin()
        return (torch.stack((one,c,s),-1),torch.stack((zero,-s,c),-1),
                torch.stack((zero,-c,-s),-1))

    bs,bt=basis(a),basis(b)
    def coefficient(i,j):
        return torch.einsum('...i,ikj,...j->...k',bs[i],checker.coeff,bt[j]).unbind(-1)
    c,aa,bb=coefficient(0,0)
    ratio=(checker.c.height-c)/torch.hypot(aa,bb)
    phi=torch.atan2(bb,aa)
    theta=ratio.clamp(-1.,1.).acos()
    roots=torch.stack((phi-theta,phi+theta),-1)
    roots=(roots+torch.pi).remainder(2*torch.pi)-torch.pi
    possible=roots.abs()<=torch.pi/2-1e-9
    e=torch.where(possible[...,0],roots[...,0],roots[...,1])
    ce,se=e.cos(),e.sin()
    fe=-aa*se+bb*ce
    fee=-aa*ce-bb*se

    def partial(i,j):
        c,x,y=coefficient(i,j)
        return c+x*ce+y*se,-x*se+y*ce

    fs,fse=partial(1,0)
    ft,fte=partial(0,1)
    gs,gt=-fs/fe,-ft/fe
    hss=-(partial(2,0)[0]+2*fse*gs+fee*gs*gs)/fe
    hst=-(partial(1,1)[0]+fse*gt+fte*gs+fee*gs*gt)/fe
    htt=-(partial(0,2)[0]+2*fte*gt+fee*gt*gt)/fe
    v,w=velocity[...,1],velocity[...,2]
    da=gs*v+gt*w
    dda=gs*acceleration[...,1]+gt*acceleration[...,2]+hss*v*v+2*hst*v*w+htt*w*w
    q=torch.stack((u[...,0],a,e,b,zero),-1)
    qd=torch.stack((velocity[...,0],v,da,w,zero),-1)
    qdd=torch.stack((acceleration[...,0],acceleration[...,1],dda,acceleration[...,2],zero),-1)
    valid=(ratio.abs()<=1)&(possible.sum(-1)==1)
    valid&=(bs[0]*checker.elbow_coeff).sum(-1)>=checker.c.height-1e-10
    valid&=((u>=checker.lower-1e-10)&(u<=checker.upper+1e-10)).all(-1)
    valid&=((q>=checker.full_lower-1e-9)&(q<=checker.full_upper+1e-9)).all(-1)
    return q,qd,qdd,valid


def sampled_rejection(coefficients,duration,checker):
    """Reference's 13-point early rejection. Acceptance requires full intervals."""
    coeff=coefficients.transpose(-1,-2)
    x=torch.linspace(0,1,13,dtype=coeff.dtype,device=coeff.device)
    points=[]
    for order in range(3):
        points.append((evaluate(coeff,x)/duration[:,None,None]**order).transpose(-1,-2))
        coeff=derivative(coeff)
    _,qd,qdd,valid=height_motion(*points,checker)
    v=qd.abs().amax(dim=(-1,-2))
    a=qdd.abs().amax(dim=(-1,-2))
    return (~valid.all(-1))|(v>checker.c.joint_speed+1e-9)|(a>checker.c.joint_acceleration+1e-9)


def certify_masked(coefficients, duration, checker, *, depth, node_budget):
    """Depth-first subdivision, one fixed-size work stack per candidate.

    Checker receives [N,3] position/rate/acceleration enclosures. A lane whose
    work budget expires is unresolved. No candidate is accepted before all its
    subintervals pass the continuous checks.
    """
    from single_pickplace.rl.gpu_certificate import TensorInterval
    bounds=PolynomialBounds(coefficients,duration)
    lanes=len(duration)
    stack=coefficients.new_zeros((lanes,depth+2,2))
    level=torch.zeros((lanes,depth+2),dtype=torch.int64,device=duration.device)
    stack[:,0,1]=1.
    ids=torch.arange(lanes,device=duration.device)
    top=torch.ones_like(ids)
    rejected=sampled_rejection(coefficients,duration,checker)
    for _ in range(node_budget):
        active=(top>0)&~rejected
        pos=(top-1).clamp_min(0)
        lo,hi=stack[ids,pos].unbind(-1)
        d=level[ids,pos]
        midpoint=(lo+hi)*.5
        u_mid=evaluate(coefficients.transpose(-1,-2),midpoint[:,None,None]).squeeze(-1)
        portions=[TensorInterval.rounded(a,b) for a,b in bounds.bounds(lo,hi)]
        valid=checker._check(*portions,u_mid)
        split=active&~valid&(d<depth)
        rejected=rejected|(active&~valid&(d>=depth))
        next_pos=(pos+1).clamp_max(depth+1)
        for index, values in ((pos,torch.stack((midpoint,hi),-1)),
                              (next_pos,torch.stack((lo,midpoint),-1))):
            stack[ids,index]=torch.where(split[:,None],values,stack[ids,index])
            level[ids,index]=torch.where(split,d+1,level[ids,index])
        top=torch.where(active,pos+2*split.long(),top)
    return (~rejected)&(top==0),(~rejected)&(top!=0)
