"""Batched float64 interval certification; no sampled-only acceptance.

Quintic trajectories and their first two derivatives are enclosed by Bernstein
control intervals. De Casteljau subdivision preserves an enclosure over EVERY
point of each interval. All height-manifold interval arithmetic and whole-path
rate/position checks run as device tensors. CPU code only builds candidate
quintics and coordinates the existing online reference controllers.
"""
import math
import time
import numpy as np
import torch


class TensorInterval:
    """Outward-padded device intervals, carrying invalid domains as masks."""
    def __init__(self, lo, hi=None, valid=None):
        self.lo=lo;self.hi=lo if hi is None else hi
        self.valid=torch.ones_like(lo,dtype=torch.bool) if valid is None else valid

    @classmethod
    def rounded(cls,lo,hi,valid=None):
        pad=2e-14*(1+torch.maximum(lo.abs(),hi.abs()))
        return cls(lo-pad,hi+pad,valid)

    def cast(self,x):
        if isinstance(x,TensorInterval):return x
        return TensorInterval(torch.as_tensor(x,dtype=self.lo.dtype,device=self.lo.device))

    def __getitem__(self,key):return TensorInterval(self.lo[key],self.hi[key],self.valid.expand_as(self.lo)[key])
    def __neg__(self):return TensorInterval(-self.hi,-self.lo,self.valid)
    def __add__(self,x):
        x=self.cast(x)
        return self.rounded(self.lo+x.lo,self.hi+x.hi,self.valid&x.valid)
    __radd__=__add__
    def __sub__(self,x):return self+-self.cast(x)
    def __rsub__(self,x):return self.cast(x)+-self
    def __mul__(self,x):
        x=self.cast(x)
        products=torch.stack(torch.broadcast_tensors(self.lo*x.lo,self.lo*x.hi,self.hi*x.lo,self.hi*x.hi))
        return self.rounded(products.amin(0),products.amax(0),self.valid&x.valid)
    __rmul__=__mul__
    def __truediv__(self,x):
        x=self.cast(x);good=(x.lo>0)|(x.hi<0)
        lo=torch.where(good,x.lo,torch.ones_like(x.lo))
        hi=torch.where(good,x.hi,torch.ones_like(x.hi))
        reciprocal=self.rounded(1/hi,1/lo,x.valid&good)
        return self*reciprocal
    def square(self):
        low=torch.where((self.lo<=0)&(self.hi>=0),0,torch.minimum(self.lo.square(),self.hi.square()))
        return self.rounded(low,torch.maximum(self.lo.square(),self.hi.square()),self.valid)
    def sqrt(self):
        return self.rounded(self.lo.clamp_min(0).sqrt(),self.hi.clamp_min(0).sqrt(),self.valid&(self.lo>=0))
    def acos(self):
        valid=self.valid&(self.lo>=-1)&(self.hi<=1)
        return self.rounded(self.hi.clamp(-1,1).acos(),self.lo.clamp(-1,1).acos(),valid)
    def sin(self):
        # Extrema at pi/2+k*pi. Avoid host-dependent loops over critical points.
        a=self.lo.sin();b=self.hi.sin();low=torch.minimum(a,b);high=torch.maximum(a,b)
        contains_max=torch.ceil((self.lo-math.pi/2)/(2*math.pi))<=torch.floor((self.hi-math.pi/2)/(2*math.pi))
        contains_min=torch.ceil((self.lo+math.pi/2)/(2*math.pi))<=torch.floor((self.hi+math.pi/2)/(2*math.pi))
        return self.rounded(torch.where(contains_min,-1,low),torch.where(contains_max,1,high),self.valid)
    def cos(self):return (self+math.pi/2).sin()
    def sum(self,dim):
        # Absolute summation error is bounded conservatively, including each
        # addition's padding, rather than relying on a reduction's order.
        lo=self.lo.sum(dim);hi=self.hi.sum(dim)
        magnitude=torch.maximum(self.lo.abs(),self.hi.abs()).sum(dim)
        count=1
        for d in ((dim,) if isinstance(dim,int) else dim):count*=self.lo.shape[d]
        pad=2e-14*count*(1+magnitude)
        return TensorInterval(lo-pad,hi+pad,self.valid.expand_as(self.lo).all(dim))
    def inside(self,lo,hi):
        return self.valid&torch.isfinite(self.lo)&torch.isfinite(self.hi)&(self.lo>=lo)&(self.hi<=hi)


def stack(values,dim=-1):
    valid=[v.valid.expand_as(v.lo) for v in values]
    return TensorInterval(torch.stack([v.lo for v in values],dim),torch.stack([v.hi for v in values],dim),torch.stack(valid,dim))


def atan2_interval(y,x,centre):
    angles=torch.stack([torch.atan2(yy,xx) for yy in (y.lo,y.hi) for xx in (x.lo,x.hi)])
    values=centre+torch.remainder(angles-centre+math.pi,2*math.pi)-math.pi
    lo=values.amin(0);hi=values.amax(0)
    valid=x.valid&y.valid&~((x.lo<=0)&(x.hi>=0)&(y.lo<=0)&(y.hi>=0))&((hi-lo)<math.pi)
    return TensorInterval.rounded(lo,hi,valid)


class DeviceArmCertifier:
    def __init__(self,arm,device,chunk_size=2048,max_nodes=131072,compile_checks=True):
        self.device=torch.device(device);self.dtype=torch.float64;self.c=arm.config
        self.coeff=self.tensor(arm.kin.coeff);self.elbow_coeff=self.tensor(arm.kin.elbow_coeff)
        self.lower=self.tensor(arm.lower);self.upper=self.tensor(arm.upper)
        self.full_lower=self.tensor(arm.model.lower);self.full_upper=self.tensor(arm.model.upper)
        self.chunk_size=chunk_size;self.max_nodes=max_nodes
        # Degree-elevate every derivative to Bernstein degree five. Intervals
        # include rounding in the rational basis transformation itself.
        self.conversion=self.tensor([[math.comb(k,i)/math.comb(5,i) if i<=k else 0. for i in range(6)] for k in range(6)])
        self._check_impl=self._check
        self._compiled_checks=False
        if self.device.type=='cuda' and compile_checks:
            # Fuse interval arithmetic into device kernels rather than launching
            # thousands of tiny operations. There is no CPU certification here.
            self._check_impl=torch.compile(self._check,fullgraph=True,dynamic=True)
            self._compiled_checks=True
        self._compile_announced=False
        self.profile={'compiled_checks':self._compiled_checks,'certificate_calls':0,'certificate_plans':0,'certificate_nodes':0,'certificate_wall_s':0.}

    def tensor(self,x):return torch.as_tensor(x,dtype=self.dtype,device=self.device)

    def _coefficient_grid(self,s,t):
        one=TensorInterval(torch.ones_like(s.lo));zero=TensorInterval(torch.zeros_like(s.lo))
        bs=[stack([one,s.cos(),s.sin()]),stack([zero,-s.sin(),s.cos()]),stack([zero,-s.cos(),-s.sin()])]
        bt=[stack([one,t.cos(),t.sin()]),stack([zero,-t.sin(),t.cos()]),stack([zero,-t.cos(),-t.sin()])]
        left=stack([bs[i] for i in (0,1,0,2,1,0)],-2)
        right=stack([bt[i] for i in (0,0,1,0,1,2)],-2)
        products=(left[..., :,None,None]*TensorInterval(self.coeff))*right[...,None,None,:]
        return products.sum((-3,-1))  # (..., six derivative orders, three coefficients)

    def _point_coefficients(self,s,t):
        bs=torch.stack((torch.ones_like(s),s.cos(),s.sin()),-1)
        bt=torch.stack((torch.ones_like(t),t.cos(),t.sin()),-1)
        return (bs[..., :,None,None]*self.coeff*bt[...,None,None,:]).sum((-3,-1))

    def _check(self,u,v,a,midpoint):
        c=self.c
        # Pick the same unique dependent-elbow branch at the midpoint. The
        # interval enclosure below proves it remains valid across the interval.
        point=self._point_coefficients(midpoint[:,1],midpoint[:,2]);cc,aa,bb=point.unbind(-1)
        ratio=(c.height-cc)/torch.hypot(aa,bb);phi=torch.atan2(bb,aa)
        angle=ratio.clamp(-1,1).acos()
        raw=torch.stack((phi-angle,phi+angle),-1)
        roots=torch.remainder(raw+math.pi,2*math.pi)-math.pi
        admissible=roots.abs()<=math.pi/2-1e-9
        unique=(admissible.sum(-1)==1)&(ratio.abs()<=1)
        choose=admissible[:,0];sign=torch.where(choose,-1.,1.)
        root=torch.where(choose,roots[:,0],roots[:,1]);chosen_raw=torch.where(choose,raw[:,0],raw[:,1])
        winding=torch.round((root-chosen_raw)/(2*math.pi))
        coeff=self._coefficient_grid(u[:,1],u[:,2])
        cc=coeff[:,0,0];aa=coeff[:,0,1];bb=coeff[:,0,2]
        radius=(aa.square()+bb.square()).sqrt()
        phi_interval=atan2_interval(bb,aa,phi)
        elbow=phi_interval+((c.height-cc)/radius).acos()*TensorInterval(sign)+TensorInterval(2*math.pi*winding)
        sine=elbow.sin();cosine=elbow.cos()
        # f(s,t,e) and all necessary partial derivatives in one batch.
        f=coeff[:,:,0]+coeff[:,:,1]*cosine[:,None]+coeff[:,:,2]*sine[:,None]
        mixed=-coeff[:,:,1]*sine[:,None]+coeff[:,:,2]*cosine[:,None]
        fe=mixed[:,0];fee=-coeff[:,0,1]*cosine-coeff[:,0,2]*sine
        g0=-f[:,1]/fe;g1=-f[:,2]/fe
        h00=-(f[:,3]+mixed[:,1]*g0+mixed[:,1]*g0+fee*g0*g0)/fe
        h01=-(f[:,4]+mixed[:,1]*g1+mixed[:,2]*g0+fee*g0*g1)/fe
        h10=-(f[:,4]+mixed[:,2]*g0+mixed[:,1]*g1+fee*g1*g0)/fe
        h11=-(f[:,5]+mixed[:,2]*g1+mixed[:,2]*g1+fee*g1*g1)/fe
        ev=g0*v[:,1]+g1*v[:,2]
        ea=g0*a[:,1]+g1*a[:,2]+h00*v[:,1]*v[:,1]+h01*v[:,1]*v[:,2]+h10*v[:,2]*v[:,1]+h11*v[:,2]*v[:,2]
        zero=TensorInterval(torch.zeros_like(root))
        full=stack([u[:,0],u[:,1],elbow,u[:,2],zero])
        vel=stack([v[:,0],v[:,1],ev,v[:,2],zero])
        acc=stack([a[:,0],a[:,1],ea,a[:,2],zero])
        shoulder_basis=stack([TensorInterval(torch.ones_like(root)),u[:,1].cos(),u[:,1].sin()])
        elbow_height=(shoulder_basis*TensorInterval(self.elbow_coeff)).sum(-1)
        return (unique&u.inside(self.lower-1e-10,self.upper+1e-10).all(-1)
            &elbow.inside(-math.pi/2+1e-8,math.pi/2-1e-8)
            &elbow_height.inside(c.height-1e-10,math.inf)
            &full.inside(self.full_lower-1e-10,self.full_upper+1e-10).all(-1)
            &vel.inside(-c.joint_speed-1e-9,c.joint_speed+1e-9).all(-1)
            &acc.inside(-c.joint_acceleration-1e-9,c.joint_acceleration+1e-9).all(-1))

    def _check_chunks(self,u,v,a,midpoint):
        if self._compiled_checks and not self._compile_announced:
            print('CUDA区間認証カーネルを準備しています（同じGPU・認証設定では共有）。',flush=True)
            self._compile_announced=True
        results=[]
        for i in range(0,len(midpoint),self.chunk_size):
            args=(u[i:i+self.chunk_size],v[i:i+self.chunk_size],a[i:i+self.chunk_size],midpoint[i:i+self.chunk_size])
            try:result=self._check_impl(*args)
            except Exception as error:
                if not self._compiled_checks:raise
                # Some Colab/PyTorch combinations cannot compile this graph.
                # Fall back to identical CUDA tensor arithmetic, never to CPU
                # certification or to an approximate acceptance condition.
                self._compiled_checks=False;self._check_impl=self._check
                self.profile.update(compiled_checks=False,compile_error=str(error)[:600])
                print('認証カーネルのコンパイルが使えないため、CUDAテンソル演算で継続します。',flush=True)
                result=self._check_impl(*args)
            results.append(result)
        return torch.cat(results)

    def _controls(self,coefficients,durations):
        rows=[]
        for order in range(3):
            power=torch.zeros_like(coefficients)
            for i in range(order,6):power[:,i-order]=coefficients[:,i]*math.factorial(i)/math.factorial(i-order)
            # Treat the computed derivative power coefficients conservatively.
            power=TensorInterval.rounded(power,power)/TensorInterval(durations[:,None,None]**order)
            transform=TensorInterval.rounded(self.conversion,self.conversion)
            terms=power[:,None,:,:]*transform[None,:,:,None]
            rows.append(terms.sum(2))
        return stack(rows,1)  # plans, order, control point, joint

    @staticmethod
    def _split(controls):
        left=[controls[:,:,0]];right=[controls[:,:,-1]]
        for _ in range(5):
            controls=(controls[:,:,:-1]+controls[:,:,1:])*.5
            left.append(controls[:,:,0]);right.append(controls[:,:,-1])
        return stack(left,2),stack(right[::-1],2)

    def certify_many(self,plans):
        """Return per-plan acceptance and node counts; one host return per batch.

        Bernstein bounds can conservatively reject a trajectory that the CPU's
        polynomial-extremum enclosure accepted. They never accept via point
        samples alone. At maximum depth every unresolved plan is rejected.
        """
        if not plans:return np.zeros(0,bool),np.zeros(0,np.int64)
        started=time.perf_counter();n=len(plans)
        coefficients=self.tensor(np.stack([p.coeff for p in plans]));durations=self.tensor([p.duration for p in plans])
        controls=self._controls(coefficients,durations)
        # Point checks only reject. Whole-interval checks are always necessary
        # for acceptance; they cannot be bypassed by the thirteen samples.
        samples=torch.linspace(0,1,13,device=self.device,dtype=self.dtype)
        point=[]
        for order in range(3):
            value=torch.zeros((n,13,3),device=self.device,dtype=self.dtype)
            for i in range(order,6):value+=coefficients[:,i,None,:]*(math.factorial(i)/math.factorial(i-order))*samples[None,:,None]**(i-order)
            value=value/durations[:,None,None]**order
            point.append(TensorInterval.rounded(value.reshape(-1,3),value.reshape(-1,3)))
        sample_valid=self._check_chunks(*point,point[0].lo).reshape(n,13).all(-1)
        result=sample_valid.clone();counts=torch.zeros(n,device=self.device,dtype=torch.long)
        ids=torch.nonzero(sample_valid,as_tuple=False).flatten()
        controls=controls[ids];root_ids=ids
        for depth in range(self.c.reference_max_depth+1):
            if len(root_ids)==0:break
            counts.scatter_add_(0,root_ids,torch.ones_like(root_ids))
            bounds=TensorInterval.rounded(controls.lo.amin(2),controls.hi.amax(2),controls.valid.all(2))
            # The middle Bernstein split control is p(midpoint), with its full
            # rounding enclosure. It is used only to select an elbow branch.
            left,right=self._split(controls)
            midpoint=(left.lo[:,0,-1]+left.hi[:,0,-1])*.5
            valid=self._check_chunks(bounds[:,0],bounds[:,1],bounds[:,2],midpoint)
            unresolved=torch.nonzero(~valid,as_tuple=False).flatten()
            if depth==self.c.reference_max_depth:
                result[root_ids[unresolved]]=False
                break
            if len(unresolved)*2>self.max_nodes:
                raise RuntimeError('GPU certificate interval budget exceeded; reduce NUM_ROBOTS or reference_max_depth')
            controls=TensorInterval(torch.cat((left.lo[unresolved],right.lo[unresolved])),
                torch.cat((left.hi[unresolved],right.hi[unresolved])),
                torch.cat((left.valid[unresolved],right.valid[unresolved])))
            root_ids=root_ids[unresolved].repeat(2)
        packed=torch.stack((result.long(),counts),-1).cpu().numpy()
        self.profile['certificate_calls']+=1;self.profile['certificate_plans']+=n
        self.profile['certificate_nodes']+=int(packed[:,1].sum())
        self.profile['certificate_wall_s']+=time.perf_counter()-started
        return packed[:,0].astype(bool),packed[:,1]

    def replan_many(self,arms,targets):
        """Coordinate the original candidate-duration search across robots."""
        from .planar_grasp.twist_arm import Quintic
        entries=[]
        for arm,target in zip(arms,targets):
            started=time.perf_counter()
            requested,goal,duration=arm.prepare_replan(target)
            entries.append(dict(arm=arm,requested=requested,goal=goal,duration=duration,
                accepted=False,attempts=0,segments=0,started=started))
        pending=[e for e in entries if e['duration']<=e['arm'].config.reference_max_seconds]
        while pending:
            plans=[Quintic(e['arm'].reference.q,e['arm'].reference.velocity,e['arm'].reference.acceleration,e['goal'],e['duration']) for e in pending]
            valid,counts=self.certify_many(plans);next_pending=[]
            for e,plan,accept,count in zip(pending,plans,valid,counts):
                e['attempts']+=1;e['segments']+=int(count)
                if accept:
                    arm=e['arm'];arm.plan=plan;arm.elapsed=0.;arm.accepted_target=e['goal'].copy();e['accepted']=True
                else:
                    e['duration']*=1.18
                    if e['duration']<=e['arm'].config.reference_max_seconds:next_pending.append(e)
            pending=next_pending
        for e in entries:
            e['arm'].finish_replan(e['requested'],e['goal'],e['accepted'],e['attempts'],e['segments'],e['started'])
            e['arm'].audit['certification_backend']=str(self.device)
