"""Planar swept object against the reference finger and cavity geometry."""
import torch


def rectangle(centre,yaw,size):
    signs=centre.new_tensor(((-1,-1),(1,-1),(1,1),(-1,1)))
    return rotate(yaw[...,None],signs*size/2)+centre[...,None,:]


def boxes(low,high):
    return low.unsqueeze(-2)+(high-low).unsqueeze(-2)*low.new_tensor(((0,0),(1,0),(1,1),(0,1)))


class FingerSweep:
    def __init__(self,template,c,ticks=32):
        self.ticks=ticks
        pairs=torch.triu_indices(8,8,1,device=template.device)
        self.first,self.second=pairs.unbind()
        self.size=template.new_tensor(c.object_size[:2])
        self.radius=float((c.object_size[0]**2+c.object_size[1]**2)**.5/2)
        self.tip=c.finger_length/2
        self.thick=c.finger_thickness
        self.resolution=c.sweep_resolution

    def audit(self,old,old_yaw,new,new_yaw,opening,entry,departing,active):
        dy=(new_yaw-old_yaw+torch.pi).remainder(2*torch.pi)-torch.pi
        delta=new-old
        count=((delta.norm(dim=-1)+self.radius*dy.abs())/self.resolution).ceil().clamp_min(1)
        alpha=(-(old*delta).sum(-1)/delta.square().sum(-1).clamp_min(1e-30)).clamp(0,1)
        distance=(old+alpha[:,None]*delta).norm(dim=-1)
        half=opening/2
        near=distance<=torch.hypot(half+self.thick,half.new_full(half.shape,self.tip+self.thick))+self.radius
        overflow=active&near&(count>self.ticks)
        failed=torch.zeros_like(active)
        tip=half.new_full(half.shape,self.tip)
        thick=self.thick
        low=torch.stack((torch.stack((-tip,half),-1),torch.stack((-tip,-half-thick),-1),
                         torch.stack((-tip-thick,-half-thick),-1)),-2)
        high=torch.stack((torch.stack((tip,half+thick),-1),torch.stack((tip,-half),-1),
                          torch.stack((-tip,half+thick),-1)),-2)
        cavity_half=half.clamp_min(1e-9)
        gap=boxes(torch.stack((-tip,-cavity_half),-1),torch.stack((tip,cavity_half),-1))
        obstacles=boxes(low,high)
        sag=self.radius*(1-(dy.abs()/(2*count)).cos())
        padded_low=low-sag[:,None,None]+1e-9
        padded_high=high+sag[:,None,None]-1e-9
        # Hull SAT. Axes of every point pair include every hull edge normal.
        # Extra axes preserve correctness because the projection uses all points.
        def swept(hull, axes, box_low, box_high):
            p=hull@axes.mT
            a=box_low@axes.clamp_min(0).mT+box_high@axes.clamp_max(0).mT
            b=box_high@axes.clamp_min(0).mT+box_low@axes.clamp_max(0).mT
            return ~((p.amax(-2).unsqueeze(-2)<a-1e-12)|(b<p.amin(-2).unsqueeze(-2)-1e-12)).any(-1)

        for begin in range(1,self.ticks+1,8):
            ticks=torch.arange(begin,min(self.ticks+1,begin+8),device=count.device)
            fraction=(ticks/count[:,None]).clamp_max(1.)
            previous=((ticks-1)/count[:,None]).clamp_max(1.)
            last=rectangle(old[:,None]+delta[:,None]*previous[...,None],
                           old_yaw[:,None]+dy[:,None]*previous,self.size)
            current=rectangle(old[:,None]+delta[:,None]*fraction[...,None],
                              old_yaw[:,None]+dy[:,None]*fraction,self.size)
            inside=polygons_overlap(current,gap[:,None])
            front=(last[...,0].amin(-1)>tip[:,None]-1e-9)&(current[...,0].amin(-1)<=tip[:,None])
            front&=(new[:,None,0]<old[:,None,0]-1e-10)
            front&=(current[...,1].amin(-1)>=-half[:,None]-1e-9)&(current[...,1].amax(-1)<=half[:,None]+1e-9)
            hull=torch.cat((last,current),dim=-2)
            edge=hull[...,self.second,:]-hull[...,self.first,:]
            axes=torch.stack((-edge[...,1],edge[...,0]),-1)
            basis=torch.eye(2,device=axes.device,dtype=axes.dtype).expand(*axes.shape[:2],2,2)
            axes=torch.cat((axes,basis),dim=-2)
            reentry=inside|swept(hull,axes,gap.amin(-2)[:,None,None],gap.amax(-2)[:,None,None]).squeeze(-1)
            crossing=swept(hull,axes,padded_low[:,None],padded_high[:,None]).any(-1)
            touching=polygons_overlap(current[:,:,None],obstacles[:,None]).any(-1)
            for j in range(len(ticks)):
                live=active&near&~overflow&~failed&(ticks[j]<=count)
                invalid=live&~entry&departing&~front[:,j]&reentry[:,j]
                departing_update=live&~entry&departing&~front[:,j]&~reentry[:,j]
                working=live&~entry&(~departing|front[:,j])
                hit=working&crossing[:,j]
                failed|=invalid|hit
                leaving=live&entry&~inside[:,j]
                departing=(departing&~(working|departing_update&~touching[:,j]))|leaving
                entry=(entry&~leaving)|(working&front[:,j]&~hit)
        departing=departing&(~active|near)
        entry=entry&(~active|near)
        return entry,departing,failed,overflow
