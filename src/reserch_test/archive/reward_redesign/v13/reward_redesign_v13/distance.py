"""Gripper-local scalar metrics. Inputs are relative XY and catalog geometry."""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product
import math

import numpy as np
import torch

from .grasp_progress import grasp_distance


@lru_cache(maxsize=64)
def field(radius, length, thickness, opening, resolution):
    """Eight-neighbour graph on conservative, grid-expanded finger rectangles."""
    nx = math.ceil(.32/resolution)
    axis = np.arange(-nx,nx+1)*resolution
    x,y = np.meshgrid(axis,axis,indexing='ij')
    tip, half = length/2, opening/2
    pad = radius+resolution
    blocked = ((abs(x)<=tip+pad)&(abs(y)>=half-pad)&(abs(y)<=half+thickness+pad))
    blocked |= ((x>=-tip-thickness-pad)&(x<=-tip+pad)&(abs(y)<=half+thickness+pad))
    target = (abs(x)<=tip-pad)&(abs(y)<=half-pad)&~blocked
    if not target.any():
        return None
    cost = np.full(x.shape,np.inf)
    sources = list(zip(*np.where(target)))
    queue = [(0.,a,b) for a,b in sources]
    cost[target] = 0.
    neighbors = [(a,b,resolution*math.hypot(a,b)) for a,b in product((-1,0,1),repeat=2) if a or b]
    n = len(axis)
    while queue:
        distance,a,b = heappop(queue)
        if distance!=cost[a,b]:
            continue
        for dx,dy,weight in neighbors:
            i,j = a+dx,b+dy
            if not (0<=i<n and 0<=j<n) or blocked[i,j] or (dx and dy and (blocked[i,b] or blocked[a,j])):
                continue
            new = distance+weight
            if new<cost[i,j]:
                cost[i,j] = new
                heappush(queue,(new,i,j))
    # A forbidden query never uses a grid shortcut through a finger.
    # Give it the largest free distance on the padded obstacle footprint plus one cell.
    unavailable = ~np.isfinite(cost)
    near = (abs(x)<=tip+thickness+pad+3*resolution)&(abs(y)<=half+thickness+pad+3*resolution)
    cost[unavailable] = cost[near&~unavailable].max()+resolution
    return float(axis[0]), cost


class DistanceMetric:
    def __init__(self, config, mode, *, resolution=.0025, opening=None, device='cpu', dtype=torch.float64):
        if mode not in ('D0','D1','D2'):
            raise ValueError(mode)
        self.mode = mode
        self.radius = math.hypot(*config.object_size[:2])/2
        self.tip = config.finger_length/2
        self.opening = config.opening if opening is None else float(opening)
        self.width = self.opening/2-self.radius
        self.depth = self.tip-self.radius
        self.available = min(self.width,self.depth)>0
        self.resolution = resolution
        self.table = None
        if self.available and mode=='D2':
            data = field(self.radius,config.finger_length,config.finger_thickness,self.opening,resolution)
            if data is not None:
                self.low, values = data
                self.table = torch.as_tensor(values,device=device,dtype=dtype)
            else:
                self.available = False

    def __call__(self, relative):
        x,y = relative.unbind(-1)
        if not self.available:
            # Continuous, finite diagnostic fallback. Production refuses this configuration.
            return relative.norm(dim=-1)+self.tip+self.radius
        if self.mode=='D0':
            return grasp_distance(relative,(-self.depth,self.depth,self.width))
        if self.mode=='D1':
            gate = self.tip+self.radius
            side = (y.abs()-self.width).clamp_min(0)
            outside = torch.hypot(x-gate,side)+gate-self.depth
            inside = torch.hypot((x.abs()-self.depth).clamp_min(0),side)
            slot = (x>=-self.depth)&(x<gate)&(y.abs()<=self.width)
            return torch.where(slot,inside,outside)
        cells = ((relative-self.low)/self.resolution).clamp(0,self.table.shape[0]-1)
        ij = cells.floor().long().clamp_max(self.table.shape[0]-2)
        u,v = (cells-ij).to(self.table.dtype).unbind(-1)
        i,j = ij.unbind(-1)
        table = self.table
        interpolated = torch.lerp(torch.lerp(table[i,j],table[i+1,j],u),
                                 torch.lerp(table[i,j+1],table[i+1,j+1],u),v)
        extension = (relative-(self.low+cells*self.resolution)).norm(dim=-1)
        return interpolated.to(relative.dtype)+extension
