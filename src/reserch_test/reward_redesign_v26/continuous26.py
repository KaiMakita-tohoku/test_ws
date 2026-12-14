"""Closed segment / oriented rectangle distance, with finite LiDAR connectivity."""
import math
import numpy as np
from numba import njit


@njit(fastmath=False)
def segment_box(x,y,u,v,a,b):
    """Euclidean distance; zero includes contact and penetration."""
    dx,dy=u-x,v-y
    enter,leave=0.,1.
    for coordinate,delta,half in ((x,dx,a),(y,dy,b)):
        if delta==0:
            if abs(coordinate)>half:
                enter,leave=1.,0.
        else:
            p,q=(-half-coordinate)/delta,(half-coordinate)/delta
            enter=max(enter,min(p,q))
            leave=min(leave,max(p,q))
    if enter<=leave:
        return 0.
    best=min(max(abs(x)-a,0.)**2+max(abs(y)-b,0.)**2,
             max(abs(u)-a,0.)**2+max(abs(v)-b,0.)**2)
    length=dx*dx+dy*dy
    if length:
        for i in (-a,a):
            for j in (-b,b):
                t=min(1.,max(0.,((i-x)*dx+(j-y)*dy)/length))
                best=min(best,(i-x-t*dx)**2+(j-y-t*dy)**2)
    return math.sqrt(best)


@njit(fastmath=False)
def distances(local, valid, connected, centers, axes, half):
    result=np.full((local.shape[0],local.shape[1],len(centers)),np.inf)
    for i in range(local.shape[0]):
        for j in range(local.shape[1]):
            for k in range(len(centers)):
                best=np.inf
                a,b=half[k]
                for ray in range(local.shape[2]):
                    if not valid[i,ray]:
                        continue
                    x=local[i,j,ray,0]-centers[k,0]; y=local[i,j,ray,1]-centers[k,1]
                    u=x*axes[k,0,0]+y*axes[k,0,1]
                    v=x*axes[k,1,0]+y*axes[k,1,1]
                    best=min(best,math.sqrt(max(abs(u)-a,0.)**2+max(abs(v)-b,0.)**2))
                    if connected[i,ray]:
                        nxt=(ray+1)%local.shape[2]
                        x=local[i,j,nxt,0]-centers[k,0]; y=local[i,j,nxt,1]-centers[k,1]
                        w=x*axes[k,0,0]+y*axes[k,0,1]
                        z=x*axes[k,1,0]+y*axes[k,1,1]
                        best=min(best,segment_box(u,v,w,z,a,b))
                    if best==0.:
                        break
                result[i,j,k]=best
    return result


def connections(ranges,points,valid,g):
    adjacent=np.roll(ranges,-1,axis=1)
    chord=np.linalg.norm(g.beams-np.roll(g.beams,-1,axis=0),axis=-1)
    arc=np.minimum(ranges,adjacent)*chord
    return (valid&np.roll(valid,-1,axis=1)&(abs(ranges-adjacent)<=.08+.30*arc)
            &(np.linalg.norm(points-np.roll(points,-1,axis=1),axis=-1)<=.08+1.2*arc))
