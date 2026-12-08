"""Small outward-rounded interval arithmetic for reference-plan certification."""
import math


class Interval:
    def __init__(self,lo,hi=None):self.lo=float(lo);self.hi=float(lo if hi is None else hi)
    @staticmethod
    def cast(x):return x if isinstance(x,Interval) else Interval(x)
    @classmethod
    def rounded(cls,lo,hi):
        pad=2e-14*(1+max(abs(lo),abs(hi)))
        return cls(lo-pad,hi+pad)
    def __add__(self,x):
        x=self.cast(x);return self.rounded(self.lo+x.lo,self.hi+x.hi)
    __radd__=__add__
    def __neg__(self):return Interval(-self.hi,-self.lo)
    def __sub__(self,x):return self+-self.cast(x)
    def __rsub__(self,x):return self.cast(x)+-self
    def __mul__(self,x):
        if isinstance(x,Interval):
            p=[self.lo*x.lo,self.lo*x.hi,self.hi*x.lo,self.hi*x.hi]
            return self.rounded(min(p),max(p))
        # Same four products as Interval.cast(scalar), with duplicate values
        # removed. This preserves the exact extrema and outward rounding.
        scalar=float(x);a=self.lo*scalar;b=self.hi*scalar
        return self.rounded(min(a,b),max(a,b))
    __rmul__=__mul__
    def __truediv__(self,x):
        x=self.cast(x)
        if x.lo<=0<=x.hi:raise ValueError('interval contains zero')
        return self*Interval(1/x.hi,1/x.lo)
    def square(self):return self.rounded(0 if self.lo<=0<=self.hi else min(self.lo**2,self.hi**2),max(self.lo**2,self.hi**2))
    def sqrt(self):
        if self.lo<0:raise ValueError('negative interval sqrt')
        return self.rounded(math.sqrt(self.lo),math.sqrt(self.hi))
    def acos(self):
        if self.lo<-1 or self.hi>1:raise ValueError('interval acos domain')
        return self.rounded(math.acos(self.hi),math.acos(self.lo))
    def sin(self):
        if self.hi-self.lo>=2*math.pi:return Interval(-1,1)
        values=[math.sin(self.lo),math.sin(self.hi)]
        for k in range(math.ceil((self.lo-math.pi/2)/math.pi),math.floor((self.hi-math.pi/2)/math.pi)+1):values.append((-1.)**k)
        return self.rounded(min(values),max(values))
    def cos(self):return (self+math.pi/2).sin()
    def inside(self,lo,hi):return self.lo>=lo and self.hi<=hi


def atan2_interval(y,x,centre):
    if x.lo<=0<=x.hi and y.lo<=0<=y.hi:raise ValueError('atan2 interval includes origin')
    angles=[centre+math.remainder(math.atan2(yy,xx)-centre,2*math.pi) for yy in (y.lo,y.hi) for xx in (x.lo,x.hi)]
    if max(angles)-min(angles)>=math.pi:raise ValueError('atan2 interval branch')
    return Interval.rounded(min(angles),max(angles))
