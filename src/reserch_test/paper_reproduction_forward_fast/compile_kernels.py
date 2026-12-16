import sys
from pathlib import Path
import triton,triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from importlib.util import spec_from_file_location,module_from_spec
p=Path(__file__).with_name('kernels.py').resolve()
spec=spec_from_file_location('forward_kernels',p)
m=module_from_spec(spec);sys.modules[spec.name]=m
m.triton=triton;m.tl=tl;spec.loader.exec_module(m)
target=GPUTarget('cuda',86,32)
for name,sig,c in (
 ('quad_sat_kernel',{'P':'*fp64','Q':'*fp64','OUT':'*i1'},{'pairs':1536,'tables':2,'block':64}),
 ('brake_certificate_kernel',{'FULL':'*fp64','FIRST':'*fp64','TAIL':'*fp64','VALID':'*i1','TIMESTEP':'*fp64','OUT':'*i1'},
  {'n':64,'candidates':9,'ticks':26,'joints':5,'speed':2.,'accel':8.,'width':256})):
 src=ASTSource(getattr(m,name),{**sig,**dict.fromkeys(c,'constexpr')},constexprs=c)
 result=triton.compile(src,target=target,options={'enable_fp_fusion':False})
 print(name,len(result.asm['cubin']))
sig={k:'*fp64' for k in ('HULL','AXES','LOW','HIGH')}
sig.update(ACTIVE='*i1',OUT='*i1')
c={'ticks':8,'boxes':3,'axes':30,'width':32}
src=ASTSource(m.swept_sat_kernel,{**sig,**dict.fromkeys(c,'constexpr')},constexprs=c)
print('swept_sat_kernel',len(triton.compile(src,target=target,options={'enable_fp_fusion':False}).asm['cubin']))
