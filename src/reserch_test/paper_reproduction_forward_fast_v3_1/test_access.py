"""Run PyTorch's Inductor access analysis with real CPU tensors and a CUDA target.

Only the GPU target query is substituted. No CUDA kernels are executed.
"""
import ast
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ['TRITON_DEFAULT_FP_FUSION']='1'
import torch
import triton
import triton.language as tl
from torch._higher_order_ops.triton_kernel_wrap import generate_ttir, identify_accessed_tensors
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE=Path(__file__).resolve().parent
TARGET=GPUTarget('cuda',86,32)


def load_kernels(suffix,folder):
    path=HERE.parent/f'reproduction_C_inequality_retreat_auto_forward_fast_{suffix}_gpu.ipynb'
    notebook=json.loads(path.read_text())
    physics=ast.parse(''.join(notebook['cells'][4]['source']))
    gates=[node for node in physics.body if isinstance(node,ast.If)
           and ast.unparse(node.test)=='triton is not None']
    source=folder/f'kernels_{suffix}.py'
    source.write_text(ast.unparse(ast.Module(body=gates,type_ignores=[])))
    import runpy
    return runpy.run_path(str(source),init_globals={'torch':torch,'triton':triton,'tl':tl})


def arguments(floats,flags,output,constants,dtype=torch.bool):
    return {**{name:torch.empty(2,dtype=torch.float64) for name in floats},
            **{name:torch.empty(2,dtype=dtype) for name in flags},
            output:torch.empty(2,dtype=torch.bool), **constants}


def main():
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        old=load_kernels('v3',folder)
        new=load_kernels('v3_1',folder)
        brake=dict(n=4,candidates=9,ticks=26,joints=5,speed=2.,accel=8.,width=256)
        brake_inputs=arguments(('FULL','FIRST','TAIL','TIMESTEP'),('VALID','PREVALID'),'OUT',brake)
        cases=[
            ('brake_certificate_kernel',brake_inputs,{'OUT'}),
            ('swept_sat_kernel',arguments(('HULL','AXES','LOW','HIGH'),('ACTIVE',),'OUT',
                                         dict(ticks=8,boxes=3,axes=30,width=32)),{'OUT'}),
            ('quad_sat_kernel',arguments(('P','Q'),(),'OUT',dict(pairs=12,tables=2,block=64)),{'OUT'}),
            ('gae_kernel',{**{name:torch.empty(2,dtype=torch.float32) for name in
                             ('reward','value','next_value','adv','ret')},
                           'terminated':torch.empty(2,dtype=torch.bool),
                           'truncated':torch.empty(2,dtype=torch.bool),
                           'n':4,'t':8,'gamma':.99,'lam':.95,'block':64},{'adv','ret'}),
        ]
        fake_driver=SimpleNamespace(get_current_target=lambda:TARGET)
        with patch.object(triton.runtime.driver,'_active',fake_driver):
            try:
                generate_ttir(old['brake_certificate_kernel'],brake_inputs.copy(),{})
            except Exception as exc:
                assert 'Cannot bitcast data-type of size 8 to data-type of size 1' in str(exc)
                print('v3 failure reproduced',flush=True)
            else:
                raise AssertionError('Expected the v3 byte-to-bit failure')
            for name,args,outputs in cases:
                for flag_dtype in (torch.bool,torch.uint8):
                    inputs={k:(torch.empty_like(v,dtype=flag_dtype) if isinstance(v,torch.Tensor)
                               and v.dtype==torch.bool and k not in outputs else v)
                            for k,v in args.items()}
                    ttir,_=generate_ttir(new[name],inputs.copy(),{})
                    if name=='brake_certificate_kernel':
                        assert '!tt.ptr<i8>' in str(ttir)
                    accesses=identify_accessed_tensors(new[name],inputs.copy(),{})
                    actual={dep.name for dep in accesses.read_writes.writes}
                    assert actual==outputs,(name,flag_dtype,actual)
                    sig={}
                    constants={}
                    for k,v in inputs.items():
                        if isinstance(v,torch.Tensor):
                            sig[k]='*'+{torch.float64:'fp64',torch.float32:'fp32',
                                         torch.uint8:'u8',torch.bool:'i1'}[v.dtype]
                        else:
                            sig[k]='constexpr'
                            constants[k]=v
                    cubin=triton.compile(ASTSource(new[name],sig,constexprs=constants),
                                         target=TARGET,options={'enable_fp_fusion':False})
                    print(name,flag_dtype,sorted(actual),len(cubin.asm['cubin']),flush=True)


if __name__=='__main__':
    main()
