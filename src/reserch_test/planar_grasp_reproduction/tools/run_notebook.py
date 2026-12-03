"""Execute the actual notebook in an ipykernel, with training OFF by default.
No notebook/nbformat/nbclient frontend dependency is needed.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import queue
import sys
import time
from jupyter_client import KernelManager


def execute(root, timeout=180, forbid_roots=()):
    root=Path(root).resolve()
    notebook=json.loads((root/'reproduce.ipynb').read_text(encoding='utf-8'))
    executed=copy.deepcopy(notebook)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv[0]=sys.executable
    runtime=root/'outputs'/'_jupyter_runtime'
    runtime.mkdir(parents=True,exist_ok=True)
    child_env=dict(os.environ, PYTHONPATH=str(root/'src'), PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', QT_QPA_PLATFORM='offscreen',
        IPYTHONDIR=str(runtime/'ipython'),JUPYTER_RUNTIME_DIR=str(runtime))
    manager.start_kernel(cwd=str(root),env=child_env)
    client=manager.blocking_client();client.start_channels()
    report={'kernel_python':sys.executable,'training_enabled':False,'cells':[]}
    def run(source):
        message=client.execute(source,stop_on_error=True)
        outputs=[];execution_count=None;error=None
        deadline=time.monotonic()+timeout
        while True:
            if time.monotonic()>deadline:raise TimeoutError('Notebook cell timed out')
            try:item=client.get_iopub_msg(timeout=1)
            except queue.Empty:continue
            if item.get('parent_header',{}).get('msg_id')!=message:continue
            kind=item['header']['msg_type'];content=item['content']
            if kind=='status' and content['execution_state']=='idle':break
            if kind=='execute_input':execution_count=content['execution_count']
            elif kind=='stream':outputs.append({'output_type':'stream','name':content['name'],'text':content['text'].splitlines(True)})
            elif kind in ('display_data','execute_result'):
                output={'output_type':kind,'data':content['data'],'metadata':content.get('metadata',{})}
                if kind=='execute_result':output['execution_count']=content['execution_count']
                outputs.append(output)
            elif kind=='error':
                outputs.append({'output_type':'error',**{k:content[k] for k in ('ename','evalue','traceback')}})
                error=content
        if error:raise RuntimeError('\n'.join(error['traceback']))
        return outputs,execution_count
    try:
        client.wait_for_ready(timeout=40)
        if forbid_roots:
            # A successful run must not read the original project or URDF tree.
            guard="""import os, sys
_BLOCKED_ROOTS = %r
def _deny_original_file(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        candidate = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if any(candidate == value or candidate.startswith(value + os.sep) for value in _BLOCKED_ROOTS):
            raise PermissionError('Original project file access blocked: '+candidate)
sys.addaudithook(_deny_original_file)
""" % [os.path.normcase(os.path.abspath(value)) for value in forbid_roots]
            run(guard)
        for index,cell in enumerate(executed['cells']):
            if cell['cell_type']!='code':continue
            started=time.monotonic()
            outputs,count=run(''.join(cell['source']))
            cell['outputs']=outputs;cell['execution_count']=count
            report['cells'].append({'index':index,'status':'passed','seconds':time.monotonic()-started})
            print('cell',index,'passed',flush=True)
        # Locate the exact output directory from the kernel; no new simulation.
        outputs,_=run("print(str(SESSION))")
        session=''.join(''.join(item.get('text',[])) for item in outputs).strip()
        report.update(session=session,all_cells_passed=True,forbidden_original_roots=list(map(str,forbid_roots)))
        validation=Path(session)
        (validation/'reproduce.executed.ipynb').write_text(json.dumps(executed,indent=2),encoding='utf-8')
        (validation/'notebook_execution.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report
    finally:
        client.stop_channels();manager.shutdown_kernel(now=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--timeout',type=int,default=180)
    parser.add_argument('--forbid-root',action='append',default=[])
    args=parser.parse_args()
    print(json.dumps(execute(args.root,args.timeout,args.forbid_root),indent=2))
