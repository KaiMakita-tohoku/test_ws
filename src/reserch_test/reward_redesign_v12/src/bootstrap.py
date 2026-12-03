# Automatic bootstrap. Reuse compatible Colab libraries instead of pinning
# Windows-only builds or replacing Colab's preinstalled CUDA torch/numpy.
import importlib, importlib.metadata as metadata
import subprocess, sys, os, shutil, tempfile
from pathlib import Path

def pip_install(specifications, constraints=()):
    with tempfile.TemporaryDirectory(prefix='planar_dependencies_') as temporary:
        command=[sys.executable,'-m','pip','install','--disable-pip-version-check']
        if constraints:
            constraint_file=Path(temporary)/'constraints.txt'
            constraint_file.write_text('\n'.join(constraints)+'\n',encoding='utf-8')
            command+=['--constraint',str(constraint_file)]
        subprocess.check_call(command+list(specifications))
    importlib.invalidate_caches()
try:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
except ImportError:
    pip_install(['packaging>=23'])
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
if sys.version_info < (3,10):
    raise RuntimeError('Python 3.10+ is required by the preserved SB3 version.')
REQUIREMENTS={
    'torch':'>=2.8,<3',
    'numpy':'>=1.24,<3',
    'stable_baselines3':'==2.9.2',
    'gymnasium':'>=0.29.1,<2',
    'matplotlib':'>=3.7,<4',
    'cloudpickle':'>=3,<4',
    'tensorboard':'>=2.9.1,<3',
    'ipython':'>=7.34,<10',
}
def installed_version(name):
    try:return metadata.version(name)
    except metadata.PackageNotFoundError:return None
versions_before={name:installed_version(name) for name in REQUIREMENTS}
compatible={name:version for name,version in versions_before.items()
    if version is not None and Version(version) in SpecifierSet(REQUIREMENTS[name])}
constraints=[name+'=='+version for name,version in compatible.items()]
def probe_torch():
    program = "import json,torch; print(json.dumps(dict(version=torch.__version__,cuda_version=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)))"
    result = subprocess.run([sys.executable,'-c',program],capture_output=True,text=True,timeout=60)
    if result.returncode:
        return {'cuda_available':False,'cuda_version':None,'import_error':result.stderr[-2000:]}
    import json
    return json.loads(result.stdout.strip().splitlines()[-1])
TORCH_BEFORE = probe_torch() if versions_before['torch'] is not None else {'cuda_available':False,'cuda_version':None}
if 'torch' not in compatible:
    # Never explicitly install a CPU build over an existing CUDA build.
    # Use the same official CUDA wheel family when upgrading is unavoidable.
    command=[sys.executable,'-m','pip','install','--disable-pip-version-check','torch'+REQUIREMENTS['torch']]
    if TORCH_BEFORE.get('cuda_version'):
        family='cu'+TORCH_BEFORE['cuda_version'].replace('.','')
        command+=['--index-url','https://download.pytorch.org/whl/'+family]
    subprocess.check_call(command)
    importlib.invalidate_caches()
    constraints.append('torch=='+metadata.version('torch'))
needed=[name+spec for name,spec in REQUIREMENTS.items() if name not in compatible and name!='torch']
if needed:pip_install(needed,constraints)
versions={name:metadata.version(name) for name in REQUIREMENTS}
for name,spec in REQUIREMENTS.items():
    if Version(versions[name]) not in SpecifierSet(spec):raise RuntimeError('Incompatible library: '+name)
TORCH_AFTER = probe_torch()
if TORCH_BEFORE.get('cuda_available') and not TORCH_AFTER.get('cuda_available'):
    raise RuntimeError('CUDA was lost during dependency installation; do not continue with a replaced CPU build.')
if TORCH_BEFORE.get('cuda_version') and not TORCH_AFTER.get('cuda_version'):
    raise RuntimeError('The CUDA-enabled PyTorch build was replaced unexpectedly.')
print('PyTorch before dependency setup:',TORCH_BEFORE)
print('PyTorch after dependency setup:',TORCH_AFTER)
import numpy as np
import torch
# Verify ABI interoperability and CPU autograd, not just distribution metadata.
x=torch.tensor([.25,.5],device='cpu',requires_grad=True)
(x*x).sum().backward()
assert np.allclose(x.detach().numpy(),[.25,.5]) and torch.isfinite(x.grad).all()
assert Version(torch.__version__) in SpecifierSet(REQUIREMENTS['torch'])

def supports_h264(executable):
    try:
        result=subprocess.run([str(executable),'-hide_banner','-encoders'],capture_output=True,text=True,timeout=20)
        return result.returncode==0 and 'libx264' in result.stdout
    except (OSError,subprocess.SubprocessError):return False
FFMPEG_EXE=shutil.which('ffmpeg')
if not FFMPEG_EXE or not supports_h264(FFMPEG_EXE):
    if installed_version('imageio-ffmpeg') is None:
        pip_install(['imageio-ffmpeg>=0.6,<1'],constraints)
    import imageio_ffmpeg
    FFMPEG_EXE=imageio_ffmpeg.get_ffmpeg_exe()
if not supports_h264(FFMPEG_EXE):
    raise RuntimeError('No usable FFmpeg/libx264 encoder. Dependency installation requires network access.')
os.environ['PLANAR_FFMPEG_EXE']=str(FFMPEG_EXE)
os.environ.setdefault('MPLBACKEND','Agg')
sys.dont_write_bytecode=True
DEPENDENCY_REPORT={'python':sys.version,'versions_before':versions_before,'versions_used':versions,
    'reused':{name:version for name,version in compatible.items() if versions[name]==version},
    'installed_specs':needed,'ffmpeg':str(FFMPEG_EXE),'torch_numpy_cpu_autograd_test':True}
print(DEPENDENCY_REPORT)
