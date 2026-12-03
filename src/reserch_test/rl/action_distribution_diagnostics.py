"""Compatibility entry; canonical implementation is in archive/task1_d."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
_name = 'reserch_test.rl.action_distribution_diagnostics'
_path = Path(__file__).resolve().parents[1] / 'archive' / 'task1_d' / 'rl' / 'action_distribution_diagnostics.py'
_spec = spec_from_file_location(_name, _path)
_impl = module_from_spec(_spec)
sys.modules[_name] = _impl
_spec.loader.exec_module(_impl)
if __name__ == '__main__':
    _impl.main()
