"""Import the pinned local v20 Python sources without a notebook runtime."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import tempfile

from common import HERE


@lru_cache
def load():
    with gzip.open(HERE / 'vendor' / 'v20_runtime.json.gz', 'rt') as stream:
        archive = json.load(stream)
    directory = tempfile.TemporaryDirectory(prefix='v21-runtime-')
    for name, source in archive['sources'].items():
        package = Path(directory.name).joinpath(*name.split('.'))
        module = package.with_suffix('.py')
        if any(key.startswith(name + '.') for key in archive['sources']):
            module = package / '__init__.py'
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(source)
    sys.path.insert(0, directory.name)
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    from single_pickplace.sensors import Sensors
    return directory, TwistConfig(**archive['config']), archive['region'], Sensors(), archive
