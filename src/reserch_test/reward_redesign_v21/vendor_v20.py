"""Regenerate the frozen local runtime bundle from the existing v20 artifact."""
import ast
import gzip
import json
from common import HERE, digest, write

name = 'planar_grasp_colab_single_ppo_reward_redesign_v20.ipynb'
path = HERE.parent / name
book = json.loads(path.read_text())
block = ast.parse(''.join(book['cells'][1]['source']))
bundle = json.loads(ast.literal_eval(block.body[1].value.args[0]))
output = HERE / 'vendor' / 'v20_runtime.json.gz'
output.write_bytes(gzip.compress(json.dumps(bundle).encode(),mtime=0))
write(output.parent / 'provenance.json',dict(source=name,source_sha256=digest(path),
      runtime_sha256=digest(output),modules=len(bundle['sources'])))
