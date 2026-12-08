"""Build a standalone Colab notebook from the v12 runtime and the extension."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'reward_redesign_v12/tools/build_notebook.py'
DESTINATION = HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v12_d_extension.ipynb'


def build():
    archive, bootstrap = runpy.run_path(str(SOURCE))['bundle']()
    archive['sources']['single_pickplace.extension'] = (HERE/'extension.py').read_text()
    for module, source in archive['sources'].items():
        compile(source,module,'exec')
    loader = (
        "import json\nARCHIVE=json.loads("+repr(json.dumps(archive))+")\n"
        "_loader={}\nexec(ARCHIVE['loader'],_loader)\n"
        "_loader['NotebookBundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()\n"
    )
    sources = (bootstrap,loader,(HERE/'cell.py').read_text())
    cells = []
    for index, source in enumerate(sources):
        compile(source, f'cell {index}', 'exec')
        cells.append(dict(cell_type='code', id=f'v12-d-{index}', metadata={}, outputs=[],
                          execution_count=None, source=source.splitlines(True)))
    DESTINATION.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,
        metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}}),
        ensure_ascii=False))


if __name__=='__main__':
    build()
