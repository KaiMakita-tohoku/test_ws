"""Fast regressions for rerunning updated notebook cells in one kernel."""
import importlib,inspect,json,sys,types,unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.notebook_loader import NotebookBundleLoader
from single_ppo_curriculum.build_notebook import DESTINATION
from transport_reuse.bundle import BundleLoader

class NotebookLoaderTests(unittest.TestCase):
    root='_curriculum_loader_test'

    def tearDown(self):
        for finder in list(sys.meta_path):
            if self.root in getattr(finder,'sources',{}):sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if name==self.root or name.startswith(self.root+'.'):sys.modules.pop(name)

    def sources(self,code):return {self.root:'',self.root+'.training':code}

    def test_updated_bundle_replaces_legacy_cached_function_and_finder(self):
        old=BundleLoader(self.sources('def train():return "old"'),{self.root}).install()
        previous=importlib.import_module(self.root+'.training')
        new=NotebookBundleLoader(self.sources('def train(show_progress=True):return show_progress'),{self.root}).install()
        current=importlib.import_module(self.root+'.training')
        self.assertIsNot(current,previous);self.assertIn('show_progress',inspect.signature(current.train).parameters)
        self.assertTrue(current.train(show_progress=True));self.assertNotIn(old,sys.meta_path)
        self.assertGreater(new.install_report['removed_modules'],0)

    def test_identical_rerun_preserves_modules_and_cached_resources(self):
        sources=self.sources('resource=object()\ndef train(show_progress=True):return show_progress')
        first=NotebookBundleLoader(sources,{self.root}).install()
        module=importlib.import_module(self.root+'.training');resource=module.resource
        repeated=NotebookBundleLoader(dict(sources),{self.root}).install()
        self.assertIs(repeated,first);self.assertTrue(repeated.install_report['reused'])
        self.assertIs(importlib.import_module(self.root+'.training').resource,resource)

    def test_deleted_modules_are_removed_on_update(self):
        sources=self.sources('value=1');sources[self.root+'.obsolete']='value=0'
        NotebookBundleLoader(sources,{self.root}).install()
        importlib.import_module(self.root+'.obsolete')
        NotebookBundleLoader(self.sources('value=2'),{self.root}).install()
        self.assertNotIn(self.root+'.obsolete',sys.modules)
        with self.assertRaises(ModuleNotFoundError):importlib.import_module(self.root+'.obsolete')

    def test_training_cell_stops_before_overwriting_existing_model_on_mismatch(self):
        notebook=json.loads(DESTINATION.read_text())
        code=next(''.join(c['source']) for c in notebook['cells'] if 'if RUN_TRAINING and not' in ''.join(c['source']))
        fake=types.ModuleType('single_pickplace.training');fake.train=lambda:None
        marker=object();namespace={'RUN_TRAINING':True,'MODEL':marker}
        with patch.dict(sys.modules,{'single_pickplace.training':fake}):
            with self.assertRaisesRegex(RuntimeError,'ARCHIVE'):exec(code,namespace)
        self.assertIs(namespace['MODEL'],marker)

if __name__=='__main__':unittest.main()
