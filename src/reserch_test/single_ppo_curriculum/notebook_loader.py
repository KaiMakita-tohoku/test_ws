"""Version-aware notebook loader; old notebook objects remain untouched."""
import hashlib
import sys
from transport_reuse.bundle import BundleLoader

class NotebookBundleLoader(BundleLoader):
    bundle_loader_protocol=1

    def exec_module(self,module):
        super().exec_module(module)
        module.__bundle_source_sha256__=hashlib.sha256(self.sources[module.__name__].encode()).hexdigest()

    def install(self):
        roots={name for name in self.packages if '.' not in name}
        managed=lambda name:any(name==root or name.startswith(root+'.') for root in roots)
        loaded={name:module for name,module in sys.modules.items() if managed(name)}
        finders=[finder for finder in sys.meta_path
            if isinstance(getattr(finder,'sources',None),dict)
            and any(root in finder.sources for root in roots)]
        modules_match=all(name in self.sources and
            getattr(module,'__bundle_source_sha256__',None)==hashlib.sha256(self.sources[name].encode()).hexdigest()
            for name,module in loaded.items())
        if modules_match:
            for finder in finders:
                if getattr(finder,'bundle_loader_protocol',None)==1 and finder.sources==self.sources and finder.packages==self.packages:
                    finder.install_report={'reused':True,'removed_modules':0}
                    return finder
        # Installing a finder alone does not refresh sys.modules. Evict only
        # this notebook's namespace, including modules removed by a new version.
        for finder in finders:sys.meta_path.remove(finder)
        for name in loaded:sys.modules.pop(name,None)
        sys.meta_path.insert(0,self)
        self.install_report={'reused':False,'removed_modules':len(loaded)}
        return self
