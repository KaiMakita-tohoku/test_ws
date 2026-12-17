"""Source edits shared by the build script and the tests.

Each edit replaces exactly one occurrence. The replacement constants have the same
values, dtype and device as before; only the per-step host-to-device copy is gone.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = (HERE / 'graph_runtime.py').read_text()

# cell index -> [(old, new)]
CONSTANT_EDITS = {
    4: [
        # Tuple indices are copied to the device on every use; keep one device index tensor.
        ("        self.indices=(0,1,3)\n",
         "        self.indices=(0,1,3)\n        self.index_tensor=torch.tensor(self.indices,device=initial.device)\n"),
        ("        v=self.velocity[:,self.indices]", "        v=self.velocity[:,self.index_tensor]"),
        ("        obs=(tool[:,:2],rel,body,self.arm.q,self.arm.velocity[:,self.arm.indices],",
         "        obs=(tool[:,:2],rel,body,self.arm.q,self.arm.velocity[:,self.arm.index_tensor],"),
        ("        qd=self.arm.velocity[:,self.arm.indices]", "        qd=self.arm.velocity[:,self.arm.index_tensor]"),
        ("*self.arm.velocity[:,self.arm.indices].square().sum(-1)",
         "*self.arm.velocity[:,self.arm.index_tensor].square().sum(-1)"),
        # FingerSweep tick scan: the per-tick boolean recurrence becomes one table lookup.
        # The table is generated from the original expressions over all 512 input combinations.
        ("        self.resolution=c.sweep_resolution\n",
         "        self.resolution=c.sweep_resolution\n"
         "        self.scan_table=sweep_scan_table(template.device)\n"),
        ("        failed=torch.zeros_like(active)\n        tip=half.new_full(half.shape,self.tip)",
         "        state=entry.long()+2*departing.long()\n        tip=half.new_full(half.shape,self.tip)"),
        ("""            for j in range(len(ticks)):
                live=active&near&~overflow&~failed&(ticks[j]<=count)
                invalid=live&~entry&departing&~front[:,j]&reentry[:,j]
                departing_update=live&~entry&departing&~front[:,j]&~reentry[:,j]
                working=live&~entry&(~departing|front[:,j])
                hit=working&crossing[:,j]
                failed|=invalid|hit
                leaving=live&entry&~inside[:,j]
                departing=(departing&~(working|departing_update&~touching[:,j]))|leaving
                entry=(entry&~leaving)|(working&front[:,j]&~hit)
        departing=departing&(~active|near)""",
         """            inputs=(8*((active&near&~overflow)[:,None]&(ticks<=count[:,None])).long()+16*front.long()
                    +32*reentry.long()+64*crossing.long()+128*inside.long()+256*touching.long())
            for j in range(len(ticks)):
                state=self.scan_table[state+inputs[:,j]]
        entry,departing,failed=(state&1)!=0,(state&2)!=0,(state&4)!=0
        departing=departing&(~active|near)"""),
        ("    signs=centre.new_tensor(((-1,-1),(1,-1),(1,1),(-1,1)))",
         "    signs=const(centre,((-1,-1),(1,-1),(1,1),(-1,1)))"),
        ("*low.new_tensor(((0,0),(1,0),(1,1),(0,1)))",
         "*const(low,((0,0),(1,0),(1,1),(0,1)))"),
        ("        sensor=boxes(self.tensor((-c.detector_length/2,-c.opening/2)),\n"
         "                     self.tensor((c.detector_length/2,c.opening/2)))",
         "        sensor=boxes(const(self.opening,(-c.detector_length/2,-c.opening/2)),\n"
         "                     const(self.opening,(c.detector_length/2,c.opening/2)))"),
        ("        origin=ee-rotate(yaw,ee.new_tensor((c.camera_offset,0.)))",
         "        origin=ee-rotate(yaw,const(ee,(c.camera_offset,0.)))"),
        ("        lo=obj.new_tensor((c.camera_near,-lim))\n        hi=obj.new_tensor((c.camera_max_depth,lim))",
         "        lo=const(obj,(c.camera_near,-lim))\n        hi=const(obj,(c.camera_max_depth,lim))"),
    ],
}


# cell 5: route the training adapter, PPO update and evaluation through the graphs.
EXECUTION_EDITS = {
    5: [
        ("        obs,reward,term,trunc,final,extras=self.env.step(action,record_fault=True)\n",
         "        obs,reward,term,trunc,final,extras=self.graph_step(action)\n"),
        ("    def diagnostics(self):\n",
         """    def graph_step(self,action):
        if use_graph(self.env.device):
            if getattr(self,'_graph',None) is None:
                self._graph=GraphStep(self.env,record_fault=True)
            return self._graph.step(action)
        return self.env.step(action,record_fault=True)

    def diagnostics(self):
"""),
        ("class LoggedTrainer(Trainer):\n    def update(self, storage, advantage, returns):\n        cfg=self.config\n",
         """class LoggedTrainer(Trainer):
    def update(self, storage, advantage, returns):
        if use_graph(self.device):
            if getattr(self,'_graph_update',None) is None:
                self._graph_update=GraphUpdate(self,storage['obs'].shape[0]*storage['obs'].shape[1],loss)
            return self._graph_update.update(storage,advantage,returns)
        return self.eager_update(storage,advantage,returns)

    def eager_update(self, storage, advantage, returns):
        cfg=self.config
"""),
        ("    env.curriculum.fill_(1.)\n    records=[]\n",
         "    env.curriculum.fill_(1.)\n    stepper=GraphStep(env) if use_graph(env.device) else env\n    records=[]\n"),
        ("                obs,_,term,trunc,_,info=env.step(action)\n",
         "                obs,_,term,trunc,_,info=stepper.step(action)\n"),
    ],
}


def replace_once(text, old, new, where=''):
    count = text.count(old)
    if count != 1:
        raise ValueError(f'{where}: expected one occurrence, found {count}: {old[:70]!r}')
    return text.replace(old, new)


def patched_sources(cells):
    """cells: list of source strings. Returns a new list with the runtime and constant edits."""
    out = list(cells)
    for index, edits in CONSTANT_EDITS.items():
        text = out[index]
        for old, new in edits:
            text = replace_once(text, old, new, f'cell {index}')
        out[index] = RUNTIME + '\n\n' + text
    for index, edits in EXECUTION_EDITS.items():
        for old, new in edits:
            out[index] = replace_once(out[index], old, new, f'cell {index}')
    return out
