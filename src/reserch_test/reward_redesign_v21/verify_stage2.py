"""CPU integration checks for Stage 2 queue and rollout receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from common import BASE, CONFIG, read
from learning import DEFAULT_SCORE, run
from stage2 import INITIAL_NAME, INITIAL_POINTS, prepare, run_stage2


if __name__=='__main__':
    torch.set_num_threads(1)
    seed_settings=read(CONFIG/'default.json')|dict(eval_points=INITIAL_POINTS,score_spec=DEFAULT_SCORE)
    space=read(CONFIG/'search_space_weights.json')
    with TemporaryDirectory(prefix='v21-stage2-check-') as tmp:
        root=Path(tmp)
        database=f'sqlite:///{root/"study.db"}'
        study=prepare(root,database,INITIAL_NAME,space,seed_settings)
        assert type(study.pruner).__name__=='NopPruner'
        assert [t.user_attrs['initial_label'] for t in study.trials]==[f'W{i}' for i in range(8)]
        assert len(prepare(root,database,INITIAL_NAME,space,seed_settings).trials)==8
        assert all(t.state.name=='WAITING' for t in study.trials)
        try:
            run_stage2(root,database,INITIAL_NAME,space,seed_settings,'cpu','initial',16,1)
        except RuntimeError as err:
            assert 'CUDA' in str(err)
        else:
            raise AssertionError('GPU gate accepted CPU')
        from unittest.mock import patch
        with patch('notebook_workflow.gpu_device',return_value='cuda:0'):
            try:
                run_stage2(root,database,INITIAL_NAME,space,seed_settings,'cuda:0','additional',16,1)
            except RuntimeError as err:
                assert 'Initial conditions still missing' in str(err)
            else:
                raise AssertionError('Additional stage accepted an incomplete queue')
        folder=root/'case'
        smoke=seed_settings|dict(smoke=True,envs=8,rollout=8,budget=128,evaluation_every=128,
            checkpoint_every=64,log_rollouts=True,eval_points=[0,128],stage2_seeds=[31000])
        run(folder,BASE,smoke,'cpu',42)
        assert (folder/'checkpoint_0.zip').is_file() and (folder/'evaluation_0.json').is_file()
        files=sorted((folder/'rollouts').glob('*.npz'))
        assert len(files)==2
        for path in files:
            with np.load(path,allow_pickle=False) as arrays:
                assert arrays['observations'].shape==(8,8,147) and arrays['values'].size==64
                assert arrays['reward_components'].shape[:2]==(8,8)
                assert arrays['episode_starts'].shape==(8,8)
                assert arrays['minibatch_indices'].size==192 and len(arrays['minibatch_offsets'])==4
                assert np.isfinite(arrays['minibatch_advantage']).all()
                np.testing.assert_allclose(arrays['reward_components'].sum(-1),arrays['raw_reward'],atol=1e-6)
                assert arrays['terminal_coords'].shape==(16,2)
        print('Fixed queue, no initial pruning, CPU rejection, two full rollout logs and zero-step evaluation verified')
