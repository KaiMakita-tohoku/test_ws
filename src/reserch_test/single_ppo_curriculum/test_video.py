"""Small video replay/encoding tests; never trains or bulk-evaluates."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import json,sys,tempfile,unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit,DESTINATION
from transport_reuse.bundle import BundleLoader

class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        s,p,g,t=prepare();cls.loader=BundleLoader(s,p).install()
        from single_pickplace import video,training
        from single_pickplace.env import MixedTaskEnv,Phase
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        cls.v=video;cls.t=training
        cls.config=replace(TwistConfig(**audit(g,t)['default_config']),duration=.2,batch_size=2,n_epochs=1)
        env=MixedTaskEnv(cls.config,1,'cpu',Phase('test',(1.,0.,0.)),())
        try:cls.model=training.make_model(env,cls.config,rollout_steps=2)
        finally:env.close()

    @classmethod
    def tearDownClass(cls):cls.loader.uninstall();torch.set_num_threads(cls.threads)

    def test_recording_preserves_weights_optimizer_rng_and_mode(self):
        before=self.t.model_hash(self.model);optimizer=self.t.optimizer_steps(self.model)
        self.model.policy.set_training_mode(True);rng=self.t.rng_snapshot()
        with patch.object(self.model,'learn',side_effect=AssertionError('No training during video')):
            trace,result=self.v.record_episode(self.model,self.config,seed=30000)
        self.assertTrue(self.model.policy.training)
        self.assertEqual(before,self.t.model_hash(self.model));self.assertEqual(optimizer,self.t.optimizer_steps(self.model))
        self.assertTrue(torch.equal(rng[2],torch.get_rng_state()))
        self.assertEqual(len(trace),3);self.assertAlmostEqual(trace[0]['t'],0.)
        self.assertAlmostEqual(trace[-1]['t'],.2)
        self.assertFalse(result['recording_capped']);self.assertEqual(result['actual_terminal_reason'],'timeout')
        self.assertEqual(result['video_replay_robots'],1);self.assertFalse(result['training_parallelism_changed'])
        self.assertTrue(np.isfinite(np.array(trace[-1]['arm_points'])).all())
        self.assertEqual(len(trace[-1]['object_pose_world']),3)

    def test_recording_cap_is_not_reported_as_environment_failure(self):
        trace,result=self.v.record_episode(self.model,self.config,seed=30000,max_seconds=.1)
        self.assertTrue(result['recording_capped']);self.assertIsNone(result['actual_terminal_reason'])
        self.assertEqual(result['display_end_reason'],'recording_limit')
        self.assertEqual(trace[-1]['reason'],'running');self.assertEqual(result['evaluation_info']['reason'],'running')

    def test_mp4_encodes_decodes_and_refuses_overwrite(self):
        trace,result=self.v.record_episode(self.model,self.config,seed=30001)
        with tempfile.TemporaryDirectory() as directory:
            path,report=self.v.export_video(trace,result,Path(directory)/'episode',fps=2,speed=2.,dpi=50)
            self.assertGreater(path.stat().st_size,0);self.assertTrue(report['decoded_frames_verified'])
            self.assertTrue((path.parent/'final_frame.png').is_file())
            self.assertEqual(json.loads((path.parent/'episode.json').read_text())['actual_terminal_reason'],'timeout')
            with self.assertRaises(FileExistsError):self.v.export_video(trace,result,path.parent)

    def test_saved_single_policy_loads_with_matching_protocol(self):
        from single_pickplace.state import dump
        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'single_ppo.zip';self.model.save(path)
            dump(Path(directory)/'protocol.json',{'config':asdict(self.config)})
            before=torch.get_rng_state().clone()
            model,config=self.v.load_video_model(path)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertEqual(self.t.model_hash(model),self.t.model_hash(self.model))
            self.assertEqual(config.gamma,self.model.gamma)
            self.assertEqual(model.observation_space.shape,(97,))

    def test_video_is_opt_in_and_render_source_is_bundled(self):
        nb=json.loads(DESTINATION.read_text());code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        self.assertIn('RUN_VIDEO=False',code);self.assertIn('VIDEO_MODEL_PATH=None',code)
        self.assertIn('single_pickplace.rl.planar_grasp.view',code)
        self.assertIn('display(Video(str(video_file),embed=True))',code)

if __name__=='__main__':unittest.main()
