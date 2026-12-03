"""Height-only geometry checks; no policy learning."""
import copy
import json
import unittest
import tempfile
from pathlib import Path
import numpy as np
from reserch_test.rl.configs import load_config
from reserch_test.rl.whole_body.object_geometry import resolve_object_geometry
from reserch_test.rl.whole_body.taller_object_diagnostics import obb_distance
from reserch_test.rl.whole_body.grasp import box_corners


class TallerObjectTests(unittest.TestCase):
    def test_profile_bottom_and_single_source(self):
        data=json.loads((Path(__file__).parent/'rl/experiments/joint_stage1.json').read_text())
        before=copy.deepcopy(data);data['object_geometry']={'size_m':[.04,.04,.09],'placement':'bottom_on_table'}
        resolved=resolve_object_geometry(data)
        self.assertEqual(data['scene'],before['scene'])
        self.assertEqual(resolved['environment']['object_size'],[.04,.04,.09])
        self.assertEqual(resolved['scene']['object']['size'],[.04,.04])
        self.assertAlmostEqual(resolved['scene']['object']['z'],.795)
        corners=box_corners(np.array([0,0,.795]),np.eye(3),[.04,.04,.09])
        self.assertAlmostEqual(corners[:,2].min(),.75);self.assertAlmostEqual(corners[:,2].max(),.84)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'profile.json';path.write_text(json.dumps(data))
            cfg,_,loaded=load_config(path)
            np.testing.assert_allclose(cfg.object_size,[.04,.04,.09])
            self.assertAlmostEqual(loaded['scene']['object']['z'],.795)

    def test_existing_grasp_constraints_incompatible(self):
        c,_,_=load_config(Path(__file__).parent/'rl/experiments/stage1_curriculum_A.json')
        minimum_extent=.09*np.cos(c.grasp_angle_tolerance)
        self.assertGreater(minimum_extent,c.grasp_height)
        self.assertLess((c.grasp_height-minimum_extent)/2,c.curriculum_margin_lower[2])

    def test_box_distance(self):
        z=np.zeros(3);r=np.eye(3);s=np.ones(3)
        self.assertAlmostEqual(obb_distance(z,r,s,np.array([2.,0,0]),r,s),1.)
        self.assertAlmostEqual(obb_distance(z,r,s,np.array([2.,2,0]),r,s),np.sqrt(2))
        self.assertEqual(obb_distance(z,r,s,z,r,s),0.)


if __name__=='__main__':unittest.main()
