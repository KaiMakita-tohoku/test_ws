from dataclasses import replace
import unittest
from test_sensors import ARCHIVE

from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward
from single_pickplace.workflow import require_matching_validation


class ComparisonValidationTests(unittest.TestCase):
    def setUp(self):
        self.config=TwistConfig(**ARCHIVE['config'])
        self.region=ARCHIVE['region']
        self.rewards=[Reward(variant=mode) for mode in ('R0','R1','R2')]
        self.report=ARCHIVE['default_validation']

    def test_default_embedded_report_matches_all_variants(self):
        require_matching_validation(self.report,self.config,self.region,self.rewards,Sensors())

    def test_same_cell_validation_accepts_dataclass_tuples(self):
        from dataclasses import asdict
        report={reward.variant:dict(self.report[reward.variant], reward=asdict(reward), sensors=asdict(Sensors()))
                for reward in self.rewards}
        require_matching_validation(report,self.config,self.region,self.rewards,Sensors())

    def test_changed_configuration_requires_revalidation(self):
        for config,rewards,sensors,reason in (
            (replace(self.config,gamma=.98),self.rewards,Sensors(),'環境設定'),
            (self.config,[replace(self.rewards[0],radius=.2)],Sensors(),'報酬設定'),
            (self.config,self.rewards,Sensors(ir_mode='single'),'センサ設定'),
        ):
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):
                require_matching_validation(self.report,config,self.region,rewards,sensors)

    def test_missing_report_explains_next_step(self):
        with self.assertRaisesRegex(ValueError,'RUN_REWARD_VALIDATION=True'):
            require_matching_validation({},self.config,self.region,self.rewards,Sensors())
