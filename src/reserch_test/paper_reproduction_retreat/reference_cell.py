# Executed after the original environment and adapter are embedded in the notebook.
from retreat_task import RetreatConfig, clearance_to_table, transition


class RetreatPhysics(PlanarGraspEnv):
    def reset(self, **kwargs):
        self.grasp_base = None
        self.retreat_clearance = None
        return super().reset(**kwargs)

    def log(self, rewards):
        # This hook executes after the original substep safety checks.
        if self.grasp_base is None and self.picked_up and self.reason in ('running','timeout'):
            self.grasp_base = self.drive.base_pose.copy()
        if self.grasp_base is not None and self.gripper.geometric_grasp:
            parts = list(self.robot.collision_footprints().values())
            self.retreat_clearance = min(
                float(clearance_to_table(torch.tensor(poly[None],dtype=torch.float64),
                                        torch.tensor(self.scene.table.polygon(),dtype=torch.float64)))
                for poly in parts
            )
            if (self.reason in ('running','timeout')
                    and np.linalg.norm(self.drive.base_pose[:2]-self.grasp_base[:2]) >= self.retreat_config.distance
                    and self.retreat_clearance >= self.retreat_config.clearance):
                self.reason = 'retreat_success'
        super().log(rewards)


class RetreatReference(PaperEnv):
    def __init__(self, config, retreat, record=False):
        super().__init__('C',config,record)
        self.retreat = retreat
        self.observation_space = spaces.Box(-np.inf,np.inf,(16,),np.float32)

    def make_physics(self,c):
        env = RetreatPhysics(c,record=self.record)
        env.retreat_config = self.retreat
        return env

    def obs(self):
        # Original observation shape check in PaperEnv.obs uses ORIGINAL_OBSERVATION_SIZE.
        original = super().obs()
        if self.e.grasp_base is None:
            return np.r_[original,np.zeros(3,dtype=np.float32)]
        b = self.e.drive.base_pose
        relative = rotation(b[2]).T @ (self.e.grasp_base[:2]-b[:2])
        return np.r_[original,1.,relative].astype(np.float32)

    def reset(self, **kwargs):
        self.phi_prev = 0.
        return super().reset(**kwargs)

    def step(self, action):
        was_in_retreat = self.e.grasp_base is not None
        obs, reward, terminated, truncated, info = super().step(action)
        physical_reason = self.e.reason
        unsafe = physical_reason in ('body_collision','finger_penetration','out_of_bounds')
        terms = info['reward_terms']
        if unsafe and not was_in_retreat:
            terms['grasp'] = 0.
        if self.e.grasp_base is not None:
            t = lambda x: torch.as_tensor(x,dtype=torch.float64)
            b = lambda x: torch.as_tensor(x,dtype=torch.bool)
            if was_in_retreat:
                terms['distance'] = 0.
            displacement, success, terminated, truncated, shaping, bonus, phi = transition(
                t(self.e.drive.base_pose[:2]),t(self.e.grasp_base[:2]),t(self.e.retreat_clearance),
                b(self.e.gripper.geometric_grasp),b(True),b(unsafe),b(physical_reason=='timeout'),
                t(self.phi_prev),self.retreat)
            terms.update(retreat_progress=float(shaping),retreat_success=float(bonus))
            self.phi_prev = float(phi)
            info.update(success=bool(success), phase=1, retreat_distance_m=float(displacement),
                        retreat_clearance_m=self.e.retreat_clearance,
                        grasp_base_pose=self.e.grasp_base.copy())
            info['reason'] = (physical_reason if unsafe else 'retreat_success' if success
                              else 'hold_lost' if terminated else 'timeout' if truncated else 'running')
        else:
            info['success'] = False
        self.e.done = bool(terminated or truncated)
        revised = float(sum(terms.values()))
        self.ret += revised - reward
        return obs,revised,bool(terminated),bool(truncated),info


def make_reference(task_mode=None, *, record=False):
    mode = TASK_MODE if task_mode is None else task_mode
    if mode=='C_ORIGINAL':
        return make_env(record=record)
    if mode=='C_RETREAT':
        return RetreatReference(cfg,RetreatConfig(
            RETREAT_DISTANCE,RETREAT_CLEARANCE,W_RETREAT,R_RETREAT_SUCCESS),record)
    raise ValueError(f'Unknown TASK_MODE: {mode}')
