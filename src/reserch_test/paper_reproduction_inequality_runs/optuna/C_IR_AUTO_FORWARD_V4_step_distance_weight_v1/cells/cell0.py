TASK_MODE = 'C_IR_AUTO_FORWARD_V4'
DEVICE = 'cuda:0'
TRAINING_PRESET = 'THROUGHPUT'
SEED = 42
TOTAL_TIMESTEPS = 3_000_000
RUN_CPU_VALIDATION = False
RUN_CUDA_VALIDATION = True
RUN_STANDARD_CUDA_SMOKE = False
RUN_LONG_CUDA_COMPARISON = False
RUN_CUDA_PROFILE = False
RUN_BENCHMARK = False
RUN_STANDARD_BENCHMARK = False
RUN_PRESET_BENCHMARK = False
RUN_TRAINING = False
RESUME_TRAINING = False
CHECKPOINT_PATH = None
RUN_EVALUATION = False
GENERATE_VIDEOS = False
EXPORT_RESULTS = True
MODE = 'C'

BACKEND = 'FULL_GRAPH'
RUN_SHORT_BENCHMARK = False
RUN_DETAILED_PROFILE = False

# BACKEND: AUTO, EAGER, COMPILE, CUDA_GRAPH, FUSED, COMPILE_GRAPH, FULL_GRAPH

# Enable larger candidates separately when GPU memory allows.
BENCHMARK_LARGE_PRESETS = False
FULL_ROLLOUT_FINALISTS = 3

RUN_STATISTICS_VALIDATION = True
RUN_STANDARD_STATISTICS_VALIDATION = True

ARM_REPLAY_PATH = None  # v3.4 arm fixture replay is skipped in this series (other task mode)

# IR break-beam sensor: distance of the beam behind the fingertips (m), 0 < d <= 0.07.
# The fingers start closing when the object cuts the beam. 0.045: a square 0.04 m object
# entering straight is wholly between the fingers when the beam breaks.
IR_BEAM_FROM_TIP = 0.045

# v4: weight of the per-step pre-grasp penalty -w*|gripper-object distance|, added to the
# potential difference of v3. 0 reproduces v3; v2 used 1 without the potential.
STEP_DISTANCE_WEIGHT = 0.03

RUN_TRAINING = True
RUN_EVALUATION = False
EXPORT_RESULTS = False
