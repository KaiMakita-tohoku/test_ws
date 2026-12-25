# Comparison (1024 episodes per cell, evaluation seed 50000)

| method | S0_stop | S1_init_vel | S2_pass | S3_edge | S4_depart | stage2d_no_table | stage4_full | stage4_unseen_size | stage4_unseen_height | stage4_edge_depth |
|---|---|---|---|---|---|---|---|---|---|---|
| N0_min_jerk | 0.939 / 0.000 / 0.061 | 0.915 / 0.002 / 0.085 | 0.899 / 0.265 / 0.101 | 0.998 / 0.162 / 0.002 | 0.934 / 0.283 / 0.066 | 0.999 / 0.000 / 0.000 | 0.895 / 0.213 / 0.105 | 0.894 / 0.223 / 0.106 | 0.894 / 0.213 / 0.105 | 0.895 / 0.237 / 0.105 |
| N1_online_min_jerk | 0.939 / 0.000 / 0.061 | 0.916 / 0.002 / 0.084 | 0.683 / 0.215 / 0.101 | 0.868 / 0.150 / 0.001 | 0.729 / 0.248 / 0.062 | 0.821 / 0.000 / 0.000 | 0.739 / 0.188 / 0.101 | 0.742 / 0.202 / 0.101 | 0.738 / 0.188 / 0.101 | 0.739 / 0.218 / 0.101 |
| B3_reference_only | 0.939 / 0.000 / 0.061 | 0.915 / 0.002 / 0.085 | 0.052 / 0.255 / 0.101 | 0.509 / 0.168 / 0.002 | 0.060 / 0.284 / 0.063 | 0.353 / 0.000 / 0.000 | 0.277 / 0.205 / 0.105 | 0.279 / 0.219 / 0.105 | 0.277 / 0.205 / 0.105 | 0.277 / 0.231 / 0.105 |

cells: success / excess-episode rate / table collision

## stage4_full details

| method | success_rate | table_collision_rate | out_of_bounds_rate | timeout_rate | time_success | pos_error | yaw_error | terminal_speed_error_pass | pass_dir_error_success | depart_max_excess | path | max_tcp_depth | max_depth | max_excess | excess_time | excess_integral | excess_episode_rate | jerk_rms_lin | jerk_max_lin | jerk_rms_yaw | jerk_max_yaw | jerk_sq_integral | v_max | a_max | curvature_mean | curvature_max | curvature_change | overlap_pos | overlap_yaw | overlap_vel | overlap_acc | jerk_jump | lam_mean | correction_rate | fallback_rate | raw_violation_rate | violation_rate | pred_max_excess | pred_interference_rate | pred_jerk | start_ok_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N0_min_jerk | 0.895 | 0.105 | 0.000 | 0.000 | 3.391 | 0.128 | 0.051 | 0.008 | 0.059 | 0.000 | 0.923 | 0.124 | 0.161 | 0.012 | 0.195 | 0.010 | 0.213 | 0.913 | 2.301 | 1.273 | 3.484 | 0.147 | 0.463 | 0.587 | 5.181 | 52.212 | 0.793 | 0.000 | 0.000 | 0.000 | 0.000 | 0.059 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.015 | 0.105 | 0.039 | 1.000 |
| N1_online_min_jerk | 0.739 | 0.101 | 0.001 | 0.159 | 3.257 | 0.063 | 0.051 | 0.020 | 0.094 | 0.000 | 1.020 | 0.120 | 0.157 | 0.008 | 0.552 | 0.014 | 0.188 | 1.600 | 3.819 | 1.291 | 3.632 | 0.832 | 0.477 | 0.783 | 5.679 | 65.399 | 1.013 | 0.004 | 0.002 | 0.012 | 0.040 | 0.511 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.012 | 0.104 | 0.079 | 1.000 |
| B3_reference_only | 0.277 | 0.105 | 0.001 | 0.616 | 2.719 | 0.070 | 0.053 | 0.001 | 0.029 | 0.000 | 1.084 | 0.120 | 0.157 | 0.009 | 1.379 | 0.027 | 0.205 | 1.347 | 3.684 | 0.933 | 3.732 | 1.245 | 0.460 | 0.684 | 3.730 | 48.823 | 0.529 | 0.008 | 0.003 | 0.025 | 0.076 | 0.822 | 0.997 | 0.004 | 0.003 | 0.001 | 0.003 | 0.013 | 0.112 | 0.045 | 1.000 |
