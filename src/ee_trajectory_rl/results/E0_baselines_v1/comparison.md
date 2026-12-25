# Comparison (1024 episodes per cell, evaluation seed 50000)

| method | stage1 | stage2 | stage3 | stage4 | stage4_unseen_size | stage4_unseen_height | stage4_edge_depth |
|---|---|---|---|---|---|---|---|
| N0_min_jerk | 1.000 / 0.000 / 0.000 | 0.994 / 0.000 / 0.000 | 0.866 / 0.000 / 0.134 | 0.868 / 0.000 / 0.132 | 0.865 / 0.000 / 0.135 | 0.866 / 0.000 / 0.132 | 0.868 / 0.001 / 0.132 |
| N1_online_min_jerk | 1.000 / 0.000 / 0.000 | 0.936 / 0.000 / 0.000 | 0.872 / 0.000 / 0.128 | 0.876 / 0.000 / 0.123 | 0.871 / 0.000 / 0.128 | 0.873 / 0.000 / 0.123 | 0.876 / 0.000 / 0.123 |

cells: success / excess-episode rate / table collision

## stage4 details

| method | success_rate | table_collision_rate | out_of_bounds_rate | timeout_rate | time_success | pos_error | yaw_error | terminal_speed_error | path | max_tcp_depth | max_depth | max_excess | excess_time | excess_integral | excess_episode_rate | jerk_rms_lin | jerk_max_lin | jerk_rms_yaw | jerk_max_yaw | jerk_sq_integral | v_max | a_max | curvature_mean | curvature_max | curvature_change | overlap_pos | overlap_yaw | overlap_vel | overlap_acc | jerk_jump | lam_mean | correction_rate | fallback_rate | raw_violation_rate | violation_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N0_min_jerk | 0.868 | 0.132 | 0.000 | 0.000 | 3.164 | 0.043 | 0.056 | 0.093 | 0.882 | 0.092 | 0.127 | 0.000 | 0.000 | 0.000 | 0.000 | 0.766 | 1.827 | 1.336 | 3.342 | 0.112 | 0.471 | 0.520 | 4.915 | 43.085 | 0.682 | 0.000 | 0.000 | 0.000 | 0.000 | 0.035 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| N1_online_min_jerk | 0.876 | 0.123 | 0.001 | 0.000 | 2.950 | 0.042 | 0.053 | 0.095 | 0.885 | 0.094 | 0.129 | 0.000 | 0.000 | 0.000 | 0.000 | 0.945 | 2.271 | 1.524 | 3.627 | 0.149 | 0.488 | 0.696 | 5.115 | 43.134 | 0.712 | 0.002 | 0.003 | 0.006 | 0.019 | 0.215 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
