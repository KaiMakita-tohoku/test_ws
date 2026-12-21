ARM_MODEL_DATA={'urdf_path': '../../../src/urdf_zentai/urdf/zentai3.urdf', 'urdf_sha256': 'e2d2df3163556fd3877320794110eab80edb6b29717262cf5abf1db8cba99109', 'runtime_chain': [{'name': 'Chasis', 'type': 'fixed', 'parent': 'base_link', 'child': 'Chasis_Link', 'q_index': None, 'origin_matrix': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.345999999999996], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.345999999999996, 'axis_raw': [0.0, 0.0, 0.0], 'axis_unit': None}, {'name': 'Arm_Base', 'type': 'fixed', 'parent': 'Chasis_Link', 'child': 'Arm_Base_Link', 'q_index': None, 'origin_matrix': [[0.9999996378519349, -0.000851055814263009, 0.0, -0.220399429650029], [0.000851055814263009, 0.9999996378519349, 0.0, -0.000178891925750108], [0.0, 0.0, 1.0, 0.169999999999995], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.27834500281553015, 'axis_raw': [0.0, 0.0, 0.0], 'axis_unit': None}, {'name': 'Shoulder_Revolve', 'type': 'continuous', 'parent': 'Arm_Base_Link', 'child': 'Shoulder_Revolve_Link', 'q_index': 0, 'origin_matrix': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.00799999999999979], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.00799999999999979, 'axis_raw': [0.0, 0.0, -1.0], 'axis_unit': [0.0, 0.0, -1.0]}, {'name': 'Shoulder_Bend', 'type': 'continuous', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Bend_Link', 'q_index': 1, 'origin_matrix': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.143999999999999], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.143999999999999, 'axis_raw': [0.0, 1.0, 0.0], 'axis_unit': [0.0, 1.0, 0.0]}, {'name': 'Elbow_Bend', 'type': 'continuous', 'parent': 'Shoulder_Bend_Link', 'child': 'Elbow_Bend_Link', 'q_index': 2, 'origin_matrix': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.350000000000001], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.350000000000001, 'axis_raw': [0.0, -1.0, 0.0], 'axis_unit': [0.0, -1.0, 0.0]}, {'name': 'Elbow_Twist', 'type': 'continuous', 'parent': 'Elbow_Bend_Link', 'child': 'Elbow_Twist_Link', 'q_index': 3, 'origin_matrix': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0610000000000002], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.0610000000000002, 'axis_raw': [0.0, 0.0, -0.999999999999815], 'axis_unit': [0.0, 0.0, -1.0]}, {'name': 'Wrist_Twist', 'type': 'continuous', 'parent': 'Elbow_Twist_Link', 'child': 'Wrist_Twist_Link', 'q_index': 4, 'origin_matrix': [[-1.7224567012801323e-08, -2.689861650976389e-07, 0.9999999999999637, 0.0500000022570176], [0.8660251201009624, -0.5000004913538577, -1.1957630700026535e-07, 0.0], [0.5000004913538717, 0.866025120100929, 2.4156106790393816e-07, 0.0649999959609209], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.08200609550894067, 'axis_raw': [0.0, 0.0, 0.999999999999594], 'axis_unit': [0.0, 0.0, 1.0]}, {'name': 'Gripper_Base', 'type': 'fixed', 'parent': 'Wrist_Twist_Link', 'child': 'Gripper_Base_Link', 'q_index': None, 'origin_matrix': [[-6.298542360349443e-09, 0.8660252099894556, 0.5000003356626066, 0.0], [-4.839601118584626e-07, -0.5000003356625506, 0.8660252099893527, 0.0], [0.9999999999998829, -2.3652552190629547e-07, 4.2227093079310503e-07, 0.250000009496617], [0.0, 0.0, 0.0, 1.0]], 'origin_translation_norm_m': 0.250000009496617, 'axis_raw': [0.0, 0.0, 0.0], 'axis_unit': None}], 'tool_extension_local_x_m': 0.11, 'full_joint_lower_rad': [-3.14159, -3.14159, -3.14159, -3.14159, -3.14159], 'full_joint_upper_rad': [3.14159, 3.14159, 3.14159, 3.14159, 3.14159], 'independent_joint_lower_rad': [-3.141592653589793, -1.5707963267948966, -3.141592653589793], 'independent_joint_upper_rad': [3.141592653589793, 1.5707963267948966, 3.141592653589793], 'height_constraint': {'height_m': 0.795, 'coefficients': [[[0.6679999999999898, 1.3877787807814457e-17, 1.0408340855860843e-16], [-1.5959455978986625e-16, 1.3877787807814457e-17, -3.469446951953614e-17], [6.245004513516506e-17, -2.7755575615628914e-17, -1.3877787807814457e-17]], [[0.35000000000000075, 4.163336342344337e-17, 4.85722573273506e-17], [0.12600003647311, -1.3877787807814457e-17, -6.938893903907228e-18], [7.632783294297951e-17, 0.4100000117536229, -1.7029656032563345e-08]], [[3.469446951953614e-17, -2.7755575615628914e-17, 1.0408340855860843e-16], [4.85722573273506e-17, -0.4100000117536229, 1.7029655963174406e-08], [0.12600003647311012, 8.326672684688674e-17, -1.249000902703301e-16]]], 'elbow_height_coefficients': [0.6679999999999897, 0.350000000000001, 0.0]}, 'urdf_arm_joints': [{'name': 'Arm_Base', 'parent': 'Chasis_Link', 'child': 'Arm_Base_Link', 'type': 'fixed', 'origin': {'xyz': [-0.220399429650029, -0.000178891925750108, 0.169999999999995], 'rpy': [0.0, 0.0, 0.000851055916999096]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Revolve', 'parent': 'Arm_Base_Link', 'child': 'Shoulder_Revolve_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, 0.0, 0.00799999999999979], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, -1.0]}, {'name': 'Shoulder_Bend', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Bend_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, 0.0, 0.143999999999999], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 1.0, 0.0]}, {'name': 'Elbow_Bend', 'parent': 'Shoulder_Bend_Link', 'child': 'Elbow_Bend_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, 0.0, 0.350000000000001], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, -1.0, 0.0]}, {'name': 'Elbow_Twist', 'parent': 'Elbow_Bend_Link', 'child': 'Elbow_Twist_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, 0.0, 0.0610000000000002], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, -0.999999999999815]}, {'name': 'Wrist_Twist', 'parent': 'Elbow_Twist_Link', 'child': 'Wrist_Twist_Link', 'type': 'continuous', 'origin': {'xyz': [0.0500000022570176, 0.0, 0.0649999959609209], 'rpy': [1.57079604786411, -0.523599342964972, 1.57079634668412]}, 'axis': [0.0, 0.0, 0.999999999999594]}, {'name': 'Gripper_Base', 'parent': 'Wrist_Twist_Link', 'child': 'Gripper_Base_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.250000009496617], 'rpy': [-0.510585308063703, -1.5707958427938, -1.58381018191933]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Gripper_Robate', 'parent': 'Gripper_Base_Link', 'child': 'Gripper_Rotate_Link', 'type': 'continuous', 'origin': {'xyz': [0.0452, 0.0, 0.0], 'rpy': [0.295847159719896, 0.0, 0.0]}, 'axis': [-0.999999999999938, 0.0, 0.0]}, {'name': 'Finger_1', 'parent': 'Gripper_Base_Link', 'child': 'Finger_1_Link', 'type': 'prismatic', 'origin': {'xyz': [0.0751, 2.49999999995775e-05, 0.0], 'rpy': [3.14159265358979, 0.0, 0.0]}, 'axis': [0.0, -0.999999999999968, 0.0]}, {'name': 'Finger_1_Linear_Guide_Block', 'parent': 'Finger_1_Link', 'child': 'Finger_1_Linear_Guide_Block_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Finger_2', 'parent': 'Gripper_Base_Link', 'child': 'Finger_2_Link', 'type': 'prismatic', 'origin': {'xyz': [0.0751, -2.50000000000059e-05, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, -1.0, 0.0]}, {'name': 'Finger_2_Linear_Guide_Block', 'parent': 'Finger_2_Link', 'child': 'Finger_2_Linear_Guide_Block_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Gripper_Motor', 'parent': 'Gripper_Base_Link', 'child': 'Gripper_Motor_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Gripper_Rail', 'parent': 'Gripper_Base_Link', 'child': 'Gripper_Rail_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Lower_Arm_Frame', 'parent': 'Wrist_Twist_Link', 'child': 'Lower_Arm_Frame_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Wrist_Twist_Bearing', 'parent': 'Wrist_Twist_Link', 'child': 'Wrist_Twist_Bearing_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Twist_Bearings', 'parent': 'Elbow_Twist_Link', 'child': 'Elbow_Twist_Bearings_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Twist_AlminumParts', 'parent': 'Elbow_Twist_Link', 'child': 'Elbow_Twist_AlminumParts_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Wrist_Twist_Motor', 'parent': 'Elbow_Twist_Link', 'child': 'Wrist_Twist_Motor_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Bend_SUS304Parts', 'parent': 'Elbow_Bend_Link', 'child': 'Elbow_Bend_SUS304Parts_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Bend_Bearings', 'parent': 'Elbow_Bend_Link', 'child': 'Elbow_Bend_Bearings_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Motor_1', 'parent': 'Shoulder_Bend_Link', 'child': 'Elbow_Motor_1_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, -0.0758999999303269, 0.349999999271023], 'rpy': [0.0, 0.0, -0.000851055917057965]}, 'axis': [0.000851055814263009, -0.999999637851935, 0.0]}, {'name': 'Elbow_Motor_2', 'parent': 'Shoulder_Bend_Link', 'child': 'Elbow_Motor_2_Link', 'type': 'continuous', 'origin': {'xyz': [0.0, 0.0759000001112227, 0.350000020200595], 'rpy': [0.0, 0.0, -0.000851055917057965]}, 'axis': [0.000851055814263009, -0.999999637851935, 0.0]}, {'name': 'Upper_Arm_Frame', 'parent': 'Shoulder_Bend_Link', 'child': 'Upper_Arm_Frame_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Bend_SUS304Parts', 'parent': 'Shoulder_Bend_Link', 'child': 'Shoulder_Bend_SUS304Parts_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Bend_AlminumParts', 'parent': 'Shoulder_Bend_Link', 'child': 'Shoulder_Bend_AlminumParts_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Elbow_Motors', 'parent': 'Shoulder_Bend_Link', 'child': 'Elbow_Motors_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Bearings', 'parent': 'Shoulder_Bend_Link', 'child': 'Shoulder_Bearings_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Revolve_SUS304Parts', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Revolve_SUS304Parts_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Brake', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Brake_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Bend_Motor', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Bend_Motor_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Cover', 'parent': 'Shoulder_Revolve_Link', 'child': 'Shoulder_Cover_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'Shoulder_Revolve_Motor', 'parent': 'Arm_Base_Link', 'child': 'Shoulder_Revolve_Motor_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}, {'name': 'BA6590', 'parent': 'Arm_Base_Link', 'child': 'BA6590_Link', 'type': 'fixed', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'axis': [0.0, 0.0, 0.0]}], 'urdf_arm_collision': [{'link': 'Arm_Base_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.502000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Arm_Base_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Arm_Base_Link.STL', 'sha256': 'cc3526ee87ed89fa4bc970038e362717ec7fc4b65920c82f63b8c024ea2679ca', 'scale': [1.0, 1.0, 1.0]}, {'link': 'BA6590_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.502000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/BA6590_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/BA6590_Link.STL', 'sha256': '9127a39aa25d914e4f734cc6b2bedfdfd572cbe159a3be8028ad6175c1f46412', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Bend_Bearings_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 9.32587340685131e-15], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Bend_Bearings_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Bend_Bearings_Link.STL', 'sha256': '44075c590481e495359c9f58665f0307820f2e6dc8512c018d5f0edbb140f548', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Bend_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 9.32587340685131e-15], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Bend_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Bend_Link.STL', 'sha256': 'a092861b9e65e23faa61f3b25ca162a2279133339386ec6e01a7b4b159a1a391', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Bend_SUS304Parts_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 9.32587340685131e-15], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Bend_SUS304Parts_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Bend_SUS304Parts_Link.STL', 'sha256': '1301c77f6e30abbdc3d7d300156220148104ff89ceb76011ee3d23124f601ea6', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Motor_1_Link', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Motor_1_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Motor_1_Link.STL', 'sha256': '492f5552c5e1a6160bab4f604c9ee8f54617cc2778fd7dac897b05fc03a96fab', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Motor_2_Link', 'origin': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Motor_2_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Motor_2_Link.STL', 'sha256': 'b73dd45d8a9d8c226714199c6ef28e8ea965270f97c22c6054a75c6deaa29fcd', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Motors_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Motors_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Motors_Link.STL', 'sha256': 'a5e9ef92254d76703ac857f6c11e3141b8f14d471d1d1d1991c4c484cd8b81a5', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Twist_AlminumParts_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, -0.0609999999999908], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Twist_AlminumParts_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Twist_AlminumParts_Link.STL', 'sha256': '4d5ff7771768ceaeac051c7de26dc330d4dc24dedff9d3247951cddf6b5ad35a', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Twist_Bearings_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, -0.0609999999999908], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Twist_Bearings_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Twist_Bearings_Link.STL', 'sha256': '371202998ec4a71556e56cd2c8872426d44902528a5b6ce29756e2f384d22fdd', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Elbow_Twist_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, -0.0609999999999908], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Elbow_Twist_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Elbow_Twist_Link.STL', 'sha256': '8439fe6173a24e1d2505e4f01595e372d87cb0b589eaee97482d24c03639a875', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Finger_1_Linear_Guide_Block_Link', 'origin': {'xyz': [-0.375100425321723, -0.0758750421187054, 0.126000124209278], 'rpy': [3.14159247396683, 1.80862776089086e-07, 0.000851172866257466]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Finger_1_Linear_Guide_Block_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Finger_1_Linear_Guide_Block_Link.STL', 'sha256': '7773487febd18bd0e76c130c21531804ab73108f81e7371f8d2e8b0e2efd7e34', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Finger_1_Link', 'origin': {'xyz': [-0.375100425321723, -0.0758750421187054, 0.126000124209278], 'rpy': [3.14159247396683, 1.80862776089086e-07, 0.000851172866257466]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Finger_1_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Finger_1_Link.STL', 'sha256': 'ba905aa3b45291e4c71921f1b5a827254cbed3098d0a7ea45aab41076043662a', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Finger_2_Linear_Guide_Block_Link', 'origin': {'xyz': [-0.375100425321723, 0.0759250421187046, -0.126000124209278], 'rpy': [-1.79622964690521e-07, -1.80862775867041e-07, -0.000851172866257443]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Finger_2_Linear_Guide_Block_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Finger_2_Linear_Guide_Block_Link.STL', 'sha256': 'dd68b59b76917b8242597b92de1de687f5e0561a4e9a460e45b409d2500d7cd7', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Finger_2_Link', 'origin': {'xyz': [-0.375100425321723, 0.0759250421187046, -0.126000124209278], 'rpy': [-1.79622964690521e-07, -1.80862775867041e-07, -0.000851172866257443]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Finger_2_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Finger_2_Link.STL', 'sha256': '43e4f8840538b1e0a06e4271e6e473375905d4985f006eb576bd62d4c3286088', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Gripper_Base_Link', 'origin': {'xyz': [-0.300000425321723, 0.0759000421187046, -0.126000124209278], 'rpy': [-1.79622964690521e-07, -1.80862775867041e-07, -0.000851172866257443]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Gripper_Base_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Gripper_Base_Link.STL', 'sha256': 'a9a6a53484d420efccbece84c6e2b5390b04215cd382ae7dfa4f395aa12f63f4', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Gripper_Motor_Link', 'origin': {'xyz': [-0.300000425321723, 0.0759000421187046, -0.126000124209278], 'rpy': [-1.79622964690521e-07, -1.80862775867041e-07, -0.000851172866257443]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Gripper_Motor_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Gripper_Motor_Link.STL', 'sha256': 'e647d95ac0fc95f405621d25a0f75722655d3e070865f500a434e3a5b9f67b61', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Gripper_Rail_Link', 'origin': {'xyz': [-0.300000425321723, 0.0759000421187046, -0.126000124209278], 'rpy': [-1.79622964690521e-07, -1.80862775867041e-07, -0.000851172866257443]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Gripper_Rail_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Gripper_Rail_Link.STL', 'sha256': '086983c101d7b1e1d97a9aaaed4a68b5f8b2e48a689ed0ffcbda4b2ccb411bd5', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Gripper_Rotate_Link', 'origin': {'xyz': [-0.345200425321723, 0.0358672271645893, -0.142654792102819], 'rpy': [-0.295847238330869, -0.000248332690833131, -0.000814141369329086]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Gripper_Rotate_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Gripper_Rotate_Link.STL', 'sha256': 'c7495dc29e7dd3d83b79709fb9242897e3439487088e0986059e58da288d59b5', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Lower_Arm_Frame_Link', 'origin': {'xyz': [0.00273124740545605, -0.147069185374939, -0.050000486983558], 'rpy': [1.57051244998885, -1.56994539041992, 2.61827718732807]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Lower_Arm_Frame_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Lower_Arm_Frame_Link.STL', 'sha256': '6e37ab17292c1c4846e6622d2fbdfc08749f74c4471813aa0aaa5bfa747702a6', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Bearings_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Bearings_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Bearings_Link.STL', 'sha256': '099d05604da28002b0b622ce02013701a9d466da3479bf6e962a8be5c194f58c', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Bend_AlminumParts_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Bend_AlminumParts_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Bend_AlminumParts_Link.STL', 'sha256': '84129a08174de3c4c318b2baba64fe53cc40ae0f5c9948b3036855d062a1a137', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Bend_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Bend_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Bend_Link.STL', 'sha256': '41f21ab7e001c3ed9a99fc2b849ee0b228cffeb94bb6f6f011538891bc7563bf', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Bend_Motor_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.494000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Bend_Motor_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Bend_Motor_Link.STL', 'sha256': '8b4b9990bff3e0d59388f7e0b0661c5e5ca1720e2ec6b6817c3c89c5c81293e6', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Bend_SUS304Parts_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Bend_SUS304Parts_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Bend_SUS304Parts_Link.STL', 'sha256': '9a9a63fab95e17a906526b479133a42fa3bf08ae412c942ebce5061d1c261cc4', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Brake_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.494000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Brake_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Brake_Link.STL', 'sha256': 'ee6566587d14bd5c1ff705b8fb954b557fdcaf794fd4b26d504824ac4e1c21d0', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Cover_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.494000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Cover_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Cover_Link.STL', 'sha256': 'fe05ccad0a2ea37bbb4670e93cec9f2732347ab19452b41fbab66ff97e3a7f35', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Revolve_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.494000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Revolve_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Revolve_Link.STL', 'sha256': '9139e57dc773f26c0a0b3e484e577c75845722493d725af463bfe2d471c82b98', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Revolve_Motor_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.502000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Revolve_Motor_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Revolve_Motor_Link.STL', 'sha256': 'e27771429950a9511883c2393b0bca6c20aac291e951e18acdb1a737d279a7ea', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Shoulder_Revolve_SUS304Parts_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.494000000000009], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Shoulder_Revolve_SUS304Parts_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Shoulder_Revolve_SUS304Parts_Link.STL', 'sha256': '2e4bcc22d5c89e766c00abbd80939995384e37ee0e95ee20e1db2c95eaec7366', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Upper_Arm_Frame_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, 0.35000000000001], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Upper_Arm_Frame_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Upper_Arm_Frame_Link.STL', 'sha256': '9062e3e3514639acbc04e6a5f79aa16ea8ffc7f94408b4191e37a859fb2cff9c', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Wrist_Twist_Bearing_Link', 'origin': {'xyz': [0.00273124740545605, -0.147069185374939, -0.050000486983558], 'rpy': [1.57051244998885, -1.56994539041992, 2.61827718732807]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Wrist_Twist_Bearing_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Wrist_Twist_Bearing_Link.STL', 'sha256': '133dee2470bca2a09a77be66a2fcfc7a4efaa28291f0a33655686f609ce22cc6', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Wrist_Twist_Link', 'origin': {'xyz': [0.00273124740545605, -0.147069185374939, -0.050000486983558], 'rpy': [1.57051244998885, -1.56994539041992, 2.61827718732807]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Wrist_Twist_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Wrist_Twist_Link.STL', 'sha256': 'b42b057b20906f779b17cf0df3a20d530e1fb3a5453abf607cb8a68d75642776', 'scale': [1.0, 1.0, 1.0]}, {'link': 'Wrist_Twist_Motor_Link', 'origin': {'xyz': [-4.4521400691111e-07, 0.0758999997916901, -0.0609999999999908], 'rpy': [0.0, 0.0, -0.000851055916999096]}, 'geometry': 'mesh', 'parameters': {'filename': 'package://zentai3/meshes/Wrist_Twist_Motor_Link.STL'}, 'mesh_path': '../../../src/urdf_zentai/meshes/Wrist_Twist_Motor_Link.STL', 'sha256': '0b611692f4a0d3615f073b7a6e27d396447f554c214cd850445108bcc7bbd4ba', 'scale': [1.0, 1.0, 1.0]}], 'runtime_gripper_aabbs': [{'link': 'Gripper_Base_Link', 'min': [-5.286925156000599e-07, -0.0774999548311886, -0.03999997892484665], 'max': [0.06709950508763718, 0.07750004927797062, 0.040000012739982355], 'opening_axis': [0.0, 0.0, 0.0]}, {'link': 'Finger_1_Link', 'min': [0.07009947946243544, 2.504165254534063e-05, -0.029999953308239152], 'max': [0.14509951763710716, 0.025025048250183375, 0.030000049567920822], 'opening_axis': [0.0, 0.999999999999968, -3.23108914886507e-15]}, {'link': 'Finger_2_Link', 'min': [0.07009948293762752, -0.025024956050463315, -0.02999995285309559], 'max': [0.14509951829019463, -2.495614798195267e-05, 0.03000005376085682], 'opening_axis': [0.0, -1.0, 0.0]}], 'planar_gripper': {'finger_length_m': 0.07, 'thickness_m': 0.005, 'nominal_opening_m': 0.09}}
"""Batched arm kinematics in body coordinates, on the input tensor's device."""
from pathlib import Path
import json
import math
import torch


class ArmKinematics(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        chain=model['runtime_chain']
        self.indices=tuple(x['q_index'] for x in chain)
        self.tool_offset=model['tool_extension_local_x_m']
        self.height=model['height_constraint']['height_m']
        for name,value in {
            'origins':[x['origin_matrix'] for x in chain],
            'axes':[x['axis_unit'] or [0.,0.,0.] for x in chain],
            'height_coefficients':model['height_constraint']['coefficients'],
            'elbow_height_coefficients':model['height_constraint']['elbow_height_coefficients'],
            'lower':model['full_joint_lower_rad'],'upper':model['full_joint_upper_rad'],
            'u_lower':model['independent_joint_lower_rad'],'u_upper':model['independent_joint_upper_rad'],
        }.items():
            self.register_buffer(name,torch.tensor(value,dtype=torch.float64))

        self.register_buffer('identity4',torch.eye(4,dtype=torch.float64),persistent=False)
        self.register_buffer('identity3',torch.eye(3,dtype=torch.float64),persistent=False)
        a0,a1,a2=self.axes.unbind(-1)
        z=torch.zeros_like(a0)
        skew=torch.stack((z,-a2,a1,a2,z,-a0,-a1,a0,z),-1).reshape(-1,3,3)
        self.register_buffer('axis_skew',skew,persistent=False)
        self.register_buffer('axis_outer',self.axes[...,None]*self.axes[...,None,:],persistent=False)

    def forward(self,q,*, frames_needed=True):
        """Return gripper-frame transform, tool XYZ and each joint-frame transform."""
        t=self.identity4.expand(q.shape[:-1]+(4,4))
        eye=self.identity3
        frames=[]
        for i,j in enumerate(self.indices):
            t=t@self.origins[i]
            if j is not None:
                angle=q[...,j,None,None]
                co,si=angle.cos(),angle.sin()
                rot=co*eye+(1-co)*self.axis_outer[i]+si*self.axis_skew[i]
                rotation=t[...,:3,:3]@rot
                t=torch.cat((torch.cat((rotation,t[...,:3,3:]),dim=-1),t[...,3:,:]),dim=-2)
            if frames_needed:
                frames.append(t)
        tool=t[...,:3,3]+self.tool_offset*t[...,:3,0]
        return t,tool,torch.stack(frames,dim=-3) if frames_needed else None

    def constrained_angles(self,u):
        """Return full q and validity mask. Reject invalid lanes before using q."""
        def basis(x):
            return torch.stack((torch.ones_like(x),x.cos(),x.sin()),dim=-1)
        s,t=basis(u[...,1]),basis(u[...,2])
        c,a,b=torch.einsum('...i,ikj,...j->...k',s,self.height_coefficients,t).unbind(-1)
        radius=torch.hypot(a,b)
        ratio=(self.height-c)/radius
        angle=ratio.clamp(-1,1).acos()
        phi=torch.atan2(b,a)
        roots=torch.stack((phi-angle,phi+angle),dim=-1)
        roots=torch.remainder(roots+math.pi,2*math.pi)-math.pi
        admissible=(roots.abs()<=math.pi/2-1e-9)
        e=torch.where(admissible[...,0],roots[...,0],roots[...,1])
        elbow=s@self.elbow_height_coefficients
        q=torch.stack((u[...,0],u[...,1],e,u[...,2],torch.zeros_like(e)),dim=-1)
        valid=(torch.isfinite(u).all(-1)&(u>=self.u_lower-1e-10).all(-1)&(u<=self.u_upper+1e-10).all(-1)&
               torch.isfinite(ratio)&(ratio.abs()<=1)&(admissible.sum(-1)==1)&(elbow>=self.height-1e-10)&
               (q>=self.lower-1e-9).all(-1)&(q<=self.upper+1e-9).all(-1))
        return q,valid

"""Device-local arm command conversion. Certification stays in the reference simulator."""
import torch


def relative_position_command(kin, q, local_yaw, action):
    """Match the reference's clipped central differences and damped least squares."""
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    hi = (q[:, None] + eye * 1e-5).clamp(kin.u_lower, kin.u_upper)
    lo = (q[:, None] - eye * 1e-5).clamp(kin.u_lower, kin.u_upper)
    samples, valid = kin.constrained_angles(torch.stack((hi, lo)))
    xy = kin(samples.nan_to_num(),frames_needed=False)[1][..., :2]
    delta_xy = (xy[0] - xy[1]) / (hi - lo).diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)[..., None]
    jac = torch.where(valid.all(0)[..., None], delta_xy, 0).transpose(-1, -2)
    x, y = action[:, 2:4].unbind(-1)
    c, s = local_yaw.cos(), local_yaw.sin()
    delta = torch.stack((c*x - s*y, s*x + c*y), dim=-1) * .04
    regularizer = .045**2 * torch.eye(2, dtype=q.dtype, device=q.device)
    solved, _ = torch.linalg.solve_ex(jac @ jac.mT + regularizer, delta[..., None])
    target = (q + (jac.mT @ solved).squeeze(-1)).clamp(kin.u_lower, kin.u_upper)
    return torch.cat((action[:, :2], 2*(target-kin.u_lower)/(kin.u_upper-kin.u_lower)-1), dim=-1)


def rotate(angle, vector):
    x, y = vector.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x - s*y, s*x + c*y), dim=-1)


def drive_predict(pose, wheels, speed, omega, dt, axle_offset, heading_offset, track, signs, radius):
    """Exact held-input circular arc, including the URDF root-to-axle offset."""
    yaw = pose[..., 2]
    turn = omega * dt
    distance = speed * dt * torch.sinc(turn / (2*torch.pi))
    heading = yaw + heading_offset + turn / 2
    displacement = distance[..., None] * torch.stack((heading.cos(), heading.sin()), dim=-1)
    new_yaw = yaw + turn
    xy = pose[..., :2] + rotate(yaw, axle_offset) + displacement - rotate(new_yaw, axle_offset)
    sides = torch.stack((speed - omega*track/2, speed + omega*track/2), dim=-1)
    return torch.cat((xy, new_yaw[..., None]), dim=-1), wheels + signs * sides * (dt/radius)


def quintic(position, velocity, accel, goal, duration):
    """Reference quintic construction, broadcasting over lane/candidate axes."""
    horizon = duration[..., None]
    linear = velocity * horizon
    quadratic = accel * horizon.square() / 2
    rhs = torch.stack((goal-(position+linear+quadratic),
                       -linear-2*quadratic, -2*quadratic),dim=-2)
    system = position.new_tensor(((1.,1.,1.),(3.,4.,5.),(6.,12.,20.)))
    tail, _ = torch.linalg.solve_ex(system,rhs)
    return torch.cat((torch.stack((position,linear,quadratic),dim=-2),tail),dim=-2)


def quintic_at(coefficients, duration, time):
    """Evaluate state at time. Outputs alone cannot certify an interval."""
    x = (time / duration).clamp(0,1)[...,None]
    c = coefficients.unbind(-2)
    return (
        sum(c[i]*x**i for i in range(6)),
        sum(i*c[i]*x**(i-1) for i in range(1,6))/duration[...,None],
        sum(i*(i-1)*c[i]*x**(i-2) for i in range(2,6))/duration[...,None].square(),
    )


def polygons_overlap(first, second):
    """Batched convex SAT with the reference's unnormalised axes and tolerance."""
    p_edge = first.roll(-1, dims=-2) - first
    q_edge = second.roll(-1, dims=-2) - second
    batch_shape = torch.broadcast_shapes(first.shape[:-2],second.shape[:-2])
    edges = torch.cat((p_edge.expand(*batch_shape,*p_edge.shape[-2:]),
                       q_edge.expand(*batch_shape,*q_edge.shape[-2:])),dim=-2)
    axes = torch.stack((-edges[...,1],edges[...,0]),dim=-1)
    p = first @ axes.mT
    q = second @ axes.mT
    gap = (p.amax(-2) < q.amin(-2)-1e-12) | (q.amax(-2) < p.amin(-2)-1e-12)
    return ~gap.any(-1)

"""Independent tensor-owned drive state for fixed-count physics substeps."""
from dataclasses import dataclass
import math
import torch



@dataclass(frozen=True)
class DriveConfig:
    max_speed: float
    max_yaw_rate: float
    acceleration: float
    angular_acceleration: float
    dt: float
    arm_dt: float
    duration: float
    workspace: tuple


class BatchedDrive:
    def __init__(self, pose, footprints, tables, *, axle_offset, heading_offset,
                 track, wheel_signs, wheel_radius, config):
        self.pose = pose.clone()
        self.wheels = pose.new_zeros((len(pose),2))
        self.velocity = torch.zeros_like(self.wheels)
        self.time = pose.new_zeros(len(pose))
        self.footprints,self.tables = footprints,tables
        self.axle_offset,self.heading_offset = axle_offset,heading_offset
        self.track,self.wheel_signs,self.wheel_radius = track,wheel_signs,wheel_radius
        self.cfg=config
        # Upper bound implied by the physical velocity and substep limits.
        max_count=max(1,math.ceil(config.max_speed*config.arm_dt/.01),
                      math.ceil(config.max_yaw_rate*config.arm_dt/.01))
        self.ticks=torch.arange(max_count+1,device=pose.device)
        self.limit=pose.new_tensor((config.max_speed,config.max_yaw_rate))
        self.accel=pose.new_tensor((config.acceleration,config.angular_acceleration))

    def reset(self, pose, mask):
        self.pose=torch.where(mask[:,None],pose,self.pose)
        self.wheels=torch.where(mask[:,None],0.,self.wheels)
        self.velocity=torch.where(mask[:,None],0.,self.velocity)
        self.time=torch.where(mask,0.,self.time)

    def begin_control(self, action):
        duration=(self.cfg.duration-self.time).clamp(0.,self.cfg.dt)
        desired=action[:,:2].clamp(-1.,1.)*self.limit
        change=(desired-self.velocity).clamp(-duration[:,None]*self.accel,
                                             duration[:,None]*self.accel)
        return self.velocity+change,duration

    def _predict(self, pose, wheels, velocity, duration):
        speed,omega=velocity.unbind(-1)
        yaw=pose[...,2]
        delta=omega*duration
        heading=yaw+self.heading_offset+delta/2
        length=speed*duration*torch.sinc(delta/(2*torch.pi))
        translation=length[...,None]*torch.stack((heading.cos(),heading.sin()),dim=-1)
        next_yaw=yaw+delta
        root=pose[...,:2]+rotate(yaw,self.axle_offset)+translation-rotate(next_yaw,self.axle_offset)
        sides=torch.stack((speed-omega*self.track/2,speed+omega*self.track/2),dim=-1)
        wheels=wheels+sides*self.wheel_signs*(duration[...,None]/self.wheel_radius)
        return torch.cat((root,next_yaw[...,None]),dim=-1),wheels

    def substep(self, velocity, duration, active):
        """Replicate the reference's endpoint-inclusive collision subdivisions."""
        speed,omega=velocity.unbind(-1)
        count=torch.maximum((speed.abs()*duration/.01).ceil(),
                            (omega.abs()*duration/.01).ceil()).clamp_min(1)
        sampled_time=duration[:,None]*(self.ticks/count[:,None]).clamp_max(1.)
        pose,_=self._predict(self.pose[:,None],self.wheels[:,None],
                             velocity[:,None],sampled_time)
        parts=rotate(pose[:,:,None,None,2],self.footprints[None,None])+pose[:,:,None,None,:2]
        collision=polygons_overlap(parts.unsqueeze(-3),self.tables)
        per_part=(collision.any(-1)&(self.ticks<=count[:,None])[:,:,None]).any(1)&active[:,None]
        target,wheels=self._predict(self.pose,self.wheels,velocity,duration)
        self.pose=torch.where(active[:,None],target,self.pose)
        self.wheels=torch.where(active[:,None],wheels,self.wheels)
        self.velocity=torch.where(active[:,None],velocity,self.velocity)
        self.time=self.time+torch.where(active,duration,0.)
        xmin,xmax,ymin,ymax=self.cfg.workspace
        x,y,_=self.pose.unbind(-1)
        outside=~((x>xmin)&(x<xmax)&(y>ymin)&(y<ymax))
        return per_part,active&outside,active&(self.time>=self.cfg.duration-1e-9)

"""Device-local geometry and C + retreat task transition."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class RetreatConfig:
    distance: float = .75
    clearance: float = .20
    weight: float = 5.
    bonus: float = 10.
    gamma: float = .99

    def __post_init__(self):
        import math
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError('Retreat parameters must be finite')
        if min(self.distance,self.clearance) <= 0 or min(self.weight,self.bonus) < 0 or not 0 < self.gamma <= 1:
            raise ValueError('Invalid retreat configuration')


def clearance_to_table(parts, table):
    """Euclidean separation of convex polygons, 0 for touching or overlap.

    parts [..., K, V, 2], table [..., V, 2]. All polygons use world axes.
    """
    table = table.unsqueeze(-3)
    touching = polygons_overlap(parts, table)

    def vertex_edges(vertices, polygon):
        edge = polygon.roll(-1,dims=-2) - polygon
        diff = vertices.unsqueeze(-2) - polygon.unsqueeze(-3)
        edge = edge.unsqueeze(-3)
        along = (diff*edge).sum(-1) / edge.square().sum(-1).clamp_min(torch.finfo(edge.dtype).tiny)
        return (diff-along.clamp(0,1).unsqueeze(-1)*edge).square().sum(-1).amin(dim=(-1,-2))

    distance = torch.minimum(vertex_edges(parts,table),vertex_edges(table,parts)).sqrt()
    return torch.where(touching, 0., distance).amin(-1)


def potential(distance, clearance, cfg):
    return torch.minimum((distance/cfg.distance).clamp(0,1), (clearance/cfg.clearance).clamp(0,1))


def transition(base_xy, grasp_xy, clearance, held, phase, unsafe, timeout, phi_prev, cfg):
    displacement = torch.linalg.vector_norm(base_xy-grasp_xy, dim=-1)
    lost = phase & ~held
    success = phase & held & ~unsafe & (displacement >= cfg.distance) & (clearance >= cfg.clearance)
    terminated = unsafe | lost | success
    truncated = timeout & ~terminated
    phi = potential(displacement, clearance, cfg)
    next_phi = torch.where(terminated,0.,phi)
    shaping = torch.where(phase, cfg.weight*(cfg.gamma*next_phi-phi_prev), 0.)
    return displacement, success, terminated, truncated, shaping, cfg.bonus*success, next_phi
