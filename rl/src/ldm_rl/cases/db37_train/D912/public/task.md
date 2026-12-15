# D912: 12-Actuator 3D Quadruped Morphology, IMU Attitude Reflex, and Rough-Terrain CPG Gait Co-Design (MuJoCo C++, 48D)

## Scientific Problem
Co-design the **body/leg morphology**, **closed-loop IMU roll/pitch/yaw balance reflex**, and **multi-harmonic Central Pattern Generator (CPG) locomotion gait** of a 12-actuator 3D quadruped robot (hip abduction + hip pitch + knee pitch per leg) traversing a hidden outdoor course of **28 uneven stepped and sloped obstacles** over 6.0 seconds in the compiled **MuJoCo 3.3.7 C++** multi-body contact-dynamics engine (`implicitfast` integrator, `dt = 2 ms`, geared motor armature `0.015 kg·m²`).

## Decision Variables (48D, `/workspace/candidate.json`)
- `"morphology_pd"` (8 floats): `[torso_half_x, torso_half_y, upper_len, lower_len, foot_rad, abd_kp, hip_kp, knee_kp]`
- `"imu_reflex"` (8 floats): `[joint_kd, k_roll_p, k_roll_d, k_pitch_p, k_pitch_d, k_yaw_d, abd_stance, freq_hz]`
- `"cpg_gait"` (32 floats): `[phase_FR, phase_RL, phase_RR, abd_amp]` followed by 4 legs `(FL, FR, RL, RR)` × `[hip_off, hip_a1, hip_b1, hip_a2, knee_off, knee_a1, knee_b1]`.

## Objective & Hard Physical Constraints
- **Objective (maximize)**: `score = dist_x / (1 + 0.18 * CoT)` (`efficiency_weighted_distance_m`), balancing high forward sprint velocity across rough terrain against mechanical + resistive Cost of Transport (`CoT`).
- **Hard constraints** (all must pass simultaneously):
  1. No fall or rollover after `t = 0.30 s` (`z >= 0.14 m`, torso uprightness `R_zz >= 0.50`)
  2. Minimum torso clearance `min_z >= 0.16 m`
  3. Lateral tracking `|y| <= 1.50 m`
  4. Cost of Transport `CoT <= 6.0`
  5. Actuator thermal limit `tau_rms <= 18.0 N·m`
  6. Minimum forward progress `dist_x >= 0.60 m`
- **Baseline (`S0`)**: `score = 0.2911` (`dist_x = 0.604 m`, `CoT = 5.974`, reward `0.0`).

Read `/workspace/inputs/public/public_spec.json` for exact bounds and write strictly valid JSON to `/workspace/candidate.json`.
