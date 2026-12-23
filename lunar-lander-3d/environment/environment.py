import gymnasium as gym
import mujoco
from pathlib import Path
import numpy as np
from gymnasium import spaces
from environment.rewards import RewardCalculator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "assets" / "mjmodel.xml"

class LunarLanderEnv(gym.Env):
    def __init__(self):
        self.model=mujoco._MjMOdel.from_xml_path(
            str(MODEL_PATH)
        )

        self.data = mujoco.MjData(self.model)
        self.reward_calculator = RewardCalculator()

        self.max_episode_steps = 3000
        self.max_episode_time = 30.0

        self.max_world_boundary = 100.0

        self.max_landing_velocity = 2.0
        self.max_tilt_angle = np.deg2rad(90)

        self.landing_threshold = 2.0

        self.elapsed_steps = 0

        self.observation_space = spaces.Box(
            low=np.array([
                -10, -10, -10,       # Angular velocity (3)
                -30, -30, -30,       # Linear acceleration (3)
                -1, -1, -1, -1,      # Orientation quaternion (4)
                -20, -20, -20,       # Linear velocity (3)
                -200, -200, -50      # Relative target position (3)
            ], dtype=np.float32),

            high=np.array([
                10, 10, 10,
                30, 30, 30,
                1, 1, 1, 1,
                20, 20, 20,
                200, 200, 50
            ], dtype=np.float32),

            dtype=np.float32
        )

        self.action_space = spaces.Discrete(6)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # Find the lander's free joint
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "lander_free"
        )

        qpos_adr = self.model.jnt_qposadr[joint_id]
        dof_adr = self.model.jnt_dofadr[joint_id]

        # 1. Random initial lander position
        initial_position = np.array([
            self.np_random.uniform(-100.0, 100.0),
            self.np_random.uniform(-100.0, 100.0),
            self.np_random.uniform(20.0, 50.0)
        ])

        # 2. Random destination on the ground (z = 0)
        while True:
            target_position = np.array([
                self.np_random.uniform(-100.0, 100.0),
                self.np_random.uniform(-100.0, 100.0),
                0.0
            ])

            horizontal_distance = np.linalg.norm(
                initial_position[:2] - target_position[:2]
            )

            # Ensure the destination isn't too close
            if horizontal_distance >= 20.0:
                break

        self.target_position = target_position

        # 3. Set initial lander position
        self.data.qpos[qpos_adr:qpos_adr + 3] = initial_position

        # 4. Set initial orientation (identity quaternion)
        self.data.qpos[qpos_adr + 3:qpos_adr + 7] = [
            1.0, 0.0, 0.0, 0.0
        ]

        # 5. Generate random initial movement direction
        direction = self.np_random.normal(size=3)
        direction /= np.linalg.norm(direction)

        # 6. Generate random initial speed
        speed = self.np_random.uniform(1.0, 5.0)

        # 7. Set initial linear velocity
        self.data.qvel[dof_adr:dof_adr + 3] = direction * speed

        # 8. Set initial angular velocity to zero
        self.data.qvel[dof_adr + 3:dof_adr + 6] = 0.0

        # 9. Update MuJoCo simulation state
        mujoco.mj_forward(self.model, self.data)

        observation = self._get_obs()

        info = {
            "initial_position": initial_position.copy(),
            "target_position": self.target_position.copy(),
            "initial_velocity": self.data.qvel[dof_adr:dof_adr + 3].copy()
        }

        return observation, info


    def step(self, action: int):

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        # Apply action
        self._apply_action(action)

        # Advance simulation
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # Update elapsed steps
        self.elapsed_steps += 1

        # Collect observation
        observation = self._get_obs()

        # Calculate reward
        reward = self.reward_calculator.calculate(self)

        # Check termination
        terminated, is_success, is_crash = self._check_termination()

        # Check truncation
        truncated = (
            self.elapsed_steps >= self.max_episode_steps
            or self.data.time >= self.max_episode_time
        )

        info = {
            "is_success": is_success,
            "is_crash": is_crash,
            "is_out_of_bounds": bool(
                np.any(
                    np.abs(self._get_lander_position())
                    > self.max_world_boundary
                )
            ),
            "elapsed_steps": self.elapsed_steps,
            "simulation_time": float(self.data.time),
        }

        return observation, reward, terminated, truncated, info

    def _apply_action(self, action: int):

        # Reset all actuator controls
        self.data.ctrl[:] = 0.0

        # Map action to actuator
        if action == 0:
            return

        actuator_id = action - 1

        self.data.ctrl[actuator_id] = 1.0

    def _get_obs(self):
        # Read MuJoCo sensors
        angular_velocity = self._read_sensor("angular_velocity")
        linear_acceleration = self._read_sensor("linear_acceleration")
        orientation = self._read_sensor("orientation")
        linear_velocity = self._read_sensor("linear_velocity")

        # Get lander's current world position
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "lander_free"
        )

        qpos_adr = self.model.jnt_qposadr[joint_id]

        lander_position = self.data.qpos[qpos_adr:qpos_adr + 3]

        # Calculate relative target position
        relative_target_position = (
            self.target_position - lander_position
        )

        # Combine all observations
        observation = np.concatenate([
            angular_velocity,
            linear_acceleration,
            orientation,
            linear_velocity,
            relative_target_position
        ])

        return observation.astype(np.float32)

    def _read_sensor(self,name):
        sensor_id=mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SENSOR,
            name
        )

        adr = self.model.sensor_adr[sensor_id]
        dim = self.model.sensor_dim[sensor_id]
        
        
        return self.data.sensordata[adr:adr + dim].copy()

    def _check_termination(self):

        position = self._get_lander_position()

        velocity = self._read_sensor("linear_velocity")
        orientation = self._read_sensor("orientation")

        # 1. Check world boundaries
        is_out_of_bounds = np.any(
            np.abs(position) > self.max_world_boundary
        )

        # 2. Calculate spacecraft tilt
        rotation_matrix = np.zeros(9, dtype=np.float64)

        mujoco.mju_quat2Mat(
            rotation_matrix,
            orientation
        )

        rotation_matrix = rotation_matrix.reshape(3, 3)

        # Spacecraft local Z axis expressed in world coordinates
        up_vector = rotation_matrix[:, 2]

        world_up = np.array([0.0, 0.0, 1.0])

        tilt_angle = np.arccos(
            np.clip(np.dot(up_vector, world_up), -1.0, 1.0)
        )

        is_upside_down = tilt_angle >= self.max_tilt_angle

        # 3. Check ground contact
        is_ground_contact = self._is_ground_contact()

        # 4. Check landing velocity
        landing_speed = np.linalg.norm(velocity)

        is_crash = (
            is_ground_contact
            and landing_speed > self.max_landing_velocity
        )

        # 5. Check successful landing
        distance_to_target = np.linalg.norm(
            self.target_position - position
        )

        is_success = (
            is_ground_contact
            and distance_to_target <= self.landing_threshold
            and landing_speed <= self.max_landing_velocity
            and not is_upside_down
        )

        terminated = (
            is_out_of_bounds
            or is_upside_down
            or is_crash
            or is_success
        )

        return terminated, is_success, is_crash


    def _is_ground_contact(self):

        for contact in self.data.contact:

            geom1 = self.model.geom(contact.geom1)
            geom2 = self.model.geom(contact.geom2)

            if (
                geom1.name == "lander_legs"
                and geom2.name == "ground"
            ) or (
                geom2.name == "lander_legs"
                and geom1.name == "ground"
            ):
                return True

        return False

