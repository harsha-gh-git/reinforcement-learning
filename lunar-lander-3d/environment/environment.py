import gymnasium as gym
import mujoco
from pathlib import Path
import numpy as np
from gymnasium import spaces

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "assets" / "mjmodel.xml"

class LunarLanderEnv(gym.Env):
    def __init__(self):
        self.model=mujoco._MjMOdel.from_xml_path(
            str(MODEL_PATH)
        )

        self.data = mujoco.MjData(self.model)

        self.observation_space = spaces.Box(
            low=np.array([
                -10, -10, -10,       # Angular velocity
                -30, -30, -30,       # Linear acceleration
                -1, -1, -1, -1,      # Orientation
                -20, -20, -20        # Linear velocity
            ], dtype=np.float32),

            high=np.array([
                10, 10, 10,
                30, 30, 30,
                1, 1, 1, 1,
                20, 20, 20
            ], dtype=np.float32),

            dtype=np.float32
        )

        self.action_space = spaces.Discrete(6)


    def reset(self,seed=None,options=None):
        super().reset(seed=seed)

        

    def step(self,action):
        pass

    def _get_obs(self):
        observation=np.concatenate([
            self._read_sensor("angular_velocity"),
            self._read_sensor("linear_acceleration"),
            self._read_sensor("orientation"),
            self._read_sensor("linear_velocity")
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






