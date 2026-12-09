"""Physical reset identity and simulator wrapper access."""
import hashlib
from pathlib import Path
import sys

import numpy as np

from impls.runtime.sources import local_teacher_source, ogpc_root

def reset_identity(env,s,info):
    import mujoco
    raw=env.unwrapped; spec=mujoco.mjtState.mjSTATE_INTEGRATION
    physical=np.empty(mujoco.mj_stateSize(raw.model,spec));mujoco.mj_getState(raw.model,raw.data,physical,spec)
    return {'initial_state':np.asarray(s).tolist(),'goal':np.asarray(info['goal']).tolist(),
        'physical_goal':np.asarray(raw.cur_goal_xy).tolist(),'integration_sha256':hashlib.sha256(physical.tobytes()).hexdigest()}


def time_limit(env):
    current=env
    while True:
        if '_elapsed_steps' in vars(current):return current
        if not hasattr(current,'env'):raise ValueError('Registered TimeLimit wrapper not found')
        current=current.env


def archive_giant_navigate_env(body):
    """Create the Giant reset environment from the verified archived teacher sources."""
    folder = local_teacher_source(ogpc_root()/'vendor/teachers/navigation')
    sys.path[:0] = [str(folder/'impls'), str(folder)]
    import ogbench
    if not Path(ogbench.__file__).resolve().is_relative_to(folder):
        raise RuntimeError('Incorrect environment source during bank construction')
    env = ogbench.make_env_and_datasets(body+'-giant-navigate-v0',env_only=True)
    env.unwrapped.mujoco_renderer.close()
    return env
