"""Physical reset identity and simulator wrapper access."""
import hashlib
import numpy as np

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
