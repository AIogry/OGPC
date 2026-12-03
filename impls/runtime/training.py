"""Restore the exact invocation of a historical baseline training recipe."""
from pathlib import Path
import os
import sys
from impls.runtime.artifacts import read
from impls.runtime.sources import local_teacher_source
PYTHON = sys.executable

def teacher_invocation(ref, cfg, out):
    """Reuse the frozen training flags, with code loaded only from this checkout."""
    original = (dict(command=ref['recipe_command'],runtime_environment=ref['recipe_environment'])
                if ref.get('kind')=='recipe_snapshot' else read(Path(ref['artifacts']).parent/'run.json'))
    source = local_teacher_source(ref)
    _, unbuffered, entry, *flags = original['command']
    if unbuffered != '-u' or Path(entry) != Path(ref['source']) / 'impls/main.py':
        raise ValueError('Unexpected historical teacher invocation')
    flags = [
        '--run_dir=' + str(out / 'artifacts') if flag.startswith('--run_dir=') else
        '--env_name=' + cfg['dataset'] if flag == '--env_name=' + ref['env'] else flag
        for flag in flags
    ]
    command = [str(PYTHON), unbuffered, str(source / 'impls/main.py'), *flags]
    env = dict(original['runtime_environment'])
    env.update(PYTHONPATH=os.pathsep.join(map(str, (source, source / 'impls'))),
               CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='1', MPLCONFIGDIR=str(out/'mplconfig'),
               PYTHONDONTWRITEBYTECODE='1', WANDB_CACHE_DIR=str(out/'wandb_cache'),
               WANDB_CONFIG_DIR=str(out/'wandb_config'), XDG_CACHE_HOME=str(out/'cache'))
    return command, source / 'impls', env
