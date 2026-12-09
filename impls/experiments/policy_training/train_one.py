"""Offline GCRL baseline training under a frozen, deterministic evaluation protocol."""

import csv
import importlib.metadata
import os
import platform
import random
import sys
import time
from pathlib import Path

if __name__ == '__main__' and sys.argv[1:2] == ['native']:
    if len(sys.argv) < 4 or sys.argv[2] != '--source-signature':
        raise SystemExit('Native execution requires a registered source signature')

    # Bind the maintained package before adding the historical config and environment paths.
    import impls.agents
    from impls.runtime.provenance import verify_baseline_migration
    from impls.runtime.sources import local_teacher_source

    verify_baseline_migration()
    source = local_teacher_source('/registered/baseline/source', sys.argv[3])
    sys.path[:0] = [str(source/'impls'), str(source)]
    del sys.argv[1:4]

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from impls.agents import agents, training_binding
from ml_collections import config_flags
import ogbench
from impls.data.datasets import Dataset
from impls.data import dataset_type
from impls.data.environment import make_env_and_datasets
from impls.evaluation.native_policy import derive_seed, evaluate
from impls.runtime.checkpoints import (
    build_metadata, plain_config, restore_checkpoint, save_checkpoint, write_json,
)
from impls.runtime.logging import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS
flags.DEFINE_string('run_group', 'Debug', 'Experiment method/group.')
flags.DEFINE_string('wandb_project', 'OfflineGCRLBaselines', 'W&B project.')
flags.DEFINE_enum('wandb_mode', 'offline', ['offline', 'disabled', 'online'], 'W&B mode.')
flags.DEFINE_integer('seed', 0, 'Training seed.')
flags.DEFINE_string('env_name', 'antmaze-large-navigate-v0', 'Complete dataset name.')
flags.DEFINE_string('dataset_dir', os.environ.get('OGBENCH_DATASET_DIR', '~/.ogbench/data'), 'Existing dataset directory.')
flags.DEFINE_string('save_dir', 'exp/', 'Parent for standalone runs.')
flags.DEFINE_string('run_dir', None, 'Exact NEW artifact directory.')
flags.DEFINE_bool('require_gpu', False, 'Fail if JAX does not use the GPU.')
flags.DEFINE_bool('require_deterministic_gpu', True, 'Require deterministic XLA GPU operations.')
flags.DEFINE_string('restore_path', None, 'Checkpoint artifact directory.')
flags.DEFINE_integer('restore_epoch', None, 'Checkpoint update number.')
flags.DEFINE_bool('eval_only', False, 'Only evaluate the restored checkpoint.')
flags.DEFINE_bool('checkpoint_signature_required', False, 'Require source signatures when restoring.')
flags.DEFINE_string('experiment_git_commit', None, 'Frozen source base commit.')
flags.DEFINE_string('experiment_code_signature', None, 'Frozen source content signature.')
flags.DEFINE_integer('train_steps', 1000000, 'Total optimizer updates.')
flags.DEFINE_integer('stop_after_step', None, 'Optional execution boundary within the registered update budget.')
flags.DEFINE_integer('log_interval', 5000, 'Training/validation logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Environment evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Periodic checkpoint interval.')
flags.DEFINE_list('save_steps', [], 'Additional exact checkpoint update numbers.')
flags.DEFINE_integer('eval_seed', None, 'Evaluation random-stream base seed.')
flags.DEFINE_integer('train_dataset_seed', None, 'Training sampling seed.')
flags.DEFINE_integer('validation_dataset_seed', None, 'Validation sampling seed.')
flags.DEFINE_integer('environment_seed', None, 'Environment initialization seed.')
flags.DEFINE_bool('fixed_validation_batch', True, 'Reuse one validation batch and action RNG.')
flags.DEFINE_integer('eval_tasks', None, 'Evaluate first N tasks; None means every official task.')
flags.DEFINE_integer('eval_episodes', 50, 'Episodes per evaluation task.')
flags.DEFINE_float('eval_temperature', 0, 'Policy temperature at evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Optional action noise; formal runs use None.')
flags.DEFINE_integer('video_episodes', 0, 'Extra video episodes excluded from statistics.')
flags.DEFINE_integer('video_frame_skip', 3, 'Video rendering interval.')
flags.DEFINE_integer('eval_on_cpu', 1, 'Evaluate on CPU to match the research protocol.')
config_flags.DEFINE_config_file('agent', 'agents/gciql.py', lock_config=False)

def main(_):
    training_binding(FLAGS.agent['agent_name'],FLAGS.agent)
    agent_class=agents[FLAGS.agent['agent_name']]
    dataset_class=dataset_type(FLAGS.agent['dataset_class'])
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    backend = jax.default_backend()
    if FLAGS.require_gpu and backend != 'gpu':
        raise RuntimeError('The requested training GPU did not initialize.')
    if (FLAGS.require_deterministic_gpu and backend == 'gpu'
            and '--xla_gpu_deterministic_ops' not in os.environ.get('XLA_FLAGS', '')):
        raise RuntimeError('Set XLA_FLAGS=--xla_gpu_deterministic_ops before starting Python.')
    if FLAGS.checkpoint_signature_required and not (
            FLAGS.experiment_git_commit and FLAGS.experiment_code_signature):
        raise ValueError('Frozen-source commit and content signature are both required.')
    if (FLAGS.restore_path is None) != (FLAGS.restore_epoch is None):
        raise ValueError('Both restore_path and restore_epoch must be provided.')
    if FLAGS.eval_only and FLAGS.restore_path is None:
        raise ValueError('eval_only requires a checkpoint.')
    for name in ('train_steps', 'log_interval', 'eval_interval', 'save_interval', 'eval_episodes'):
        if getattr(FLAGS, name) <= 0:
            raise ValueError(f'{name} must be positive.')
    save_steps = {int(step) for step in FLAGS.save_steps}
    if any(step <= 0 or step > FLAGS.train_steps for step in save_steps):
        raise ValueError('Checkpoint steps must be within the training budget.')
    run_dir = Path(FLAGS.run_dir or Path(FLAGS.save_dir) / FLAGS.wandb_project / FLAGS.run_group / get_exp_name(FLAGS.seed)).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    FLAGS.save_dir = str(run_dir)
    FLAGS.dataset_dir = str(Path(FLAGS.dataset_dir).expanduser().resolve())
    setup_wandb(project=FLAGS.wandb_project, group=FLAGS.run_group, name=run_dir.parent.name,
                mode=FLAGS.wandb_mode, output_dir=str(run_dir))
    streams = {}
    for component, name in enumerate(('train_dataset_seed', 'validation_dataset_seed', 'environment_seed', 'eval_seed'), 1):
        streams[name] = getattr(FLAGS, name) if getattr(FLAGS, name) is not None else derive_seed(FLAGS.seed, component)
    config = FLAGS.agent
    env, train_data, val_data = make_env_and_datasets(
        FLAGS.env_name, frame_stack=config['frame_stack'], seed=streams['environment_seed'],
        dataset_dir=FLAGS.dataset_dir,
    )
    train_dataset = dataset_class(
        Dataset.create(seed=streams['train_dataset_seed'], **train_data), config,
        rng=np.random.default_rng(streams['train_dataset_seed']),
    )
    val_dataset = None
    if val_data is not None:
        val_dataset = dataset_class(
            Dataset.create(seed=streams['validation_dataset_seed'], **val_data), config,
            rng=np.random.default_rng(streams['validation_dataset_seed']),
        )
    del train_data, val_data
    # Initialization does not consume the stream used for the training batches.
    example = train_dataset.dataset.get_subset(np.array([0], dtype=np.int64))
    if config['discrete']:
        example['actions'] = np.full_like(example['actions'], env.action_space.n - 1)
    agent = agent_class.create(FLAGS.seed, example['observations'], example['actions'], config)
    resolved_config = plain_config(agent.config)
    recorded_flags = get_flag_dict()
    recorded_flags['agent'] = resolved_config
    write_json(run_dir / 'flags.json', recorded_flags)
    wandb.config.update({'agent': resolved_config}, allow_val_change=True)
    metadata = build_metadata(resolved_config, FLAGS.env_name, FLAGS.seed,
                              FLAGS.experiment_git_commit, FLAGS.experiment_code_signature)
    write_json(run_dir / 'checkpoint_metadata.json', metadata)
    runtime = dict(
        seed=FLAGS.seed, **streams, python_version=platform.python_version(),
        package_versions={name: importlib.metadata.version(name) for name in
                          ('numpy', 'jax', 'jaxlib', 'flax', 'optax', 'distrax', 'mujoco', 'gymnasium')},
        platform=platform.platform(), jax_backend=backend, jax_devices=[str(x) for x in jax.devices()],
        ogbench_file=str(Path(ogbench.__file__).resolve()), dataset_dir=FLAGS.dataset_dir,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        xla_flags=os.environ.get('XLA_FLAGS'), pythonhashseed=os.environ.get('PYTHONHASHSEED'),
        fixed_validation_batch=FLAGS.fixed_validation_batch,
        training_entry_file=str(Path(__file__).resolve()), agent_class_module=type(agent).__module__,
        data_sizes=dict(train_rows=train_dataset.size,
                        train_valid_transitions=int(np.sum(train_dataset.dataset['valids']))
                        if 'valids' in train_dataset.dataset else train_dataset.size,
                        validation_rows=val_dataset.size if val_dataset is not None else None),
    )
    write_json(run_dir / 'reproducibility.json', runtime)
    counts = {name: sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params))
              for name, params in agent.network.params.items()}
    write_json(run_dir / 'model_parameter_counts.json', dict(by_group=counts, total_stored_parameters=sum(counts.values())))
    first_update = 1
    if FLAGS.restore_path is not None:
        agent = restore_checkpoint(agent, FLAGS.restore_path, FLAGS.restore_epoch, metadata,
                                   train_dataset, val_dataset, FLAGS.checkpoint_signature_required)
        first_update = FLAGS.restore_epoch + 1
        if not FLAGS.eval_only and first_update > FLAGS.train_steps:
            raise ValueError('Restored checkpoint already reached the training budget.')
    fixed_batch = None
    if val_dataset is not None and FLAGS.fixed_validation_batch:
        fixed_batch = val_dataset.sample(config['batch_size'], evaluation=True,
                                        rng=np.random.default_rng(streams['validation_dataset_seed']))
    validation_key = jax.random.PRNGKey(derive_seed(streams['validation_dataset_seed'], 0))
    train_logger, eval_logger = CsvLogger(str(run_dir / 'train.csv')), CsvLogger(str(run_dir / 'eval.csv'))
    episode_file = (run_dir / 'eval_episodes.csv').open('x', newline='')
    episodes = csv.DictWriter(episode_file, fieldnames=['step', 'task_id', 'task_name', 'episode', 'environment_seed', 'success', 'length'])
    episodes.writeheader()
    first_time = last_time = time.perf_counter()
    start = FLAGS.restore_epoch if FLAGS.eval_only else first_update
    finish = FLAGS.restore_epoch if FLAGS.eval_only else FLAGS.train_steps
    if FLAGS.stop_after_step is not None and not FLAGS.eval_only:
        if not first_update <= FLAGS.stop_after_step <= FLAGS.train_steps:
            raise ValueError('stop_after_step must be within the remaining registered budget')
        finish = FLAGS.stop_after_step
    print(f'RUN_READY method={config["agent_name"]} env={FLAGS.env_name} seed={FLAGS.seed} '
          f'backend={backend} batch={config["batch_size"]} artifacts={run_dir}', flush=True)
    try:
        for step in tqdm.tqdm(range(start, finish + 1), smoothing=0.1, dynamic_ncols=True, mininterval=10):
            if not FLAGS.eval_only:
                batch = train_dataset.sample(config['batch_size'])
                agent, info = agent.update(batch)
                if step == first_update or step % FLAGS.log_interval == 0:
                    jax.block_until_ready(info)
                    if not all(np.isfinite(np.asarray(value)).all() for value in info.values()):
                        raise FloatingPointError(f'Non-finite training statistics at update {step}.')
                    print(f'UPDATE_OK step={step}', flush=True)
                if step % FLAGS.log_interval == 0:
                    metrics = {f'training/{k}': float(np.asarray(v)) for k, v in info.items()}
                    if val_dataset is not None:
                        val_batch = fixed_batch if fixed_batch is not None else val_dataset.sample(config['batch_size'], evaluation=True)
                        _, val_info = agent.total_loss(val_batch, grad_params=None, rng=validation_key)
                        metrics.update({f'validation/{k}': float(np.asarray(v)) for k, v in val_info.items()})
                    current = time.perf_counter()
                    metrics.update({'time/epoch_time': (current - last_time) / FLAGS.log_interval,
                                    'time/total_time': current - first_time,
                                    'training/transitions_processed': step * config['batch_size']})
                    last_time = current
                    train_logger.log(metrics, step=step)
                    wandb.log(metrics, step=step)
            if FLAGS.eval_only or step == 1 or step % FLAGS.eval_interval == 0:
                eval_agent = jax.device_put(agent, jax.devices('cpu')[0]) if FLAGS.eval_on_cpu else agent
                task_infos = env.unwrapped.task_infos
                num_tasks = len(task_infos) if FLAGS.eval_tasks is None else FLAGS.eval_tasks
                if not 1 <= num_tasks <= len(task_infos):
                    raise ValueError('Invalid evaluation task count.')
                metrics, task_scores, renders = {}, [], []
                evaluation_start = time.perf_counter()
                for task_id in range(1, num_tasks + 1):
                    task_name = task_infos[task_id - 1]['task_name']
                    task_seed = derive_seed(streams['eval_seed'], task_id)
                    stats, trajectories, task_renders = evaluate(
                        eval_agent, env, task_id=task_id, config=config,
                        num_eval_episodes=FLAGS.eval_episodes, num_video_episodes=FLAGS.video_episodes,
                        video_frame_skip=FLAGS.video_frame_skip, eval_temperature=FLAGS.eval_temperature,
                        eval_gaussian=FLAGS.eval_gaussian, seed=task_seed,
                    )
                    task_scores.append(float(stats['success']))
                    metrics[f'evaluation/{task_name}_success'] = task_scores[-1]
                    for i, trajectory in enumerate(trajectories):
                        episodes.writerow(dict(step=step, task_id=task_id, task_name=task_name, episode=i,
                                               environment_seed=derive_seed(task_seed, i, 0),
                                               success=float(trajectory['info'][-1]['success']), length=len(trajectory['action'])))
                    renders.extend(task_renders)
                metrics['evaluation/overall_success'] = float(np.mean(task_scores))
                metrics['evaluation/duration_seconds'] = time.perf_counter() - evaluation_start
                episode_file.flush()
                eval_logger.log(metrics, step=step)
                if FLAGS.video_episodes:
                    metrics['video'] = get_wandb_video(renders=renders)
                wandb.log(metrics, step=step)
                print(f'EVAL_OK step={step} success={metrics["evaluation/overall_success"]:.6f}', flush=True)
                del eval_agent, trajectories, renders
            if not FLAGS.eval_only and (step in save_steps or step % FLAGS.save_interval == 0 or step == finish):
                save_checkpoint(agent, run_dir, step, metadata, train_dataset, val_dataset)
        write_json(run_dir / 'completion.json', dict(
            status='evaluated' if FLAGS.eval_only else 'completed' if finish == FLAGS.train_steps else 'paused', final_step=finish,
            elapsed_seconds=time.perf_counter() - first_time, metadata=metadata,
        ))
    finally:
        train_logger.close()
        eval_logger.close()
        episode_file.close()
        env.close()
        wandb.finish()


if __name__ == '__main__':
    app.run(main)
