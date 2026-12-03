"""Resolve experiment settings once, before data access or worker creation."""
import copy
import json
import math
from pathlib import Path

from impls.runtime.sources import ogpc_root


from impls.agents import baseline_methods

METHODS = baseline_methods()
BODIES = ('point', 'ant', 'humanoid')
COMMON_DEFAULTS = dict(schema_version=2, mode='resume', cpu_workers=1,
                       cpu_cores_per_worker=2, cpu_core_offset=8,
                       physical_gpus=[],
                       groups_root='impls/exp/baseline/experiment_groups')
TRAIN_DEFAULTS = dict(training_only=True, training_parent=None, recipe_plan=None, maze_scales=['giant'], allow_recipe_transfer=False, training_overrides={}, agent_overrides={},
                     gpu_cores_per_worker=4,processes_per_gpu=1,
                     import_parent_seeds=[0], preflight_steps=2000, preflight_split_step=1000,
                     preflight_cases=[], stop_after_step=None, training_search_roots=[],
                     purpose='formal', validation_receipt=None)
GRAPH_DEFAULTS = dict(conditions=[dict(id='native', controller='native'),
                                  dict(id='grid_0p5_g4', controller='exact_graph',
                                       graph_bin_m=.5, lookahead_m=4., attach_limit_m=1.)],
                     checkpoint_step=1000000, episodes_per_task=20, episode_start=700,rollout_batch_size=16,
                     task_seed=20261202, bootstrap_seed=20261202, bootstrap_replicates=10000,
                     max_steps=dict(point=1000, ant=1000, humanoid=4000),
                     weight_inventories=[], training_search_roots=[],
                     reference_root=None, primary_comparison=['grid_0p5_g4', 'native'])


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number')
    return float(value)


def unique_list(value, name, allowed=None):
    if not isinstance(value, list) or not value or any(isinstance(item,(list,dict)) for item in value) or len(set(value)) != len(value):
        raise ValueError(f'{name} must be a nonempty list without duplicates')
    if allowed is not None and any(item not in allowed for item in value):
        raise ValueError(f'Unsupported {name}: {value}; supported values are {allowed}')
    return value


def resolve(config, *, base=None):
    """Validate the version-two interface; old registered protocols keep their readers."""
    if config.get('schema_version') != 2:
        raise ValueError('This entry requires schema_version 2')
    if 'training_only' in config and type(config['training_only']) is not bool:
        raise ValueError('training_only must be a boolean')
    kind = config.get('study_kind')
    if kind == 'trajectory_audit':
        return resolve_trajectory_audit(config, base=base)
    training = kind == 'stitch_baselines' and config.get('training_only', True)
    if not training and kind != 'graph_evaluation':
        raise ValueError(f'Unsupported version-two study_kind: {kind}')
    defaults = {**COMMON_DEFAULTS, **(TRAIN_DEFAULTS if training else GRAPH_DEFAULTS)}
    required = {'study_kind', 'run_root', 'design', 'bodies', 'methods', 'seeds', 'raw_directory'}
    unknown = set(config) - set(defaults) - required
    missing = required - set(config)
    if unknown or missing:
        raise ValueError(f'Configuration fields: unknown={sorted(unknown)}, missing={sorted(missing)}')
    cfg = {**copy.deepcopy(defaults), **copy.deepcopy(config)}
    unique_list(cfg['methods'], 'methods', baseline_methods())
    unique_list(cfg['bodies'], 'bodies', BODIES)
    unique_list(cfg['seeds'], 'seeds')
    for seed in cfg['seeds']:
        integer(seed, 'seed')
    if cfg['mode'] not in ('resume', 'fresh', 'reuse'):
        raise ValueError('mode must be resume, fresh or reuse')
    for key in ('cpu_workers', 'cpu_core_offset'):
        integer(cfg[key], key)
    integer(cfg['cpu_cores_per_worker'],'cpu_cores_per_worker',1)
    if not isinstance(cfg['physical_gpus'], list) or len(set(cfg['physical_gpus'])) != len(cfg['physical_gpus']):
        raise ValueError('physical_gpus must list distinct physical indices')
    for index in cfg['physical_gpus']:
        integer(index, 'physical GPU')
    if training:
        if bool(cfg['training_parent'])==bool(cfg['recipe_plan']):raise ValueError('Select exactly one recipe_plan or historical training_parent')
        if cfg['recipe_plan'] and 'maze_scales' not in config:raise ValueError('A shared recipe requires an explicit maze_scales selection')
        if cfg['recipe_plan'] and cfg['allow_recipe_transfer']:raise ValueError('Shared recipes are independent of maze scale; no transfer flag is needed')
        unique_list(cfg['maze_scales'],'maze_scales',('medium','large','giant'))
        if type(cfg['allow_recipe_transfer']) is not bool:raise ValueError('allow_recipe_transfer must be boolean')
        for key in ('gpu_cores_per_worker','processes_per_gpu'):
            integer(cfg[key],key,1)
        if cfg['purpose'] not in ('formal','preflight'):
            raise ValueError('purpose must be formal or preflight')
        if not cfg['physical_gpus']:
            raise ValueError('Training requires at least one physical GPU')
        for key in ('preflight_steps', 'preflight_split_step'):
            integer(cfg[key], key, 1)
        if cfg['preflight_split_step'] >= cfg['preflight_steps']:
            raise ValueError('preflight_split_step must be below preflight_steps')
        for key in ('training_overrides', 'agent_overrides'):
            if not isinstance(cfg[key], dict):
                raise ValueError(f'{key} must be a dictionary')
        allowed = {'train_steps', 'save_interval', 'save_steps', 'log_interval', 'eval_interval',
                   'eval_episodes', 'eval_tasks', 'fixed_validation_batch', 'eval_temperature',
                   'eval_gaussian', 'eval_on_cpu'}
        if set(cfg['training_overrides']) - allowed:
            raise ValueError('Unknown or identity-changing training override')
        for key in ('train_steps', 'save_interval', 'log_interval', 'eval_interval', 'eval_episodes'):
            if key in cfg['training_overrides']:
                integer(cfg['training_overrides'][key], key, 1)
        overrides=cfg['training_overrides']
        if 'save_steps' in overrides:
            if not isinstance(overrides['save_steps'],list):
                raise ValueError('save_steps must be a list of positive integer steps')
            for step in overrides['save_steps']:
                integer(step,'save_steps entry',1)
        if overrides.get('eval_tasks') is not None:
            integer(overrides['eval_tasks'],'eval_tasks',1)
        if 'fixed_validation_batch' in overrides and type(overrides['fixed_validation_batch']) is not bool:
            raise ValueError('fixed_validation_batch must be a boolean')
        if 'eval_on_cpu' in overrides and (type(overrides['eval_on_cpu']) is not int or overrides['eval_on_cpu'] not in (0,1)):
            raise ValueError('eval_on_cpu must be 0 or 1')
        for key in ('eval_temperature','eval_gaussian'):
            value=overrides.get(key)
            if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be a finite nonnegative number')
        if not isinstance(cfg['preflight_cases'],list) or not all(isinstance(case,dict) for case in cfg['preflight_cases']):
            raise ValueError('preflight_cases must be a list of body/method/seed records')
        cases=set()
        for case in cfg['preflight_cases']:
            if set(case) not in ({'body','method','seed'},{'body','method','seed','maze_scale'}) or case['body'] not in cfg['bodies'] or case['method'] not in cfg['methods']:
                raise ValueError(f'Preflight case is outside the requested methods and bodies: {case}')
            integer(case['seed'], 'preflight seed')
            maze=case.get('maze_scale','giant')
            if maze not in cfg['maze_scales']:raise ValueError('Preflight maze is outside the requested matrix')
            identity=(case['body'],maze,case['method'],case['seed'])
            if identity in cases:
                raise ValueError('Preflight cases must be unique')
            cases.add(identity)
        if not isinstance(cfg['import_parent_seeds'],list):
            raise ValueError('import_parent_seeds must be a list')
        for seed in cfg['import_parent_seeds']:
            integer(seed, 'parent seed')
        if len(set(cfg['import_parent_seeds']))!=len(cfg['import_parent_seeds']):
            raise ValueError('import_parent_seeds must not contain duplicates')
        if cfg['stop_after_step'] is not None:
            integer(cfg['stop_after_step'], 'stop_after_step', 1)
    else:
        if cfg['cpu_workers'] < 1:
            raise ValueError('Graph evaluation requires CPU workers')
        if not cfg['weight_inventories'] and not cfg['training_search_roots']:
            raise ValueError('Graph evaluation requires weight inventories or registered search roots')
        if cfg['physical_gpus']:
            raise ValueError('The registered graph evaluation backend is CPU; use cpu_workers for its allocation')
        for key in ('episodes_per_task', 'bootstrap_replicates', 'checkpoint_step','rollout_batch_size'):
            integer(cfg[key], key, 1)
        for key in ('episode_start', 'task_seed', 'bootstrap_seed'):
            integer(cfg[key], key)
        if not isinstance(cfg['max_steps'],dict) or set(cfg['max_steps']) != set(BODIES):
            raise ValueError('max_steps must declare all supported bodies')
        for body, steps in cfg['max_steps'].items():
            integer(steps, body + ' max_steps', 1)
        identifiers = []
        if not isinstance(cfg['conditions'],list) or not cfg['conditions'] or not all(isinstance(c,dict) for c in cfg['conditions']):
            raise ValueError('conditions must be a nonempty list of controller descriptions')
        for condition in cfg['conditions']:
            fields = {'id', 'controller'}
            if condition.get('controller') == 'exact_graph':
                fields |= {'graph_bin_m', 'lookahead_m', 'attach_limit_m'}
                for key in fields - {'id', 'controller'}:
                    condition[key] = positive(condition.get(key), key)
            elif condition.get('controller') != 'native':
                raise ValueError('Unsupported controller')
            if set(condition) != fields:
                raise ValueError(f'Unexpected condition fields: {condition}')
            ident = condition['id']
            if not isinstance(ident, str) or not ident or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in ident):
                raise ValueError('Condition ids use lowercase letters, numbers, underscores and hyphens')
            identifiers.append(ident)
        unique_list(identifiers, 'condition ids')
        definitions=[json.dumps({k:v for k,v in condition.items() if k!='id'},sort_keys=True) for condition in cfg['conditions']]
        if len(set(definitions))!=len(definitions):
            raise ValueError('Two condition labels describe the same effective controller')
        comparison = cfg['primary_comparison']
        if not isinstance(comparison, list) or len(comparison) != 2 or len(set(comparison)) != 2 or not set(comparison) <= set(identifiers):
            raise ValueError('primary_comparison must identify two distinct registered conditions')
    base = Path(base or ogpc_root())
    for key in ('run_root', 'groups_root', 'design', 'raw_directory', 'training_parent', 'reference_root',
                'validation_receipt','recipe_plan'):
        if cfg.get(key) is not None:
            if not isinstance(cfg[key],str) or not cfg[key]:
                raise ValueError(f'{key} must be a nonempty path')
            path = Path(cfg[key]).expanduser()
            cfg[key] = str((path if path.is_absolute() else base / path).resolve())
    for key in ('weight_inventories', 'training_search_roots'):
        if key in cfg:
            if not isinstance(cfg[key],list) or not all(isinstance(p,str) for p in cfg[key]):
                raise ValueError(f'{key} must be a list of paths')
            cfg[key] = [str((base / Path(p).expanduser()).resolve()) for p in cfg[key]]
    return cfg


def resolve_trajectory_audit(config, *, base=None):
    defaults = dict(schema_version=2, study_kind='trajectory_audit', bodies=list(BODIES),
        splits=['train','val'], radius_cm=[10,20,30,40,50,70,100,150,200,300,400],
        spacing_m=.05, sensitivity_spacing_m=.025, direction_halfwidth_m=.2,
        angle_degrees=30., local_window_m=1., endpoint_window_m=.5,
        statistics=list(range(1,10)), local_windows_m=[1.], local_pair_rule='straight', local_length_ratio=1.2, reuse_request=None,
        turn_length_tolerance_m=.5, distance_epsilon_m=1e-9, cpu_workers=2,
        cpu_cores=[8,9,10,11], threads_per_worker=1, sample_seed=20261203,
        preflight_episodes=16, pair_block_size=256, remove_episodes=10, remove_groups=5)
    required={'run_root','design','raw_directory'}
    unknown=set(config)-set(defaults)-required
    if unknown or required-set(config):
        raise ValueError(f'Trajectory configuration: unknown={sorted(unknown)}, missing={sorted(required-set(config))}')
    cfg={**copy.deepcopy(defaults),**copy.deepcopy(config)}
    unique_list(cfg['statistics'],'statistics')
    for value in cfg['statistics']:integer(value,'statistics',1)
    if cfg['statistics'] not in ([1],list(range(1,10))):raise ValueError('Supported statistics: [1] or all nine')
    if cfg['local_pair_rule'] not in ('straight','length_ratio'):raise ValueError('Unknown local_pair_rule')
    unique_list(cfg['local_windows_m'],'local_windows_m')
    cfg['local_windows_m']=[positive(v,'local_windows_m') for v in cfg['local_windows_m']]
    cfg['local_length_ratio']=positive(cfg['local_length_ratio'],'local_length_ratio')
    if cfg['local_length_ratio']<1:raise ValueError('Length ratio must be at least one')
    if cfg['statistics']!=[1] and (cfg['local_windows_m']!=[1.] or cfg['local_pair_rule']!='straight'):
        raise ValueError('Supplementary local matching requires statistics=[1]')
    if cfg['reuse_request'] is not None:
        if cfg['statistics']!=[1] or not isinstance(cfg['reuse_request'],str):raise ValueError('reuse_request requires a statistic-01 request path')
        cfg['reuse_request']=str((Path(base or ogpc_root())/cfg['reuse_request']).resolve())
        if not (Path(cfg['reuse_request'])/'request.json').is_file():raise ValueError('reuse_request must name an explicit registered request')
        parent=json.loads((Path(cfg['reuse_request'])/'config.json').read_text())
        if parent.get('study_kind')!='trajectory_audit' or parent.get('statistics')!=[1]:raise ValueError('reuse_request must be a statistic-01 trajectory audit')
    unique_list(cfg['bodies'],'bodies',BODIES)
    unique_list(cfg['splits'],'splits',('train','val'))
    if 'train' not in cfg['splits']:raise ValueError('Include train to register the training-derived velocity strata; completed train results can be reused')
    unique_list(cfg['radius_cm'],'radius_cm')
    for value in cfg['radius_cm']:integer(value,'radius_cm',1)
    if cfg['radius_cm']!=sorted(cfg['radius_cm']):raise ValueError('radius_cm must be ascending')
    if 9 in cfg['statistics'] and 50 not in cfg['radius_cm']:raise ValueError('The registered removal analysis requires the 0.5 m duplicate grouping')
    for key in ('cpu_workers','threads_per_worker','preflight_episodes','pair_block_size','remove_episodes','remove_groups'):
        integer(cfg[key],key,1)
    integer(cfg['sample_seed'],'sample_seed')
    unique_list(cfg['cpu_cores'],'cpu_cores')
    for core in cfg['cpu_cores']:integer(core,'CPU core')
    for key in ('spacing_m','sensitivity_spacing_m','direction_halfwidth_m','angle_degrees',
                'local_window_m','endpoint_window_m','turn_length_tolerance_m','distance_epsilon_m'):
        cfg[key]=positive(cfg[key],key)
    for length in cfg['local_windows_m']:
        if abs(length/cfg['spacing_m']-round(length/cfg['spacing_m']))>1e-8:raise ValueError('Window must be a multiple of spacing')
    if cfg['distance_epsilon_m']!=1e-9:raise ValueError('This protocol fixes the float64 distance boundary tolerance at 1e-9 m')
    if cfg['cpu_workers']*cfg['threads_per_worker']>len(cfg['cpu_cores']):
        raise ValueError('CPU threads exceed the registered CPU core allocation')
    for key in required:
        if not isinstance(cfg[key],str) or not cfg[key]:raise ValueError(f'{key} requires a path')
        cfg[key]=str((Path(base or ogpc_root())/Path(cfg[key]).expanduser()).resolve())
    return cfg
