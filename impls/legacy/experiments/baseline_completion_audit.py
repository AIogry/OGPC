"""Audit registered experimental coverage; never declare the research goal complete.

This reads the live job registry and raw outcome records independently of the
launcher's promotion function. Pending work is explicit. It does not replace
physical trace verification, interpretation, or the final portable-artifact audit.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from impls.runtime.artifacts import baseline_artifact, source_witness, read, write, sha, stamp

PROJECT = Path(__file__).resolve().parents[3]
METHODS = ('hiql', 'coghp', 'ota', 'gciql', 'gcivl', 'crl', 'qrl', 'mqe', 'gcbc')
ENVS = tuple(x+'maze-giant-navigate-v0' for x in ('point', 'ant', 'humanoid'))
SEEDS = (0, 1, 2)
GPU = 'GPU-8c1feab3-0fcf-396d-1a2e-f12af187f066'
# The registered scientific matrix, intentionally independent of arms_for().
ARMS = {
    'hiql': ['joint', 'actor_only', 'value_then_actor', 'joint_fixed_rep', 'high_actor_only', 'actor_unweighted', 'joint_td5', 'joint_td25'],
    'coghp': ['joint', 'actor_only', 'value_then_actor', 'joint_fixed_rep', 'actor_unweighted', 'joint_td5', 'joint_td25'],
    'ota': ['joint', 'actor_only', 'value_then_actor', 'joint_fixed_rep', 'high_actor_only', 'actor_unweighted'],
    'gciql': ['joint', 'actor_only', 'value_then_actor', 'actor_bc_tenth', 'actor_bc_tenfold', 'joint_td5', 'joint_td25'],
    'gcivl': ['joint', 'actor_only', 'value_then_actor', 'actor_unweighted', 'joint_td5', 'joint_td25'],
    'crl': ['joint', 'actor_only', 'value_then_actor', 'actor_bc_tenth', 'actor_bc_tenfold'],
    'qrl': ['joint', 'actor_only', 'value_then_actor', 'actor_bc_tenth', 'actor_bc_tenfold'],
    'mqe': ['joint', 'actor_only', 'value_then_actor', 'actor_bc_tenth', 'actor_bc_tenfold'],
    'gcbc': ['joint'],
}
MANDATORY_METHODS = {'hiql', 'coghp', 'gciql'}
MANDATORY_ARMS = {'joint', 'actor_only', 'value_then_actor'}


def model_id(method, env, seed):
    return f'{method}__{env}__s{seed}'


def add_job(expected, kind, model, condition='', split='', **fields):
    ident = '__'.join(str(x) for x in (kind, model, condition, split) if x)
    record = dict(id=ident, kind=kind, job=model, condition=condition, split=split, requires=[], **fields)
    if ident in expected and record != expected[ident]:
        raise ValueError('Conflicting scientific contract: '+ident)
    expected[ident] = record
    return ident


def add_training(expected, model, arm, split):
    training = add_job(expected, 'train', model, arm, steps=50000)
    for step in (25000, 50000):
        ident = add_job(expected, 'eval', model, arm, f'{split}_{step}',
                        evaluation_split=split, trained_job=training, checkpoint_step=step)
        expected[ident]['requires'] = [training]


def state(root, ident):
    p = root/'jobs'/ident/'status.json'
    return read(p)['status'] if p.exists() else 'queued'


def score(root, model, arm):
    suffix = 'pilot' if arm == 'native' else 'pilot_50000'
    ident = f'eval__{model}__{arm}__{suffix}'
    if state(root, ident) != 'completed':
        return None
    rows = read(root/'jobs'/ident/'records.json')
    expected = {(task, episode) for task in range(1, 6) for episode in range(10)}
    if len(rows) != 50 or {(r['task'], r['episode']) for r in rows} != expected:
        raise ValueError('Pilot case coverage differs: '+ident)
    return sum(bool(r['success']) for r in rows)/50


def process_live(dispatch):
    try:
        fields = (Path('/proc')/str(dispatch['pid'])/'stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] != 'Z' and int(fields[19]) == dispatch['start_ticks']
    except (FileNotFoundError, ProcessLookupError):
        return False


def audit(output=None):
    checks = []
    def check(name, outcome, details):
        checks.append(dict(name=name, status=outcome, details=details))
    def require(name, passed, details):
        check(name, 'passed' if passed else 'failed', details)

    configs = [('main', 'baseline_actor_value_study.json'),
               ('head_isolation', 'baseline_weight_isolation.json'),
               ('planner_weighting', 'planner_value_supervision.json')]
    roots = {}; all_jobs = {}; all_configs = {}; launchers = {}; registry_hashes = {}
    for name, file in configs:
        root = baseline_artifact(read(PROJECT/'configs/legacy/baseline_mechanisms'/file)['run_root']); roots[name] = root
        cfg = read(root/'config.json'); all_configs[name] = cfg
        registry_hashes[name]=sha(root/'jobs.json')
        jobs = read(root/'jobs.json'); all_jobs[name] = {j['id']: j for j in jobs}
        launcher = read(root/'launcher.json'); launchers[name] = launcher
        campaign = read(root/'campaign.json')
        require(name+'/unique_job_ids', len(all_jobs[name]) == len(jobs), len(jobs))
        require(name+'/registered_config', sha(root/'config.json') == campaign['config_sha256'], str(root/'config.json'))
        require(name+'/gpu1_contract', cfg['physical_gpu'] == 1 and cfg['gpu_uuid'] == GPU and cfg['gpu_workers'] <= 2,
                {'physical_gpu': cfg['physical_gpu'], 'gpu_uuid': cfg['gpu_uuid'], 'workers': cfg['gpu_workers']})
        manifest = read(root/'source_manifest.json')
        bad = []
        for rel, digest in manifest.items():
            try:
                source_witness(root/'source', rel, digest)
            except (OSError, ValueError):
                bad.append(rel)
        require(name+'/frozen_runtime', not bad and sha(root/'source_manifest.json') == campaign['source_manifest_sha256'], bad)
        counts = Counter(state(root, j['id']) for j in jobs)
        live = process_live(read(root/'launcher_dispatch.json'))
        complete = counts == {'completed': len(jobs)} and launcher['status'] == 'completed' and not live
        check(name+'/execution_complete', 'passed' if complete else 'pending',
              {'job_states': dict(counts), 'launcher_status': launcher['status'], 'launcher_live': live})
        verification = root/'analysis/final_verification.json'
        passed = False
        if verification.exists():
            certificate=read(verification)
            evaluated={j['id'] for j in jobs if j['kind']=='eval'}
            verified={j['id'] for j in certificate['verified_evaluations']}
            passed=(certificate['passed'] and not certificate['noncompleted_jobs'] and evaluated==verified
                    and certificate['job_registry_sha256']==sha(root/'jobs.json')
                    and certificate['selected_environments'] is None
                    and certificate.get('selected_evaluation_split') is None)
        check(name+'/all_record_checks', 'passed' if complete and passed else 'pending', str(verification))
        pairing = root/'analysis/batch_pairing.json'
        check(name+'/native_batch_pairing', 'passed' if complete and pairing.exists() and read(pairing)['passed'] else 'pending', str(pairing))

    main = roots['main']; cfg = all_configs['main']; jobs = all_jobs['main']
    require('main/original_scope', set(cfg['methods']) == set(METHODS) and set(cfg['environments']) == set(ENVS)
            and set(cfg['training_seeds']) == set(SEEDS), {'methods': cfg['methods'], 'environments': cfg['environments'], 'seeds': cfg['training_seeds']})
    inventory=read(main/'inventory.json')['selected']
    wanted_models={model_id(m,e,s) for m in METHODS for e in ENVS for s in SEEDS}
    require('main/all_81_original_models',len(inventory)==81 and {r['id'] for r in inventory}==wanted_models,len(inventory))
    require('main/confirmation_rule', set(cfg['mandatory_confirmation_methods']) == MANDATORY_METHODS
            and set(cfg['mandatory_confirmation_arms']) == MANDATORY_ARMS and cfg['training_promotion_gain_pp'] == 10
            and cfg['confirmation_episode_start'] == 10 and cfg['confirmation_episodes_per_task'] == 40,
            'Three seeds, fixed episodes10..49, mandatory three mechanisms and +10pp against both references')
    expected = {}
    for method in METHODS:
        for env in ENVS:
            model = model_id(method, env, 0)
            if env.startswith('point') or method in ('coghp', 'gciql', 'ota'):
                add_job(expected, 'preflight', model)
            add_job(expected, 'eval', model, 'native', 'pilot', evaluation_split='pilot')
            for arm in ARMS[method]:
                add_training(expected, model, arm, 'pilot')
    initial = dict(expected)
    mismatch = [ident for ident, spec in initial.items() if jobs.get(ident) != spec]
    require('main/initial_492_job_matrix', not mismatch and len(initial) == 492, mismatch)
    pending = [ident for ident in initial if state(main, ident) != 'completed']
    check('main/all_150_pilot_trains_and_evaluations', 'pending' if pending else 'passed', {'remaining': len(pending), 'jobs': pending})

    predictions = []; complete_cohorts = 0
    for method in METHODS:
        for env in ENVS:
            model = model_id(method, env, 0)
            scores = {arm: score(main, model, arm) for arm in ['native']+ARMS[method]}
            arms = set(MANDATORY_ARMS) if method in MANDATORY_METHODS else set()
            selected = None
            if all(v is not None for v in scores.values()):
                complete_cohorts += 1
                eligible = [(min(scores[a]-scores['native'], scores[a]-scores['joint']), a, scores[a])
                            for a in ARMS[method] if a != 'joint'
                            and min(scores[a]-scores['native'], scores[a]-scores['joint']) >= .10-1e-12]
                selected = sorted(eligible, reverse=True)[:1]
                if selected:
                    arms.update(('joint', 'actor_only', selected[0][1]))
            predictions.append({'model': model, 'selected': selected, 'confirmation_arms': sorted(arms), 'scores': scores})
            for seed in SEEDS:
                rr = model_id(method, env, seed)
                if arms:
                    add_job(expected, 'eval', rr, 'native', 'confirmation', evaluation_split='confirmation')
                for arm in sorted(arms):
                    add_training(expected, rr, arm, 'confirmation')
    decisions_file = main/'promotion_decisions.json'
    if complete_cohorts == 27 and decisions_file.exists():
        decisions = read(decisions_file)['decisions']; index = {r['model']: r for r in decisions}; errors = []
        for prediction in predictions:
            saved = index.get(prediction['model'])
            if saved is None or saved['confirmation_arms'] != prediction['confirmation_arms']:
                errors.append(prediction['model']+': confirmation arms'); continue
            if [list(x) for x in prediction['selected']] != saved['selected']:
                errors.append(prediction['model']+': selected condition')
        require('main/promotion_recomputed_from_raw_cases', not errors and len(index) == 27 and len(decisions) == 27, errors)
        mismatches = sorted(ident for ident in jobs.keys() | expected.keys() if jobs.get(ident) != expected.get(ident))
        require('main/exact_confirmation_registry', not mismatches, mismatches)
    else:
        check('main/promotion_recomputed_from_raw_cases', 'pending', {'complete_cohorts': complete_cohorts, 'total_cohorts': 27})
        check('main/exact_confirmation_registry', 'pending', 'Await completed pilot and registered promotion decisions')
    checked_confirmation=0;bad_cases=[]
    confirmation_jobs=[j for j in jobs.values() if j['kind']=='eval' and j['evaluation_split']=='confirmation']
    for j in confirmation_jobs:
        if state(main,j['id'])!='completed':continue
        cases=read(main/'jobs'/j['id']/'records.json');checked_confirmation+=1
        if len(cases)!=200 or {(r['task'],r['episode']) for r in cases}!={(t,e) for t in range(1,6) for e in range(10,50)}:
            bad_cases.append(j['id'])
    check('main/actual_confirmation_case_coverage','failed' if bad_cases else
          'passed' if decisions_file.exists() and checked_confirmation==len(confirmation_jobs) and checked_confirmation else 'pending',
          {'checked':checked_confirmation,'registered':len(confirmation_jobs),'bad':bad_cases})

    for name, total, train_kind, expected_train in [('head_isolation',42,'train',12), ('planner_weighting',54,'planner',24)]:
        root = roots[name]; registry = all_jobs[name]; cfg = all_configs[name]; kinds = Counter(j['kind'] for j in registry.values())
        require(name+'/fixed_matrix_size', len(registry) == total and kinds[train_kind] == expected_train
                and kinds['preflight'] == 3 and kinds['eval'] == 27, dict(kinds))
        models = {r['id'] for r in read(root/'inventory.json')['selected']}
        method = 'hiql' if name == 'head_isolation' else 'coghp'
        require(name+'/model_seeds', models == {model_id(method, ENVS[0], seed) for seed in SEEDS}, sorted(models))
        start = 10 if name == 'head_isolation' else 50
        require(name+'/held_out_episode_contract', cfg['confirmation_episode_start'] == start
                and cfg['confirmation_episodes_per_task'] == 40, {'episode_start': start, 'episodes_per_task':40})
        fixed={}
        for seed in SEEDS:
            model=model_id(method,ENVS[0],seed)
            add_job(fixed,'preflight',model,'head_weight_isolation' if name=='head_isolation' else 'planner_weights')
            add_job(fixed,'eval',model,'native','confirmation',evaluation_split='confirmation')
            if name=='head_isolation':
                for arm in ('high_actor_only','high_actor_unit','low_actor_only','low_actor_unit'):
                    add_training(fixed,model,arm,'confirmation')
            else:
                for base in ('trajectory_regression','trajectory_classification','route_regression','route_classification'):
                    for arm in (base,base+'_awr'):
                        pl=add_job(fixed,'planner',f'seed{seed}',arm,seed=seed,steps=30000)
                        ev=add_job(fixed,'eval',model,arm,'confirmation',evaluation_split='confirmation',planner_job=pl)
                        fixed[ev]['requires']=[pl]
        differing=sorted(ident for ident in fixed.keys()|registry.keys() if fixed.get(ident)!=registry.get(ident))
        require(name+'/exact_fixed_registry',not differing,differing)
        if name == 'head_isolation':
            planned = sum(j['steps'] for j in registry.values() if j['kind'] == 'train')
            require(name+'/training_budget', planned == 600000 == cfg['maximum_training_updates'], planned)
        else:
            new = [j for j in registry.values() if j['kind']=='planner' and j['condition'].endswith('_awr')]
            require(name+'/new_training_budget', len(new)==12 and sum(j['steps'] for j in new)==360000==cfg['maximum_new_training_updates'], {'new_planners':len(new),'updates':sum(j['steps'] for j in new)})
            reuse = read(root/'control_reuse.json')
            require(name+'/old_planners_reused', len(reuse['jobs'])==12 and all(not j['id'].endswith('_awr') for j in reuse['jobs']), len(reuse['jobs']))
            q = root/'analysis/query_pairing.json'
            matched=(q.exists() and read(q)['passed'] and set(read(q)['checked_weighted_planners'])=={j['id'] for j in new})
            check(name+'/same_queries_and_weights', 'passed' if matched else 'pending', str(q))
        checked=0;bad=[]
        wanted={(task,episode) for task in range(1,6) for episode in range(start,start+40)}
        for j in registry.values():
            if j['kind']!='eval' or state(root,j['id'])!='completed':continue
            cases=read(root/'jobs'/j['id']/'records.json');checked+=1
            if len(cases)!=200 or {(r['task'],r['episode']) for r in cases}!=wanted:bad.append(j['id'])
        check(name+'/actual_evaluation_coverage', 'failed' if bad else 'passed' if checked==27 else 'pending', {'evaluations_checked':checked,'bad':bad})

    context = main.parent.parent/'analysis_context'; replays = context/'replay_audits'
    for env in ENVS:
        available = [p for p in replays.glob('*/protocol.json') if read(p)['environment']==env and read(p)['split']=='pilot']
        matches = []
        for protocol_file in available:
            p=protocol_file.parent; summary=p/'summary.json'
            if summary.exists() and read(summary)['passed']:
                protocol=read(protocol_file);certificate=read(summary);case_count=step_count=0;condition_ids=set();good=True
                for model,selections in protocol['groups'].items():
                    actual=read(p/'jobs'/model/'summary.json');wanted={};seen=set()
                    good=good and actual['passed']
                    for selection in selections:
                        ident=selection['job']['id'];condition_ids.add(ident)
                        original=main/'jobs'/ident/'records.json';records=read(original)
                        good=good and sha(original)==selection['records_sha256']
                        for index in selection['case_indices']:
                            record=records[index];wanted[(ident,record['task'],record['episode'])]=record
                    for row in actual['rows']:
                        key=(row['job'],row['task'],row['episode']);record=wanted.get(key)
                        good=good and key not in seen and record is not None
                        if record is not None:
                            good=good and (record['success'],record['steps'])==(row['success'],row['steps'])
                        good=good and row['simulator_observations_bitwise_equal'] and row['action_max_abs_error']<=1e-6
                        seen.add(key);case_count+=1;step_count+=row['steps']
                    good=good and seen==set(wanted)
                good=good and case_count==protocol['cases']==certificate['cases'] and step_count==certificate['steps']
                good=good and len(condition_ids)==protocol['conditions']==59 and Path(protocol['root'])==main
                require('replay_detail/'+env,good,{'conditions':len(condition_ids),'cases':case_count,'steps':step_count})
                matches.append({'root':str(p),'conditions':len(condition_ids),'cases':case_count,'details_passed':good})
        check('replay/'+env, 'passed' if len(matches)==1 and matches[0]['details_passed'] else 'pending', matches)
    interface=context/'value_interface_audit'
    if (interface/'summary.json').exists():
        certificate=read(interface/'summary.json');protocol=read(interface/'protocol.json')
        expected_models={model_id(method,env,0) for method in ('hiql','ota','coghp') for env in ENVS}
        observed={r['model'] for r in certificate['rows']}
        require('value_interface/registered_scope',set(protocol['models'])==expected_models and len(protocol['models'])==9
                and protocol['queries_per_trajectory_set']==256 and protocol['checkpoint_step']==25000,
                {'models':protocol['models'],'queries_per_trajectory_set':protocol['queries_per_trajectory_set']})
        ready=certificate['passed'] and observed==expected_models and len(certificate['rows'])==9 and not certificate['remaining_models']
        check('value_interface/all_registered_models','passed' if ready else 'pending',
              {'completed_models':len(observed),'remaining_models':certificate['remaining_models']})
    else:
        check('value_interface/all_registered_models','pending','Read-only representation interface audit has not produced a summary')
    inputs = main/'analysis/original_input_audit.json'
    if inputs.exists() and all(s['status']=='completed' for s in launchers.values()):
        record=read(inputs); latest=max(datetime.fromisoformat(s['updated_at']) for s in launchers.values())
        passed=record['passed'] and record['original_models']==81 and len(record['original_datasets'])==6
        passed=passed and datetime.fromisoformat(record['verified_at']) >= latest
        check('original_assets_checked_after_all_runs', 'passed' if passed else 'pending', str(inputs))
    else:
        check('original_assets_checked_after_all_runs','pending','Final original-input audit must follow all three terminal campaigns')
    if any(sha(roots[name]/'jobs.json')!=digest for name,digest in registry_hashes.items()):
        raise RuntimeError('Job registry changed during audit; retry after the phase transition')
    result={'audited_at':stamp(),'auditor_sha256':sha(Path(__file__)),
            'scope':'Experimental registration, completed coverage and existing integrity evidence only. Does not certify interpretation, portable delivery, or the whole research goal.',
            'checks':checks,'counts':dict(Counter(r['status'] for r in checks)),
            'experiment_checks_all_passed':all(r['status']=='passed' for r in checks),
            'pilot_predictions':predictions,'research_goal_completion_evaluated':False}
    write(output or context/'experimental_completion_audit.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=audit(args.output)
    print(json.dumps({k:result[k] for k in ('audited_at','counts','experiment_checks_all_passed','research_goal_completion_evaluated')},ensure_ascii=False))


if __name__=='__main__':main()
