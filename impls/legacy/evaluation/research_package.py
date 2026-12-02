"""Standard-library checks for a relocated research reading package.

The publisher also copies this file to package/tools/verify_package.py. Neither
the copied verifier nor the report needs the original experiment filesystem.
"""
import argparse
from collections import defaultdict
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import statistics
from urllib.parse import unquote, urlsplit


def read(path): return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []; self.ids = set()
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a: self.ids.add(a['id'])
        for k in ('href', 'src'):
            if k in a: self.links.append((a[k], tag in ('img', 'script', 'link', 'iframe', 'video', 'audio')))


def verify(root, seal=False):
    root = Path(root).resolve(); links = {}; parsed = {}; local_links = external_refs = 0
    for p in root.rglob('*.html'):
        parser = Links(); parser.feed(p.read_text()); parsed[p] = parser; links[p] = parser.links
    for p in root.rglob('*.md'):
        links[p] = [(url, bool(image)) for image, url in re.findall(r'(!?)\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)', p.read_text())]
    for source, targets in links.items():
        for raw, asset in targets:
            u = urlsplit(raw)
            if u.scheme or u.netloc:
                if u.scheme not in ('https', 'http') or asset:
                    raise ValueError(f'External reading dependency: {source}: {raw}')
                external_refs += 1; continue
            if u.path.startswith('/'): raise ValueError(f'Absolute reading path: {source}: {raw}')
            target = (source.parent/unquote(u.path)).resolve() if u.path else source
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f'Missing/outside reading target: {source}: {raw}')
            if u.fragment and target.suffix == '.html' and unquote(u.fragment) not in parsed[target].ids:
                raise ValueError('Missing HTML anchor: '+raw)
            local_links += 1
    for p in root.rglob('*.css'):
        if re.search(r'@import|url\s*\(', p.read_text(), re.I):
            raise ValueError('Unexpected CSS asset dependency: '+str(p))
    manifest = read(root/'evidence/source_manifest.json')
    for row in manifest['copied']:
        if digest(root/row['file']) != row['sha256']: raise ValueError('Copied source mismatch: '+row['file'])
    stats = {}; all_groups = read(root/'evidence/grouped_results.json')
    families=['round4','round5']
    if (root/'evidence/head_weight_isolation/snapshot.json').exists():families.append('head_weight_isolation')
    if (root/'evidence/planner_value_supervision/snapshot.json').exists():families.append('planner_value_supervision')
    for name in families:
        s = read(root/f'evidence/{name}/snapshot.json'); ids = set(); by_group = defaultdict(list)
        for r in s['evaluations']:
            if r['id'] in ids: raise ValueError('Duplicate evaluation id')
            ids.add(r['id']); cases = s['cases'][r['id']]
            if len({(x['task'], x['episode']) for x in cases}) != len(cases): raise ValueError('Duplicate case')
            rate = sum(x['success'] for x in cases)/len(cases)
            if len(cases) != r['episodes'] or abs(rate-r['success']) > 1e-12: raise ValueError('Case-score mismatch')
            by_group[(r['environment'], r['method'], r['condition'], r['split'], r['step'])].append(r)
        if ids != set(s['cases']): raise ValueError('Case ledger lacks an evaluation')
        for g in all_groups[name]:
            rows = by_group[(g['environment'], g['method'], g['condition'], g['split'], g['step'])]
            if len({r['seed'] for r in rows}) != len(rows) or len(rows) != g['n_seeds']:
                raise ValueError('Independent seed count mismatch')
            if abs(statistics.mean(r['success'] for r in rows)-g['mean_success']) > 1e-12:
                raise ValueError('Seed-weighted mean mismatch')
        stats[name] = {'evaluations': len(ids), 'episodes': sum(r['episodes'] for r in s['evaluations']),
                       'training_conditions': len(s['training']), 'planner_conditions':len(s.get('planners',[]))}
    final_record_checks={}
    for name in families:
        final_path=root/f'evidence/{name}/analysis/final_verification.json'
        if not final_path.exists():continue
        certificate=read(final_path);snap=read(root/f'evidence/{name}/snapshot.json')
        actual={r['id']:r['records_sha256'] for r in snap['evaluations']}
        checked={r['id']:r['records_sha256'] for r in certificate['verified_evaluations']}
        if not certificate['passed'] or certificate['noncompleted_jobs'] or actual!=checked:
            raise ValueError('Final verification does not cover the exported study: '+name)
        if certificate['selected_environments'] is not None or certificate.get('selected_evaluation_split') is not None:
            raise ValueError('Final verification has a cohort filter: '+name)
        if certificate['job_registry_sha256']!=snap['job_registry_sha256']:raise ValueError('Final verification registry differs: '+name)
        if certificate.get('auditor_sha256')!=digest(root/'evidence/record_audits/code/baseline_verify.py'):
            raise ValueError('Final verification source differs: '+name)
        final_record_checks[name]={'episodes':certificate['physical_episodes_verified'],'checkpoints':certificate['experimental_checkpoints_verified']}
        if certificate['float32_goal_boundary_cases']:
            boundary=root/f'evidence/{name}/boundary_replay';proof=read(boundary/'summary.json');protocol=read(boundary/'protocol.json')
            if not proof['passed'] or proof['cases']!=certificate['float32_goal_boundary_cases'] or proof['full_audit_sha256']!=digest(final_path):
                raise ValueError('Unresolved goal-boundary precision cases: '+name)
            for rel,h in read(boundary/'source_manifest.json').items():
                if digest(boundary/'source'/rel)!=h:raise ValueError('Boundary replay source differs')
            expected={(c['job']['id'],c['index']):c for c in protocol['cases']};seen=set()
            if len(expected)!=proof['cases']:raise ValueError('Boundary protocol coverage differs')
            for i,row in enumerate(proof['rows']):
                if read(boundary/'cases'/f'{i:03d}.json')!=row:raise ValueError('Boundary replay aggregate differs')
                key=(row['job'],row['index'])
                if key in seen or key not in expected:raise ValueError('Boundary replay coverage differs')
                seen.add(key);case=snap['cases'][row['job']][row['index']]
                if row['records_sha256']!=actual[row['job']] or row['records_sha256']!=expected[key]['records_sha256']:
                    raise ValueError('Boundary source records differ')
                if row['trajectories_sha256']!=expected[key]['trajectories_sha256']:raise ValueError('Boundary action-trace source differs')
                if (row['task'],row['episode'],row['steps'],row['recorded_success'])!=(case['task'],case['episode'],case['steps'],case['success']):
                    raise ValueError('Boundary replay does not match the case ledger')
                if not row['passed'] or not row['simulator_observations_bitwise_equal'] or row['replayed_success']!=row['recorded_success']:
                    raise ValueError('Boundary replay failed')
                if row['replayed_success']!=bool(row['simulator_distance']<=row['goal_tolerance']):raise ValueError('Exact boundary predicate differs')
            if seen!=set(expected) or proof['steps']!=sum(r['steps'] for r in proof['rows']):raise ValueError('Boundary replay count mismatch')
            final_record_checks[name]['boundary_cases_resolved']=proof['cases']
    n_pairs = 0
    for name in [f for f in families if f!='round4']:
        snap=read(root/f'evidence/{name}/snapshot.json');index={r['id']:r for r in snap['evaluations']}
        keys=(('vs_original','vs_weighted') if name=='head_weight_isolation' else
              ('vs_original','vs_unweighted') if name=='planner_value_supervision' else
              ('vs_original','vs_joint','vs_actor_only','vs_actor_same_update_count','vs_joint_same_component_update_counts'))
        for row in read(root/f'evidence/{name}/paired_comparisons.json'):
            left = {(x['task'], x['episode']): x for x in snap['cases'][row['id']]}
            for key in keys:
                ref = row[key]
                if ref is None: continue
                right = {(x['task'], x['episode']): x for x in snap['cases'][ref['reference']]}
                if left.keys() != right.keys() or any(left[k]['identity_sha256'] != right[k]['identity_sha256'] for k in left):
                    raise ValueError('Unpaired comparison')
                gain = 100*(index[row['id']]['success']-index[ref['reference']]['success'])
                if abs(gain-ref['gain_pp']) > 1e-10: raise ValueError('Paired gain mismatch')
                if sum(left[k]['success'] and not right[k]['success'] for k in left) != ref['rescued']:
                    raise ValueError('Rescue count mismatch')
                if sum(right[k]['success'] and not left[k]['success'] for k in left) != ref['harmed']:
                    raise ValueError('Harm count mismatch')
                n_pairs += len(left)
    for row in read(root/'evidence/round4/original_reference.json')['rows']:
        if abs(sum(x['original_success'] for x in row['pairs'])/len(row['pairs'])-row['original_success']) > 1e-12:
            raise ValueError('Historical mean mismatch')
    if not read(root/'evidence/round4/analysis/verification.json')['passed']:
        raise ValueError('Round4 physical verification failed')
    weight_checks = None
    weight_root = root/'evidence/actor_weight_audit'
    if weight_root.exists():
        wa = read(weight_root/'analysis.json'); certificate = read(weight_root/'verification.json')
        max_error = 0.; draws = 0
        for row in wa['rows']:
            path = weight_root/'models'/f"{row['job']}.json"
            if digest(path) != row['summary_sha256']: raise ValueError('Actor-weight source differs')
            data = read(path)
            if not data['native_sampling_unchanged'] or not data['model_parameters_unchanged']:
                raise ValueError('Read-only weight contract failed')
            draws += data['samples']
            for head, aggregate in data['aggregate'].items():
                bands = data['by_future_goal_steps'][head]
                if sum(x['samples'] for x in bands) != aggregate['samples']: raise ValueError('Weight stratum count differs')
                mean = sum(x.get('weight_mean',0)*x['samples'] for x in bands)/aggregate['samples']
                if abs(mean-aggregate['weight_mean']) > 1e-5: raise ValueError('Weight stratum mean differs')
            for batch in data['gradient_comparisons']:
                max_error = max(max_error, *[v['max_abs_delta_to_native'] for v in batch['modes']['native']['modules'].values()])
        if draws != wa['sample_draws'] or max_error != certificate['native_actor_gradient_max_abs_error']:
            raise ValueError('Weight audit aggregate differs')
        weight_checks = {'models': len(wa['rows']), 'sample_draws': draws, 'native_gradient_max_abs_error': max_error}
    round5=read(root/'evidence/round5/snapshot.json')
    round5_index={r['id']:r for r in round5['evaluations']}
    record_checks=[]
    for path in sorted((root/'evidence/record_audits').glob('*_trace_verification.json')):
        certificate=read(path)
        if not certificate['passed']:raise ValueError('Saved record audit failed')
        episodes=steps=0
        for row in certificate['verified_evaluations']:
            result=round5_index[row['id']];cases=round5['cases'][row['id']]
            if result['records_sha256']!=row['records_sha256']:raise ValueError('Audited records differ from report')
            if row['episodes']!=len(cases) or row['steps']!=sum(c['steps'] for c in cases):
                raise ValueError('Record audit coverage differs')
            episodes+=row['episodes'];steps+=row['steps']
        if episodes!=certificate['physical_episodes_verified'] or steps!=certificate['environment_steps_verified']:
            raise ValueError('Record audit totals differ')
        record_checks.append({'file':path.name,'episodes':episodes,'steps':steps,
            'noncompleted_jobs':len(certificate['noncompleted_jobs'])})
    replay_checks=[]
    for folder in sorted((root/'evidence/replay_audits').glob('*')):
        protocol=read(folder/'protocol.json');certificate=read(folder/'summary.json')
        if not certificate['passed'] or certificate['failed']:raise ValueError('Saved replay audit failed')
        for rel,expected in read(folder/'source_manifest.json').items():
            if digest(folder/'code'/rel)!=expected:raise ValueError('Frozen replay audit code differs')
        count=conditions=steps=bitwise_actions=bitwise_observations=0;max_error=0.
        for model,selections in protocol['groups'].items():
            result=read(folder/'models'/f'{model}.json')
            if not result['passed']:raise ValueError('Model replay failed')
            expected={}
            for selection in selections:
                job=selection['job']['id'];cases=round5['cases'][job];conditions+=1
                chosen=[]
                for success in (True,False):
                    hits=[i for i,c in enumerate(cases) if c['success']==success]
                    if hits:chosen.append(hits[0])
                if chosen!=selection['case_indices']:raise ValueError('Replay selection rule differs')
                if selection['records_sha256']!=round5_index[job]['records_sha256']:
                    raise ValueError('Replay records differ from report')
                for index in chosen:
                    case=cases[index];expected[(job,case['task'],case['episode'])]=case
            seen=set()
            for row in result['rows']:
                key=(row['job'],row['task'],row['episode'])
                if key in seen or key not in expected:raise ValueError('Replay case duplicate or outside selection')
                seen.add(key);case=expected[key]
                if (row['success'],row['steps'])!=(case['success'],case['steps']):raise ValueError('Replay outcome differs')
                if row['records_sha256']!=round5_index[row['job']]['records_sha256']:raise ValueError('Replay source differs')
                if not row['simulator_observations_bitwise_equal'] or row['action_max_abs_error']>protocol['policy_action_tolerance']:
                    raise ValueError('Replay numeric contract failed')
                count+=1;steps+=row['steps'];bitwise_actions+=row['actions_bitwise_equal']
                bitwise_observations+=row['simulator_observations_bitwise_equal']
                max_error=max(max_error,row['action_max_abs_error'])
            if seen!=set(expected):raise ValueError('Replay omitted selected case')
        if (conditions,count)!=(protocol['conditions'],protocol['cases']):raise ValueError('Replay protocol counts differ')
        if (count,steps,max_error)!=(certificate['cases'],certificate['steps'],certificate['maximum_action_error']):
            raise ValueError('Replay summary differs')
        replay_checks.append({'cohort':folder.name,'conditions':conditions,'cases':count,'steps':steps,
            'bitwise_action_cases':bitwise_actions,'bitwise_observation_cases':bitwise_observations})
    interface_checks=None
    interface_root=root/'evidence/value_interface_audit'
    if interface_root.exists():
        interface=read(interface_root/'summary.json');protocol=read(interface_root/'protocol.json');queries=0
        for rel,expected in read(interface_root/'source_manifest.json').items():
            if digest(interface_root/'source'/rel)!=expected:raise ValueError('Interface auditor source differs')
        completed=set()
        for row in interface['rows']:
            folder=interface_root/'models'/row['model']
            if read(folder/'summary.json')!=row or not row['passed']:raise ValueError('Interface aggregate differs')
            if digest(folder/'queries.json')!=row['queries_sha256']:raise ValueError('Interface query selection differs')
            ledger=read(folder/'queries.json');n=protocol['queries_per_trajectory_set']
            if len(ledger)!=2*n or len({(q['source'],q['action_index']) for q in ledger})!=2*n:raise ValueError('Interface query coverage differs')
            if any(v!=0 for name,v in row['parameter_max_changes'].items() if 'actor' in name):raise ValueError('Interface actor was not frozen')
            if not row['native_and_midpoint_saved_actions_bitwise_reproduced']:raise ValueError('Interface native replay differs')
            native_id=f"eval__{row['model']}__native__pilot"
            reference={(x['task'],x['episode']):x for x in round5['cases'][native_id]}
            for condition,suffix in [('original','native__pilot'),('value_only_25k','value_then_actor__pilot_25000'),('actor_adapted_50k','value_then_actor__pilot_50000')]:
                ident=f"eval__{row['model']}__{suffix}";cases=round5['cases'][ident]
                result=next(x for x in row['paired_observed_outcomes'] if x['condition']==condition)
                if result['episodes']!=len(cases) or abs(result['success']-sum(x['success'] for x in cases)/len(cases))>1e-12:
                    raise ValueError('Interface outcome rate differs')
                if result['rescued']!=sum(x['success'] and not reference[(x['task'],x['episode'])]['success'] for x in cases):raise ValueError('Interface rescue count differs')
                if result['harmed']!=sum(not x['success'] and reference[(x['task'],x['episode'])]['success'] for x in cases):raise ValueError('Interface harm count differs')
                if condition=='actor_adapted_50k':continue
                if row['records_sha256'][condition]['records']!=round5_index[ident]['records_sha256']:raise ValueError('Interface trajectory records differ')
                locations={};offset=0
                for case in cases:
                    locations[(case['task'],case['episode'])]=(offset,case['steps']);offset+=case['steps']
                chosen=[q for q in ledger if q['source']==condition]
                if len(chosen)!=n:raise ValueError('Interface source split differs')
                for q in chosen:
                    offset,length=locations[(q['task'],q['episode'])]
                    if not 0<=q['step']<length or q['action_index']!=offset+q['step']:raise ValueError('Interface query lies outside saved case')
            completed.add(row['model']);queries+=len(ledger)
        if len(completed)!=interface['completed_models'] or completed|set(interface['remaining_models'])!=set(protocol['models']):
            raise ValueError('Interface model coverage differs')
        interface_checks={'completed_models':len(completed),'queries':queries,'remaining_models':interface['remaining_models']}
    completion_checks=None
    completion_file=root/'evidence/completion/experimental_completion_audit.json'
    if completion_file.exists():
        from collections import Counter
        completion=read(completion_file)
        if digest(root/'evidence/completion/code/baseline_completion_audit.py')!=completion['auditor_sha256']:
            raise ValueError('Completion-auditor code differs from saved audit')
        counts=dict(Counter(r['status'] for r in completion['checks']))
        if counts!=completion['counts'] or completion['experiment_checks_all_passed']!=all(r['status']=='passed' for r in completion['checks']):
            raise ValueError('Completion audit aggregates differ')
        completion_checks={'counts':counts,'experiment_checks_all_passed':completion['experiment_checks_all_passed']}
    if read(root/'package_state.json')['goal_complete'] and (completion_checks is None or not completion_checks['experiment_checks_all_passed']):
        raise ValueError('Final package claims completion with pending experimental checks')
    legacy_checks=None
    legacy=root/'evidence/legacy_hrm_framework'
    if legacy.exists():
        review=read(legacy/'review.json');verified=0
        for row in review['files']:
            if digest(legacy/row['file'])!=row['sha256']:raise ValueError('Historical HRM source copy differs')
            if row['matched_registered_code_hash']:
                prefix=row['file'].split('/')[0]
                legacy_manifest=(read(legacy/'base/source_manifest.json')['files'] if prefix=='base' else
                                 read(legacy/prefix/'protocol.json')['source_files'])
                if legacy_manifest[row['registered_member']]!=row['sha256']:raise ValueError('Historical HRM code differs from registration')
                verified+=1
        if verified!=review['registered_code_files_verified']:raise ValueError('Historical code count differs')
        flags=read(legacy/'base/flags.json');comparison=read(legacy/'comparison/protocol.json')
        if (flags['h_cycles'],flags['l_cycles'])!=(review['facts']['internal_hrm_cycles_in_this_recipe']['H'],review['facts']['internal_hrm_cycles_in_this_recipe']['L']):
            raise ValueError('Historical HRM iteration configuration differs')
        if not comparison['training']['no_Q_gradient_into_proposals']:raise ValueError('Historical proposal objective differs')
        legacy_checks={'registered_code_files_verified':verified,'copied_metadata_files':len(review['files'])-verified,
                       'scope':review['scope']}
    result = {'passed': True, 'scope': 'Portable links/assets, copied evidence, case scores, model-seed grouping and paired comparisons. Does not re-simulate trajectories or declare the research goal complete.',
        'local_links': local_links, 'external_optional_references': external_refs, 'external_assets': 0,
        'copied_files': len(manifest['copied']), 'paired_case_comparisons': n_pairs, 'rounds': stats,
        'actor_weight_audit': weight_checks,
        'record_audits':record_checks,'replay_audits':replay_checks,
        'final_record_audits':final_record_checks,
        'experimental_completion_audit':completion_checks,
        'value_interface_audit':interface_checks,
        'legacy_hrm_interface_review':legacy_checks,
        'research_goal_complete': read(root/'package_state.json')['goal_complete']}
    if seal:
        (root/'package-validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        files = sorted(p for p in root.rglob('*') if p.is_file() and p.relative_to(root).as_posix() != 'CHECKSUMS.sha256')
        (root/'CHECKSUMS.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(root).as_posix()}\n' for p in files))
    else:
        for line in (root/'CHECKSUMS.sha256').read_text().splitlines():
            expected, relative = line.split('  ', 1)
            if digest(root/relative) != expected: raise ValueError('Package checksum mismatch: '+relative)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args(); print(json.dumps(verify(args.root, args.seal), ensure_ascii=False))


if __name__ == '__main__': main()
