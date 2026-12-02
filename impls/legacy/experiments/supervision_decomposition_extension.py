"""Registered SPOOL4 extension, reusing the matched student and evaluator."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from impls.runtime.artifacts import baseline_artifact, read, write, sha, stamp, dependencies, worker_source
from impls.legacy.utils.supervision_sources import freeze_stage, verify_snapshot
from impls.legacy.experiments.supervision_decomposition_runner import identity, state, child_environment, device_busy
from impls.legacy.utils.supervision_decomposition_training import train
from impls.legacy.utils.supervision_decomposition_pool import generate_pool
from impls.legacy.evaluation.supervision_decomposition_rollouts import evaluate,preflight
from impls.legacy.utils.supervision_action_distillation import produce_labels,train as train_actions

from impls.runtime.sources import ogpc_root

PROJECT = ogpc_root()
FILES = ['impls/legacy/experiments/supervision_decomposition_extension.py',
         'impls/legacy/utils/supervision_decomposition_training.py',
         'impls/legacy/utils/supervision_decomposition_pool.py',
         'impls/legacy/utils/supervision_decomposition_labels.py',
         'impls/legacy/utils/supervision_decomposition.py',
         'impls/legacy/utils/supervision_action_distillation.py',
         'impls/runtime/artifacts.py',
         'impls/legacy/evaluation/supervision_decomposition_rollouts.py',
         'tests/graphs/test_supervision_decomposition.py']


def prepare(root):
    root = Path(root)
    dependencies(root)
    stats = read(root / 'analysis/paired_statistics_confirmation.json')
    audit = read(root / 'analysis/trace_audit_confirmation.json')
    if not audit['passed'] or audit['episodes'] != 9600: raise ValueError('Fixed A confirmation must be audited first')
    gains = {m: d['mean_success']['G4']-d['mean_success']['S4'] for m,d in stats['executors'].items()}
    if max(gains.values()) <= 0: raise ValueError('Registered SPOOL4 entry condition not met')
    import unittest
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(PROJECT/'tests'), pattern='test_supervision_decomposition.py'))
    if not result.wasSuccessful(): raise ValueError('Source/route contracts failed')
    ext = root / 'extensions/SPOOL4'
    ext.mkdir(parents=True, exist_ok=False)
    cfg = read(root / 'config.json')
    models = [x for x in read(root/'inventory.json')['selected'] if x['method'] in cfg['core_executors']]
    jobs = [{'id': 'labels__SPOOL4', 'kind': 'labels', 'output': 'labels/SPOOL4', 'requires': []}]
    for seed in cfg['seeds']:
        jobs.append({'id': f'train__SPOOL4__s{seed}', 'kind': 'train', 'seed': seed,
                     'output': f'jobs/train__SPOOL4__s{seed}', 'requires': ['labels__SPOOL4']})
    for split in ['pilot', 'confirmation']:
        for model in models:
            for condition in ['S4', 'SPOOL4', 'G4']:
                ident = f'eval__{model["id"]}__{condition}__SPOOL4_{split}'
                jobs.append({'id': ident, 'kind': 'eval', 'model': model['id'], 'seed': model['seed'],
                    'condition': condition, 'split': split, 'output': 'evaluations/'+ident,
                    'requires': [f'train__SPOOL4__s{model["seed"]}'] if condition == 'SPOOL4' else []})
    freeze_execution(ext)
    allocation = read(root/'protocol.json')['allocation']
    protocol = {'registered_at': stamp(), 'condition': 'SPOOL4', 'entry_G4_minus_S4': gains,
        'entry_evidence_sha256': sha(root/'analysis/paired_statistics_confirmation.json'),
        'episodes_enumerated': 500, 'selection': 'Exhaustively minimize the complete route cost among all500 episode edge graphs. Ascending episode ID breaks cost ties (frozen tolerance); within episode retain frozen sorted-CSR routing.',
        'state_representation': 'Same original0.5m nodes, actual-bin attachment, directed edge costs, common4m readout.',
        'queries': 520000, 'training_queries': 500000, 'validation_queries': 20000,
        'training_networks': 3, 'training_updates_per_network': 30000, 'total_new_updates': 90000,
        'conditions': ['S4', 'SPOOL4', 'G4'], 'executors': cfg['core_executors'], 'seeds': cfg['seeds'],
        'allocation': {s: allocation['SPOOL4_'+s] for s in ['pilot','confirmation']},
        'official_episodes': 4500, 'pilot_episodes': 900, 'confirmation_episodes': 3600,
        'confirmation_rule': 'All18 fixed confirmation cells run after all18 pilot cells finish; no performance-based selection or tuning.',
        'comparison_pairs': [['SPOOL4','S4'], ['G4','SPOOL4']],
        'statistics': read(root/'protocol.json')['statistics'],
        'scope': 'Best whole single-episode path under the shared abstraction, not restricted to chronological continuous record segments. This isolates a stronger single-record reference but does not prove physical-state stitching.',
        'source_manifest_sha256': sha(ext/'source_manifest.json')}
    write(ext / 'protocol.json', protocol)
    write(ext / 'jobs.json', jobs)
    write(ext / 'registration.json', {n: sha(ext/n) for n in ['protocol.json','jobs.json','source_manifest.json']})
    return protocol


def prepare_reuse(root):
    root=Path(root);dependencies(root)
    decision=read(root/'analysis/post_SPOOL4_decision.json');cfg=read(root/'config.json')
    methods=decision['C_additional_executors'];conditions=decision['C_reuse_conditions']
    if set(methods)!={'gciql','hiql','crl','qrl','gcbc'} or conditions!=['NATIVE','SPOOL4','G4']:
        raise ValueError('C reuse selection differs from the post-SPOOL4 decision')
    ext=root/'extensions/C_reuse';ext.mkdir(parents=True,exist_ok=False)
    models=[m for m in read(root/'inventory.json')['selected'] if m['method'] in methods]
    if len(models)!=15:raise ValueError('C must cover all five executors and all three seeds')
    jobs=[]
    for model in models:
        old=baseline_artifact(cfg['origin'])/'jobs'/f'eval__{model["id"]}__native__pilot'
        if not (old/'trajectories.npz').exists():raise FileNotFoundError('Old native reproduction required: '+str(old))
        ident='preflight_C_reuse__'+model['id'];jobs.append({'id':ident,'kind':'cpu_preflight','model':model['id'],
            'output':'jobs/'+ident,'requires':[]})
    for split in ['pilot','confirmation']:
        for model in models:
            for condition in conditions:
                ident=f'eval__{model["id"]}__{condition}__C_reuse_{split}'
                jobs.append({'id':ident,'kind':'eval','model':model['id'],'seed':model['seed'],'condition':condition,
                    'split':split,'output':'evaluations/'+ident,'requires':['preflight_C_reuse__'+model['id']]})
    freeze_execution(ext)
    allocation=read(root/'protocol.json')['allocation']
    protocol={'registered_at':stamp(),'phase':'C_reuse','conditions':conditions,'executors':methods,'seeds':cfg['seeds'],
        'selection_decision_sha256':sha(root/'analysis/post_SPOOL4_decision.json'),
        'allocation':{s:allocation['C_reuse_'+s] for s in ['pilot','confirmation']},
        'comparison_pairs':[['SPOOL4','NATIVE'],['G4','NATIVE'],['G4','SPOOL4']],
        'official_episodes':11250,'pilot_episodes':2250,'confirmation_episodes':9000,'old_native_reproduction_episodes':75,
        'new_training_updates':0,'new_predictors':0,'reuse':'The same six already-trained SPOOL4/G4 students are reused, seed-paired, across all five additional executors.',
        'fixed_matrix':'All45 pilot and45 confirmation cells run; no performance-based removal of methods or conditions.',
        'statistics':{**read(root/'protocol.json')['statistics'],
                      'multiple_testing':'No p-values planned; any added tests must apply Holm across3contrasts x5executors.'},
        'scope':'Same-map Point transfer across frozen execution algorithms. No new body/map generalization claim. Paired-model episode intervals are not independent-training-run confidence intervals.'}
    write(ext/'protocol.json',protocol);write(ext/'jobs.json',jobs)
    write(ext/'registration.json',{n:sha(ext/n) for n in ['protocol.json','jobs.json','source_manifest.json']})
    return protocol


def freeze_execution(ext):
    freeze_stage(ext/'source', FILES)


def prepare_bank_evaluation(root):
    root=Path(root);ext=root/'extensions/C_bank';cfg=read(root/'config.json');protocol=read(ext/'protocol.json');bank=read(ext/'bank.json')
    if read(ext/'bank/status.json')['status']!='completed':raise ValueError('Task bank incomplete')
    models=[m for m in read(root/'inventory.json')['selected'] if m['method'] in protocol['executors']]
    if len(bank['records'])!=bank['pairs']:raise ValueError('Bank size mismatch')
    jobs=[]
    for model in models:
        for condition in protocol['conditions']:
            ident=f'eval__{model["id"]}__{condition}__C_bank_confirmation'
            jobs.append({'id':ident,'kind':'eval','model':model['id'],'seed':model['seed'],'condition':condition,
                         'split':'confirmation','output':'evaluations/'+ident,'requires':[]})
    freeze_execution(ext);write(ext/'jobs.json',jobs)
    write(ext/'evaluation_protocol.json',{'registered_at':stamp(),'bank_sha256':sha(ext/'bank.json'),'actual_pairs':bank['pairs'],
        'coverage_counts':bank['coverage_counts'],'jobs':len(jobs),'physical_episodes':len(jobs)*bank['pairs'],
        'conditions':protocol['conditions'],'executors':protocol['executors'],'seeds':protocol['seeds'],
        'evaluation_role':'Fixed independent same-map task-combination bank; all cells run, no pilot promotion.',
        'task_construction':'Temporarily replace only the frozen evaluator task-list constructor with bank IDs and original seed derivation; use its initializer hook to set recordedXY,zero velocity,and bank goal. The physical stepping/evaluation loop is shared.'})
    write(ext/'registration.json',{n:sha(ext/n) for n in ['protocol.json','evaluation_protocol.json','jobs.json','source_manifest.json','bank.json']})
    return read(ext/'evaluation_protocol.json')


def prepare_actions(root):
    root=Path(root);ext=root/'extensions/C_action';ext.mkdir(parents=True,exist_ok=False);cfg=read(root/'config.json')
    selection=read(root/'analysis/post_SPOOL4_decision.json')
    if not selection['C_action_teacher'].startswith('G4'):raise ValueError('Changed interface teacher')
    allocation=read(root/'protocol.json')['allocation']
    protocol={'registered_at':stamp(),'phase':'C_action','conditions':['NATIVE','G4','ACTION_G4'],
        'executors':cfg['core_executors'],'seeds':cfg['seeds'],'selection_decision_sha256':sha(root/'analysis/post_SPOOL4_decision.json'),
        'teacher':'Original complete executor at temperature0, queried on actual dataset state and exact G4 supervised goal, not on the learned G4 prediction or on the original final goal.',
        'teacher_key_seed':38112026,'teacher_queries_per_model':520000,'training_queries':500000,'validation_queries':20000,
        'student_input':'Common normalized(s,original g,g-s), six inputs','student_output':'Two raw action coordinates, clip to original[-1,1] only for deployment',
        'new_networks':6,'updates_per_network':30000,'total_new_updates':180000,'milestones':[10000,30000],
        'hidden_dims':[256,256,256],'activation':'GELU','batch_size':256,'learning_rate':.0003,'optimizer':'Adam','loss':'MSE against teacher actions, no raw-behavior BC targets',
        'matching':'Same initialization,500k query bank,and batch-index stream as the original outer regression MLP. Match the student network size, not total deployed outer-MLP-plus-executor capacity.',
        'allocation':{s:allocation['C_action_distillation_'+s] for s in ['pilot','confirmation']},
        'comparison_pairs':[['ACTION_G4','G4'],['ACTION_G4','NATIVE']],
        'physical_episodes':4500,'pilot_episodes':900,'confirmation_episodes':3600,
        'statistics':{**read(root/'protocol.json')['statistics'],'multiple_testing':'No p-values planned; any added tests must correct all4 primary interface contrasts.'},
        'scope':'One interface replacement only. Direct student deploys without calling the original policy. The G4 reference retains its original complete-policy outer interface. All conditions use unchanged official task goals,budget,and success definition.'}
    write(ext/'protocol.json',protocol);jobs=[]
    models=[m for m in read(root/'inventory.json')['selected'] if m['method'] in cfg['core_executors']]
    for m in models:
        label='actions_label__'+m['id'];train='action__'+m['id']
        jobs.append({'id':label,'kind':'action_labels','model':m['id'],'output':'labels/ACTION_G4__'+m['id'],'requires':[]})
        jobs.append({'id':train,'kind':'action_train','model':m['id'],'output':'jobs/'+train,'requires':[label]})
    for split in ['pilot','confirmation']:
        for m in models:
            for condition in protocol['conditions']:
                ident=f'eval__{m["id"]}__{condition}__C_action_{split}'
                jobs.append({'id':ident,'kind':'eval','model':m['id'],'seed':m['seed'],'condition':condition,'split':split,
                    'output':'evaluations/'+ident,'requires':['action__'+m['id']] if condition=='ACTION_G4' else []})
    freeze_execution(ext);write(ext/'jobs.json',jobs)
    write(ext/'registration.json',{n:sha(ext/n) for n in ['protocol.json','jobs.json','source_manifest.json']})
    return protocol


def prepare_bank_action(root):
    root=Path(root);ext=root/'extensions/C_bank_action';ext.mkdir(parents=True,exist_ok=False);cfg=read(root/'config.json')
    bank=read(root/'extensions/C_bank/bank.json')
    protocol={'registered_at':stamp(),'phase':'C_bank_action','conditions':['ACTION_G4'],'executors':cfg['core_executors'],'seeds':cfg['seeds'],
        'bank_reference':'extensions/C_bank/bank.json','bank_sha256':sha(root/'extensions/C_bank/bank.json'),
        'trigger':'Direct students substantially improved official-task confirmation. Add an interface transfer check on the already fixed bank, without training or changing any bank/model/hyperparameter.',
        'trigger_results_sha256':sha(root/'analysis/paired_statistics_C_action_confirmation.json'),
        'registration_scope':'Additional exploratory transfer condition, registered after official interface results and after other conditions on the fixed bank had run. It is not presented as an original bank condition.',
        'pairs':bank['pairs'],'new_physical_episodes':bank['pairs']*6,'new_training_updates':0,
        'comparisons':['ACTION_G4 versus matched G4','ACTION_G4 versus matched NATIVE'],
        'bootstrap':'Use the same directed-pair clusters and fixed-model scope as the original bank; retain all models and both coverage classes.'}
    write(ext/'protocol.json',protocol);jobs=[]
    for model in read(root/'inventory.json')['selected']:
        if model['method'] not in cfg['core_executors']:continue
        ident=f'eval__{model["id"]}__ACTION_G4__C_bank_action_confirmation'
        jobs.append({'id':ident,'kind':'eval','model':model['id'],'seed':model['seed'],'condition':'ACTION_G4',
                     'split':'confirmation','output':'evaluations/'+ident,'requires':[]})
    freeze_execution(ext);write(ext/'jobs.json',jobs)
    write(ext/'registration.json',{n:sha(ext/n) for n in ['protocol.json','jobs.json','source_manifest.json']})
    return protocol


def check(root,extension='SPOOL4'):
    root = Path(root); ext = root/'extensions'/extension
    for name, digest in read(ext/'registration.json').items():
        if sha(ext/name) != digest: raise ValueError(extension+' registration changed: '+name)
    verify_snapshot(ext/'source', ext/'source_manifest.json')
    dependencies(root)
    return ext


def worker(root, ident, extension='SPOOL4'):
    root = Path(root).resolve(); ext = check(root,extension)
    job = next(j for j in read(ext/'jobs.json') if j['id'] == ident)
    out = root/job['output']
    if out.exists(): raise FileExistsError('Immutable '+extension+' output already exists: '+str(out))
    try:
        if job['kind'] == 'cpu_preflight':preflight(root,job['model'],native_only=True,output=out)
        elif job['kind'] == 'action_labels':produce_labels(root,job['model'])
        elif job['kind'] == 'action_train':train_actions(root,job['model'])
        elif job['kind'] == 'labels': generate_pool(root)
        elif job['kind'] == 'train': train(root, 'SPOOL4', job['seed'], extension='SPOOL4')
        else:
            registration=read(ext/'protocol.json')
            if extension in ('C_bank','C_bank_action'):
                bank_ext=root/'extensions/C_bank';bank=read(bank_ext/'bank.json');bank_registration=read(bank_ext/'protocol.json')
                interval=[bank_registration['bank_episode_base'],bank_registration['bank_episode_base']+int((bank['pairs']+4)//5)-1]
            else:interval = registration['allocation'][job['split']]
            evaluate(root, job['model'], job['condition'], extension+'_'+job['split'], out,
                     episode_start=interval[0], episodes=interval[1]-interval[0]+1,
                     bank=root/'extensions/C_bank/bank.json' if extension in ('C_bank','C_bank_action') else None,
                     action_checkpoint=root/'jobs'/('action__'+job['model'])/'checkpoint_30000.pkl' if job['condition']=='ACTION_G4' else None)
    except BaseException as error:
        write(out/'status.json', {'status': 'failed', 'updated_at': stamp(), 'pid': os.getpid(),
              'error': repr(error), 'numerical_failure': isinstance(error, FloatingPointError), 'traceback': traceback.format_exc()})
        raise


def execute(root,extension='SPOOL4'):
    root = Path(root).resolve(); ext = check(root,extension)
    cfg = read(root/'config.json'); jobs = read(ext/'jobs.json')
    if read(root/'launcher.json')['status'] != 'completed': raise ValueError('Wait for fixed A scheduler to finish before sharing CPU slots')
    lock = (ext/'launcher.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (ext/'logs').mkdir(exist_ok=True)
    live = []; cores = sorted(os.sched_getaffinity(0)); own = identity(os.getpid()); began = time.monotonic()
    while True:
        for item in list(live):
            code = item['process'].poll()
            if code is None: continue
            item['stream'].close(); live.remove(item)
            if code != 0 or state(root,item['job']) != 'completed':
                write(ext/'launcher.json', {'status':'failed', 'updated_at':stamp(), 'job':item['job']['id'], 'exit_code':code, 'launcher':own})
                for child in live: child['process'].wait(); child['stream'].close()
                raise RuntimeError('Preserved extension failure: '+item['job']['id'])
        states = {j['id']:state(root,j) for j in jobs}
        # A child may write its intermediate completed marker before finishing
        # provenance metadata. Dependencies wait for process completion too.
        for item in live: states[item['job']['id']] = 'running'
        if 'failed' in states.values(): raise RuntimeError('Preserved failed output needs diagnosis')
        if all(s == 'completed' for s in states.values()):
            write(ext/'launcher.json', {'status':'completed', 'updated_at':stamp(), 'launcher':own, 'live':[], 'completed':len(jobs), 'wall_seconds':time.monotonic()-began})
            return
        pilot_done = all(states[j['id']] == 'completed' for j in jobs if j['kind']=='eval' and j['split']=='pilot')
        active = {x['job']['id'] for x in live}; own_pids = {x['process'].pid for x in live}
        for job in jobs:
            if states[job['id']] != 'queued' or job['id'] in active or any(states[r] != 'completed' for r in job['requires']): continue
            if job['kind']=='eval' and job['split']=='confirmation' and not pilot_done: continue
            gpu = job['kind'] in ('train','action_train')
            available = [s for s in range(2 if gpu else cfg['cpu_evaluation_workers']) if s not in {x['slot'] for x in live if x['gpu']==gpu}]
            if gpu: available = [s for s in available if not device_busy(cfg,s,own_pids)]
            if not available: continue
            slot = available[0]; affinity = cores[(slot if gpu else slot+2)::6]
            env = child_environment(root,slot if gpu else None)
            cmd = ['taskset','-c',','.join(map(str,affinity)),sys.executable,'-u','-m',
                   'impls.legacy.experiments.supervision_decomposition_extension','worker','--root',str(root),'--job',job['id'],'--extension',extension]
            stream = (ext/'logs'/(job['id']+'.log')).open('x')
            process = subprocess.Popen(cmd,cwd=worker_source(),env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            live.append({'job':job,'process':process,'stream':stream,'identity':identity(process.pid),'slot':slot,'gpu':gpu})
            active.add(job['id']); own_pids.add(process.pid)
            print('STARTED',job['id'],process.pid,'gpu' if gpu else 'cpu',slot,flush=True)
        write(ext/'launcher.json', {'status':'running','updated_at':stamp(),'launcher':own,
            'live':[{'id':x['job']['id'],'slot':x['slot'],'gpu':x['gpu'],**x['identity']} for x in live],
            'counts':dict(Counter(states.values())),'wall_seconds':time.monotonic()-began})
        time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','execute','worker'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job')
    parser.add_argument('--extension',choices=['SPOOL4','C_reuse','C_bank','C_action','C_bank_action'],default='SPOOL4')
    args = parser.parse_args()
    if args.action == 'prepare': print({'SPOOL4':prepare,'C_reuse':prepare_reuse,'C_bank':prepare_bank_evaluation,'C_action':prepare_actions,'C_bank_action':prepare_bank_action}[args.extension](args.root))
    elif args.action == 'execute': execute(args.root,args.extension)
    else: worker(args.root,args.job,args.extension)
