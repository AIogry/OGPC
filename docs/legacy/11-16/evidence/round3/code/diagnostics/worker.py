import argparse
import traceback
from pathlib import Path

from .common import read, status, write, sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--job',required=True)
    parser.add_argument('--phase',choices=('screen','native','goal_alias','oracle_route','native_cpu','goal_alias_cpu','oracle_route_cpu','point_field','action_gain2_cpu','point_counterfactual_cpu','local_witness_cpu','local_scale_cpu','goal_alias_scores','flat_probe','flat_decode_cpu','generalization_cpu'),required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--episodes',type=int)
    parser.add_argument('--platform',choices=('gpu','cpu'))
    parser.add_argument('--oracle-lookahead',type=float)
    parser.add_argument('--counterfactual-prefix',type=int,default=25)
    parser.add_argument('--decoder',choices=('noise_iid','noise_hold10','q_local','random_local','q_grid','retrieval_adv','retrieval_random','retrieval_mean'))
    parser.add_argument('--episode-start',type=int,default=0)
    parser.add_argument('--diagnostic',choices=('reverse','graph_policy','graph_reference','reverse_reference','fixed1','fixed2','periodic','stalled','fast_periodic','action_mean'))
    args=parser.parse_args()
    args.platform=args.platform or ('cpu' if args.phase.endswith('_cpu') else 'gpu')
    if args.phase.endswith('_cpu') and args.platform!='cpu':parser.error('CPU protocol requires --platform cpu.')
    config=read(args.campaign/'config.json')
    record=next(r for r in read(args.campaign/'inventory.json')['selected'] if r['id']==args.job)
    output=args.output or args.campaign/args.phase/args.job
    output.mkdir(parents=True,exist_ok=False)
    status(output,'running',stage='load_checkpoint',job=args.job)
    try:
        from .adapter import Policy
        policy=Policy(record,platform=args.platform)
        write(output/'identity.json',{'checkpoint':record,'arguments':vars(args),'devices':[str(x) for x in policy.jax.devices()],
             'diagnostic_sources':{str(p.relative_to(Path(__file__).parent.parent)):sha256(p)
                for p in Path(__file__).parent.glob('*.py')}})
        if args.phase=='generalization_cpu':
            from .generalization import run
            run(policy,output,config,args.campaign,args.diagnostic,args.episodes,args.episode_start)
        elif args.phase=='flat_probe':
            from .flat_probe import run
            run(policy,output,config)
        elif args.phase=='flat_decode_cpu':
            from .flat_decode import run
            run(policy,output,config,args.decoder,args.episodes,args.episode_start)
        elif args.phase=='goal_alias_scores':
            from .goal_alias_scores import run
            run(policy,output,config,args.campaign)
        elif args.phase=='local_scale_cpu':
            from .local_scale import run
            run(policy,output,config,args.campaign)
        elif args.phase=='local_witness_cpu':
            from .local_witness import run
            run(policy,output,config)
        elif args.phase=='point_counterfactual_cpu':
            from .point_counterfactual import run
            # run() owns directory creation to make accidental overwrites fail.
            # The worker already created and registered this directory, so use
            # one explicit child for the intervention records.
            run(policy,args.campaign,output/'interventions',prefix=args.counterfactual_prefix)
            write(output/'summary.json',read(output/'interventions/summary.json'))
            status(output,'completed',stage='point_counterfactual',job=record['id'])
        elif args.phase=='point_field':
            from .point_field import run
            run(policy,output,config)
        elif args.phase=='screen':
            from .screen import screen
            screen(policy,output,config)
        else:
            from .rollouts import run
            run(policy,output,config,args.phase.removesuffix('_cpu'),args.episodes,args.oracle_lookahead)
    except BaseException as error:
        status(output,'failed',job=args.job,error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        if 'policy' in locals():policy.env.close()


if __name__=='__main__':main()
