"""Can the existing value rank already executed equivalent-goal policy branches?"""
import numpy as np
from .common import read,write,status,sha256


def run(policy,output,config,campaign):
    a_path=campaign/'native_cpu'/policy.record['id']/'records.json'
    b_path=campaign/'goal_alias_cpu'/policy.record['id']/'records.json'
    a,b=read(a_path),read(b_path)
    s=np.asarray([x['initial_state'] for x in a],np.float32)
    g=np.asarray([x['policy_goal'] for x in a],np.float32)
    alias=np.asarray([x['policy_goal'] for x in b],np.float32)
    if not np.array_equal(g[:,:2],alias[:,:2]):raise ValueError('Goal XY changed.')
    va=np.asarray(policy.value(s,g));vb=np.asarray(policy.value(s,alias))
    ya=np.asarray([x['success'] for x in a]);yb=np.asarray([x['success'] for x in b])
    tol=1e-5*(1+np.maximum(np.abs(va),np.abs(vb)))
    pick_alias=vb>va+tol;ties=np.abs(vb-va)<=tol;discordant=ya!=yb
    selected=np.where(pick_alias,yb,ya)
    rows=[{'task':x['task'],'episode':x['episode'],'native_value':va[i],'alias_value':vb[i],
       'native_success':ya[i],'alias_success':yb[i],'select_alias':pick_alias[i],
       'tie':ties[i],'selected_success':selected[i]} for i,x in enumerate(a)]
    write(output/'records.json',rows)
    summary={'job':policy.record['id'],'n':len(a),'discordant_pairs':int(discordant.sum()),
      'discordant_nontie_pairs':int(np.sum(discordant&~ties)),
      'correct_on_discordant_nonties':int(np.sum(selected[discordant&~ties])),
      'native_successes':int(ya.sum()),'alias_successes':int(yb.sum()),
      'value_selected_successes':int(selected.sum()),'two_branch_oracle_successes':int(np.sum(ya|yb)),
      'native_records_sha256':sha256(a_path),'alias_records_sha256':sha256(b_path),
      'scope':'Retrospective, predeclared max-value selection between two already executed branches; tie retains native. Existing optimal/behavioral value is not guaranteed to evaluate the branch policy. No additional environment rollouts or training.'}
    write(output/'summary.json',summary);status(output,'completed',stage='goal_alias_scores',job=policy.record['id'])
