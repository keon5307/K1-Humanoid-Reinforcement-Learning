"""NN10 high hurdle curriculum. No simulation or checkpoint loading at import."""
import os,sys,time,json
from pathlib import Path
import torch
from nn09 import (make_world,release,validation,signature,summarize,HORIZON,OUT,
                  write,memory,D,save,Agent,reference,sha,collect,update)
SOURCE=Path(__file__).resolve().parent/'NN09_EXT2_train_YkkN5Dr8'
SEED=80100
STAGES=((.23,12,'step_12'),(.27,16,'step_28'),(.31,16,'step_44'),(.35,20,'final'))
SOURCE_HASH='b4f1e1fb7d0a4c5f06597915f88cfbc79505876dc654eff1819d0c182919259d'

def approved():
    if os.getenv('APPROVE_NN10_HIGH')!='YES' or sys.argv[1:]!=['train']:
        raise PermissionError('APPROVE_NN10_HIGH=YES required')

@torch.no_grad()
def warm(net,ref):
    result=json.loads((SOURCE/'result.json').read_text())
    assert (SOURCE/'status.txt').read_text().strip()=='COMPLETE' and not (SOURCE/'overflow.txt').stat().st_size
    assert result['global_step']==144 and sha(SOURCE/'final.pt')==result['sha']==SOURCE_HASH
    ck=torch.load(SOURCE/'final.pt',map_location='cpu',weights_only=True)
    assert (ck['global_step'],ck['height'],ck['base_sha'])==(144,.20,sha(os.environ['ONNX']))
    net.load_state_dict(ck['net'],strict=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    assert all(torch.equal(t,ref.state_dict()[k]) for k,t in net.actor.base.state_dict().items())
    head=net.actor.res[-1]
    # First-order continuity around zero; tanh saturation makes this approximate.
    head.weight.mul_(0.9/2.2)
    head.bias.mul_(0.9/2.2)

def train():
    approved()
    assert HORIZON==128
    torch.backends.cuda.matmul.allow_tf32=False
    ref=reference()
    net=Agent('R',ref)
    warm(net,ref)
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    torch.manual_seed(SEED)
    gen=torch.Generator(device=D).manual_seed(SEED+1)
    mix=torch.Generator(device=D).manual_seed(SEED+2)
    write('setup.json',dict(source=str(SOURCE),source_sha=SOURCE_HASH,source_step=144,
          head_ratio=.9/2.2,optimizer='fresh Adam, shared across stages',train_seed=SEED,
          validation_seed=75001,stages=STAGES,n=512,horizon=128,action_bound=4.,residual_bound=2.2))
    history,results=[],{}
    offset=0
    for stage,(height,count,label) in enumerate(STAGES,1):
        w=make_world(512,height)
        try:
            run_stage(w,net,ref,opt,stage,offset,height,count,label,history,gen,mix)
            offset+=count
            results[f'validation_{offset}']=validation(w,net,ref,offset)
            write('evaluations.json',results)
        finally:
            w.env.close()
            del w
            release()
    assert offset==64 and len(results)==4
    write('result.json',dict(mode='train',source_step=144,updates=64,global_step=64,
          height=.35,seed=SEED,n=512,validation_seed=75001,evals=results,stages=STAGES,
          transitions=64*512*128,final=results['validation_64'],sha=sha(OUT/'final.pt')))

def run_stage(w,net,ref,opt,stage,offset,height,count,label,history,gen,mix):
    approved()
    seed=SEED
    net.train()
    state=w.begin(seed)
    init=signature(w,state)
    actions=[]
    for step in range(1,count+1):
        tic=time.monotonic()
        idx=offset+step
        state,batch,tr=collect(w,state,net,HORIZON,gen)
        actions.append(batch[2].reshape(HORIZON,w.n,23).cpu())
        metrics=update(net,ref,batch,opt,mix)
        with torch.no_grad():
            x=batch[0]
            near=batch[8]
            sq=net.actor.delta(x).square().mean(1)
            def rms(mask):
                return float(((sq*mask).sum()/mask.sum().clamp_min(1.)).sqrt())
            far_rmse,near_rmse=rms(1.-near),rms(near)
            if not (0<=far_rmse<=2.20001 and 0<=near_rmse<=2.20001):
                raise FloatingPointError('invalid residual')
        row=dict(stage=stage,height=height,seed=seed,step=step,global_step=idx,initial=init,
                 transitions=w.n*HORIZON*idx,ppo=metrics,ref_rmse_far=far_rmse,ref_rmse_near=near_rmse,
                 std_mean=float(net.logstd.detach().clamp(-3.2,-1.4).exp().mean()),
                 clip_action_fraction=float((batch[2].abs()>4.).float().mean()),
                 steps_per_s=w.n*HORIZON/(time.monotonic()-tic),memory=memory(),
                 terms=dict(zip(w.names,tr.mean(0).tolist())),
                 episodes=summarize(w,f'episodes_{idx}'),trace=w.flush(f'train_{idx}'))
        assert row['trace']['outside_nonzero']==0
        history.append(row)
        write('history.json',history)
        print(stage,step,metrics,flush=True)
        if step==count:
            stem=label
            torch.save(dict(net=net.state_dict(),actor=net.actor.state_dict(),arm='R_V3',stage=stage,
                            height=height,step=idx,stage_step=step,global_step=idx,obs='actor80 + raw terrain77 metres',
                            base_sha=sha(os.environ['ONNX'])),OUT/(stem+'.pt'))
            save(OUT/f'update_{idx:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(None,None))
            torch.save(dict(hold=w.hold,loaded=w.loaded,bar_hits=w.bar_hits,seen_landing=w.seen_landing,
                            bar_forces=[s.data.force_history for s,_ in w.sensors]),OUT/f'bar_state_{idx:02}.pt')


if __name__=='__main__':
    train()
