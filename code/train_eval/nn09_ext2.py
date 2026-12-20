"""NN09 extension. Continue model, Adam and RNG streams; start a fresh 20 cm world."""
import os,sys,time,json,random
from pathlib import Path
import numpy as np
import torch
from nn09 import (make_world,release,validation,signature,summarize,HORIZON,OUT,
                  write,memory,D,save,Agent,reference,sha,collect,update)
from state_io import same

SOURCE=Path(__file__).resolve().parent/'NN09_EXT_train_wleUMpj9'
START=96
SEED=79500
CHECKS=(108,120,132,144)

def approved():
    if os.getenv('APPROVE_NN09_EXT2')!='YES' or sys.argv[1:]!=['train']:
        raise PermissionError('Explicit NN09_EXT2 training approval required')

def load_source(net,opt):
    assert (SOURCE/'status.txt').read_text().strip()=='COMPLETE'
    assert (SOURCE/'overflow.txt').stat().st_size==0
    result=json.loads((SOURCE/'result.json').read_text())
    assert result['global_step']==START and result['height']==.20 and result['updates']==48 and result['n']==512
    assert sha(SOURCE/'final.pt')==result['sha']=='0083509b2cfbf2da38bc6811e3697a81c7bf7f25b8bb305680d37a26dc8dfbdc'
    assert sha(SOURCE/'update_96.pt')=='7982b59c94ba3a3a268616c04d220722378f668cb034e9e7816d579fa9f211d3'
    f=torch.load(SOURCE/'final.pt',weights_only=True,map_location='cpu')
    ck=torch.load(SOURCE/'update_96.pt',weights_only=True,map_location='cpu')
    assert (f['global_step'],f['height'],f['stage'],f['base_sha'])==(START,.20,3,sha(os.environ['ONNX']))
    assert ck['manifest']==sha(SOURCE/'SHA256SUMS')==sha('NN09_EXT_ORIGINAL.sha256')
    assert ck['history'][-1]['global_step']==START and ck['n']==512
    assert same(f['net'],ck['net']) and ck['optimizer']['state']
    net.load_state_dict(f['net'],strict=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    opt.load_state_dict(ck['optimizer'])
    return ck['rng']

def restore_streams(r,gen,mix):
    torch.set_rng_state(r['torch'])
    torch.cuda.set_rng_state_all(r['cuda'])
    gen.set_state(r['gen'])
    mix.set_state(r['mix'])
    random.setstate(r['python'])
    alg,keys,pos,g,c=r['numpy']
    np.random.set_state((alg,np.asarray(keys,dtype=np.uint32),pos,g,c))

def train():
    approved()
    torch.backends.cuda.matmul.allow_tf32=False
    assert HORIZON==128
    ref=reference()
    net=Agent('R',ref)
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    streams=load_source(net,opt)
    write('setup.json',dict(source=str(SOURCE),source_sha=sha(SOURCE/'final.pt'),
          model_optimizer_rng_restored=True,environment_reset=True,train_seed=SEED,
          validation_seed=75001,checkpoints=CHECKS,n=512,height=.20,horizon=128))
    w=make_world(512,.20)
    try:
        extend(w,net,ref,opt,streams)
        results={}
        for idx in CHECKS:
            path=OUT/('final.pt' if idx==CHECKS[-1] else f'step_{idx}.pt')
            ck=torch.load(path,map_location=D,weights_only=True)
            assert ck['global_step']==idx
            net.load_state_dict(ck['net'],strict=True)
            results[f'step_{idx}']=validation(w,net,ref,idx)
            write('evaluations.json',results)
        write('result.json',dict(mode='train',source_step=START,updates=48,global_step=CHECKS[-1],
              height=.20,seed=SEED,n=512,validation_seed=75001,evals=results,
              transitions=48*512*128,total_transitions=CHECKS[-1]*512*128,
              final=results['step_144'],sha=sha(OUT/'final.pt')))
    finally:
        w.env.close()
        del w
        release()

def extend(w,net,ref,opt,streams):
    approved()
    stage,height,seed=3,.20,SEED
    history=[]
    net.train()
    gen=torch.Generator(device=D)
    mix=torch.Generator(device=D)
    state=w.begin(seed)
    restore_streams(streams,gen,mix)
    init=signature(w,state)
    actions=[]
    for idx in range(START+1,CHECKS[-1]+1):
        step=idx
        tic=time.monotonic()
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
            if not (0<=far_rmse<=.90001 and 0<=near_rmse<=.90001):
                raise FloatingPointError('invalid residual')
        row=dict(stage=stage,height=height,seed=seed,step=step,global_step=idx,initial=init,
                 transitions=w.n*HORIZON*idx,ppo=metrics,ref_rmse_far=far_rmse,ref_rmse_near=near_rmse,
                 std_mean=float(net.logstd.detach().clamp(-3.2,-1.6).exp().mean()),
                 clip_action_fraction=float((batch[2].abs()>4.).float().mean()),
                 steps_per_s=w.n*HORIZON/(time.monotonic()-tic),memory=memory(),
                 terms=dict(zip(w.names,tr.mean(0).tolist())),
                 episodes=summarize(w,f'episodes_{idx}'),trace=w.flush(f'train_{idx}'))
        assert row['trace']['outside_nonzero']==0
        history.append(row)
        write('history.json',history)
        print(stage,step,metrics,flush=True)
        if idx in CHECKS:
            stem='final' if idx==CHECKS[-1] else f'step_{idx}'
            torch.save(dict(net=net.state_dict(),actor=net.actor.state_dict(),arm='R_V3',stage=stage,
                            height=height,step=step,global_step=idx,obs='actor80 + raw terrain77 metres',
                            base_sha=sha(os.environ['ONNX'])),OUT/(stem+'.pt'))
            save(OUT/f'update_{idx:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(None,None))
            torch.save(dict(hold=w.hold,loaded=w.loaded,bar_hits=w.bar_hits,seen_landing=w.seen_landing,
                            bar_forces=[s.data.force_history for s,_ in w.sensors]),OUT/f'bar_state_{idx:02}.pt')


if __name__=='__main__':
    train()
