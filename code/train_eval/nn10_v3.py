"""NN10 V3 focused hurdle curriculum. No simulation or checkpoint loading at import."""
import os,sys,time,json
from pathlib import Path
import torch
from nn09 import (make_world,release,validation,signature,summarize,HORIZON,OUT,
                  write,memory,D,save,Agent,reference,sha,collect,update)
SOURCE=Path(__file__).resolve().parent/'NN10_V2_train_OeSrOg6H'
SEED=80300
HEIGHTS=(.28,.32,.35)
MAX_STEPS=96
SOURCE_HASH='bb0bebfba20637e1272a4b83dbef8795d738feacf9ccd080421b86fb43226769'

def approved():
    if os.getenv('APPROVE_NN10_V3')!='YES' or sys.argv[1:]!=['train']:
        raise PermissionError('APPROVE_NN10_V3=YES required')

@torch.no_grad()
def warm(net,ref):
    result=json.loads((SOURCE/'result.json').read_text())
    assert (SOURCE/'status.txt').read_text().strip()=='COMPLETE' and not (SOURCE/'overflow.txt').stat().st_size
    assert result['global_step']==96 and sha(SOURCE/'final.pt')==result['sha']==SOURCE_HASH
    ck=torch.load(SOURCE/'final.pt',map_location='cpu',weights_only=True)
    assert (ck['global_step'],ck['height'],ck['base_sha'])==(96,.28,sha(os.environ['ONNX']))
    net.load_state_dict(ck['net'],strict=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    assert all(torch.equal(t,ref.state_dict()[k]) for k,t in net.actor.base.state_dict().items())
    # Same 2.2*tanh head as V2. Only the exploration parameter may change.
    old=ck['net']['logstd']
    net.logstd.clamp_(-3.0,-1.3)
    for k,t in net.state_dict().items():
        expected=old.clamp(-3.,-1.3) if k=='logstd' else ck['net'][k]
        assert torch.equal(t.cpu(),expected),k
    head=net.actor.res[-1]
    prefix=next(name for name,module in net.named_modules() if module is head)
    diffs={k:float((t.cpu()-ck['net'][prefix+'.'+k]).abs().max()) for k,t in head.named_parameters()}
    return dict(head_max_diff=diffs,logstd_before=[float(old.min()),float(old.max())],
                logstd_after=[float(net.logstd.min()),float(net.logstd.max())],
                clamped_count=int((old!=net.logstd.cpu()).sum()),all_other_tensors_equal=True)

def validation(w, net, ref, step_num):
    net.eval()
    tag = f'validation_{step_num}_{round(w.c.low_hurdle_height*100)}cm'
    result = evaluate(w, net, 75001, tag)
    result['trace'] = w.flush(tag)
    assert result['trace']['outside_nonzero']==0
    import numpy as np
    with np.load(OUT / (tag + '.npz')) as z:
        f = z['trace']
        live = f[:, :, 0] > 0
        contact = (f[:, :, FIELDS.index('bar_hit')] > 0) & live
        success = (f[:, :, FIELDS.index('success')] > 0) & live
        ok = success.any(0)
        hit = contact.any(0)
        result.update(
            shin_bar_rate=float(hit.mean()),
            clean_success_rate=float((ok & ~hit).mean()),
            success_count=int(ok.sum()),
            clean_success_count=int((ok & ~hit).sum()),
        )
    result['height']=w.c.low_hurdle_height
    result['transitions'] = step_num * w.n * HORIZON
    result['success_rate']=result['terrain']['hurdle']['success_rate']
    write(tag + '.json', result)
    net.train()
    return result

import shutil
import numpy as np
from train7 import evaluate
from reward import FIELDS,GUIDES,guides
from ppo import objective

def advance(success,clean):
    return success>=.50 or (clean>=.10 and success>=.35)

@torch.no_grad()
def smoke(net,ref):
    net.train()
    initial={k:v.clone() for k,v in net.state_dict().items()}
    assert ((net.logstd>=-3.) & (net.logstd<=-1.3)).all() and not net.actor.base.training
    assert advance(.50,0.) and advance(.35,.10) and not advance(.349,.11) and not advance(.499,.099)
    legs=torch.zeros(4,8,device=D)
    legs[0,0],legs[0,3]=-1.5,1.8
    legs[1,4],legs[1,7]=-1.5,1.8
    legs[2:]=legs[:2].clone()
    mask=legs.new_tensor([[1,0],[0,1],[0,0],[1,1]]).bool()
    test=guides(legs,mask,legs.new_ones(4),legs.new_tensor([.6,.45,.6,.45]),legs.new_tensor([1,1,1,0]).bool(),.35)
    torch.testing.assert_close(test,legs.new_tensor([[.08,0],[.08,-.10],[0,0],[0,0]]))
    w=make_world(16,HEIGHTS[0])
    try:
        state=w.begin(SEED)
        state,batch,tr=collect(w,state,net,1,torch.Generator(device=D).manual_seed(SEED+1))
        loss,metrics=objective(net,ref,batch)
        assert torch.isfinite(loss) and torch.isfinite(metrics).all() and torch.isfinite(tr).all()
        assert w.tick==1 and getattr(w,'quarantine_count',0)==0
        assert all(torch.equal(v,initial[k]) for k,v in net.state_dict().items())
        summary=w.flush('smoke')
        with np.load(OUT/'smoke.npz') as z:
            assert z['trace'].shape==(1,16,len(FIELDS)) and list(z['fields'])==FIELDS
        assert summary['outside_nonzero']==0
        write('result.json',dict(mode='smoke',steps=1,n=16,height=HEIGHTS[0],weights_changed=False,optimizer_steps=0,
              source_step=96,logstd=float(net.logstd.mean()),objective=float(loss),guide_test=True,promotion_test=True,
              joint_map={w.robot.joint_names[i]:i for i in w.leg_ids},trace_fields=len(FIELDS),trace=summary))
    finally:
        w.env.close()

def train(net,ref):
    approved()
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    gen=torch.Generator(device=D).manual_seed(SEED+1)
    mix=torch.Generator(device=D).manual_seed(SEED+2)
    history,results,best=[],{},{}
    idx=0
    for stage,height in enumerate(HEIGHTS,1):
        w=make_world(512,height)
        try:
            val=make_world(512,height)
            try:
                idx=run_height(w,val,net,ref,opt,stage,idx,height,history,results,best,gen,mix)
            finally:
                val.env.close()
                del val
        finally:
            w.env.close()
            del w
            release()
        if idx==MAX_STEPS:break
    assert idx==MAX_STEPS and len(results)==12
    write('result.json',dict(mode='train',source_step=96,updates=idx,global_step=idx,height=height,
          seed=SEED,n=512,validation_seed=75001,evals=results,best=best,transitions=idx*512*128,
          final=list(results.values())[-1],sha=sha(OUT/'final.pt')))

def run_height(w,val,net,ref,opt,stage,offset,height,history,results,best,gen,mix):
    approved()
    seed=SEED
    cm=round(height*100)
    net.train()
    state=w.begin(seed)
    init=signature(w,state)
    actions=[]
    for idx in range(offset+1,MAX_STEPS+1):
        step=idx-offset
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
                 std_mean=float(net.logstd.detach().clamp(-3.0,-1.3).exp().mean()),
                 clip_action_fraction=float((batch[2].abs()>4.).float().mean()),
                 steps_per_s=w.n*HORIZON/(time.monotonic()-tic),memory=memory(),
                 terms=dict(zip(w.names,tr.mean(0).tolist())),
                 episodes=summarize(w,f'episodes_{idx}'),trace=w.flush(f'train_{idx}'))
        assert row['trace']['outside_nonzero']==0
        history.append(row)
        write('history.json',history)
        print(stage,step,metrics,flush=True)
        if idx%8==0:
            stem=f'step_{idx}_{cm}cm'
            torch.save(dict(net=net.state_dict(),actor=net.actor.state_dict(),arm='R_V3',stage=stage,
                            height=height,step=idx,stage_step=step,global_step=idx,obs='actor80 + raw terrain77 metres',
                            base_sha=sha(os.environ['ONNX'])),OUT/(stem+'.pt'))
            save(OUT/f'update_{idx:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(None,None))
            torch.save(dict(hold=w.hold,loaded=w.loaded,bar_hits=w.bar_hits,seen_landing=w.seen_landing,
                            bar_forces=[s.data.force_history for s,_ in w.sensors]),OUT/f'bar_state_{idx:02}.pt')
            ck=OUT/(stem+'.pt')
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                result=validation(val,net,ref,idx)
            success,clean=result['success_rate'],result['clean_success_rate']
            key=f'{cm}cm'
            score=(success,clean)
            if key not in best or score>tuple(best[key]['score']):
                shutil.copyfile(ck,OUT/f'best_{key}.pt')
                best[key]=dict(step=idx,score=score,sha=sha(ck))
            promote=idx<MAX_STEPS and stage<len(HEIGHTS) and advance(success,clean)
            result['promote']=promote
            tag=f'validation_{idx}_{key}'
            results[tag]=result
            write(tag+'.json',result)
            write('evaluations.json',results)
            write('best.json',best)
            print(tag,score,'promote',promote,flush=True)
            if idx==MAX_STEPS:
                shutil.copyfile(ck,OUT/'final.pt')
                return idx
            if promote:return idx
    raise RuntimeError('missing validation')

if __name__=='__main__':
    if sys.argv[1:]==['train']:approved()
    elif sys.argv[1:]!=['smoke']:raise SystemExit(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(SEED)
    ref=reference()
    net=Agent('R',ref)
    load_info=warm(net,ref)
    rates=[g["lr"] for g in net.groups()]
    assert rates==[1.5e-4,1e-4,3e-4]
    write('setup.json',dict(mode=sys.argv[1],source=str(SOURCE),source_sha=SOURCE_HASH,seed=SEED,
          heights=HEIGHTS,validation_seed=75001,load_info=load_info,lr=rates,optimizer="fresh Adam",
          best_order=['success_rate','clean_success_rate'],max_updates=MAX_STEPS,horizon=HORIZON))
    if sys.argv[1]=='smoke':smoke(net,ref)
    else:train(net,ref)
