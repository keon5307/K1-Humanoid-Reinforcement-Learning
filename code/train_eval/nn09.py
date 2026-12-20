"""NN09 three-stage terrain residual curriculum."""
import os, sys, json, time
from pathlib import Path
import torch
from reward import RewardWorldV3, FIELDS
from main import signature, summarize, HORIZON, OUT, write, memory, D
from state_io import save
from ppo import Agent, reference, sha, collect, update
from train7 import evaluate

def validation(w, net, ref, step_num):
    net.eval()
    tag = f'validation_{step_num}'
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
    write(tag + '.json', result)
    net.train()
    return result

def smoke(w, ref, net):
    import copy
    from reward import clearance, clean_event
    net.train()
    assert not net.actor.base.training and not any(p.requires_grad for p in net.actor.base.parameters())
    initial={k:v.clone() for k,v in net.state_dict().items()}
    with torch.no_grad():
        x=torch.randn(64,157,device=D,generator=torch.Generator(device=D).manual_seed(78203))
        random_diff=float((net(x)-ref(x[:,:80])).abs().max())
        assert random_diff==0.
        probe=copy.deepcopy(net.actor)
        probe.res[-1].weight.fill_(.01)
        probe.res[-1].bias.fill_(1.)
        x[:,80:]=0.
        flat_diff=float((probe(x)-ref(x[:,:80])).abs().max())
        assert flat_diff==0. and not probe.delta(x).count_nonzero()
        x[:,80]=.20
        assert 0<float(probe.delta(x).abs().max())<=.900001
        fg=torch.tensor([[.03,-.01],[.2,.09],[.1,.1],[.1,.1]],device=D)
        fm=torch.tensor([[1,1],[0,1],[0,0],[1,1]],device=D,dtype=torch.bool)
        torch.testing.assert_close(clearance(fg,fm,fg.new_tensor([1.,1.,1.,0.])),fg.new_tensor([.05,.10,0.,0.]))
        zero=torch.zeros(1,3,device=D,dtype=torch.bool)
        h,seen=zero.clone(),zero.clone()
        a,b,c=torch.eye(3,device=D,dtype=torch.bool).split(1)
        def event(hit,land):
            return tuple(t.item() for t in clean_event(h,seen,hit,land,~zero,~zero))
        assert event(a,zero)==(0,0)
        dirty=event(zero,a)
        assert dirty==(0,-2) and event(zero,a)==(0,0)
        clean=event(zero,b)
        assert clean==(3,0) and event(zero,b)==(0,0)
        assert event(c,c)==(0,-2)
        h.zero_();seen.zero_()
        assert event(zero,a)==(3,0)
    state = w.begin(74000)
    assert torch.equal(state[0][:,:80],state[1][:,:80]) and not state[1][:,80:95].count_nonzero()
    assert torch.equal(state[0][:,80:],state[1][:,95:])
    assert state[0].shape == (16, 157) and state[1].shape == (16, 172)
    with torch.no_grad():
        diff0 = float((net(state[0]) - ref(state[0][:, :80])).abs().max())
    assert diff0 == 0.0, f'Initial output mismatch: {diff0}'
    gen = torch.Generator(device=D).manual_seed(74001)
    state, batch, _ = collect(w, state, net, 112, gen)
    raw=batch[2]
    assert torch.equal(w.last['action'],raw[-16:].clamp(-4.,4.))
    check = update(net, ref, batch, opt=None, gen=gen)
    grad_norm = float(net.actor.res[-1].weight.grad.norm())
    assert check['optimizer_steps'] == 0 and abs(check['kl']) < 1e-5 and grad_norm > 0
    assert not net.actor.res[-1].weight.count_nonzero()
    assert all(torch.equal(v,initial[k]) for k,v in net.state_dict().items())
    assert all(p.grad is None for p in net.actor.base.parameters())
    summary = w.flush('smoke')
    assert 0 < summary['near_steps'] < summary['live_steps'] and summary['outside_nonzero'] == 0
    write('result.json', dict(
        mode='smoke', height=.143, heights=geometry,
        landing_tests=dict(clean_bar_bonus=clean[0],dirty_land_cancel=dirty[1],single_payment=True,same_step_contact=True),
        clipped_components=int((raw.abs()>4).sum()),raw_max=float(raw.abs().max()),applied_max=float(raw.clamp(-4,4).abs().max()), n=16, steps=112, init_diff=diff0, random_init_diff=random_diff, flat_gate_diff=flat_diff, reward_fixture_pass=True, res_last_grad_norm=grad_norm,
        metrics=check, trace=summary, weights_changed=False, optimizer_steps=0,
    ))

import gc
STAGES=[(.143,12,79100,'stage1_143'),(.170,12,79200,'stage2_170'),(.200,24,79300,'final')]
geometry={}
def make_world(n,height):
    w=RewardWorldV3(n,74010,'E',height)
    assert len(w.geometry)==3 and all(abs(b['top']-height)<2e-5 for b in w.geometry)
    geometry[f'{height:.3f}']=w.geometry
    write('geometry.json',geometry)
    return w

def release():
    gc.collect()
    torch.cuda.empty_cache()

def run_stage(w,net,ref,opt,stage,offset,spec,history):
    height,count,seed,label=spec
    net.train()
    gen=torch.Generator(device=D).manual_seed(seed+1)
    mix=torch.Generator(device=D).manual_seed(seed+2)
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
        if step in (12,count):
            stem=label if step==count else 'stage3_200_step12'
            torch.save(dict(net=net.state_dict(),actor=net.actor.state_dict(),arm='R_V3',stage=stage,
                            height=height,step=step,global_step=idx,obs='actor80 + raw terrain77 metres',
                            base_sha=sha(os.environ['ONNX'])),OUT/(stem+'.pt'))
            save(OUT/f'update_{idx:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(None,None))
            torch.save(dict(hold=w.hold,loaded=w.loaded,bar_hits=w.bar_hits,seen_landing=w.seen_landing,
                            bar_forces=[s.data.force_history for s,_ in w.sensors]),OUT/f'bar_state_{idx:02}.pt')

def train(net,ref):
    if os.getenv('APPROVE_NN09')!='YES':raise PermissionError()
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    history=[]
    results={}
    w=make_world(512,.20)
    try:
        results['stage0_200']=validation(w,net,ref,0)
    finally:
        w.env.close()
        del w
        release()
    offset=0
    for stage,spec in enumerate(STAGES,1):
        height,count,seed,label=spec
        w=make_world(512,height)
        try:
            run_stage(w,net,ref,opt,stage,offset,spec,history)
            if stage==3:
                # Replay both checkpoints after the final rollout, without interrupting training.
                for step,stem in [(12,'stage3_200_step12'),(24,'final')]:
                    ck=torch.load(OUT/(stem+'.pt'),map_location=D,weights_only=True)
                    net.load_state_dict(ck['net'],strict=True)
                    del ck
                    results[f'stage3_200_step{step}']=validation(w,net,ref,offset+step)
            else:
                results[label]=validation(w,net,ref,offset+count)
            offset+=count
            write('evaluations.json',results)
        finally:
            w.env.close()
            del w
            release()
    assert len(results)==5 and offset==48
    write('result.json',dict(mode='train',n=512,updates=offset,stages=STAGES,validation_seed=75001,
        transitions=512*HORIZON*offset,evals=results,final=results['stage3_200_step24'],sha=sha(OUT/'final.pt')))

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('smoke','train') and HORIZON==128
    if mode=='train' and os.getenv('APPROVE_NN09')!='YES':raise PermissionError()
    torch.backends.cuda.matmul.allow_tf32=False
    ref=reference()
    net=Agent('R',ref)
    write('setup.json',dict(mode=mode,stages=STAGES,validation_seed=75001,horizon=128,
          actor='ResidualActorV3',critic='80+15 zero+77 raw',action_bound=4.,residual_bound=.9,
          lr=[g['lr'] for g in net.groups()],trace_fields=FIELDS,base_sha=sha(os.environ['ONNX'])))
    if mode=='smoke':
        for height in (.17,.20,.143):
            w=make_world(16,height)
            try:
                if height==.143:smoke(w,ref,net)
                else:
                    x,c=w.begin(74000)
                    assert x.shape==(16,157) and c.shape==(16,172)
                    del x,c
            finally:
                w.env.close()
                del w
                release()
    else:
        train(net,ref)
