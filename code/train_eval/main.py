import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import k1_course as k
from world import World,TERRAINS,D
from state_io import compatible,save,recover
from ppo import reference,Agent,collect,update,sha

OUT=Path(os.environ['OUT'])
TRAIN,VALID,FINAL,SMOKE,PROFILE=61010,62010,63010,64010,65010
UPDATES=10
HORIZON=128

def write(name,v):
    f=OUT/name
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False))
    tmp.replace(f)

def memory():
    free,total=torch.cuda.mem_get_info()
    return dict(total=total,free=free,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name())

def signature(w,state):
    t=torch.cat([w.u.sim.data.qpos[:],w.u.sim.data.qvel[:],*(s[:] for s in state)],1).contiguous()
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()

def terms(w,t):
    return {name:dict(zip(w.names,t[w.kind==i].mean(0).tolist())) for i,name in enumerate(TERRAINS)}

def summarize(w,tag):
    fields=['slot','terrain','episode','steps','success','fall','shin','stall','timeout','exit','landings','bars']
    if not w.episodes:return {}
    rows=torch.cat(w.episodes).cpu().numpy()
    w.episodes.clear()
    np.savetxt(OUT/(tag+'.csv'),rows,delimiter=',',header=','.join(fields+w.names),comments='')
    result={}
    for i,name in enumerate(TERRAINS):
        x=rows[rows[:,1]==i]
        if len(x)==0:continue
        ok=x[x[:,4]>0]
        result[name]=dict(n=len(x),**{fields[j]+'_rate':float(x[:,j].mean()) for j in range(4,10)},
            pass_s=float(ok[:,3].mean()*.02) if len(ok) else None,
            episode_return=float(x[:,12:].sum(1).mean()),
            components=dict(zip(w.names,x[:,12:].mean(0).tolist())),
            landed=int(x[:,10].sum()),bars=int(x[:,11].sum()))
    return result

def probe(w,ref,profile):
    seed=PROFILE if profile else SMOKE
    state=w.begin(seed)
    x,c=state
    b=Agent('B',ref)
    net=Agent('C',ref)
    with torch.no_grad():
        refout=ref(x[:,:80])
        onnxout=k.OnnxPolicy(Path(os.environ['ONNX']),D)({'actor':x[:16,:80]})
        torch.testing.assert_close(refout[:16],onnxout,rtol=1e-4,atol=1e-4)
        for m in (b,net):torch.testing.assert_close(m(x),refout,rtol=1e-6,atol=1e-6)
        torch.testing.assert_close(b.value(c),net.value(c))
        torch.testing.assert_close(x[:,6:9],w.base.vel_command_b)
        assert x[:,9:11].std()>.1 and c.shape==(w.n,172)
        # Exercise terminal parking on a disposable step, then selective respawn.
        w.live[0]=False
        w.step(refout,False)
        w.reset(w.all[:1])
        assert w.live.all()
    state=w.begin(seed)
    torch.cuda.synchronize()
    tic=time.monotonic()
    steps=HORIZON if profile else 64
    gen=torch.Generator(device=D).manual_seed(seed)
    state,batch,tr=collect(w,state,net,steps,gen)
    torch.cuda.synchronize()
    secs=time.monotonic()-tic
    metrics=update(net,ref,batch,gen=gen)
    grad=float(net.actor.terrain_proj.weight.grad.abs().max())
    assert grad>0 and not net.actor.terrain_proj.weight.count_nonzero()
    assert all(p.grad is None for p in ref.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert abs(metrics['kl'])<1e-5
    out=dict(n=w.n,seed=seed,steps=steps,map=w.verify,steps_per_s=w.n*steps/secs,
        memory=memory(),metrics=metrics,gradient=grad,terms_per_step=terms(w,tr),
        finished=summarize(w,'completed'),onnx_error=float((refout[:16]-onnxout).abs().max()),
        init_error=float((net(x)-refout).detach().abs().max()),optimizer_updates=0)
    write('result.json',out)
    print('NO UPDATE',out['steps_per_s'],metrics,grad)

@torch.no_grad()
def assess(w,net,ref,seed,tag):
    state=w.begin(seed)
    key=signature(w,state)
    sq=torch.zeros(w.n,device=D)
    tic=time.monotonic()
    for t in range(750):
        x=state[0]
        a=net(x)
        sq+=(a-ref(x[:,:80])).square().mean(1)*w.live
        state,_,_,_=w.step(a,False)
        if not w.live.any():break
    assert not w.live.any()
    metrics=summarize(w,tag)
    assert all(metrics[k]['n']==w.n//4 for k in TERRAINS)
    for i,kname in enumerate(TERRAINS):
        ids=w.kind==i
        metrics[kname]['ref_rmse']=float((sq[ids].sum()/w.age[ids].sum()).sqrt())
    return dict(seed=seed,initial=key,terrain=metrics,steps_per_s=int(w.age.sum())/(time.monotonic()-tic))

def rank(v):
    groups=v['terrain'].values()
    return (sum(q['success_rate'] for q in groups),-sum(q['fall_rate'] for q in groups),
            -sum(q['stall_rate'] for q in groups),-sum(q['pass_s'] or 15 for q in groups))

def train(w,net,ref):
    assert os.environ.get('APPROVE_NN06')=='YES' and net.arm in 'BC'
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    gen=torch.Generator(device=D).manual_seed(TRAIN)
    mix=torch.Generator(device=D).manual_seed(TRAIN+1)
    history=[]
    # Two identical fresh waves for B and C. Validation uses its own resets.
    best=None
    selected=None
    start=1
    actions=[]
    recovery=os.environ.get('RECOVERY','fresh')
    def validate(step,row):
        nonlocal best,selected
        val=assess(w,net,ref,VALID,f'validation_{step}')
        row['validation']=val
        if best is None or rank(val)>best:
            best=rank(val)
            selected=dict(arm=net.arm,net={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                          step=step,seed=TRAIN,init=sha('terrain_actor_init.pt'))
        torch.save(selected,OUT/'best.pt')
        write('history.json',history)
    if recovery!='fresh':
        path=os.environ['SNAPSHOT']
        ck,state=recover(path,w,net,opt,gen,mix,recovery)
        history=ck['history']
        start=ck['step']+1
        best,selected=ck['best']
        initial=history[-1]['initial'] if recovery=='replay' else signature(w,state)
        actions=ck['actions'] if recovery=='replay' else []
        write('recovery.json',dict(mode=recovery,path=path,sha=sha(path),step=start-1))
        if selected:torch.save(selected,OUT/'best.pt')
        if ck['step'] in (5,10):validate(ck['step'],history[-1])
    elif os.environ.get('SNAPSHOT'):raise ValueError('explicit RECOVERY required')
    for step in range(start,UPDATES+1):
        if step in (1,6):
            actions=[]
            state=w.begin(TRAIN+step)
            initial=signature(w,state)
        tic=time.monotonic()
        state,batch,tr=collect(w,state,net,HORIZON,gen)
        actions.append(batch[2].reshape(HORIZON,w.n,23).cpu())
        metrics=update(net,ref,batch,opt,mix)
        with torch.no_grad():
            xx=batch[0][::8]
            diff=float((net(xx)-ref(xx[:,:80])).square().mean().sqrt())
        if not np.isfinite(diff) or diff>.18:raise RuntimeError('anchor drift')
        row=dict(update=step,initial=initial,ppo=metrics,post_rmse=diff,
                 steps_per_s=w.n*HORIZON/(time.monotonic()-tic),memory=memory(),
                 terms_per_step=terms(w,tr),finished=summarize(w,f'episodes_{step}'))
        history.append(row)
        write('history.json',history)
        print(step,metrics,diff)
        save(OUT/f'update_{step:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(best,selected))
        if step in (5,10):validate(step,row)
    write('result.json',dict(arm=net.arm,recovery=recovery,seed=TRAIN,n=w.n,updates=len(history),
                              transitions=w.n*HORIZON*len(history),sha=sha(OUT/'best.pt')))

def prior(folder,mode):
    p=Path(folder)
    assert (p/'status.txt').read_text().strip()=='COMPLETE'
    assert (p/'mode.txt').read_text().strip()==mode
    compatible(p,mode)
    return json.loads((p/'result.json').read_text())

def choose():
    profiles=[prior(p,'profile') for p in os.environ['PROFILES'].split(':')]
    possible=[p for p in profiles if p['memory']['gpu']==torch.cuda.get_device_name() and
              p['memory']['free']/p['memory']['total']>=.25 and p['n'] in (256,512)]
    assert possible,'no profile with 25% free memory'
    return max(possible,key=lambda p:p['steps_per_s'])['n']

def main(mode,arm):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    n=16
    if mode=='profile':
        n=int(os.getenv('N','512'))
        assert n in (512,256)
    if mode=='train':
        assert arm in ('B','C') and os.getenv('APPROVE_NN06')=='YES'
        n=choose()
    if mode=='eval':
        folders=[Path(os.environ['TRAIN_'+a]) for a in 'BC']
        reports=[prior(p,'train') for p in folders]
        assert all(x.get('recovery','fresh')=='fresh' for x in reports),'recovery run excluded'
        assert [x['arm'] for x in reports]==['B','C']
        assert reports[0]['n']==reports[1]['n'] and all(x['updates']==UPDATES for x in reports)
        histories=[json.loads((p/'history.json').read_text()) for p in folders]
        assert [x['initial'] for x in histories[0]]==[x['initial'] for x in histories[1]]
        for i in [4,9]:
            assert histories[0][i]['validation']['initial']==histories[1][i]['validation']['initial']
    ref=reference()
    # Keep identical startup randomization across all modes and arms.
    w=World(n,61000)
    try:
        write('setup.json',dict(mode=mode,n=n,arm=arm,geometry=w.verify,gpu=memory(),
              dt=w.u.step_dt,action_scale=str(w.u.cfg.actions['joint_pos'].scale),
              clip=w.env.clip_actions,terrain=list(TERRAINS),torch=str(torch.__version__)))
        if mode in ('profile','smoke'):probe(w,ref,mode=='profile')
        elif mode=='train':train(w,Agent(arm,ref),ref)
        elif mode=='eval':
            net=Agent(arm,ref)
            if arm!='A':
                i='BC'.index(arm)
                path=folders[i]/'best.pt'
                assert reports[i]['sha']==sha(path)
                ck=torch.load(path,map_location=D,weights_only=True)
                assert ck['arm']==arm and ck['init']==sha('terrain_actor_init.pt')
                net.load_state_dict(ck['net'])
            result=assess(w,net.eval(),ref,FINAL,'episodes')
            result.update(arm=arm,memory=memory(),sources=[x['sha'] for x in reports])
            write('result.json',result)
        else:raise ValueError(mode)
    finally:w.env.close()

if __name__=='__main__':main(*sys.argv[1:])


