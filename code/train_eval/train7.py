"""NN07-A warm-start only, matched 10-update budgets, no promotion beyond 20 cm."""
from course7 import *
from main import signature,summarize,memory,rank,HORIZON
from ppo import reference,Agent,collect,update,sha
from state_io import save
import time

@torch.no_grad()
def evaluate(w,net,seed,tag):
    state=w.begin(seed)
    key=signature(w,state)
    for _ in range(750):
        state,_,_,_=w.step(net(state[0]),False)
        if not w.live.any():break
    assert not w.live.any()
    data=summarize(w,tag)
    assert sum(row['n'] for row in data.values())==w.n
    return dict(seed=seed,initial=key,terrain=data)

def score(pair):
    t=pair['target']['terrain']['hurdle']
    return (t['success_rate'],-t['fall_rate'],-t['stall_rate'],*rank(pair['retain']),-(t['pass_s'] or 15))

def warm(arm,ref):
    sources,info=fx.inputs()
    net=Agent(arm,ref)
    net.load_state_dict(sources[arm].state_dict(),strict=True)
    assert all(p.requires_grad for p in net.parameters())
    return net,info[arm]

def run(arm):
    if os.environ.get('APPROVE_NN07')!='YES' or arm not in ('B','C'):
        raise PermissionError('NN07 approval required')
    torch.backends.cuda.matmul.allow_tf32=False
    n=int(os.environ.get('N','512'))
    if n not in (256,512):raise ValueError('same N required for both arms')
    ref=reference()
    net,source=warm(arm,ref)
    opt=torch.optim.Adam(net.groups(),eps=1e-5)
    gen=torch.Generator(device=D).manual_seed(72010)
    mix=torch.Generator(device=D).manual_seed(72011)
    target=Course(n,72000,all_bars=True)
    keep=None
    try:
        keep=Course(n,72001,height=.143)
        config=dict(arm=arm,warm_start=source,n=n,horizon=HORIZON,updates=10,
                    train_seeds=[72100,72101,72102],validation_seeds=[73010,73011],
                    source_code=sha(ROOT/'NN07.sha256'),train_code=sha(ROOT/'TRAIN.sha256'),
                    target=target.geometry,retain=keep.geometry,optimizer='fresh Adam')
        write('setup.json',config)
        history=[]
        best=None
        selected=None
        seen={k:0 for k in ('flat','rough','stairs','hurdle143','hurdle200')}
        def validation(i):
            net.eval()
            v=dict(target=evaluate(target,net,73010,f'target_{i}'),
                   retain=evaluate(keep,net,73011,f'retain_{i}'),experience=seen.copy())
            net.train()
            write(f'validation_{i}.json',v)
            return v
        baseline=validation(0)
        for step in range(1,11):
            if step in (1,5,7):
                w=keep if step==5 else target
                state=w.begin({1:72100,5:72101,7:72102}[step])
                init=signature(w,state)
                actions=[]
            tic=time.monotonic()
            state,batch,tr=collect(w,state,net,HORIZON,gen)
            actions.append(batch[2].reshape(HORIZON,n,23).cpu())
            m=update(net,ref,batch,opt,mix)
            with torch.no_grad():
                xx=batch[0][::8]
                rmse=float((net(xx)-ref(xx[:,:80])).square().mean().sqrt())
            if not math.isfinite(rmse) or rmse>.18:raise RuntimeError('anchor drift')
            terms={}
            for j,name in enumerate(TERRAINS):
                subset=w.kind==j
                count=int(subset.sum())
                if not count:continue
                if name=='hurdle':name='hurdle200' if w is target else 'hurdle143'
                seen[name]+=count*HORIZON
                terms[name]=dict(zip(w.names,tr[subset].mean(0).tolist()))
            assert sum(seen.values())==step*HORIZON*n
            row=dict(step=step,initial=init,height=w.c.low_hurdle_height,ppo=m,rmse=rmse,
                     memory=memory(),steps_per_s=n*HORIZON/(time.monotonic()-tic),
                     experience=seen.copy(),terms=terms,episodes=summarize(w,f'episodes_{step}'),
                     source_sha=source['report']['sha'],train_code=config['train_code'])
            history.append(row)
            save(OUT/f'update_{step:02}.pt',step,w,state,net,opt,gen,mix,actions,history,(best,selected))
            write('history.json',history)
            print(step,arm,seen,m,flush=True)
            if step in (4,6,10):
                v=validation(step)
                row['validation']=v
                if best is None or score(v)>best:
                    best=score(v)
                    selected=dict(arm=arm,net={k:a.detach().cpu().clone() for k,a in net.state_dict().items()},
                                  step=step,source=source['report']['sha'],height=.20)
                    torch.save(selected,OUT/'best.pt')
                write('history.json',history)
        write('result.json',dict(arm=arm,updates=10,n=n,experience=seen,baseline=baseline,
            best_step=selected['step'],best_sha=sha(OUT/'best.pt'),validation=history[-1]['validation']))
    finally:
        if keep is not None:keep.env.close()
        target.env.close()

if __name__=='__main__':run(sys.argv[1])

