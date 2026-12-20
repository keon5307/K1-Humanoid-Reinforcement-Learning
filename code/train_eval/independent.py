"""Seeded randomized evaluation of three frozen policies; no optimizer."""
import os, sys, json, hashlib, itertools, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'base'))
from main import World, TERRAINS, FINAL, Agent, reference, D, prior, sha, write, OUT, memory, rank

def inputs():
    ref=reference()
    nets={}
    info={}
    for arm in 'ABC':
        net=Agent(arm,ref)
        if arm!='A':
            p=Path(os.environ['TRAIN_'+arm]).resolve()
            report=prior(p,'train')
            assert report.get('recovery','fresh')=='fresh'
            assert (report['arm'],report['seed'],report['updates'],report['n'],report['transitions'])==(arm,61010,10,512,655360)
            hist=json.loads((p/'history.json').read_text())
            assert [x['update'] for x in hist]==list(range(1,11))
            path=p/'best.pt'
            assert sha(path)==report['sha']
            ck=torch.load(path,map_location=D,weights_only=True)
            assert ck['init']==sha('terrain_actor_init.pt') and ck['arm']==arm and ck['seed']==61010
            vals={i:hist[i-1]['validation'] for i in (5,10)}
            assert ck['step']==max(vals,key=lambda i:rank(vals[i]))
            net.load_state_dict(ck['net'],strict=True)
            info[arm]=dict(folder=str(p),report=report,step=ck['step'],manifest=sha(p/'SHA256SUMS'),
                training=[r['initial'] for r in hist],validation=[v['initial'] for v in vals.values()])
        else:
            info[arm]=dict(onnx=sha(os.environ['ONNX']))
        assert all(torch.isfinite(t).all() for t in net.state_dict().values())
        nets[arm]=net.eval().requires_grad_(False)
    return nets,info

def schedule():
    rng=np.random.default_rng(FINAL+71329)
    plan=np.empty((3,16),dtype=int)
    # Each terrain has 4 scenarios. Randomized Latin rotation, one extra arm per stratum.
    offset=rng.permutation(3)
    for terrain in range(4):
        order=rng.permutation(4)
        for j,sub in enumerate(order):
            plan[:,terrain+4*sub]=(offset[(terrain+j)%3]+np.arange(3))%3
    assert all(sorted(col)==[0,1,2] for col in plan.T)
    return plan

def array(t):
    x=t.detach().cpu().numpy().copy()
    assert np.isfinite(x).all()
    return x

def observations(w,state):
    d=w.u.sim.data
    return dict(qpos=array(d.qpos[:]),qvel=array(d.qvel[:]),origin=array(w.origin),
        root=array(w.pos()),ctrl=array(d.ctrl[:]),warmstart=array(d.qacc_warmstart[:]),
        actor=array(state[0]),critic=array(state[1]),scenario=array(w.table[0]),
        phase=array(w.u.episode_length_buf))

def differences(samples,plan):
    ids=np.arange(16)
    result={}
    for a,b in itertools.combinations(range(3),2):
        diff={}
        for key in samples[0]:
            stacked=np.stack([s[key] for s in samples])
            x=stacked[(plan==a).argmax(0),ids]
            y=stacked[(plan==b).argmax(0),ids]
            gap=abs(x.astype(float)-y.astype(float)).reshape(16,-1)
            diff[key]=dict(max_abs=float(gap.max()),rms=float(np.sqrt(np.mean(gap**2))),
                unequal_slots=int((gap.max(1)>0).sum()),max_abs_by_slot=gap.max(1).tolist())
        assert diff['scenario']['unequal_slots']==0
        result['ABC'[a]+'-'+'ABC'[b]]=diff
    return result

@torch.no_grad()
def run():
    assert torch.cuda.is_available() and FINAL==63010
    torch.backends.cuda.matmul.allow_tf32=False
    nets,info=inputs()
    plan=schedule()
    write('design.json',dict(seed=FINAL,assignment_seed=FINAL+71329,plan=plan.tolist(),
        labels='ABC',training=info,mode='independent',paired=False,causal_claim=False,
        training_initial_match=info['B']['training']==info['C']['training'],
        validation_initial_match=info['B']['validation']==info['C']['validation'],
        limitation='Training initial hashes differ. No isolated causal effect of terrain input is established. Shared scenarios may induce dependence.'))
    w=World(16,61000)
    try:
        initial=[]
        rows=[]
        tic=time.monotonic()
        for batch in range(3):
            state=w.begin(FINAL)
            snap=observations(w,state)
            initial.append(snap)
            np.savez_compressed(OUT/f'initial_{batch}.npz',**snap)
            indices=[torch.as_tensor(np.flatnonzero(plan[batch]==i),device=D) for i in range(3)]
            for step in range(750):
                x=state[0]
                actions=x.new_empty(16,23)
                for arm,idx in zip('ABC',indices):
                    actions[idx]=nets[arm](x[idx])
                state,_,_,_=w.step(actions,False)
                if not w.live.any():break
            assert not w.live.any()
            data=array(torch.cat(w.episodes))
            assert sorted(data[:,0].tolist())==list(range(16))
            keys='slot terrain_id episode steps success fall shin stall timeout exit landings bars'.split()
            for raw in data:
                r=dict(zip(keys,map(int,raw[:12])))
                i=r['slot']
                assert i%4==r['terrain_id'] and r['episode']==1
                r.update(batch=batch,arm='ABC'[plan[batch,i]],terrain=TERRAINS[i%4],
                    seconds=r['steps']*.02,scenario=snap['scenario'][i].tolist(),
                    qpos_sha256=hashlib.sha256(snap['qpos'][i].tobytes()).hexdigest(),
                    qvel_sha256=hashlib.sha256(snap['qvel'][i].tobytes()).hexdigest(),
                    components=dict(zip(w.names,raw[12:].tolist())),episode_return=float(raw[12:].sum()))
                rows.append(r)
            write('episodes.json',rows)
            print('batch',batch,'episodes',len(rows),'steps',step+1,flush=True)
        write('initial_differences.json',differences(initial,plan))
        write('result.json',dict(mode='independent',seed=FINAL,elapsed=time.monotonic()-tic,
            memory=memory(),geometry=w.verify,optimizer_steps=0,n=48,dt=w.u.step_dt,
            scenario_columns='x y goal speed yaw phase roll pitch'.split()))
    finally:w.env.close()

if __name__=='__main__':run()

