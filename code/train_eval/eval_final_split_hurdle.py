#!/usr/bin/env python3
"""Original CourseCfg, three paired one-shot batches. No training or checkpoint writes."""
import os,sys,json,time,hashlib,subprocess,tempfile,re,statistics
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
PROJECT=Path('/root/projects/kw_rl_termprj_2026')
MC=Path('/root/NN02.WxVzWMkh/runtime')
CK=ROOT/'NN10_V4_train_o7aT63EM/best_35cm.pt'
LOW=Path('/root/NN10_V2/NN10_V2_train_OeSrOg6H/best_20cm.pt')
PREV=ROOT/'eval_final_switching_result.json'
DEST=ROOT/'eval_final_split_hurdle_result.json'
SEED=75001
N=16
MODES=('Baseline_Stairs','Split_HighOnly','Split_DualHurdle')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    for folder,manifest in [(ROOT,ROOT/'SHA256SUMS'),(PROJECT/'mission/src/k1_course',ROOT/'course.sha256')]:
        subprocess.run(['sha256sum','-c',str(manifest),'--quiet'],cwd=folder,check=True)
    assert (CK.parent/'status.txt').read_text().strip()=='COMPLETE' and not (CK.parent/'overflow.txt').stat().st_size
    assert sha(CK)==json.loads((CK.parent/'best.json').read_text())['35cm']['sha']=='b9ff0ed152b7189bcc70e79412aac9d083485e4fe35fa5285976b34eb04bda17'
    assert (LOW.parent/'status.txt').read_text().strip()=='COMPLETE' and not (LOW.parent/'overflow.txt').stat().st_size
    assert sha(LOW)==json.loads((LOW.parent/'best.json').read_text())['20cm']['sha']=='84f2ad6baa40a3d0419f9f41ea2e3a0242a2c779c60f477c36fb95e04061dde1'
    assert sha(PREV)==PREV.with_suffix('.json.sha256').read_text().split()[0]=='a0294319acff1e7731bad51d14bb7ea55a25466076f636e8e2c942bc23540877'
    prev=json.loads(PREV.read_text())
    assert prev['seed']==SEED and prev['n_per_mode']==N and prev['overflow_count']==0
    assert all(sha(Path(path))==h for path,h in prev['sha256'].items())
    return {str(p):sha(p) for p in [CK,LOW,PREV,ROOT/'eval_final_switching.py',ROOT/'residual_actor.py',LOW.parents[1]/'residual_actor.py',ROOT/'eval_30cm_course.py',ROOT/'SHA256SUMS',ROOT/'course.sha256',ROOT/'k1_stairs.onnx',Path(__file__),*sorted(MC.rglob('*.npy')),*sorted(MC.rglob('*.json')),MC/'k1_official_safe_driver.py']}
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False)

def enrich(d):
    rows=d['rows']
    assert len(rows)==N and [t['slot'] for t in rows]==list(range(N)) and not any(t['respawns'] for t in rows)
    assert sum(t['lap_s'] is not None for t in rows)==d['finished']
    missing=sum(t['fail_reason'].startswith('missed') for t in rows if t['dnf_type']=='other')
    def place(t):
        return 'lap_line_missed' if t['dnf_type']=='other' and t['fail_reason'].startswith('missed') else t['section']
    d.update(mission_missed=missing,bonus_rate=d['bonus']/N,
        low_falls=sum(t['dnf_type']=='fall' and t['section'].startswith('low_') for t in rows),
        dnf_locations=dict(Counter(place(t) for t in rows if t['dnf_type'])),
        dnf_details=[dict(slot=t['slot'],section=place(t),reason=t['fail_reason'],x=t['fail_x'],y=t['fail_y']) for t in rows if t['dnf_type']])
    return d

def paired(a,b):
    both=[];gain=[];lost=[];neither=[];diff=[];plus=[];minus=[]
    for i,(x,y) in enumerate(zip(a['rows'],b['rows'])):
        if x['lap_s'] is not None and y['lap_s'] is not None:
            both.append(i);diff.append(y['lap_s']-x['lap_s'])
        elif y['lap_s'] is not None:gain.append(i)
        elif x['lap_s'] is not None:lost.append(i)
        else:neither.append(i)
        if y['bonus']>x['bonus']:plus.append(i)
        if y['bonus']<x['bonus']:minus.append(i)
    return dict(both=both,gained=gain,lost=lost,neither=neither,bonus_gained=plus,bonus_lost=minus,
                mean_lap_delta_s=statistics.mean(diff) if diff else None)

def report(r,path):
    fmt=lambda t:'--' if t is None else f'{t:.2f}'
    print('Mode                Lap    Rate    Fall Stuck Miss LowFalls Mean(s) Best(s) Bonus  BRate   DNF sections')
    for name,v in r['modes'].items():
        print(f"{name:19} {v['finished']:2}/16 {v['completion_rate']*100:6.2f}% {v['fall_dnf']:4} {v['stuck_dnf']:5} {v['mission_missed']:4} {v['low_falls']:8} {fmt(v['mean_lap_s']):>7} {fmt(v['best_lap_s']):>7} {v['bonus']:2}/16 {100*v['bonus_rate']:6.2f}% {v['dnf_locations']}")
    for pair,t in r['paired'].items():
        print(pair,'both',len(t['both']),'gain',t['gained'],'lost',t['lost'],'mean paired delta(s)',fmt(t['mean_lap_delta_s']))
    print('Initial SHA256',r['initial'],'overflow=0 integrity=PASS')
    print('SHA256',sha(path),path)
    # Historical remote download command omitted for publication.
def main():
    hashes=verify()
    out=Path(tempfile.mkdtemp(prefix='eval_split_',dir=ROOT))
    print(out,flush=True)
    env=dict(os.environ,OUT=str(out),PROJECT=str(PROJECT),ONNX=str(ROOT/'k1_stairs.onnx'),
             MC_ASSETS=str(MC),K1_OFFICIAL_MC_MODE='both',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',
             PYTHONPATH=str(PROJECT/'mission/src')+':'+str(MC),MUJOCO_GL='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    modes={}
    for mode in MODES:
        log=out/(mode+'.log')
        with log.open('x') as f:
            proc=subprocess.run([sys.executable,'-Bu',__file__,'--worker',mode],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=885)
        lines=log.read_text(errors='replace').splitlines()
        bad=[s for s in lines if re.search(r'overflow|too many contacts|buffer full|contact buffer.*(limit|exceed)',s,re.I)]
        (out/(mode+'_overflow.txt')).write_text('\n'.join(bad))
        if proc.returncode or bad:raise RuntimeError(str(bad[:3])+'\n'+'\n'.join(lines[-18:]))
        assert hashes==verify()
        modes[mode]=json.loads((out/(mode+'.json')).read_text())
        print(mode,'finished',modes[mode]['finished'],'of',N,flush=True)
    prev=json.loads(PREV.read_text())
    modes['Switching_prior']=prev['modes']['Switching']
    for name,v in modes.items():
        assert v['initial']==modes['Baseline_Stairs']['initial'] and v['course']==prev['course']
        enrich(v)
    from itertools import combinations
    pairs={a+' -> '+b:paired(modes[a],modes[b]) for a,b in combinations(modes,2)}
    protocol=dict(prev['protocol'])
    protocol.update(policy='Base Stairs except for listed windows; same MC drivers in all modes',
        windows={'Baseline_Stairs':[], 'Split_HighOnly':['high:V4_35'], 'Split_DualHurdle':['low:V2_20','high:V4_35'], 'Switching_prior':['low:V4_35','high:V4_35']})
    r=dict(status='COMPLETE',seed=SEED,n_per_mode=N,course=prev['course'],initial_match=True,initial=modes[MODES[0]]['initial'],
        overflow_count=0,sha256=hashes,integrity_verified=True,modes=modes,paired=pairs,protocol=protocol,
        historical_reference=str(PREV),raw_dir=str(out))
    path=DEST if not DEST.exists() else out/DEST.name
    save(path,r)
    path.with_suffix('.json.sha256').write_text(sha(path)+'  '+path.name+'\n')
    report(r,path)
def worker(mode):
    import torch,numpy as np
    from nn10_v4 import Agent,reference,OUT,D
    import world as src
    import k1_course as k
    from k1_official_safe_driver import make_driver
    torch.set_grad_enabled(False)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    ref=reference()
    net=Agent('R',ref)
    ck=torch.load(CK,map_location='cpu',weights_only=True)
    assert ck['base_sha']==sha(Path(os.environ['ONNX']))
    net.load_state_dict(ck['net'],strict=True)
    net.eval().requires_grad_(False)
    assert all(torch.equal(t,ref.state_dict()[key]) for key,t in net.actor.base.state_dict().items())
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    import copy
    low=copy.deepcopy(net)
    low_ck=torch.load(LOW,map_location='cpu',weights_only=True)
    assert low_ck['base_sha']==ck['base_sha'] and low_ck['height']==.20 and ck['height']==.35
    low.load_state_dict(low_ck['net'],strict=True)
    assert all(torch.equal(t,ref.state_dict()[key]) for key,t in low.actor.base.state_dict().items())
    assert all(torch.isfinite(t).all() for t in low.state_dict().values())
    c=k.CourseCfg()
    cfg=k.make_course_env_cfg(c,num_envs=N,spawn_noise=.05,terminate_on_fall=True)
    cfg.seed=SEED
    u=src.ManagerBasedRlEnv(cfg=cfg,device=D)
    env=src.RslRlVecEnvWrapper(u,clip_actions=src.load_rl_cfg(k.POLICY_TASK_ID).clip_actions)
    try:
        judge=k.Referee(env,c,k.RefereeCfg(fall_mode='dnf',max_lap_time=600.,stuck_timeout=40.,one_shot=True),verbose=False)
        assert judge.sensor is not None and abs(u.step_dt-.02)<1e-6
        grid=src.MeshMap(c,src.RoughProfile(c),D)
        grid.verify(u)
        robot=u.scene['robot'].data
        drivers=[make_driver(c,i) for i in range(N)]
        course=dict(low_height=c.low_hurdle_height,low_y=list(c.low_hurdles),high_height=c.high_hurdle_height,
                    high_y=c.high_hurdle_y,lap_end_y=c.lap_end_y,bonus_finish_y=c.bonus_finish_y)
        print(course)
        alpha=np.zeros((N,2),dtype=np.float32)
        last_target=['base']*N
        events=[[] for _ in range(N)]
        last=['start']*N
        prev=[None]*N
        end_section=[None]*N
        class Monitor(k.CourseController):
            def states(self):
                self.sample=super().states()
                return self.sample
        def section(i,x,y):
            dr=drivers[i]
            task=dr.inner.k
            if task>=4:
                if abs(x)<=c.half_w+.35:
                    if y<=c.high_hurdle_y+1.2:return 'high_hurdle'
                    if y<min(c.low_hurdles)-.8:return 'lap_approach'
                    if y<=max(c.low_hurdles)+1.2:
                        return 'low_'+str(1+int(np.argmin(np.abs(np.asarray(c.low_hurdles)-y))))
                return 'return_turn'
            if task in (1,2,3) or (y>=c.top_y0-.25 and x<=c.ball_x+1.15):return 'soccer'
            if dr.active or (abs(x-c.L)<c.half_w+.4 and c.stairs_y0-.7<=y<=c.cp2_y):return 'stairs'
            if y>c.cp2_y:return 'zigzag'
            if x>=c.rough_x0-.5 and x<=c.rough_x1+.3 and abs(y)<c.half_w+.2:return 'rough'
            return 'flat'
        def act(obs):
            for i,s in enumerate(ctrl.sample):
                if judge.retired[i]:
                    if end_section[i] is None:end_section[i]=last[i]
                    continue
                key=section(i,s.x,s.y)
                last[i]=key
                prev[i]=[s.x,s.y]
                target='base'
                if mode=='Split_DualHurdle' and key.startswith('low_'):target='low'
                if mode!='Baseline_Stairs' and key=='high_hurdle':target='high'
                if target!=last_target[i]:
                    events[i].append(dict(t=s.t,x=s.x,y=s.y,section=key,target=target))
                    last_target[i]=target
                for j,kind in enumerate(('low','high')):
                    alpha[i,j]=min(1.,alpha[i,j]+.125) if target==kind else max(0.,alpha[i,j]-.125)
            assert (alpha.sum(1)<=1).all()
            actions=ref(obs['actor'])
            if alpha.any():
                h=grid.raw(robot.root_link_pos_w-u.scene.env_origins,robot.heading_w)
                x=torch.cat((obs['actor'],h),1)
                for j,specialist in enumerate((low,net)):
                    if alpha[:,j].any():
                        actions=torch.lerp(actions,specialist(x),torch.as_tensor(alpha[:,j],device=D)[:,None])
            if not torch.isfinite(actions).all():raise FloatingPointError(mode)
            return actions.clamp(-4.,4.)
        ctrl=Monitor(env,act,judge,drivers)
        obs=env.get_observations()
        home={key:getattr(u.sim.data,key).clone() for key in ('qpos','qvel')}
        init=hashlib.sha256(torch.cat([home['qpos'],home['qvel']],1).cpu().numpy().tobytes()).hexdigest()
        prior=json.loads(PREV.read_text())['modes']['Switching']
        assert init==prior['initial'] and course==prior['course'],'unequal initial physics or course'
        print('initial',init)
        for tick in range(int(720/u.step_dt)):
            a=ctrl(obs)
            if judge.all_done:break
            if any(judge.retired):
                ids=torch.tensor(judge.retired,device=D)
                a[ids]=0.
                for key,value in home.items():getattr(u.sim.data,key)[ids]=value[ids]
            obs,_,_,_=env.step(a)
            if not torch.isfinite(u.sim.data.qvel[:]).all():raise FloatingPointError('nonfinite qvel')
            if tick%1000==0:print('lap',mode,tick,sum(judge.retired),flush=True)
        judge.finalize()
        assert judge.all_done and len(judge.results)==N
        rows=[]
        for i,t in enumerate(judge.timers):
            rec=t.row()
            ok=t.status in ('finished','bonus')
            assert t.respawns==0 and (ok or t.status=='dnf')
            reason=t.fail_reason
            typ=None if ok else ('fall' if reason.startswith('fell') else 'stuck' if reason.startswith('stuck') else 'other')
            rows.append(dict(**rec,slot=i,section=end_section[i] if not ok else None,dnf_type=typ,
                lap_s=float(t.lap_time) if ok else None,events=events[i],last_live_xy=prev[i]))
        laps=[v['lap_s'] for v in rows if v['lap_s'] is not None]
        cnt=Counter(v['dnf_type'] for v in rows)
        save(OUT/(mode+'.json'),dict(initial=init,course=course,rows=rows,finished=len(laps),completion_rate=len(laps)/N,
             fall_dnf=cnt['fall'],stuck_dnf=cnt['stuck'],other_dnf=cnt['other'],bonus=sum(v['bonus'] for v in rows),
             dnf_sections=dict(Counter(v['section'] for v in rows if v['dnf_type'])),
             mean_lap_s=statistics.mean(laps) if laps else None,best_lap_s=min(laps) if laps else None))
    finally:env.close()
if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:worker(sys.argv[2])
    else:main()

