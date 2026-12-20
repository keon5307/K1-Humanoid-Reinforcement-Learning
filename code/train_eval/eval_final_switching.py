#!/usr/bin/env python3
"""Original CourseCfg, two paired one-shot batches. No training or checkpoint writes."""
import os,sys,json,time,hashlib,subprocess,tempfile,re,statistics
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
PROJECT=Path('/root/projects/kw_rl_termprj_2026')
MC=Path('/root/NN02.WxVzWMkh/runtime')
CK=ROOT/'NN10_V4_train_o7aT63EM/best_35cm.pt'
DEST=ROOT/'eval_final_switching_result.json'
SEED=75001
N=16
MODES=('Single','Switching')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    for folder,manifest in [(ROOT,ROOT/'SHA256SUMS'),(PROJECT/'mission/src/k1_course',ROOT/'course.sha256')]:
        subprocess.run(['sha256sum','-c',str(manifest),'--quiet'],cwd=folder,check=True)
    assert (CK.parent/'status.txt').read_text().strip()=='COMPLETE' and not (CK.parent/'overflow.txt').stat().st_size
    assert sha(CK)==json.loads((CK.parent/'best.json').read_text())['35cm']['sha']=='b9ff0ed152b7189bcc70e79412aac9d083485e4fe35fa5285976b34eb04bda17'
    return {str(p):sha(p) for p in [CK,ROOT/'eval_30cm_course.py',ROOT/'SHA256SUMS',ROOT/'course.sha256',ROOT/'k1_stairs.onnx',Path(__file__),*sorted(MC.rglob('*.npy')),*sorted(MC.rglob('*.json')),MC/'k1_official_safe_driver.py']}
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
def report(r,path):
    fmt=lambda t:'--' if t is None else f'{t:.2f}'
    print('Mode        Lap   Rate     Fall Stuck Other Mean(s) Best(s) Bonus  DNF sections')
    for name,v in r['modes'].items():
        print(f"{name:10} {v['finished']:2}/16 {v['completion_rate']*100:6.2f}%  {v['fall_dnf']:3} {v['stuck_dnf']:5} {v['other_dnf']:5} {fmt(v['mean_lap_s']):>7} {fmt(v['best_lap_s']):>7} {v['bonus']:5}  {v['dnf_sections']}")
        for t in v['rows']:
            if t['status']=='dnf':print(" ",t['slot'],t['section'],t['fail_reason'],t['fail_x'],t['fail_y'])
    print('SHA256',sha(path),path)
    # Historical remote download command omitted for publication.
def main():
    hashes=verify()
    out=Path(tempfile.mkdtemp(prefix='eval_switch_',dir=ROOT))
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
    a,b=modes.values()
    assert a['initial']==b['initial'] and a['course']==b['course']
    diffs=[y['lap_s']-x['lap_s'] for x,y in zip(a['rows'],b['rows']) if x['lap_s'] is not None and y['lap_s'] is not None]
    r=dict(status='COMPLETE',seed=SEED,n_per_mode=N,course=a['course'],initial_match=True,overflow_count=0,sha256=hashes,integrity_verified=True,
        modes=modes,paired_finish_count=len(diffs),paired_mean_switch_minus_single_s=statistics.mean(diffs) if diffs else None,
        paired_outcomes=dict(Counter(''.join('Y' if z['lap_s'] is not None else 'N' for z in pair) for pair in zip(a['rows'],b['rows']))),
        protocol=dict(fall_mode='dnf',respawn=False,stuck_s=40,spawn_noise=.05,driver='Safe Driver, stairs and soccer MC',blend_s=.16,
        low_entry_m=1.2,high_entry_m=1.2,exit_m=.8,policy='base on stairs and soccer for both; residual elsewhere for Single, only in hurdle windows for Switching',action_clamp=4),
        raw_dir=str(out))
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
        alpha=np.full(N,float(mode=='Single'),dtype=np.float32)
        last_target=alpha.copy()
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
                use=(key not in ('stairs','soccer')) if mode=='Single' else (key.startswith('low_') or key=='high_hurdle')
                if use!=last_target[i]:
                    events[i].append(dict(t=s.t,x=s.x,y=s.y,section=key,use_residual=use))
                    last_target[i]=use
                alpha[i]=min(1.,alpha[i]+.125) if use else max(0.,alpha[i]-.125)
            h=grid.raw(robot.root_link_pos_w-u.scene.env_origins,robot.heading_w)
            base=ref(obs['actor'])
            specialist=net(torch.cat((obs['actor'],h),1))
            actions=torch.lerp(base,specialist,torch.as_tensor(alpha,device=D)[:,None])
            if not torch.isfinite(actions).all():raise FloatingPointError(mode)
            return actions.clamp(-4.,4.)
        ctrl=Monitor(env,act,judge,drivers)
        obs=env.get_observations()
        home={key:getattr(u.sim.data,key).clone() for key in ('qpos','qvel')}
        init=hashlib.sha256(torch.cat([home['qpos'],home['qvel']],1).cpu().numpy().tobytes()).hexdigest()
        if mode=='Switching':
            assert init==json.loads((OUT/'Single.json').read_text())['initial'],'unequal starting physics'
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

