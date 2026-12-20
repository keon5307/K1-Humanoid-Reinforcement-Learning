#!/usr/bin/env python3
"""Read-only deterministic checkpoint evaluation; outputs only to fresh eval paths."""
import os,sys,json,hashlib,tempfile,subprocess,re,time
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
PROJECT=Path('/root/projects/kw_rl_termprj_2026')
MC=Path('/root/NN02.WxVzWMkh/runtime')
DEST=ROOT/'eval_30cm_course_result.json'
SEED=75001
MODELS={'V4_35':ROOT/'NN10_V4_train_o7aT63EM/best_35cm.pt',
        'V4_32':ROOT/'NN10_V4_train_o7aT63EM/best_32cm.pt',
        'V3_28':Path('/root/NN10_V3/NN10_V3_train_9jlyIljU/best_28cm.pt')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    for folder,manifest in [(ROOT,ROOT/'SHA256SUMS'),(PROJECT/'mission/src/k1_course',ROOT/'course.sha256')]:
        subprocess.run(['sha256sum','-c',str(manifest),'--quiet'],cwd=folder,check=True)
    for p in MODELS.values():
        assert (p.parent/'status.txt').read_text().strip()=='COMPLETE' and not (p.parent/'overflow.txt').stat().st_size
        assert sha(p)==json.loads((p.parent/'best.json').read_text())[p.stem[5:]]['sha']
def report(r):
    print('Seed 75001 | 30 cm hurdles | 512 trials per policy')
    print('Model   Succ% Clean% Fall% Stall%     Ret  foot_z_p90(m) ForceInt(Ns)  Sum(Ns)')
    for name,d in r['models'].items():
        t=d['hurdle']['terrain']['hurdle']
        print('%-6s %6.2f %6.2f %5.2f %6.2f %8.3f %13.4f %12.3f %9.2f'%(name,100*t['success_rate'],100*d['hurdle']['clean_success_rate'],100*t['fall_rate'],100*t['stall_rate'],t['episode_return'],d['foot_z_p90_m'],d['mean_force_Ns'],d['hurdle']['trace']['force_integral_Ns']))
    print('Segments: Succ/Fall/Stall (%) per 128 trials | continuous lap: DNF on fall')
    print('Model      flat              rough             stairs            hurdle30          Lap (%)')
    for name,d in r['models'].items():
        cells=[]
        for terrain in ('flat','rough','stairs','hurdle'):
            t=d['segments']['terrain'][terrain]
            cells.append(('%5.1f/%5.1f/%5.1f'%tuple(100*t[k+'_rate'] for k in ('success','fall','stall'))))
        l=d['lap']
        print(name,' '.join(cells),'%d/%d (%.2f%%)'%(l['finished'],l['n'],100*l['completion_rate']))
def main():
    verify()
    out=Path(tempfile.mkdtemp(prefix='eval30_',dir=ROOT))
    print(out,flush=True)
    env=dict(os.environ,OUT=str(out),PROJECT=str(PROJECT),ONNX=str(ROOT/'k1_stairs.onnx'),
             MC_ASSETS=str(MC),K1_OFFICIAL_MC_MODE='both',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',
             PYTHONPATH=str(PROJECT/'mission/src')+':'+str(MC),MUJOCO_GL='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('RESUME_EVAL',None)
    if len(sys.argv)>1:
        assert len(sys.argv)==3 and sys.argv[1]=='--resume'
        prev=Path(sys.argv[2]).resolve()
        assert prev.parent==ROOT and prev.name.startswith('eval30_')
        assert (prev/'status.txt').read_text().strip()=='FAILED'
        log0=(prev/'run.log').read_text(errors='replace')
        assert not re.search(r'overflow|too many contacts|buffer full|contact buffer.*(limit|exceed)|Traceback',log0,re.I)
        env['RESUME_EVAL']=str(prev)
    log=out/'run.log'
    try:
        with log.open('w') as f:
            proc=subprocess.run([sys.executable,'-Bu',__file__,'--worker'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=885)
        lines=log.read_text(errors='replace').splitlines()
        bad=[s for s in lines if re.search(r'overflow|too many contacts|buffer full|contact buffer.*(limit|exceed)',s,re.I)]
        (out/'overflow.txt').write_text('\n'.join(bad))
        if proc.returncode or bad:raise RuntimeError('worker failed or overflow: '+str(bad[:2]))
        verify()
        r=json.loads((out/'summary.json').read_text())
        assert len(r['models'])==3
        r.update(status='COMPLETE',overflow=False,output_dir=str(out),script_sha256=sha(Path(__file__)))
        target=DEST if not DEST.exists() else out/DEST.name
        with target.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
        report(r)
        print(target,sha(target))
        (out/'status.txt').write_text('COMPLETE\n')
    except BaseException:
        (out/'status.txt').write_text('FAILED\n')
        print('\n'.join(log.read_text(errors='replace').splitlines()[-24:]))
        raise

def worker():
    import torch,numpy as np
    from nn10_v4 import Agent,reference,make_world,validation,release,OUT,write,D,FIELDS,evaluate
    from course7 import Course
    import world as src
    import k1_course as k
    from k1_official_safe_driver import make_driver
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_grad_enabled(False)
    ref=reference()
    nets={}
    r=dict(seed=SEED,low_hurdle_height=.30,models={},lap_protocol=dict(n=16,driver='Safe Driver + stairs and soccer MC',mode='dnf',spawn_noise=.05,stuck_timeout_s=40,max_lap_s=600),
           definitions=dict(foot_z_p90_m='pooled live left/right sole minima, metres',mean_force_Ns='sum of shin force integral over live steps / 512',clean='success without shin-bar contact',segments='independent resets per terrain; not lap completion'))
    for name,p in MODELS.items():
        ck=torch.load(p,map_location='cpu',weights_only=True)
        assert ck['base_sha']==sha(Path(os.environ['ONNX']))
        net=Agent('R',ref)
        net.load_state_dict(ck['net'],strict=True)
        net.eval().requires_grad_(False)
        assert all(torch.isfinite(t).all() for t in net.state_dict().values())
        nets[name]=net
        r['models'][name]=dict(path=str(p),sha=sha(p),height=ck['height'],step=ck['global_step'])
    if os.environ.get('RESUME_EVAL'):
        previous=Path(os.environ['RESUME_EVAL'])
        old=json.loads((previous/'progress.json').read_text())
        assert old['seed']==SEED and old['low_hurdle_height']==.30
        for name,d in r['models'].items():
            v=old['models'][name]
            assert all(v[k]==val for k,val in d.items())
            if 'hurdle' in v:
                assert v['hurdle']['terrain']['hurdle']['n']==512 and v['hurdle']['seed']==SEED
            if 'segments' in v:
                assert v['segments']['seed']==SEED and sum(q['n'] for q in v['segments']['terrain'].values())==512
            if 'lap' in v:assert len(v['lap']['rows'])==v['lap']['n']==16
        r=old
        r.setdefault('previous_batches',[]).append(dict(dir=str(previous),progress_sha=sha(previous/'progress.json'),log_sha=sha(previous/'run.log')))
        write('progress.json',r)
    for i,(name,net) in enumerate(nets.items()):
        if 'hurdle' in r['models'][name]:continue
        w=make_world(512,.30)
        try:
            print('hurdle',name,flush=True)
            d=r['models'][name]
            h=validation(w,net,ref,name)
            net.eval()
            assert h['terrain']['hurdle']['n']==512
            with np.load(OUT/f'validation_{name}_30cm.npz') as z:
                f=z['trace']
                live=f[:,:,FIELDS.index('live')]>0
                feet=f[:,:,[FIELDS.index('foot_z_L'),FIELDS.index('foot_z_R')]]
                force=f[:,:,FIELDS.index('force_integral_Ns')]
                d.update(foot_z_p90_m=float(np.percentile(feet[live],90)),
                         foot_z_per_trial_peak_p90_m=float(np.percentile(np.where(live[:,:,None],feet,-np.inf).max((0,2)),90)),
                         mean_force_Ns=float(force[live].sum(dtype=np.float64)/512))
            d['hurdle']=h
            print('hurdle done',name,h['success_count'],h['clean_success_count'],flush=True)
            write('progress.json',r)
        finally:w.env.close()
        del w
        release()
    for name,net in nets.items():
        if 'segments' in r['models'][name]:continue
        w=Course(512,74010,height=.30,all_bars=False)
        try:
            print('segments',name,flush=True)
            t=evaluate(w,net,SEED,'segments_'+name)
            assert all(t['terrain'][k]['n']==128 for k in src.TERRAINS)
            r['models'][name]['segments']=t
            write('progress.json',r)
        finally:w.env.close()
        del w
        release()
    def lap(name,net):
        n=16
        c=src.curriculum(.30)
        cfg=k.make_course_env_cfg(c,num_envs=n,spawn_noise=.05,terminate_on_fall=True)
        cfg.seed=SEED
        u=src.ManagerBasedRlEnv(cfg=cfg,device=D)
        env=src.RslRlVecEnvWrapper(u,clip_actions=src.load_rl_cfg(k.POLICY_TASK_ID).clip_actions)
        try:
            r['lap_protocol']['high_hurdle_height']=c.high_hurdle_height
            judge=k.Referee(env,c,k.RefereeCfg(fall_mode='dnf',max_lap_time=600.,stuck_timeout=40.,one_shot=True),verbose=False)
            assert judge.sensor is not None
            grid=src.MeshMap(c,src.RoughProfile(c),D)
            grid.verify(u)
            robot=u.scene['robot'].data
            def act(obs):
                h=grid.raw(robot.root_link_pos_w-u.scene.env_origins,robot.heading_w)
                a=net(torch.cat((obs['actor'],h),1))
                if not torch.isfinite(a).all():raise FloatingPointError(name)
                return a.clamp(-4.,4.)
            ctrl=k.CourseController(env,act,judge,[make_driver(c,i) for i in range(n)])
            obs=env.get_observations()
            home={key:getattr(u.sim.data,key).clone() for key in ('qpos','qvel')}
            init=hashlib.sha256(torch.cat([home['qpos'],home['qvel']],1).cpu().numpy().tobytes()).hexdigest()
            for tick in range(int(720/u.step_dt)):
                a=ctrl(obs)
                if judge.all_done:break
                if any(judge.retired):
                    ids=torch.tensor(judge.retired,device=D)
                    a[ids]=0.
                    for key,value in home.items():getattr(u.sim.data,key)[ids]=value[ids]
                obs,_,_,_=env.step(a)
                if not torch.isfinite(u.sim.data.qvel[:]).all():raise FloatingPointError('nonfinite qvel')
                if tick%1000==0:print('lap',name,tick,sum(judge.retired),flush=True)
            judge.finalize()
            assert judge.all_done and len(judge.results)==n
            rows=[dict(slot=i,**t.row()) for i,t in enumerate(judge.timers)]
            done=sum(x['status'] in ('finished','bonus') for x in rows)
            return dict(n=n,initial=init,finished=done,completion_rate=done/n,rows=rows)
        finally:env.close()
    for name,net in nets.items():
        if 'lap' in r['models'][name]:continue
        r['models'][name]['lap']=lap(name,net)
        print('lap done',name,r['models'][name]['lap']['finished'],flush=True)
        write('progress.json',r)
        release()
    r['matching_initial_hashes']={k:len({d[k]['initial'] for d in r['models'].values()})==1 for k in ('hurdle','segments','lap')}
    write('summary.json',r)
if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    else:main()

