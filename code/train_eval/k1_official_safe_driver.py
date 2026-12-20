"""K1 official MJLab/Warp custom driver; use with unmodified run_course.py.
Frozen PPO + R30 + EFF03 MC + soccer MC. No training or scoring overrides.
Required env vars: ONNX, MC_ASSETS. Optional K1_OFFICIAL_MC_MODE (both default).
Derived from the verified native demo; official CP1 gates stairs entry.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from k1_course.follower import CourseFollower, PoseTask, PushTask

EXPECTED_HASH = '9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c'
ACTIONS = ((.06,.60),(.00,.60),(.03,.60),(.09,.60),(.06,.45),(.06,.75))
BINS = dict(relative_x_m=.05, yaw_rad=.12, ball_x_m=.04)
SOCCER_DIR = 'XP-SOCCER-CONTACT-20261215_113942'
STAIRS_DIR = 'XP-STAIRS-EFF02-20261215_164637'

def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))

def tri(x,t):
    return 0 if x < -t else 2 if x > t else 1

def encode(s,c):
    dx = s.x-s.ball_x-.06
    yaw = wrap(s.yaw-math.pi/2)
    bx = s.ball_x-c.goal_centre_x
    st = (tri(dx,BINS['relative_x_m'])*2+int(abs(yaw)>BINS['yaw_rad']))*3+tri(bx,BINS['ball_x_m'])
    return st,dx,yaw,bx

@lru_cache(maxsize=4)
def load_assets(root,onnx):
    root=Path(root); sr=root/SOCCER_DIR
    sha=hashlib.sha256(Path(onnx).read_bytes()).hexdigest()
    cfg=json.loads((sr/'train/config.json').read_text())
    if sha!=EXPECTED_HASH or cfg['actor_sha256']!=sha:
        raise RuntimeError('ONNX SHA256 mismatch')
    if cfg['bins']!=BINS or cfg['actions']!=[list(a) for a in ACTIONS]:
        raise RuntimeError('Soccer state/action definition mismatch')
    q=np.load(sr/'train/q_values.npy',allow_pickle=False)
    v=np.load(sr/'train/visits.npy',allow_pickle=False)
    if q.shape!=(18,6) or v.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(v).all() or (v<0).any():
        raise RuntimeError('Invalid MC arrays')
    for name,arr in [('q_values.npy',q),('visits.npy',v)]:
        if not np.array_equal(arr,np.load(sr/'eval'/name,allow_pickle=False)):
            raise RuntimeError('Train/eval mismatch: '+name)
    q.setflags(write=False); v.setflags(write=False)
    records=json.loads((root/STAIRS_DIR/'policies_A6.json').read_text())
    r=next(r for r in records['371101'] if r['budget']==384)
    speeds=tuple(map(float,r['policy_speeds']['mc']))
    if speeds!=(.60,.75,.75):
        raise RuntimeError('Unexpected stairs policy')
    return q,v,speeds

class OffsetPush(PushTask):
    def __init__(self,old):
        super().__init__(tuple(old.target),old.y_end,old.speed)
        self.offset=.06
    def command(self,s):
        if s.y>=self.y_end: return None
        if self.origin is None:
            b=np.array([s.ball_x,s.ball_y],dtype=float)
            d=self.target-b
            self.dir=d/max(np.linalg.norm(d),1e-6)
            self.origin=b+np.array([self.offset,0.])
        return super().command(s)

class DecisionPose(PoseTask):
    def __init__(self,old,push,owner):
        super().__init__(float(old.target[0]),float(old.target[1]),old.yaw,
                         tol=old.tol,yaw_tol=old.yaw_tol,v_max=old.v_max,
                         v_min=old.v_min,timeout=old.timeout,x_from_ball=False)
        self.push=push; self.owner=owner; self.chosen=False; self.offset=.06
    def reset(self):
        super().reset(); self.chosen=False; self.offset=.06
        self.push.offset=.06; self.push.speed=.60
    def command(self,s):
        if not self.chosen:
            st,dx,yaw,bx=encode(s,self.owner.c)
            a=int(np.argmax(self.owner.q[st])) if self.owner.soccer else 0
            n=int(self.owner.v[st].sum())
            self.offset,self.push.speed=ACTIONS[a]; self.push.offset=self.offset
            self.chosen=True
            print(f'[MC_SOCCER] env={self.owner.env_id} t={s.t:.2f} enabled={self.owner.soccer} state={st} action={a} visits={n} offset={self.offset:.2f} speed={self.push.speed:.2f} dx={dx:.5f} yaw_error={yaw:.5f} ball_lateral={bx:.5f}',flush=True)
        self.target[0]=s.ball_x+self.offset
        return super().command(s)

class Driver:
    def __init__(self,c,env_id):
        self.c=c; self.env_id=env_id
        self.mode=os.environ.get('K1_OFFICIAL_MC_MODE','both')
        if self.mode not in ('both','stairs','soccer','baseline'):
            raise ValueError('K1_OFFICIAL_MC_MODE must be both/stairs/soccer/baseline')
        self.stairs=self.mode in ('both','stairs'); self.soccer=self.mode in ('both','soccer')
        self.q,self.v,self.speeds=load_assets(os.environ['MC_ASSETS'],os.environ['ONNX'])
        self.start_y=c.stairs_y0-.7; self.end_y=c.cp2_y
        self.thresholds=(c.stairs_top_y[0]+.25,c.stairs_top_y[1]-.40)
        if not self.start_y<self.thresholds[0]<self.thresholds[1]<self.end_y:
            raise RuntimeError('Unexpected stairs geometry')
        self.inner=CourseFollower(c)
        if not isinstance(self.inner.tasks[2],PoseTask) or not isinstance(self.inner.tasks[3],PushTask):
            raise RuntimeError('Unexpected official follower layout')
        push=OffsetPush(self.inner.tasks[3]); self.inner.tasks[3]=push
        self.inner.tasks[2]=DecisionPose(self.inner.tasks[2],push,self)
        self.stage=0; self.active=False; self.done=False
        if env_id==0:
            print(f'[OFFICIAL_CONFIG] mode={self.mode} actor_hash_match=True rough_scale=0.75 visits={int(self.v.sum())} stairs_seed=371101 budget=384 speeds={self.speeds} thresholds={self.thresholds} entry={self.start_y:.3f} exit={self.end_y:.3f} cp_gate=1 stairs_speed_cap=0.60',flush=True)
    def reset(self):
        self.inner.reset(); self.stage=0; self.active=False; self.done=False
    def on_respawn(self):
        self.inner.on_respawn()
        # Official respawn may move the robot to an earlier checkpoint.
        # Re-enter stairs only if actual checkpoint and geometry permit it.
        self.active=False; self.done=False; self.stage=0
        print(f'[DRIVER_RESPAWN] env={self.env_id}',flush=True)
    def command(self,s):
        c=self.c
        cmd=self.inner.command(s)
        # Exactly the native R30 region and command scaling.
        vx,vy,wz=cmd
        if self.inner.k==0 and abs(s.y)<=c.half_w and c.rough_x0-.5<=s.x<=c.rough_x1+.3:
            cmd=(float(.75*vx),float(vy),float(.75*wz))
        if not self.stairs or self.done: return cmd
        heading=wrap(s.yaw-math.pi/2)
        if not self.active:
            if (self.inner.k==0 and s.checkpoints==1 and self.start_y<=s.y<self.end_y
                    and abs(s.x-c.L)<=.20 and abs(heading)<=.35):
                self.active=True
                print(f'[MC_STAIRS_ENTER] env={self.env_id} t={s.t:.2f} cp={s.checkpoints} x={s.x:.3f} y={s.y:.3f}',flush=True)
            else: return cmd
        if s.y>=self.end_y or s.checkpoints>=2 or self.inner.k!=0:
            self.active=False; self.done=True
            print(f'[MC_STAIRS_EXIT] env={self.env_id} t={s.t:.2f} cp={s.checkpoints} x={s.x:.3f} y={s.y:.3f}',flush=True)
            return cmd
        if abs(s.x-c.L)>c.half_w+.05:
            self.active=False; self.done=True
            print(f'[MC_STAIRS_ABORT] env={self.env_id} t={s.t:.2f} x={s.x:.3f} y={s.y:.3f}',flush=True)
            return cmd
        stage=max(self.stage,int(s.y>=self.thresholds[0])+int(s.y>=self.thresholds[1]))
        if stage!=self.stage:
            print(f'[MC_STAIRS_STAGE] env={self.env_id} t={s.t:.2f} stage={stage} speed={min(self.speeds[stage], 0.60):.2f}',flush=True)
        self.stage=stage
        err=wrap(math.atan2(.55,c.L-s.x)-s.yaw)
        requested=min(self.speeds[stage], 0.60)
        v=min(requested,.30) if abs(err)>.35 or abs(s.x-c.L)>.20 else requested
        wz=2*v*math.sin(err)/max(math.hypot(.55,c.L-s.x),1e-3)
        if abs(wz)>1:
            v/=abs(wz); wz=max(-1.,min(1.,wz))
        return float(v),0.,float(wz)

def make_driver(course,env_id):
    return Driver(course,env_id)
