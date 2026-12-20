"""Native demo adapter. Keep baseline R30 driver, frozen MC tables; no training.
Stairs: exact EFF03 local command law, monotone stage, on full-course geometry.
Soccer: exact contact state encoding/greedy action, once at task 2.
No official referee or score. Use only with validated lite06b native runner.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from k1_course.policy import load_object
from k1_soccer_alignment02 import OffsetPose, OffsetPush

EXPECTED_HASH='9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c'
ACTIONS=[(.06,.60),(.00,.60),(.03,.60),(.09,.60),(.06,.45),(.06,.75)]
BINS=dict(relative_x_m=.05,yaw_rad=.12,ball_x_m=.04)

def tri(x,t): return 0 if x < -t else 2 if x > t else 1

def encode(s,c):
    dx=s.x-s.ball_x-.06
    yaw=math.atan2(math.sin(s.yaw-math.pi/2),math.cos(s.yaw-math.pi/2))
    bx=s.ball_x-c.goal_centre_x
    idx=(tri(dx,BINS['relative_x_m'])*2+int(abs(yaw)>BINS['yaw_rad']))*3+tri(bx,BINS['ball_x_m'])
    return idx, dx, yaw, bx

class DecisionPose(OffsetPose):
    def __init__(self,old,push,owner):
        self.push=push; self.owner=owner; self.chosen=False
        super().__init__(old,.06)
    def reset(self):
        super().reset(); self.chosen=False
    def command(self,s):
        if not self.chosen:
            st,dx,yaw,bx=encode(s,self.owner.c)
            v=self.owner.v; q=self.owner.q
            a=int(np.argmax(q[st])); n=int(v[st].sum())
            self.offset,self.push.speed=ACTIONS[a]; self.push.offset=self.offset; self.chosen=True
            print(f'[MC_SOCCER] t={s.t:.2f} state={st} action={a} visits={n} offset={self.offset:.2f} speed={self.push.speed:.2f} dx={dx:.5f} yaw_error={yaw:.5f} ball_lateral={bx:.5f}',flush=True)
        return super().command(s)

class Driver:
    def __init__(self,c,env_id):
        self.c=c; self.mode=os.environ['K1_DEMO_MC_MODE']
        if self.mode not in ('soccer','stairs','both','baseline'): raise ValueError(self.mode)
        self.soccer=self.mode in ('soccer','both'); self.stairs=self.mode in ('stairs','both')
        root=Path(os.environ['MC_ASSETS']); sr=root/'XP-SOCCER-CONTACT-20261215_113942'
        cfg=json.loads((sr/'train/config.json').read_text()); sha=hashlib.sha256(Path(os.environ['ONNX']).read_bytes()).hexdigest()
        if sha!=EXPECTED_HASH or cfg['actor_sha256']!=sha: raise RuntimeError('ONNX hash mismatch')
        if cfg['bins']!=BINS or cfg['actions']!=[list(x) for x in ACTIONS]: raise RuntimeError('State/action definition mismatch')
        self.q=np.load(sr/'train/q_values.npy',allow_pickle=False); self.v=np.load(sr/'train/visits.npy',allow_pickle=False)
        if self.q.shape!=(18,6) or self.v.shape!=self.q.shape or not np.isfinite(self.q).all() or not np.isfinite(self.v).all() or (self.v<0).any(): raise RuntimeError('Invalid MC table')
        for f,arr in [('q_values.npy',self.q),('visits.npy',self.v)]:
            if not np.array_equal(arr,np.load(sr/'eval'/f,allow_pickle=False)): raise RuntimeError('Train/eval mismatch '+f)
        self.q.setflags(write=False);self.v.setflags(write=False)
        p=json.loads((root/'XP-STAIRS-EFF02-20261215_164637/policies_A6.json').read_text())
        record=next(r for r in p['371101'] if r['budget']==384)
        self.speeds=tuple(map(float,record['policy_speeds']['mc']))
        if self.speeds!=(.60,.75,.75): raise RuntimeError('Unexpected selected MC policy')
        self.start_y=c.stairs_y0-.7; self.end_y=c.cp2_y
        self.thresholds=(c.stairs_top_y[0]+.25,c.stairs_top_y[1]-.40)
        if not self.start_y<self.thresholds[0]<self.thresholds[1]<self.end_y: raise RuntimeError('Stairs geometry mismatch')
        self.base=load_object(os.environ['ROUGH_DRIVER']+':make_driver')(c,env_id)
        # Known R30 wrapper -> Adaptive02 -> CourseFollower.
        self.inner=self.base.base.inner
        if self.soccer:
            d=self.base.base
            push=OffsetPush(self.inner.tasks[3],.06)
            self.inner.tasks[3]=push; d.push=push
            self.inner.tasks[2]=DecisionPose(self.inner.tasks[2],push,self)
        self.stage=0; self.active=False; self.done=False
        print(f'[MC_CONFIG] mode={self.mode} actor_hash_match=True visits={int(self.v.sum())} stairs_seed=371101 budget=384 speeds={self.speeds} thresholds={self.thresholds} entry={self.start_y:.3f} exit={self.end_y:.3f}',flush=True)
    def reset(self):
        self.base.reset(); self.stage=0; self.active=False; self.done=False
    def on_respawn(self):
        self.base.on_respawn()
    def command(self,s):
        cmd=self.base.command(s)
        if not self.stairs or self.done: return cmd
        c=self.c
        # Start only on right ascending corridor, task 0, heading approximately +y.
        # A geometric entrance gate replaces unavailable official CP1.
        heading=math.atan2(math.sin(s.yaw-math.pi/2),math.cos(s.yaw-math.pi/2))
        if not self.active:
            if self.inner.k==0 and self.start_y<=s.y<self.end_y and abs(s.x-c.L)<=.20 and abs(heading)<=.35:
                self.active=True
                print(f'[MC_STAIRS_ENTER] t={s.t:.2f} x={s.x:.3f} y={s.y:.3f}',flush=True)
            else: return cmd
        if s.y>=self.end_y or self.inner.k!=0:
            self.active=False; self.done=True
            print(f'[MC_STAIRS_EXIT] t={s.t:.2f} x={s.x:.3f} y={s.y:.3f}',flush=True)
            return cmd
        # Stage and control formula from stairs_eff_rollout.py. Existing follower
        # still advances internally (called above); only local command is replaced.
        stage=max(self.stage,int(s.y>=self.thresholds[0])+int(s.y>=self.thresholds[1]))
        if stage!=self.stage:
            print(f'[MC_STAIRS_STAGE] t={s.t:.2f} stage={stage} speed={self.speeds[stage]:.2f}',flush=True)
        self.stage=stage
        err=math.atan2(.55,c.L-s.x)-s.yaw; err=math.atan2(math.sin(err),math.cos(err))
        requested=self.speeds[stage]
        v=min(requested,.30) if abs(err)>.35 or abs(s.x-c.L)>.20 else requested
        wz=2*v*math.sin(err)/max(math.hypot(.55,c.L-s.x),1e-3)
        if abs(wz)>1: v/=abs(wz); wz=max(-1.,min(1.,wz))
        # Do not keep overriding if off the stairs corridor; no teleport/reset.
        if abs(s.x-c.L)>c.half_w+.05:
            print(f'[MC_STAIRS_ABORT] t={s.t:.2f} x={s.x:.3f} y={s.y:.3f}',flush=True)
            self.active=False; self.done=True; return cmd
        return float(v),0.,float(wz)

def make_driver(course,env_id): return Driver(course,env_id)
