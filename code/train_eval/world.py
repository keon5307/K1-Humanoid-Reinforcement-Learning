"""NN-06, GPU-only course segments. Keep simulation cfg and map on one CourseCfg."""
from dataclasses import replace
import math
import numpy as np
import torch
import mujoco
import k1_course as k
from k1_course.course_cfg import RoughProfile
from k1_course.controller import find_command_slice
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from terrain_map import TerrainMap, check_xy
import os
from pathlib import Path

D='cuda:0'
TERRAINS=('flat','rough','stairs','hurdle')
EXTRA=['clearance_relief','progress','time_cost','shin','wall','stagnation','landing','finish','fall','stall','exit','timeout']
def curriculum(height=.143):
    if not .14 <= height <= .36:
        raise ValueError(height)
    return replace(k.CourseCfg(),low_hurdle_height=height)

class MeshMap(TerrainMap):
    """Same 77 cells and sampling offsets. Warp dr=(1,0) uses the SW-NE diagonal."""
    def height(self,x,y):
        check_xy(x,y)
        w=self.c.half_w
        u=((x-self.x0)*(self.nx-1)/(self.x1-self.x0)).clamp(0,self.nx-1)
        v=((y+w)*(self.ny-1)/(2*w)).clamp(0,self.ny-1)
        i=u.long().clamp(max=self.nx-2)
        j=v.long().clamp(max=self.ny-2)
        a,b=u-i,v-j
        f=self.field
        h=(1-torch.maximum(a,b))*f[j,i]+torch.minimum(a,b)*f[j+1,i+1]
        h=h+(a-b).relu()*f[j,i+1]+(b-a).relu()*f[j+1,i]
        h=torch.where((x>=self.x0)&(x<=self.x1)&(y.abs()<=w),h,0.)
        for x0,x1,y0,y1,z in self.boxes:
            h=torch.maximum(h,torch.where((x>=x0)&(x<=x1)&(y>=y0)&(y<=y1),z,0.))
        return h

    def verify(self,u):
        m=u.sim.mj_model
        xyz=(u.sim.data.geom_xpos[0]-u.scene.env_origins[0]).cpu().numpy()
        box=m.geom_type==int(mujoco.mjtGeom.mjGEOM_BOX)
        for x0,x1,y0,y1,z in self.boxes:
            pos=[(x0+x1)/2,(y0+y1)/2,z/2]
            size=[(x1-x0)/2,(y1-y0)/2,z/2]
            ok=box & (np.abs(xyz-pos)<2e-4).all(1) & (np.abs(m.geom_size-size)<2e-5).all(1)
            assert ok.sum()==1,(pos,xyz[box][:3])
        ids=np.where(m.geom_type==int(mujoco.mjtGeom.mjGEOM_HFIELD))[0]
        assert len(ids)==1
        j=ids[0]
        idx=m.geom_dataid[j]
        np.testing.assert_allclose(xyz[j],[(self.x0+self.x1)/2,0,0],atol=2e-4)
        np.testing.assert_allclose(m.hfield_size[idx,:2],[(self.x1-self.x0)/2,self.c.half_w],atol=1e-5)
        assert (m.hfield_nrow[idx],m.hfield_ncol[idx])==(self.ny,self.nx)
        adr=m.hfield_adr[idx]
        grid=m.hfield_data[adr:adr+self.nx*self.ny].reshape(self.ny,self.nx)*m.hfield_size[idx,2]
        err=float(np.max(np.abs(grid-self.field.cpu().numpy())))
        assert err<2e-5,err
        return dict(boxes=len(self.boxes),rough_max_error=err,shape=list(grid.shape))

def make(n,seed,c):
    cfg=k.make_course_env_cfg(c,num_envs=n,spawn_noise=0.,terminate_on_fall=False)
    cfg.seed=seed
    assert not cfg.terminations
    cfg.scene.sensors=(*cfg.scene.sensors,ContactSensorCfg(name='shin_ground',
        primary=ContactMatch(mode='body',pattern=('left_knee_link','right_knee_link'),entity='robot'),
        secondary=ContactMatch(mode='body',pattern='terrain'),fields=('found','force'),
        reduce='maxforce',num_slots=1,history_length=cfg.decimation))
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg,device=D),
        clip_actions=load_rl_cfg(k.POLICY_TASK_ID).clip_actions)

def scenarios(c,n,seed):
    # Independent per-slot sequence; policy-dependent completion order never consumes another slot's RNG.
    rng=np.random.default_rng(seed)
    r=rng.uniform(size=(256,n,9))
    t=np.arange(n)%4
    e=np.arange(256)[:,None]+np.arange(n)[None,:]//4
    low=np.asarray(c.low_hurdles)[e%3]
    descent=e%2==1
    rough=np.choose(e%3,[c.rough_x0-.50,c.rough_zones()['banks'][0]+.15,c.rough_zones()['rocks2'][0]-.45])
    start=np.choose(t,[1.90+.25*r[:,:,0],rough+.26*r[:,:,0],
        np.where(descent,c.stairs_top_y[1],c.stairs_y0)-.4-.50*r[:,:,0],low+.5+.88*r[:,:,0]])
    lane=(r[:,:,1]-.5)*.22
    x=np.choose(t,[lane,start,c.L+lane,lane])
    y=np.choose(t,[start,lane,start,start])
    goal=np.choose(t,[-.30,np.minimum(start+2.10,c.rough_x1+.20),
        np.where(descent,c.stairs_y1+.34,c.stairs_top_y[0]+.56),
        -(low-.38-np.where(((e//3)%2==1)&(e%3!=2),c.low_hurdles[0]-c.low_hurdles[1],0))])
    speed=np.choose(t,[.55,.41,.35,.32])*(.85+.30*r[:,:,2])
    angle=np.choose(t,[-np.pi/2,0.,np.pi/2,-np.pi/2])+(.30*r[:,:,3]-.15)
    return torch.tensor(np.stack([x,y,goal,speed,angle,np.floor(30*r[:,:,4]),
                        .05*(r[:,:,5]-.5),.05*(r[:,:,6]-.5)],-1),device=D,dtype=torch.float32)

class World:
    def __init__(self,n,seed):
        self.c=c=curriculum()
        self.n=n
        self.env=make(n,seed,c)
        self.u=u=self.env.unwrapped
        self.robot=u.scene['robot']
        self.d=self.robot.data
        self.origin=u.scene.env_origins
        self.all=torch.arange(n,device=D)
        self.kind=self.all%4
        self.map=MeshMap(c,RoughProfile(c),D)
        self.verify=self.map.verify(u)
        self.base=u.command_manager.get_term('base_velocity')
        self.sites=self.robot.find_sites(['left_foot','right_foot'],preserve_order=True)[0]
        if len(set(self.sites))!=2 or not all(0<=i<self.d.site_pos_w.shape[1] for i in self.sites):
            raise ValueError('invalid robot foot sites')
        self.tick=0
        self.last=None
        self.names=list(u.reward_manager.active_terms)+EXTRA
        self.cleari=self.names.index('foot_clearance')
        self.contact=u.scene['shin_ground']
        self.wall=u.scene['wall_contact']
        self.h=torch.tensor(c.low_hurdles,device=D)
        self.yaw=torch.tensor([-math.pi/2,0.,math.pi/2,-math.pi/2],device=D)[self.kind]
        self.forward=torch.stack([self.yaw.cos(),self.yaw.sin()],1)
        self.center=torch.zeros(n,2,device=D)
        self.center[self.kind==2,0]=c.L
        assert abs(u.step_dt-.02)<1e-6 and find_command_slice(self.env)==slice(6,9)
        self.goal=torch.zeros(n,device=D)
        self.speed=self.goal.clone()
        self.best=self.goal.clone()
        self.mark=self.goal.clone()
        self.age=torch.zeros(n,dtype=torch.long,device=D)
        self.still=self.age.clone()
        self.stable=self.age.clone()
        self.live=torch.ones(n,dtype=torch.bool,device=D)
        self.hit=~self.live
        self.tot=torch.zeros(n,len(self.names),device=D)
        self.home={p:getattr(u.sim.data,p).clone() for p in ('qpos','qvel')}
        self.bars=torch.zeros(n,3,dtype=torch.bool,device=D)
        self.passed=self.bars.clone()
        self.land=torch.zeros_like(self.bars,dtype=torch.long)
        self.episodes=[]

    def check(self,stage,**tensors):
        flags=torch.stack([~torch.isfinite(t.reshape(self.n,-1)).all(1) for t in tensors.values()],1)
        if not flags.any():return
        ids=flags.any(1).nonzero().flatten()
        report=dict(stage=stage,tick=self.tick,slot=ids.cpu(),seq=self.seq[ids].cpu(),
                    age=self.age[ids].cpu(),kind=self.kind[ids].cpu(),bad_fields=list(tensors),
                    flags=flags[ids].cpu(),state={k:v[ids].cpu() for k,v in tensors.items()},
                    previous={k:v[ids].cpu() for k,v in (self.last or {}).items()})
        torch.save(report,Path(os.environ['OUT'])/'first_fault.pt')
        names=[k for k,f in zip(tensors,flags.any(0).tolist()) if f]
        raise FloatingPointError(f'{stage} tick={self.tick}, slots={ids.tolist()}, fields={names}')

    def physics(self,stage):
        d=self.d
        self.check(stage,position=self.pos(),yaw=d.heading_w,gravity=d.projected_gravity_b,
                   velocity=d.root_link_lin_vel_w,omega=d.root_link_ang_vel_b,
                   qpos=self.u.sim.data.qpos[:],qvel=self.u.sim.data.qvel[:],
                   shin=self.contact.data.force_history,wall=self.wall.data.force_history)

    def pos(self):
        return self.d.root_link_pos_w-self.origin

    def along(self,p):
        return (p[:,:2]*self.forward).sum(1)

    def command(self):
        p=self.pos()[:,:2]-self.center
        lateral=p[:,1]*self.forward[:,0]-p[:,0]*self.forward[:,1]
        dyaw=self.yaw-self.d.heading_w
        wz=1.6*torch.atan2(dyaw.sin(),dyaw.cos())-1.2*lateral
        self.base.vel_command_b[:]=torch.stack((self.speed,.0*self.speed,wz.clamp(-.8,.8)),1)*self.live[:,None]
        self.base.is_standing_env[:]=False
        self.base.is_heading_env[:]=False

    def observe(self):
        self.command()
        o=self.u.observation_manager.compute(update_history=True)
        h=self.map.raw(self.pos(),self.d.heading_w)
        assert o['actor'].shape==(self.n,80) and o['critic'].shape==(self.n,95)
        self.check('observations',actor=o['actor'],critic=o['critic'],terrain=h)
        # Only observable inputs, no privileged 95-vector in the policy or value input.
        obs=o['actor']
        return torch.cat((obs,h),1),torch.cat((obs,obs.new_zeros((self.n,15)),h),1)

    def begin(self,seed):
        self.last=None
        self.wave_seed=seed
        self.tick=0
        self.table=scenarios(self.c,self.n,seed)
        self.seq=torch.zeros_like(self.age)
        self.episodes=[]
        self.u.reset(seed=seed)
        self.reset(self.all,False)
        return self.observe()

    def reset(self,ids,partial=True):
        u=self.u
        if ids.ndim!=1 or ids.dtype!=torch.long or ids.device!=self.all.device:
            raise ValueError('invalid reset IDs')
        if not len(ids):return
        if (ids<0).any() or (ids>=self.n).any() or (ids[1:]<=ids[:-1]).any():
            raise IndexError('reset IDs must be unique, ordered, in range')
        seq=self.seq[ids]
        if (seq<0).any() or (seq>=len(self.table)).any():
            raise IndexError(f'scenario sequence exhausted before reset: tick={self.tick}, max={int(seq.max())}')
        if partial:
            if self.live[ids].any():raise RuntimeError('reset of live slot')
            u.reset(env_ids=ids)
        x,y,goal,speed,yaw,phase,roll,pitch=self.table[self.seq[ids],ids].T
        self.seq[ids]+=1
        self.goal[ids]=goal
        self.speed[ids]=speed
        root=torch.zeros(len(ids),13,device=D)
        z=self.map.height(x,y)+self.d.default_root_state[ids,2]+.025
        root[:,:3]=torch.stack((x,y,z),1)+self.origin[ids]
        a,b,g=(roll/2,pitch/2,yaw/2)
        cr,sr,cp,sp,cy,sy=a.cos(),a.sin(),b.cos(),b.sin(),g.cos(),g.sin()
        root[:,3:7]=torch.stack((cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,
                                 cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy),1)
        self.robot.write_root_state_to_sim(root,env_ids=ids)
        self.robot.write_joint_state_to_sim(self.d.default_joint_pos[ids],
            torch.zeros_like(self.d.default_joint_pos[ids]),env_ids=ids)
        u.episode_length_buf[ids]=phase.long()
        u.scene.write_data_to_sim()
        u.sim.forward()
        u.sim.sense()
        for name in ['feet_ground_contact','shin_ground','wall_contact','self_collision']:
            u.scene[name].reset(ids)
        for key,v in self.home.items():
            v[ids]=getattr(u.sim.data,key)[ids]
        for v in [self.age,self.still,self.stable,self.tot,self.hit,self.land,self.passed]:
            v[ids]=0
        self.live[ids]=True
        self.best[ids]=self.mark[ids]=self.along(self.pos())[ids]
        self.physics('after_reset')
        self.bars[ids]=(self.kind[ids,None]==3)&(y[:,None]>self.h)&(-goal[:,None]<self.h)

    def step(self,action,refill):
        u=self.u
        if not refill:
            ids=(~self.live).nonzero().flatten()
            for key,v in self.home.items():
                getattr(u.sim.data,key)[ids]=v[ids]
            action=action*self.live[:,None]
        if action.shape!=(self.n,23):raise ValueError('invalid actions')
        self.check('pre_step',action=action)
        # Bound the simulator input only. Keep the original Gaussian draw for PPO.
        action=action.clamp(-4.,4.)
        self.last=dict(action=action.detach().clone(),qpos=u.sim.data.qpos[:].clone(),
                       qvel=u.sim.data.qvel[:].clone(),cmd=self.base.vel_command_b.clone())
        self.tick+=1
        _,native,unexpected,_=self.env.step(action)
        bad_q=None
        try:
            self.physics('after_physics')
        except FloatingPointError:
            if not refill:raise
            d=self.d
            ts=(self.pos(),d.heading_w,d.projected_gravity_b,d.root_link_lin_vel_w,
                d.root_link_ang_vel_b,u.sim.data.qpos[:],u.sim.data.qvel[:],
                self.contact.data.force_history,self.wall.data.force_history)
            flags=torch.stack([~torch.isfinite(t.reshape(self.n,-1)).all(1) for t in ts],1)
            bad_q=flags.any(1).nonzero().flatten()
            qc=getattr(self,'quarantine_count',0)+1
            if len(bad_q)==0 or len(bad_q)>2 or qc>8:raise
            self.quarantine_count=qc
            import json
            lp=Path(os.environ['OUT'])/'fault_log.json'
            log=json.loads(lp.read_text()) if lp.exists() else []
            log.append(dict(count=qc,tick=int(self.tick),slots=bad_q.tolist(),
                            prev_act=float(self.last['action'][bad_q].abs().max()),
                            prev_qvel=float(self.last['qvel'][bad_q].abs().max())))
            lp.write_text(json.dumps(log,indent=2))
            self.live[bad_q]=False
            self.reset(bad_q)
            self.live[bad_q]=False
        if unexpected.any(): raise RuntimeError('Unexpected MJLab reset')
        p=self.pos()
        along=self.along(p)
        self.age+=self.live.long()
        cos=-self.d.projected_gravity_b[:,2]
        ground=self.map.height(p[:,0],p[:,1])
        ground=torch.where(self.kind==3,0.,ground)
        fall=(p[:,2]-ground<self.c.fall_height)|(cos<math.cos(math.radians(k.RefereeCfg().fall_tilt_deg)))
        lateral=((p[:,:2]-self.center)*self.forward.flip(1).abs()).sum(1).abs()
        outside=(lateral>self.c.half_w+.03)&~fall
        gain=(along-self.best).clamp(0,.05)
        self.best=torch.maximum(along,self.best)
        moved=along>self.mark+.05
        self.mark=torch.where(moved,along,self.mark)
        self.still=torch.where(moved,0,self.still+1)
        steady=(cos>.94)&(self.d.root_link_ang_vel_b.norm(dim=1)<1.8)&(self.along(self.d.root_link_lin_vel_w)>.04)
        foot_y=self.d.site_pos_w[:,self.sites,1].amax(1)-self.origin[:,1]
        crossed=(p[:,1,None]<self.h-.25)&(foot_y[:,None]<self.h-.09)
        self.land=torch.where(self.bars&crossed&steady[:,None],self.land+1,0)
        landed=(self.land>=12)&~self.passed
        self.passed|=landed
        ready=(along>=self.goal)&steady&(~self.bars|self.passed).all(1)
        self.stable=torch.where(ready,self.stable+1,0)
        success=(self.stable>=12)&~fall&~outside
        stall=(self.still>=150)&~(fall|outside|success)
        timeout=(self.age>=750)&~(fall|outside|success|stall)
        end=(success|fall|outside|stall|timeout)&self.live
        def touching(sensor):
            data=sensor.data
            return (data.found.reshape(self.n,-1)>0).any(1)|(data.force_history.abs().flatten(1).amax(1)>1e-5)
        shin=touching(self.contact)
        wall=touching(self.wall)
        self.hit|=shin&self.live
        near=(self.kind==3)&((p[:,1,None]-self.h).abs()<.42).any(1)
        rm=u.reward_manager
        base=rm._step_reward*(u.step_dt if rm._scale_by_dt else 1.)
        extra=torch.stack([-.85*near*base[:,self.cleari],3*gain,-.065*torch.ones_like(gain),
            -.08*shin,-.04*wall,-.12*(self.still>25),2.*landed.sum(1),6.*success,
            -10.*fall,-12.*stall,-6.*outside,-12.*timeout],1)
        terms=torch.cat([base,extra],1)*self.live[:,None]
        reward=terms.sum(1)
        if hasattr(self,'obstacle'):
            self.training_reward=refill
            delta=self.obstacle(p,gain,cos,shin,landed,fall,stall,success,end,reward)
            reward=reward+delta.sum(1)
            terms=torch.cat((terms,delta),1)
        self.tot+=terms
        if not torch.isfinite(reward).all() or not torch.isfinite(p).all():
            raise RuntimeError('nonfinite simulation')
        ids=end.nonzero().flatten()
        if len(ids):
            info=torch.stack([self.all,self.kind,self.seq,self.age,success,fall,self.hit,stall,
                              timeout,outside,self.passed.sum(1),self.bars.sum(1)],1)
            self.episodes.append(torch.cat([info[ids],self.tot[ids]],1))
            self.live[ids]=False
            if refill:self.reset(ids)
        if bad_q is not None:
            self.still[bad_q]=0;self.land[bad_q]=0;self.stable[bad_q]=0
            self.live[bad_q]=True
            end[bad_q]=True;reward[bad_q]=0.;terms[bad_q]=0.
        return self.observe(),reward,end,terms



