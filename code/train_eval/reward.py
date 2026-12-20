"""Training-only reward hook. No privileged features enter the actor or critic."""
from course7 import Course,D,torch,mujoco,np,OUT
BONUS=['approach_lift','foot_margin','shin_margin','bar_impact','transfer','recovery','bar_clearance','clean_bar_bonus','dirty_land_cancel']
FIELDS=['live','episode','age','bar','dy','root_z','tilt_cos','forward_speed','near','ground_shin',
        'foot_z_L','foot_z_R','toe_gap_L','toe_gap_R','foot_gap_L','foot_gap_R','foot_mask_L','foot_mask_R',
        'shin_gap_L','shin_gap_R','shin_mask_L','shin_mask_R','shin_N_L','shin_N_R','bar_hit',
        'force_integral_Ns','load_L','load_R','transfer_event','landed','fall','stall','success','end','native',*BONUS]

def select_bonus(candidate,arm):
    assert arm in ('D','E')
    return candidate if arm=='E' else torch.zeros_like(candidate)

def clearance(fg,fm,moving):
    return .100*((fg/.06).clamp(0.,1.)*fm).amax(1)*moving

def clean_event(hit_history,seen,hit_now,landed,active,near_bar):
    # Update all three independently, including contact on the landing sample.
    hit_history |= hit_now & active
    first=landed & active & ~seen
    seen |= first
    clean=(first & ~hit_history & near_bar).float().sum(1)
    dirty=(first & hit_history & near_bar).float().sum(1)
    return 3.*clean,-2.*dirty

GUIDES=['high_knee_bonus','pelvis_margin']
def guides(legs,eligible,moving,z,near,height):
    hip=(-legs[:,[0,4]]).clamp(0,1.8)/1.5
    knee=legs[:,[3,7]].clamp(0,2.2)/1.8
    scale=min(1.,max(.2,(height-.14)/.21))
    high=.08*(torch.minimum(hip,knee)*eligible).amax(1)*moving*scale
    pelvis=-.10*((.52-z)/.07).clamp(0,1)
    return torch.stack((high,pelvis),1)*near[:,None]

class RewardWorldV3(Course):
    def __init__(self,n,seed,arm,height):
        super().__init__(n,seed,height=height,diagnose=True,all_bars=True)
        self.arm=arm
        self.names+=BONUS+GUIDES
        # MJLab joint_pos includes ankles. Build the requested 8-column leg view by name.
        names=[k.split('/')[-1] for k in self.robot.joint_names]
        self.leg_ids=[names.index(side+'_'+joint+'_joint') for side in ('left','right')
                      for joint in ('hip_pitch','hip_roll','hip_yaw','knee')]
        self.guide_frames=[]
        self.tot=torch.zeros(n,len(self.names),device=D)
        m=self.u.sim.mj_model
        self.shins=[next(i for i in range(m.ngeom) if m.geom(i).name.endswith(
            side+'_knee_link_collision_0')) for side in ('left','right')]
        assert (m.geom_type[self.shins]==mujoco.mjtGeom.mjGEOM_CYLINDER).all()
        self.shape=torch.as_tensor(m.geom_size[self.shins,:2],device=D,dtype=torch.float32)
        self.feet_force=self.u.scene['feet_ground_contact']
        names=list(dict.fromkeys(t.primary_name.split('/')[-1] for t in self.feet_force._slots))
        self.order=[names.index(k+'_ankle_roll_link') for k in ('left','right')]
        self.hold=torch.zeros(n,3,2,device=D,dtype=torch.long)
        self.loaded=torch.zeros(n,3,device=D,dtype=torch.bool)
        self.bar_hits=torch.zeros_like(self.loaded)
        self.seen_landing=torch.zeros_like(self.loaded)
        self.frames=[]
        self.idx=torch.arange(n,device=D)
        self.last_near=torch.zeros(n,device=D,dtype=torch.bool)

    def reset(self,ids,partial=True):
        super().reset(ids,partial)
        self.hold[ids]=0
        self.loaded[ids]=False
        self.bar_hits[ids]=False
        self.seen_landing[ids]=False
        for s,_ in self.sensors:s.reset(ids)

    def obstacle(self,p,gain,cos,shin,landed,fall,stall,success,end,reward):
        sim=self.u.sim.data
        idx=self.idx
        rel=p[:,1,None]-self.h
        j=rel.abs().masked_fill(~self.bars,torch.inf).argmin(1)
        dy=rel[idx,j]
        near=self.live & self.bars[idx,j] & (dy.abs()<=.55)
        self.last_near=near
        y=self.h[j]
        half=self.c.hurdle_thickness/2
        height=self.c.low_hurdle_height
        xyz=(sim.geom_xpos[:,self.feet]-self.origin[:,None,:]).view(self.n,2,9,3)
        bottom=xyz[...,2]-self.radius
        foot_z=bottom.amin(2)
        fy=xyz[...,1]-y[:,None,None]
        toe=fy.amin(2)-half
        # Only spheres projecting onto the obstacle contribute to the foot margin.
        over=(fy.abs()<=half+self.radius)&(xyz[...,0].abs()<=self.c.half_w+self.radius)
        fm=over.any(2)
        fg=(bottom-height).masked_fill(~over,torch.inf).amin(2).masked_fill(~fm,0.)
        # Exact cylinder support extents in Y/Z, conservative simultaneous overlap proxy.
        sc=sim.geom_xpos[:,self.shins]-self.origin[:,None,:]
        axis=sim.geom_xmat[:,self.shins].reshape(self.n,2,3,3)[...,2].abs().clamp(max=1)
        ext=self.shape[:,1,None]*axis+self.shape[:,0,None]*(1-axis.square()).clamp_min(0).sqrt()
        sm=((sc[...,1]-y[:,None]).abs()<=half+ext[...,1])&(sc[...,0].abs()<=self.c.half_w+ext[...,0])
        sg=sc[...,2]-ext[...,2]-height
        # Isolate knee_link vs actual bar geom. Include all physics substeps.
        hist=torch.stack([s.data.force_history[:,ix[2:4]].norm(dim=-1) for s,ix in self.sensors],1)
        force=hist.masked_fill(~self.bars[:,:,None,None],0.).amax(1)
        peak=force.amax(2)
        hit=peak.amax(1)>1e-5
        integral=force.sum((1,2))*self.u.physics_dt
        load=self.feet_force.data.force[:,self.order,2].abs()
        speed=self.along(self.d.root_link_lin_vel_w)
        upright=(cos>.85)&(self.d.root_link_ang_vel_b.norm(dim=1)<1.8)&(speed>.04)
        moving=(gain/.012).clamp(0,1)*upright.float()
        # Reward a rising clearance target during approach, capped at the target height.
        approach=(toe>=0)&(toe<.45)
        target=(height+.04)*(1-toe/.45).clamp(0,1)
        lift=(((foot_z-.02).clamp_min(0).minimum(target)/(.04+height))*approach).amax(1)
        foot_cost=(((.025-fg)/.10).clamp(0,1)*fm).amax(1)
        shin_cost=(((.025-sg)/.10).clamp(0,1)*sm).amax(1)
        # Three control samples of weight-bearing behind the rear face; once per bar.
        bearing=(fy.amax(2)<-half)&(load>40)&(load>.45*load.sum(1,keepdim=True))
        good=bearing&upright[:,None]&near[:,None]
        self.hold[idx,j]=torch.where(good,self.hold[idx,j]+1,0)
        shifted=(self.hold[idx,j]>=3).any(1)&~self.loaded[idx,j]
        self.loaded[idx,j]|=shifted
        landing=landed[idx,j]
        clean,dirty=clean_event(self.bar_hits,self.seen_landing,hist.amax((2,3))>1e-5,
                          landed,self.bars & self.live[:,None],rel.abs()<=.55)
        impact=-.08*hit-.12*(peak.amax(1)/1000).clamp(max=1)
        clear=clearance(fg,fm,moving)
        if self.training_reward:
            impact=1.5*impact
        else:
            # Preserve the V2 validation reward and episode definitions.
            clear=.060*((fg/.06).clamp(0.,1.)*fm).amax(1)*moving
            clean=clean/3.
            dirty=torch.zeros_like(dirty)
        delta=torch.stack([.060*lift*moving,-.025*foot_cost,-.04*shin_cost,
            impact,
            .35*shifted,.55*(landing&self.loaded[idx,j]),clear,clean,dirty],1)*near[:,None]
        guide=guides(self.d.joint_pos[:,self.leg_ids],approach|fm,moving,p[:,2],near,height) if self.training_reward else delta.new_zeros((self.n,2))
        self.guide_frames.append(guide)
        self.check('obstacle',guide=guide,bottom=bottom,shin_gap=sg,peak=peak,load=load,extra=delta)
        frame=torch.cat([torch.stack([self.live,self.seq,self.age,j,dy,p[:,2],cos,speed,near,shin],1),
             foot_z,toe,fg,fm,sg,sm,peak,hit[:,None],integral[:,None],load,
             torch.stack([shifted,landing,fall,stall,success,end,reward],1),delta],1)
        assert frame.shape==(self.n,len(FIELDS))
        self.frames.append(frame)
        return select_bonus(torch.cat((delta,guide),1),self.arm)

    def flush(self,tag):
        data=torch.stack(self.frames).cpu().numpy()
        self.frames.clear()
        g=torch.stack(self.guide_frames).cpu().numpy()
        self.guide_frames.clear()
        assert not np.count_nonzero(g[data[:,:,FIELDS.index('near')]==0])
        # Keep the legacy fields and trace dimensions unchanged.
        if tag.startswith('train_') or tag=='smoke':
            np.savez_compressed(OUT/('guides_'+tag+'.npz'),fields=GUIDES,trace=g)
        np.savez_compressed(OUT/(tag+'.npz'),fields=FIELDS,trace=data)
        a=data[data[:,:,0]>0]
        def col(k):return a[:,FIELDS.index(k)]
        peak=np.maximum(col('shin_N_L'),col('shin_N_R'))
        mask=a[:,[FIELDS.index('foot_mask_'+s) for s in 'LR']].astype(bool)
        gaps=a[:,[FIELDS.index('foot_gap_'+s) for s in 'LR']]
        valid=gaps[mask]
        return dict(guide_sums=dict(zip(GUIDES,g.sum(axis=(0,1),dtype=np.float64).tolist())),foot_gap_positive_rate=float((valid>0).mean()) if valid.size else None,
            foot_projection_samples=int(valid.size),live_steps=len(a),near_steps=int(col('near').sum()),bar_contact_steps=int(col('bar_hit').sum()),
            ground_contact_steps=int(col('ground_shin').sum()),peak_N=float(peak.max()),
            force_integral_Ns=float(col('force_integral_Ns').sum()),
            landed=int(col('landed').sum()),transfers=int(col('transfer_event').sum()),
            candidate_sums={k:float(col(k).sum()) for k in BONUS},
            outside_nonzero=int(np.count_nonzero(a[col('near')==0,-len(BONUS):])))

