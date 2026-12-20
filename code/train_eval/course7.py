"""Thin NN07 adapter around the unchanged NN06 FIX02 World."""
import sys,os,math
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import torch,mujoco
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'fix03'))
import independent as fx
import world as src
from world import D,TERRAINS,ContactMatch,ContactSensorCfg
from mjlab.sensor.contact_sensor import ContactSensor
from main import OUT,write
PARTS=('left_ankle_roll_link','right_ankle_roll_link','left_knee_link','right_knee_link','pelvis','torso_link')

def instrument(ctx,c):
    make=src.k.make_course_env_cfg
    old=ContactSensor.edit_spec
    def cfg(*args,**kw):
        spec=make(*args,**kw)
        spec.scene.sensors=(*spec.scene.sensors,*(ContactSensorCfg(name=f'bar_{j}',
            primary=ContactMatch(mode='body',pattern=PARTS,entity='robot'),
            secondary=ContactMatch(mode='geom',pattern='placeholder'),fields=('found','force'),
            reduce='maxforce',num_slots=1,history_length=spec.decimation) for j in range(3)))
        return spec
    def edit(sensor,scene_spec,entities):
        if sensor.cfg.name.startswith('bar_'):
            size=[c.half_w,c.hurdle_thickness/2,c.low_hurdle_height/2]
            bars=sorted([g for g in scene_spec.geoms if g.type==mujoco.mjtGeom.mjGEOM_BOX and
                 g.contype and g.conaffinity and np.allclose(g.size,size,atol=1e-6)
                 and abs(g.pos[2]-size[2])<1e-6],key=lambda g:-g.pos[1])
            # At 35 cm the separate official high hurdle has the same dimensions.
            # Match the ordered Y gaps, independent of the terrain origin offset.
            if len(bars)==4 and abs(c.low_hurdle_height-c.high_hurdle_height)<1e-6:
                targets=(*c.low_hurdles,c.high_hurdle_y)
                assert min(c.low_hurdles)>c.high_hurdle_y
                np.testing.assert_allclose(np.diff([g.pos[1] for g in bars]),np.diff(targets),atol=1e-5)
                bars=bars[:3]
            assert len(bars)==3 and len({g.name for g in bars})==3
            np.testing.assert_allclose(np.diff([g.pos[1] for g in bars]),np.diff(c.low_hurdles),atol=1e-5)
            sensor.cfg.secondary.pattern=bars[int(sensor.cfg.name[-1])].name
        return old(sensor,scene_spec,entities)
    ctx.enter_context(patch.object(src.k,'make_course_env_cfg',cfg))
    ctx.enter_context(patch.object(ContactSensor,'edit_spec',edit))

class Course(src.World):
    def __init__(self,n,seed,height=.20,diagnose=False,all_bars=False):
        assert .14 <= height <= .36
        c=src.curriculum(height)
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(src,'curriculum',return_value=c))
            if diagnose:instrument(ctx,c)
            super().__init__(n,seed)
        if all_bars:
            self.kind.fill_(3)
            self.yaw.fill_(-math.pi/2)
            self.forward=torch.stack([self.yaw.cos(),self.yaw.sin()],1)
            self.center.zero_()
        self.all_bars=all_bars
        m=self.u.sim.mj_model
        xyz=fx.array(self.u.sim.data.geom_xpos[0]-self.origin[0])
        self.geometry=[]
        for y in c.low_hurdles:
            hits=np.flatnonzero((m.geom_type==int(mujoco.mjtGeom.mjGEOM_BOX))&
                (np.abs(xyz-[0,y,height/2])<2e-4).all(1)&(m.geom_contype!=0)&(m.geom_conaffinity!=0))
            assert len(hits)==1
            j=int(hits[0])
            z=float(xyz[j,2]+m.geom_size[j,2])
            yy=torch.tensor([y-.051,y-.049,y,y+.049,y+.051],device=D)
            h=self.map.height(torch.zeros_like(yy),yy)
            np.testing.assert_allclose(fx.array(h),[0,z,z,z,0],atol=2e-5)
            self.geometry.append(dict(y=y,geom=m.geom(j).name,top=z,width=2*m.geom_size[j,0],
                                       thickness=2*m.geom_size[j,1],map_samples=h.tolist()))
        if diagnose:
            self.sensors=[]
            for j in range(3):
                s=self.u.scene[f'bar_{j}']
                assert s.cfg.secondary.pattern==self.geometry[j]['geom']
                names=list(dict.fromkeys(t.primary_name.split('/')[-1] for t in s._slots))
                assert set(names)==set(PARTS)
                self.sensors.append((s,[names.index(p) for p in PARTS]))
            ids=[next(i for i in range(m.ngeom) if m.geom(i).name.endswith(
                f'{side}_ankle_roll_link_collision_{k}')) for side in ('left','right') for k in range(9)]
            assert (m.geom_type[ids]==mujoco.mjtGeom.mjGEOM_SPHERE).all()
            self.feet=ids
            self.radius=torch.as_tensor(m.geom_size[ids,0],device=D,dtype=torch.float32).view(1,2,9)

    def begin(self,seed):
        if not self.all_bars:return super().begin(seed)
        # Extract all hurdle scenarios from the unchanged four-terrain generator.
        original=src.scenarios
        def only(c,n,seed):return original(c,4*n,seed)[:,3::4].contiguous()
        with patch.object(src,'scenarios',only):
            state=super().begin(seed)
        for s,_ in getattr(self,'sensors',[]):s.reset()
        return state

