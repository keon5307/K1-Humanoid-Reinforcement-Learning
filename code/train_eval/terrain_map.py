"""GPU-vectorized, privileged static course-map observations (not a physical sensor).
Rough heightfield uses bilinear interpolation of generated samples, not exact
MuJoCo triangle interpolation. Raised tread and hurdle boxes follow course cfg.
Walls, ball and visual markers excluded. Nine samples per cell reduce aliasing.
"""
import torch

def check_xy(x,y):
    # No conversion of NaN to INT64_MIN. Clipping is only for finite off-patch samples.
    if x.shape!=y.shape or x.device!=y.device:
        raise ValueError('xy layout mismatch')
    bad=~(torch.isfinite(x)&torch.isfinite(y))
    if bad.any():
        raise FloatingPointError(f'nonfinite terrain coordinates at {bad.nonzero()[:8].tolist()}')

class TerrainMap:
    def __init__(self,c,profile,device='cuda:0'):
        self.c=c; self.device=torch.device(device)
        p=profile
        self.field=torch.as_tensor(p.H,device=device,dtype=torch.float32)
        self.x0=float(p.x0); self.x1=float(p.x1)
        self.nx=p.nx; self.ny=p.ny
        if self.field.shape!=(self.ny,self.nx) or min(self.nx,self.ny)<2 or not self.x1>self.x0 or not torch.isfinite(self.field).all():
            raise ValueError('invalid heightfield')
        self.boxes=[]
        w=c.half_w
        for y0,y1,z in c.stair_treads():
            self.boxes.append((c.L-w,c.L+w,y0,y1,z))
        for y in c.low_hurdles:
            self.boxes.append((-w,w,y-c.hurdle_thickness/2,y+c.hurdle_thickness/2,c.low_hurdle_height))
        if c.high_hurdle_height>0:
            y=c.high_hurdle_y
            self.boxes.append((-w,w,y-c.hurdle_thickness/2,y+c.hurdle_thickness/2,c.high_hurdle_height))
        f=torch.arange(-1,10,device=device,dtype=torch.float32)*.1
        l=torch.arange(-3,4,device=device,dtype=torch.float32)*.1
        L,F=torch.meshgrid(l,f,indexing='ij')
        sub=torch.tensor([-.04,0.,.04],device=device)
        U,V=torch.meshgrid(sub,sub,indexing='ij')
        self.f=F.flatten()[:,None]+U.flatten()[None,:]
        self.l=L.flatten()[:,None]+V.flatten()[None,:]
    def height(self,x,y):
        check_xy(x,y)
        w=self.c.half_w
        ix=((x-self.x0)/(self.x1-self.x0)*(self.nx-1)).clamp(0,self.nx-1)
        iy=((y+w)/(2*w)*(self.ny-1)).clamp(0,self.ny-1)
        i0=ix.floor().long(); j0=iy.floor().long()
        i1=(i0+1).clamp(max=self.nx-1); j1=(j0+1).clamp(max=self.ny-1)
        a=ix-i0; b=iy-j0
        h=(1-b)*((1-a)*self.field[j0,i0]+a*self.field[j0,i1])+b*((1-a)*self.field[j1,i0]+a*self.field[j1,i1])
        h=torch.where((x>=self.x0)&(x<=self.x1)&(y.abs()<=w),h,0.)
        for x0,x1,y0,y1,z in self.boxes:
            hit=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
            h=torch.maximum(h,torch.where(hit,z,0.))
        return h
    def raw(self,pos,yaw):
        """pos: [B,3] course-frame root position, yaw [B] radians, output [B,77]."""
        cos=yaw.cos()[:,None,None]; sin=yaw.sin()[:,None,None]
        x=pos[:,0,None,None]+cos*self.f-sin*self.l
        y=pos[:,1,None,None]+sin*self.f+cos*self.l
        return self.height(x,y).amax(dim=-1)
    def features(self,pos,yaw):
        return ((self.raw(pos,yaw)-pos[:,2:3])/.5).clamp(-3.,3.)

