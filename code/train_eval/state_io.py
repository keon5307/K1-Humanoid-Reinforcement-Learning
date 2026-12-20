"""Atomic update-boundary snapshots. Recovery requires a verified replay or explicit warm reset."""
import hashlib, os, random, json
from pathlib import Path
import numpy as np
import torch

def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def compatible(p,mode):
    p=Path(p)
    if (p/'overflow.txt').stat().st_size:raise ValueError('overflow evidence')
    manifest=digest(p/'SHA256SUMS')
    if manifest==digest('SHA256SUMS'):return
    # Only these audited legacy artifacts. Never accept an arbitrary changed manifest.
    if mode=='profile' and manifest=='367ce2a24779995afc1f80a6326911012c5e6eae21a33e18f7b96a1ae05bdae9':
        hashes={'result.json':'ec19018950939c673beebe2d0ba686ca8a67acad05ddfa5f9078c0c1a1087115',
                'setup.json':'9cb31fe35cf16de5cdaacbdbb9e296651f2e3c1ea4af1277264cffcb87584a28'}
    elif mode=='train' and manifest=='9007e02848c8d301d827c1bfc425825c0749a41b851003485b75dbc94d01c9c3':
        hashes={'result.json':'76adad85f7fbf868c50ef0c0d4a65ef13f22457c6e2d6c3b7f17c06d96e2cc9e',
                'history.json':'394876376abc7e818b53eef37b4f1673f2c019daf576994060aa0b131909afaf',
                'best.pt':'a0796eedf15da72ab87fbc8097b3123d57f143dc3ef65cfe98d8f66ff97daf89'}
    else:raise ValueError('unrecognized legacy manifest')
    for f,h in hashes.items():
        if digest(p/f)!=h:raise ValueError(f'changed legacy {f}')
    print('verified legacy',mode,manifest)

def snapshot(w,s):
    env={k:getattr(w,k) for k in ('table','seq','age','still','stable','live','hit','tot','best',
         'mark','speed','goal','bars','passed','land')}
    env.update(tick=w.tick,wave_seed=w.wave_seed,home=w.home,obs=s,
        episode=w.u.episode_length_buf,command=w.base.vel_command_b,
        physics={k:getattr(w.u.sim.data,k)[:] for k in ('qpos','qvel','ctrl','qacc_warmstart')},
        contact=[v.data.force_history for v in (w.contact,w.wall)])
    return env

def rng(gen,mix):
    alg,keys,pos,g,c=np.random.get_state()
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
        numpy=(alg,keys.tolist(),pos,g,c),python=random.getstate(),gen=gen.get_state(),mix=mix.get_state())

def save(path,step,w,state,net,opt,gen,mix,actions,history,best):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    obj=dict(format=2,manifest=digest('SHA256SUMS'),arm=net.arm,n=w.n,step=step,
        net=net.state_dict(),optimizer=opt.state_dict(),rng=rng(gen,mix),env=snapshot(w,state),
        actions=actions,history=history,best=best)
    torch.save(obj,tmp)
    sha=digest(tmp)
    tmp.replace(path)
    path.with_suffix('.sha256').write_text(sha+'  '+path.name+'\n')
    return sha

def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

@torch.no_grad()
def recover(path,w,net,opt,gen,mix,mode):
    path=Path(path).resolve()
    if digest(path)!=path.with_suffix('.sha256').read_text().split()[0]:raise ValueError('snapshot hash mismatch')
    if (path.parent/'overflow.txt').stat().st_size:raise ValueError('invalid source run')
    ck=torch.load(path,weights_only=True,map_location='cpu')
    if (ck['format'],ck['manifest'],ck['arm'],ck['n'])!=(2,digest('SHA256SUMS'),net.arm,w.n):
        raise ValueError('snapshot provenance')
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['optimizer'])
    if mode=='replay':
        state=w.begin(ck['env']['wave_seed'])
        for block in ck['actions']:
            for a in block.to('cuda:0'):
                state,_,_,_=w.step(a,True)
        if not same(snapshot(w,state),ck['env']):raise RuntimeError('replay diverged; no automatic fallback')
        w.episodes.clear()
    elif mode=='warm':
        state=w.begin(ck['env']['wave_seed'])
    else:raise ValueError(mode)
    r=ck['rng']
    torch.set_rng_state(r['torch'])
    torch.cuda.set_rng_state_all(r['cuda'])
    gen.set_state(r['gen'])
    mix.set_state(r['mix'])
    random.setstate(r['python'])
    alg,keys,pos,g,c=r['numpy']
    np.random.set_state((alg,np.asarray(keys,dtype=np.uint32),pos,g,c))
    return ck,state

