"""SoCATS experimental neural controls. Only origin fields enter Net.forward."""
import math
import torch
from torch import nn
import torch.nn.functional as F
ARMS=('LOCAL','ORD','MOVE','LIST','JOINT','CAP','COVER','VISION','ORDERLESS','SHUFFLE')
def mlp(a,h,b):
    return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Dropout(.10),nn.Linear(h,b))
def avg(t,m):
    return (t*m).sum()/m.sum().clamp_min(1)
def bce(p,y):
    p=p.float().clamp(1e-6,1-1e-6)
    return -y*p.log()-(1-y)*torch.log1p(-p)
def movement(x):
    obs=(x>0).float()
    delta=(x[:,:,:-1]-x[:,:,1:])*obs[:,:,:-1]*obs[:,:,1:]
    return torch.cat([x,obs,delta],-1)
def repair(p,slot):
    # Exit mass remains fixed. Redistribute excess inventory only over unfilled ranks.
    q=p[:,:,1:]
    a=q/q.sum(1,keepdim=True).clamp_min(1.)
    slack=(slot.float()-a.sum(1)).clamp_min(0)
    free=slack/slack.sum(-1,keepdim=True).clamp_min(1e-8)
    z=a+(q-a).sum(-1,keepdim=True)*free[:,None,:]
    return torch.cat([p[:,:,:1],z],-1)
class Context(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.heads=4
        self.qkv=nn.Linear(h,h*3)
        self.norm=nn.LayerNorm(h)
        self.mix=nn.Linear(h,h)
        self.ff=nn.Sequential(nn.LayerNorm(h),mlp(h,2*h,h))
    def forward(self,u,mask):
        n,m,h=u.shape
        q,k,v=self.qkv(self.norm(u)).reshape(n,m,3,4,h//4).permute(2,0,3,1,4).unbind(0)
        w=(q@k.transpose(-1,-2))/math.sqrt(h//4)
        w=w.masked_fill(~mask[:,None,None,:],-1e5).softmax(-1)
        u=u+self.mix((w@v).transpose(1,2).reshape(n,m,h))
        return u+self.ff(u)
class Net(nn.Module):
    def __init__(self,arm,rescue,h=64):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.ordered=arm!='LOCAL'
        self.dynamic=arm not in ('LOCAL','ORD')
        self.listwise=arm not in ('LOCAL','ORD','MOVE')
        self.joint=arm in ('JOINT','CAP','VISION','COVER','SHUFFLE','ORDERLESS')
        self.anchor=arm not in ('LOCAL','ORD','ORDERLESS')
        self.image=arm in ('VISION','COVER','SHUFFLE')
        self.rescue=float(rescue)
        self.song=mlp((11 if self.dynamic else 4)+11,h,h)
        self.artist=mlp(12+11,h,h)
        if self.image:
            self.visual=mlp(41,h,h)
        if self.listwise:
            self.stack=nn.ModuleList([Context(h),Context(h)])
        if self.joint:
            self.parent=mlp(2*h,h,h)
        if self.ordered:
            self.ranker=nn.Linear(h,32)
            self.slotnet=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
            self.inject=nn.Linear(h,8)
            self.tail=nn.Linear(h,1)
        else:self.reg=mlp(h,h,2)
        self.areg=mlp(h,h,2)
        self.register_buffer('js',torch.arange(1,21,dtype=torch.float32))
    def forward(self,x,artist,K,G,gid,chart,img):
        b,n,_=x.shape
        valid=self.js[None,:]<=K[:,None]
        active=self.js[None,:]<=G[:,None]
        # Rows are sorted in the source but the network has no row-index embedding.
        common=torch.cat([chart,K[:,None].float()/20],1)[:,None,:].expand(-1,n,-1)
        u=self.song(torch.cat([movement(x) if self.dynamic else x,common],-1))
        v=self.artist(torch.cat([artist,common],-1))
        if self.image:
            if self.arm=='COVER':
                img=torch.cat([img[:,:,:-1]*0,img[:,:,-1:]],2)
            u=u+.12*self.visual(img)
        if self.listwise:
            for block in self.stack:u=block(u,valid)
        mem=(gid[:,:,None]==(self.js[None,None,:]-1))&valid[:,:,None]
        w=mem.transpose(1,2).float()
        if self.joint:
            z=(w@u)/w.sum(2,keepdim=True).clamp_min(1)
            v=v+self.parent(torch.cat([v,z],2))
        prob=None
        if self.ordered:
            mat=self.js[None,None,:].expand(b,n,-1)
            rel=mat/K[:,None,None]
            dist=rel-x[:,:,0:1]
            if not self.anchor:dist=dist*0
            # Fixed-scale basis explicitly allows no change. The exit state has its own head.
            gap=dist*K[:,None,None]
            basis=torch.stack([rel,1-rel,dist,dist.abs(),gap.clamp(-3,3)/3,
                         (gap.abs()<.01).float(),torch.exp(-gap.abs()),(mat==1).float()],3)
            ctx=self.ranker(u).unsqueeze(2)
            # Conditional logits over positions given that the current title remains.
            logits=(self.slotnet[2](F.silu(self.slotnet[0](basis)+ctx))).squeeze(-1)
            logits=logits+(.35*basis*self.inject(u).unsqueeze(2)).sum(-1)
            if self.anchor: logits=logits-.52*gap.abs()
            mass=logits.masked_fill(~valid[:,None,:],-1e5).softmax(-1)
            risk=self.tail(u).squeeze(-1).sigmoid()
            prob=torch.cat([risk[:,:,None],mass*(1-risk[:,:,None])],-1)*valid[:,:,None]
            if self.arm=='CAP':prob=repair(prob,valid)
            surv=prob[:,:,1:].flip(2).cumsum(2).flip(2)
            sc=(surv>.5).float().sum(-1)/K[:,None]
        else:
            raw=self.reg(u)
            risk=raw[:,:,0].sigmoid()
            sc=(x[:,:,0]+.25*raw[:,:,1].tanh()).clamp(0,1)
        ra=self.areg(v)
        artist_score=(artist[:,:,0]+.4*ra[:,:,1].tanh()).clamp_min(0)
        gone=ra[:,:,0].sigmoid()
        if self.joint:
            lo=(1.-(w@(1-risk).unsqueeze(2)).squeeze(2)).clamp_min(0)
            hi=risk[:,None,:].expand(-1,n,-1).masked_fill(~mem.transpose(1,2),1).amin(2)
            lo=torch.where(w.sum(-1)==1,hi,torch.minimum(lo,hi))
            gone=lo+gone*(hi-lo)
            artist_risk=gone*(1-self.rescue)
        else:artist_risk=gone
        return sc,risk,artist_score,artist_risk,prob,gone,valid,active,w
def objective(out,y,ya,K,joint):
    song,exit,art,ax,prob,h,valid,active,w=out
    sy=y.float()/K[:,None]
    ev=(y==0).float();av=(ya==0).float()
    a=avg(bce(exit,ev),valid)+avg(bce(ax,av),active)+2*avg((art-ya).abs(),active)
    if prob is None:return a+2*avg((song-sy).abs(),valid)
    tail=prob[:,:,1:].flip(2).cumsum(2).flip(2)
    true=(torch.arange(1,21,device=y.device)[None,None,:]<=y[:,:,None]).float()
    rps=((tail-true)**2).sum(2)/K[:,None]
    nll=-prob.gather(2,y[:,:,None]).squeeze(2).clamp_min(1e-9).log()
    loss=a+avg(3*rps+.20*nll,valid)
    if joint:
        allgone=((w@y.float().unsqueeze(2)).squeeze(2)==0).float()
        loss=loss+.25*avg(bce(h,allgone),active)
    return loss
