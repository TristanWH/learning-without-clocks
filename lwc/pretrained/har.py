from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def rotate(x,angles):
    a,b=x[:,:,0::3],x[:,:,2::3]
    c,s=angles.cos().reshape(-1,1,1),angles.sin().reshape(-1,1,1)
    q=torch.stack((a*c-b*s,x[:,:,1::3],a*s+b*c),-1)
    return q.flatten(-2)


class TiltNet(nn.Module):
    def __init__(self,directed,mean,std):
        super().__init__();self.directed=directed
        self.register_buffer('mean',mean)
        self.register_buffer('std',std)
        self.register_buffer('angles',torch.arange(-2,3,dtype=torch.float32)*np.pi/18)
        self.pose=nn.Sequential(nn.Linear(12,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,5))
        self.head=nn.Sequential(nn.Conv1d(17,64,7,padding=3),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv1d(64,96,5,stride=2,padding=2),nn.GroupNorm(8,96),nn.GELU(),
            nn.Conv1d(96,96,5,stride=2,padding=2),nn.GroupNorm(8,96),nn.GELU())
        self.read=nn.Linear(192,8)

    def forward(self,x):
        standardized=(x-self.mean)/self.std
        pose=self.pose(torch.cat((standardized.mean(1),standardized.std(1,unbiased=False)),1))
        z=torch.sum(torch.stack([rotate(x,a.expand(len(x))) for a in self.angles],dim=1)*pose.softmax(1)[:,:,None,None],dim=1)
        g=F.normalize(x[:,:,:3].mean(1),dim=1);gz=F.normalize(z[:,:,:3].mean(1),dim=1)
        u=((z[:,:,:3]-z[:,:,:3].mean(1,keepdim=True))*gz[:,None]).sum(2)
        v=(z[:,:,3:]*gz[:,None]).sum(2)
        i=(u.cumsum(1)-u)*v;j=(v.cumsum(1)-v)*u
        q=(i-j if self.directed else i+j)/x.shape[1]
        axis=torch.cat((g,gz),1)[:,None].expand(-1,x.shape[1],-1)
        x=torch.cat((standardized,axis,u[:,:,None],v[:,:,None],q[:,:,None],
                     z[:,:,:2]/self.std[:2]),dim=2)
        u=self.head(x.transpose(1,2))
        v=self.read(torch.cat((u.mean(2),u.amax(2)),1))
        coarse=v[:,:2].log_softmax(1)
        return torch.cat((v[:,2:5].log_softmax(1)+coarse[:,:1],v[:,5:8].log_softmax(1)+coarse[:,1:]),1),pose


def yaw(x, axis, angles):
    """Rotate both three-axis sensors around their estimated gravity axis."""
    v=x.reshape(len(x),x.shape[1],2,3)
    n=axis[:,None,None,:]
    c,s=angles.cos()[:,None,None,None],angles.sin()[:,None,None,None]
    rotated=v*c+torch.cross(n.expand_as(v),v,dim=-1)*s+n*(n*v).sum(-1,keepdim=True)*(1-c)
    return rotated.flatten(2)


class TiltYaw(TiltNet):
    def features(self,x,z,g,gz):
        stan=(x-self.mean)/self.std
        u=((z[:,:,:3]-z[:,:,:3].mean(1,keepdim=True))*gz[:,None]).sum(2)
        v=(z[:,:,3:]*gz[:,None]).sum(2)
        left=(u.cumsum(1)-u)*v;right=(v.cumsum(1)-v)*u
        q=(left-right if self.directed else left+right)/x.shape[1]
        axis=torch.cat((g,gz),1)[:,None].expand(-1,x.shape[1],-1)
        return torch.cat((stan,axis,u[:,:,None],v[:,:,None],q[:,:,None],z[:,:,:2]/self.std[:2]),dim=2)

    def classify(self,features):
        y=self.head(features.transpose(1,2))
        return self.read(torch.cat((y.mean(2),y.amax(2)),1))

    def forward(self,x):
        y=(x-self.mean)/self.std
        pose=self.pose(torch.cat((y.mean(1),y.std(1,unbiased=False)),1))
        rotations=torch.stack([rotate(x,a.expand(len(x))) for a in self.angles],dim=1)
        z=(rotations*pose.softmax(1)[:,:,None,None]).sum(1)
        g=F.normalize(x[:,:,:3].mean(1),dim=1)
        gz=F.normalize(z[:,:,:3].mean(1),dim=1)
        views=[self.features(x,z,g,gz)]
        for i in range(1,4):
            a=z.new_full((len(z),), i*torch.pi/2)
            views.append(self.features(yaw(x,g,a),yaw(z,gz,a),g,gz))
        scores=self.classify(torch.cat(views,dim=0)).reshape(4,len(x),8)
        static=scores[:,:,:2].mean(0).log_softmax(1)
        output=torch.cat((scores[0,:,2:5].log_softmax(1)+static[:,:1],
                          scores[:,:,5:8].mean(0).log_softmax(1)+static[:,1:]),1)
        return output,pose
