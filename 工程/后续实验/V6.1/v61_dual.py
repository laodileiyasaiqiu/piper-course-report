"""Dual-channel V6.1 control with the V6 plant, servo references and physical guards."""
import json
import gymnasium as gym
import numpy as np
from piper_rl.management import git,sha256
from scripts.diagnose_v61 import OUT,BRANCH
from scripts.course_surface_wipe import ROOT
from scripts.v6_contact import Scan,ScanLog,Plate,CAP,DT
from scripts.surface_wipe_evidence import Record

CONFIG=ROOT/"configs/course_v61.json"
P=json.loads(CONFIG.read_text())
V6_BASE=dict(gain=.004,span=12.,slopes=[-10,10],base_method="schedule")


def record(name,f,settings):
    return Record(name,f,dict(settings,config_sha256=sha256(CONFIG)),root=OUT,branch=BRANCH)


def spec(b=1.,kp=0.,ki=0.,bias_by_sign=None):
    return dict(b=b,kp=kp,ki=ki,bias_by_sign=bias_by_sign)


class DualLog(ScanLog):
    def control(self,row):
        e=self.env
        row.update(feed=e.mult,feed_base=e.feed_base,slope_base=e.slope_base,feed_request=e.feed_request,
                   feed_integral=e.fi,normal_request=e.request)
        super().control(row)


class Dual(Scan):
    def __init__(self,f,rec,method,settings):
        super().__init__(f,rec,method,**V6_BASE)
        self.rec=DualLog(rec,self)
        self.settings=settings
        self.action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(74,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        self.feed_request=self.fi=self.slope_base=0.
        self.mult=self.feed_base=1.
        self.quality_credit=0.
        self.last_paid=-1
        self.bin_stats=np.zeros((24,3))
        return super().reset(seed=seed,options=options)

    def feed_reference(self):
        d=self.settings
        bias=d["b"] if d["bias_by_sign"] is None else np.interp(self.estimate,[-.05,.05],d["bias_by_sign"])
        err=float(np.clip(1-self.smooth_v/self.speed,-2,2))
        raw=bias+d["kp"]*err+d["ki"]*self.fi
        return float(raw),err

    def observation(self):
        old=super().observation()
        raw,_=self.feed_reference()
        return np.r_[old,np.clip(raw,.5,1.2),self.mult,self.fi,self.feed_request].astype(np.float32)

    def public_base(self):
        base=super().public_base()
        if self.phase()=="slide":base[1]=self.mult
        return base

    def prepare_action(self,action):
        a=np.asarray(action)
        if a.shape!=(2,) or not np.isfinite(a).all() or np.max(abs(a))>1.00001:raise ValueError("Invalid dual action")
        self.request=float(a[0])
        self.slope_base=float(np.interp(self.estimate,[-.05,.05],np.tan(np.deg2rad(self.slopes))))
        normal_law=self.settings.get("normal_law","schedule")
        if normal_law=="regression":
            self.slope_base=self.estimate
        elif normal_law=="force_trim":
            self.slope_base=float(np.clip(self.slope_base+np.tan(np.deg2rad(4))*
                np.clip((self.fctrl-1)/.15,-1,1),-CAP,CAP))
        span=CAP-self.slope_base if self.request>=0 else CAP+self.slope_base
        self.slope=float(np.clip(self.slope_base+self.request*span,-CAP,CAP))
        self.feed_request=float(a[1])
        self.executing_phase=self.phase()
        self.mult=self.feed_base=1.
        if self.executing_phase=="slide":
            raw,err=self.feed_reference()
            self.feed_base=float(np.clip(raw,.5,1.2))
            v=self.feed_request
            self.mult=float(np.clip(self.feed_base+v*(1.2-self.feed_base if v>=0 else self.feed_base-.5),.5,1.2))
            if self.plan<self.end-1e-9 and not ((raw>=1.2 and err>0) or (raw<=.5 and err<0)):
                self.fi=float(np.clip(self.fi+DT*err,-.5,.5))

    def measure(self):
        super().measure()
        self.quality_credit=0.
        if self.executing_phase=="slide":
            i=int(np.clip(np.floor(24*self.s/self.arc.length),0,23))
            self.bin_stats[i]+=[1,abs(self.fctrl-1),self.vel-.003]
            while self.last_paid<i-1:
                self.last_paid+=1
                self.quality_credit+=self.bin_credit(self.last_paid)

    def bin_credit(self,i):
        count,f,v=self.bin_stats[i]
        return 1. if count and f/count<=.15 and abs(v/count)<=.00075 else -1.

    def public_reward(self,phase,stop,timeout):
        if stop or timeout:return -30.
        if phase=="exit" and self.plant.ticks-self.exit_tick>=self.c["exit_ticks"]:
            return 8.+sum(self.bin_credit(i) for i in range(self.last_paid+1,24))
        if phase!="slide":return 0.
        excess=np.clip([abs(self.fctrl-1)/.15-1,abs(self.vel-.003)/.00075-1],0,5)
        return float(self.quality_credit-.04*sum(excess)-.01+.1*(self.s-self.s_before)/(.003*DT))


def rollout(f,rec,name,settings,angle_gap,policy=None):
    e=Dual(f,rec,name,settings);e.index=len(rec.episodes)
    obs,_=e.reset(options=dict(case=(1,angle_gap/1000,.003)))
    while True:
        obs,_,done,trunc,info=e.step(np.zeros(2) if policy is None else policy(obs))
        if done or trunc:return info["summary"]
