"""Open-curvature contact candidate: public nominal CAD, hidden setup shift and two bounded knobs."""
import gzip
import json
import time
from itertools import product
import gymnasium as gym
import mujoco as mj
import numpy as np
from piper_rl.management import git,sha256
from piper_rl.utils.artifacts import write_json
from scripts.course_surface_wipe import Fixture,ROOT
from scripts.surface_wipe_env import WipeEnv,DT
from scripts.surface_wipe_evidence import Record
from scripts.v62_phase import OUT,BRANCH,scores

CONFIG=ROOT/"configs/course_v62_curve.json"
C=json.loads(CONFIG.read_text())
FIXED=[dict(law="fixed",g=g,m=m) for g,m in product((.004,.006,.008),(.8,1.))]


class Part(Fixture):
    def __init__(self,shift):
        self.shift=shift
        super().__init__()
        self.pair=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_PAIR,"wipe_interface")
        self.c["gain_bounds_m_s_N"]=[.004,.008]
        self.c["feed_multiplier_bounds"]=[.65,1.2]

    def add_workpiece(self,spec):
        super().add_workpiece(spec)
        geom=spec.geom("reach_obstacle")
        geom.pos=np.asarray(geom.pos)+self.shift*.001*self.arc.u

    def material_frame(self,tcp):
        # Audit only: exact closest-point normal to the translated ellipsoid.
        arc=self.arc; axes=np.array(self.c["ellipsoid_axes_m"]);aa=axes**2
        center=arc.apex-arc.c*arc.n0+self.shift*.001*arc.u
        xyz=arc.basis.T@(tcp-center)
        lam=0.
        for _ in range(8):
            terms=(axes*xyz/(aa+lam))**2
            lam+=(sum(terms)-1)/(2*np.sum(terms/(aa+lam)))
        point=aa*xyz/(aa+lam)
        normal=arc.basis@(point/aa)
        theta=np.arctan2(point[0]/axes[0],point[2]/axes[2])
        return float(np.interp(theta,arc.angle,arc.s)),normal/np.linalg.norm(normal)


def zone(k):
    return int(k>=39.5)+int(k>=47.)


class Logger:
    def __init__(self,rec,env):
        self.rec,self.env=rec,env
    def native(self,rows):self.rec.native(rows)
    def episode(self,row):self.rec.episode(row)
    def control(self,row):
        e=self.env
        actual,normal=e.f.material_frame(e.plant.tcp)
        vel=e.direction*(actual-e.prev_truth)/DT
        force=e.wrench[:3]@normal
        k=e.arc.frame(e.s)[3]
        row.update(actual_material_s=actual,true_fn=force,true_speed=vel,nominal_curvature=k,
                   preview_s=e.s+e.direction*.0015,preview_curvature=e.arc.frame(e.s+e.direction*.0015)[3])
        e.trace62.append((row["phase"],actual,force,vel,float(e.plant.contact),k))
        self.rec.control(row)


class Curve(WipeEnv):
    enable_establish_normal_action=True

    def __init__(self,f,rec,settings,name):
        super().__init__(f,Logger(rec,self),settings,name=name,conventional=False)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(69,),dtype=np.float32)

    def scan_limits(self):
        return (-.0045,.0135) if self.direction==1 else (.0155,-.0035)

    def reset(self,*,seed=None,options=None):
        self.trace62=[];self.fi=0.;self.last_ref=0.;self.vref=0.
        return super().reset(seed=seed,options=options)

    def observation(self):
        old=super().observation()
        _,t,_,k=self.arc.frame(self.s+self.direction*.0015)
        return np.r_[old,k/50,t@self.arc.n0,self.fi].astype(np.float32)

    def public_base(self):
        phase=self.phase()
        if phase not in ("establish","slide"):return np.array([.006,1.])
        law=self.spec["law"]
        g=self.spec.get("g",.006);m=self.spec.get("m",1.)
        if phase=="establish":return np.array([g,1.])
        if law.startswith("preview"):
            z=zone(self.arc.frame(self.s+self.direction*.0015)[3]);g,m=self.spec["zones"][z]
        if law=="reactive":
            g=float(np.clip(.006-.002*np.clip((self.filtered-1)*self.df/.15,-1,1),.004,.008))
        if law in ("reactive","preview_PI"):
            m=float(np.clip(m+.7*np.clip(1-self.direction*self.smooth_v/.003,-2,2)+.6*self.fi,.65,1.2))
        return np.array([g,m])

    def slide_distance(self,knobs):
        j=self.plant.ticks-155
        u=min(1.,(j+1)*DT/.6)
        return min(abs(self.end-self.plan),DT*self.speed*knobs[1]*(.5-.5*np.cos(np.pi*u)))

    def end_of_scan(self):
        return self.s>=.012 if self.direction==1 else self.s<=-.002

    def step(self,action):
        self.prev_truth=self.f.material_frame(self.plant.tcp)[0]
        return super().step(action)

    def target(self,phase,knobs):
        h=self.offset
        pos=super().target(phase,knobs)
        if phase=="slide":
            old=self.last_ref;self.last_ref=self.plan+self.lead
            self.vref=float(np.clip((self.last_ref-old)/DT,-.0036,.0036))
            if self.spec["law"] in ("reactive","preview_PI"):
                err=np.clip(1-self.direction*self.smooth_v/.003,-2,2)
                if not ((knobs[1]>=1.2 and err>0) or (knobs[1]<=.65 and err<0)):
                    self.fi=float(np.clip(self.fi+DT*err,-.5,.5))
        elif phase=="exit":
            T=self.c["exit_ticks"]*DT;u=min(1.,(self.plant.ticks+1-self.exit_tick)*DT/T)
            q=u*u*(3-2*u);dest=.0124 if self.direction==1 else -.0024
            x=(1-q)*self.last_ref+T*u*(1-u)**2*self.vref+q*dest
            new=(1-q)*self.exit_initial[0]+q*self.gap
            self.offset=float(np.clip(h+np.clip(new-h,-.008*DT,.008*DT),-.009,.003))
            pos=self.arc.target(x,self.offset)
        return pos

    def summary(self,done,stop):
        row=super().summary(done,stop)
        ph=np.array([r[0] for r in self.trace62]);s,fn,v,touch,k=np.array([r[1:] for r in self.trace62]).T
        x=1000*s+1 if self.direction==1 else 11-1000*s
        slide=ph=="slide";mask=(slide|((ph=="exit")&(touch>0)&(fn>=.15)))&(x>=0)&(x<12)
        cost,parts,missing,bins=scores(x,fn,1000*v,mask,slide,done,stop)
        row.update(success=bool(done and not stop and not missing and row["native_contact_fraction"]>=.98 and row["longest_off_s"]<=.06),
                   shift_mm=self.f.shift,direction=self.direction,roi_rework=cost,section_loss=parts,missing_bins=missing,
                   bins=bins,force_roi=np.sqrt(np.mean((fn[mask]-1)**2)) if mask.any() else None,
                   speed_roi=np.sqrt(np.mean((1000*v[mask]-3)**2)) if mask.any() else None,time_s=self.plant.ticks*DT,
                   roi_k_range=[min(k[mask]),max(k[mask])] if mask.any() else [])
        return row


def run_panel(name,panel,split):
    f=Part(split["registration_mm"][0])
    rec=Record(name,f,dict(panel=panel,split=split,protocol=sha256(CONFIG)),root=OUT,branch=BRANCH)
    start=time.perf_counter()
    groups={n:[] for n,_ in panel}
    try:
        for i,shift in enumerate(split["registration_mm"]):
            if i:f=Part(shift)
            for d,gap in product(split["direction"],split["gap_mm"]):
                for label,settings in panel:
                    e=Curve(f,rec,settings,label);e.index=len(rec.episodes)
                    e.reset(options=dict(case=(d,gap/1000,.003)))
                    while True:
                        _,_,done,trunc,info=e.step(np.zeros(2))
                        if done or trunc:
                            groups[label].append(info["summary"]);break
            print(name,shift,len(rec.episodes),flush=True)
        rec.close("COMPLETE",dict(episodes=len(rec.episodes),wall_s=time.perf_counter()-start))
    except Exception as exc:
        rec.close("ERROR",dict(error=repr(exc)));raise
    return groups


def main():
    assert not git(ROOT,"status","--porcelain") and git(ROOT,"branch","--show-current")==BRANCH
    write_json(OUT/"curve_freeze.json",dict(git=git(ROOT,"rev-parse","HEAD"),config=C,sha256=sha256(CONFIG)))
    fixed=[(f"fixed_{i}",v) for i,v in enumerate(FIXED)]
    reactive=("reactive",dict(law="reactive",g=.006,m=.8))
    groups=run_panel("curve_tune",fixed+[reactive],C["tune"])
    # Physical material-bin scores on calibration are mapped to nominal CAD zone; no true label at execution.
    arc=Part(0).arc
    zones=[]
    for z in range(3):
        def score(pair):
            n,_=pair;rows=groups[n];sub=[]
            for r in rows:
                for b in r["bins"]:
                    s=(-1+(b["bin"]+.5)*.5) if r["direction"]==1 else (11-(b["bin"]+.5)*.5)
                    if zone(arc.frame(s*.001)[3])==z:sub.append(b)
            return (-sum(r["success"] for r in rows),np.mean([b["bad"] for b in sub]),
                    np.mean([b["mae"] if b["mae"] is not None else 1. for b in sub]),
                    np.mean([abs(b["mean_v_err"]) if b["mean_v_err"] is not None else 3. for b in sub]))
        _,settings=min(fixed,key=score);zones.append([settings["g"],settings["m"]])
    best=min(fixed+[reactive],key=lambda pair:(-sum(r["success"] for r in groups[pair[0]]),
                     np.mean([r["roi_rework"] for r in groups[pair[0]]])))
    dev=fixed+[reactive,("preview",dict(law="preview",zones=zones)),("preview_PI",dict(law="preview_PI",zones=zones))]
    write_json(OUT/"curve_dev_freeze.json",dict(zones=zones,best_tune=best,methods=dev,development=C["development"],
                  source=sha256(OUT/"curve_tune/ARTIFACT_MANIFEST.sha256")))
    run_panel("curve_dev",dev,C["development"])


if __name__=="__main__":main()
