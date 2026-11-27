"""Phase-aware scanning with unchanged workpiece, ROI, and safety limits."""
import json
from itertools import product
import time

import numpy as np
from piper_rl.management import git,sha256,verify_manifest
from piper_rl.utils.artifacts import write_json
from scripts.diagnose_v62 import OUT,BRANCH,REVIEW,ROOT,OLD,table
from scripts.v61_dual import Dual,DualLog,Plate,DT
from scripts.surface_wipe_evidence import Record
from scripts.v6_contact import CONFIG as PLATFORM

CONFIG=ROOT/"configs/course_v62.json"
P=json.loads(CONFIG.read_text())
PI=P["strong"]


def record(name,f,settings):
    return Record(name,f,dict(settings,protocol_sha256=sha256(CONFIG)),root=OUT,branch=BRANCH)


def scores(x,force,speed,mask,slide,complete,stop):
    bins=[];loss=[0.,0.,0.];missing=0
    xx=x[slide]
    for i in range(24):
        select=mask&(x>=i*.5)&(x<(i+1)*.5)
        cnt=int(select.sum());mae=float(np.mean(abs(force[select]-1))) if cnt else None
        ve=float(speed[select].mean()-3) if cnt else None
        covered=bool(cnt and len(xx) and (i!=0 or xx.min()<=.20) and (i!=23 or xx.max()>=11.80))
        bad=not covered or mae>.15 or abs(ve)>.75
        loss[0 if i<8 else 1 if i<20 else 2]+=.5*bad
        missing+=int(not covered)
        bins.append(dict(bin=i,count=cnt,covered=covered,mae=mae,mean_v_err=ve,bad=bool(bad)))
    return (sum(loss) if complete and not stop else 12.),loss,missing,bins


class PhaseLog(DualLog):
    def control(self,row):
        e=self.env;x=row["s_m"]*1000
        fn=float(e.wrench[:3]@e.f.true_normal)
        e.phase_trace.append((row["phase"],x,fn,1000*e.vel,float(e.plant.contact)))
        row.update(scan_mode=e.mode,ref_step_mm=e.last_step*1000,exit_reference_x_m=e.exit_x,
                   roi_audit=0<=x<12,ramp_fraction=e.ramp_fraction)
        super().control(row)


class PhaseScan(Dual):
    def __init__(self,f,rec,mode,settings):
        self.mode=mode
        self.entry=mode in ("entry","both");self.flyexit=mode in ("exit","both")
        super().__init__(f,rec,mode,settings)
        self.rec=PhaseLog(rec,self)

    def reset(self,*,seed=None,options=None):
        self.phase_trace=[];self.last_step=0.;self.exit_x=.012;self.previous_x=.012
        self.exit_v=0.;self.ramp_fraction=1.
        return super().reset(seed=seed,options=options)

    def scan_limits(self):
        return (-.0055 if self.entry else 0.),(.0145 if self.flyexit else .012)

    def slide_distance(self,knobs):
        tick=self.plant.ticks-sum(self.c[k] for k in ("settle_ticks","approach_ticks","establish_ticks"))
        u=np.clip((tick+1)*DT/.60,0.,1.)
        self.ramp_fraction=float(.5-.5*np.cos(np.pi*u)) if self.entry else 1.
        self.last_step=min(abs(self.end-self.plan),self.speed*knobs[1]*DT*self.ramp_fraction)
        return self.last_step

    def end_of_scan(self):
        return self.s>=.0122 if self.flyexit else super().end_of_scan()

    def target(self,phase,knobs):
        previous_h=self.offset
        target=super().target(phase,knobs)
        if phase=="slide":
            self.previous_x,self.exit_x=self.exit_x,self.arc.project(target)
            self.exit_v=float(np.clip((self.exit_x-self.previous_x)/DT,-.0036,.0036))
        elif phase=="exit" and self.flyexit:
            T=self.c["exit_ticks"]*DT
            u=min(1.,(self.plant.ticks+1-self.exit_tick)*DT/T)
            q=u*u*(3-2*u)
            x=(1-q)*self.exit_x+T*u*(1-u)**2*self.exit_v+q*.01265
            desired=(1-q)*self.exit_initial[0]+q*self.release
            self.offset=float(np.clip(previous_h+np.clip(desired-previous_h,-.008*DT,.008*DT),-.009,.003))
            target=self.arc.target(x,self.offset)
        return target

    def summary(self,done,stop):
        row=super().summary(done,stop)
        t=self.phase_trace
        ph=np.array([r[0] for r in t]);x,fn,v,touch=np.array([r[1:] for r in t]).T
        slide=ph=="slide";loaded=(ph=="exit")&(touch>0)&(fn>=.15)
        mask=(slide|loaded)&(x>=0)&(x<12)
        cost,loss,missing,_=scores(x,fn,v,mask,slide,done,stop)
        success=bool(done and not stop and missing==0 and row["native_contact_fraction"]>=.98 and row["longest_off_s"]<=.06)
        row.update(mode=self.mode,success=success,roi_rework=cost,section_loss=loss,missing_bins=missing,
                   force_roi=float(np.sqrt(np.mean((fn[mask]-1)**2))) if mask.any() else None,
                   speed_roi=float(np.sqrt(np.mean((v[mask]-3)**2))) if mask.any() else None,
                   loaded_exit_roi=int(np.sum(mask&loaded)),outside_slide_ticks=int((slide&~mask).sum()),
                   actual_min_mm=x[slide].min() if slide.any() else None,actual_max_mm=x[slide].max() if slide.any() else None,
                   time_s=self.plant.ticks*DT,slide_time_s=DT*slide.sum())
        return row


def cases(name,panel,split):
    f=Plate(split["angles"][0]);rec=record(name,f,dict(panel=panel,split=split));start=time.perf_counter()
    by={label:[] for label,_,_ in panel}
    try:
        for j,a in enumerate(split["angles"]):
            if j:f=Plate(a)
            for gap in split["gaps_mm"]:
                for label,mode,settings in panel:
                    e=PhaseScan(f,rec,mode,settings);e.index=len(rec.episodes)
                    e.name=label
                    obs,_=e.reset(options=dict(case=(1,gap/1000,.003)))
                    while True:
                        obs,_,done,trunc,info=e.step(np.zeros(2))
                        if done or trunc:
                            by[label].append(info["summary"]);break
            print(name,a,len(rec.episodes),flush=True)
        rec.close("COMPLETE",dict(episodes=len(rec.episodes),wall_s=time.perf_counter()-start,training_steps=0))
    except Exception as exc:
        rec.close("ERROR",dict(error=repr(exc)));raise
    return by


def main():
    assert git(ROOT,"branch","--show-current")==BRANCH and not git(ROOT,"status","--porcelain")
    assert sha256(OLD/"test/ARTIFACT_MANIFEST.sha256")==P["v61_test_manifest"]
    write_json(OUT/"flat_freeze.json",dict(git=git(ROOT,"rev-parse","HEAD"),protocol=P,hash=sha256(CONFIG)))
    panel=[(v,v,PI) for v in P["methods"]]
    data=cases("flat_dev",panel,P["development"])
    ranks={k:dict(n=sum(e["success"] for e in g),mm=np.mean([e["roi_rework"] for e in g]),
                  sec=np.mean([e["time_s"] for e in g]),force=np.mean([e["force_roi"] for e in g])) for k,g in data.items()}
    N=max(r["n"] for r in ranks.values());valid=[k for k in data if ranks[k]["n"]==N]
    floor=min(ranks[k]["mm"] for k in valid)
    best=min([k for k in valid if ranks[k]["mm"]<=floor+.5],key=lambda k:(ranks[k]["sec"],ranks[k]["force"]))
    for b in (.8,1.):
        panel.append((f"selected_fixed_{b}",best,dict(PI,b=b,kp=0.,ki=0.)))
    write_json(OUT/"flat_test_freeze.json",dict(winner=best,ranks=ranks,panel=panel,test=P["test"],
                    development_sha256=sha256(OUT/"flat_dev/ARTIFACT_MANIFEST.sha256")))
    cases("flat_test",panel,P["test"])


if __name__=="__main__":main()
