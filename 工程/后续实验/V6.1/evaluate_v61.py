"""A single frozen development and independent panel. Test outcomes do not select methods."""
import json
import time
import torch
from stable_baselines3 import PPO
from piper_rl.management import git,sha256,verify_manifest
from piper_rl.utils.artifacts import write_json
from scripts.course_surface_wipe import ROOT
from scripts.diagnose_v61 import OLD
from scripts.train_v6_scan import residual_spec
from scripts.evaluate_v6_scan import rollout as old_rollout
from scripts.v61_dual import OUT,P,CONFIG,Plate,record,rollout,spec


def main():
    gate=json.loads((OUT/"final_training_gate.json").read_text())
    if gate["allow"]:
        raise ValueError("Train eligible two-channel policy before evaluation")
    frozen=json.loads((OUT/"final_classic.json").read_text())
    v6=json.loads((OLD/"strong_freeze.json").read_text())["strong"]
    checkpoint=OLD/"training/checkpoint_24000.zip"
    expected="fe7ef59e250f7080b4e4426ac4b30bb3a0dc0a1d3d1aa22a3c275c652f6ccdad"
    if sha256(checkpoint)!=expected or verify_manifest(OUT/"normal_tune")["errors"]:
        raise RuntimeError("Source changed")
    torch.set_num_threads(1)
    model=PPO.load(checkpoint,device="cpu")
    dual={"dual_fixed":frozen["fixed"],"dual_bias":spec(frozen["strong"]["b"]),
          "dual_PI":frozen["strong"],"dual_trim":frozen["configs"][1]}
    assert len(set(P["test"]["angles"])&set([*P["train_angles"],*P["development"]["angles"],-11,-7,7,11,-10,-8,8,10]))==0
    write_json(OUT/"evaluation_freeze.json",dict(git=git(ROOT,"rev-parse","HEAD"),protocol_sha256=sha256(CONFIG),
               original_split_sha256=sha256(OUT/"freeze.json"),new_training_steps=0,gate=gate,dual=dual,one_dim=v6,
               one_dim_checkpoint_sha256=expected,dev=P["development"],independent=P["test"],
               status="No eligible 2D policy; run both panels for the engineering and matched fixed-feedback comparisons only. No model/parameter selection."))
    for stage in ("development","test"):
        p=P[stage];f=Plate(p["angles"][0]);rec=record(stage,f,dict(split=p,freeze=sha256(OUT/"evaluation_freeze.json")))
        start=time.perf_counter()
        try:
            for j,angle in enumerate(p["angles"]):
                if j:f=Plate(angle)
                for gap in p["gaps_mm"]:
                    old_rollout(f,rec,dict(v6,method="v6_schedule",base_method=v6["method"]),gap)
                    old_rollout(f,rec,residual_spec(v6,"v6_ppo24"),gap,lambda o:model.predict(o,deterministic=True)[0])
                    for name,settings in dual.items():
                        rollout(f,rec,name,settings,gap)
                print(stage,angle,len(rec.episodes),flush=True)
            rec.close("COMPLETE",dict(episodes=len(rec.episodes),wall_s=time.perf_counter()-start,new_training_steps=0))
        except Exception as exc:
            rec.close("ERROR",dict(error=repr(exc)));raise


if __name__=="__main__":main()
