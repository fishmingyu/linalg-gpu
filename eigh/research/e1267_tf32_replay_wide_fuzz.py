"""E1267 worker: wide fuzz for TF32 replay followed by two Newton steps."""
import argparse,json,re
from pathlib import Path
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1266_tf32_replay_then_newton as e
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument("--lane",type=int,required=True);p.add_argument("--count",type=int,default=20);a=p.parse_args();rows=[];worst=0.0
for i in range(a.count):
 rotation=2000+a.lane+4*i;cond=(1,2,4)[i%3];batch=(31,60)[(i//3)%2]
 data=generate_input(batch,1024,cond,benchmark_input_seed(_combine(770002,rotation)),"mixed")
 check=list(check_implementation(data,e.parent(data,"tf32")));m=re.search(r"scaled_orthogonality_residual=([0-9.eE+-]+)",check[1]);orth=float(m.group(1)) if m else float("inf")
 row={"rotation":rotation,"batch":batch,"cond":cond,"checker":check,"orth":orth};rows.append(row);worst=max(worst,orth);print(json.dumps(row),flush=True)
 if not check[0]:break
result={"lane":a.lane,"rows":rows,"passed":sum(x["checker"][0] for x in rows),"worst_orth":worst};(ROOT/f"results/e1267_tf32_replay_wide_fuzz_lane{a.lane}.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
