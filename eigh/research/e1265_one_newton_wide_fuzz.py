"""E1265 worker: wide mixed1024 fuzz for E1264 one-Newton normalization."""

import argparse,json,re
from pathlib import Path
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1264_one_newton_normalize as e

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument("--lane",type=int,required=True);parser.add_argument("--count",type=int,default=20)
args=parser.parse_args();rows=[];worst=0.0
for index in range(args.count):
 rotation=1000+args.lane+4*index
 cond=(1,2,4)[index%3];batch=(31,60)[(index//3)%2]
 declared=_combine(770002,rotation)
 data=generate_input(batch,1024,cond,benchmark_input_seed(declared),"mixed")
 output=e.parent(data,1);check=list(check_implementation(data,output))
 match=re.search(r"scaled_orthogonality_residual=([0-9.eE+-]+)",check[1]);orth=float(match.group(1)) if match else float("inf")
 worst=max(worst,orth);row={"rotation":rotation,"batch":batch,"cond":cond,"checker":check,"orth":orth};rows.append(row);print(json.dumps(row),flush=True)
 if not check[0]:break
result={"lane":args.lane,"rows":rows,"passed":sum(x["checker"][0] for x in rows),"worst_orth":worst}
path=ROOT/f"results/e1265_one_newton_wide_fuzz_lane{args.lane}.json";path.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)
