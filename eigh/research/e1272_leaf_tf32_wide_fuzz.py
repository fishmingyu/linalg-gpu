"""E1272 worker: wider seed fuzz for promising E1270 replay lanes."""
import argparse,hashlib,json,re
from pathlib import Path
from eval import _combine
from reference import check_implementation
from research import e1270_leaf_replay_tf32_frontier as e

ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument("lane",choices=("dense512_n160","nearrank1024_n192"));p.add_argument("--count",type=int,default=24);a=p.parse_args()
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=e.EXPECTED:raise RuntimeError(digest)
 spec=e.LANES[a.lane];target=spec[0];rows=[]
 seeds=(3,5,11,17,29,42,67,101,123,257,509,1021,1729,4099,5907,8191,16381,32749,65521,99173,131071,20260703,314159,271828)[:a.count]
 for rotation in seeds:
  data=e.matrix(spec,rotation);check=list(check_implementation(data,e.parent(data,target,True)))
  match=re.search(r"scaled_orthogonality_residual=([0-9.eE+-]+)",check[1]);orth=float(match.group(1)) if match else float("inf")
  rows.append({"rotation":rotation,"checker":check,"orth":orth});print(json.dumps(rows[-1]),flush=True)
  if not check[0]:break
 result={"experiment":"E1272 leaf TF32 wide fuzz","submission_sha256":digest,"lane":a.lane,"rows":rows,"passed":sum(r["checker"][0] for r in rows),"worst_orth":max(r["orth"] for r in rows)}
 (ROOT/f"results/e1272_{a.lane}.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
if __name__=="__main__":main()
