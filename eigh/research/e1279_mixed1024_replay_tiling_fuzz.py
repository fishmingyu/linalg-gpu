"""E1279: wide mixed1024 fuzz for E1277's 32x64/2-warp TF32 replay."""
import json,re
from pathlib import Path
from reference import check_implementation
from research import e1277_mixed1024_tf32_replay_tiling as e

ROOT=Path(__file__).resolve().parents[1];CFG=(32,64,2,2,2)
def main():
 seeds=(3,5,11,17,29,42,67,101,123,257,509,1021,1729,4099,5907,8191,16381,32749,65521,99173,131071,20260703,314159,271828)
 rows=[]
 for seed in seeds:
  data=e.matrix(seed);check=list(check_implementation(data,e.parent(data,CFG)));m=re.search(r"scaled_orthogonality_residual=([0-9.eE+-]+)",check[1]);orth=float(m.group(1)) if m else float("inf")
  row={"rotation":seed,"checker":check,"orth":orth};rows.append(row);print(json.dumps(row),flush=True)
  if not check[0]:break
 result={"experiment":"E1279 mixed1024 replay tiling fuzz","submission_sha256":e.EXPECTED,"config":CFG,"rows":rows,"passed":sum(r["checker"][0] for r in rows),"worst_orth":max(r["orth"] for r in rows),"submission_modified":False}
 (ROOT/"results/e1279_mixed1024_replay_tiling_fuzz.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
if __name__=="__main__":main()
