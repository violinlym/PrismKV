import json,statistics,hashlib
from pathlib import Path
from scipy.stats import spearmanr
p=Path(__file__).resolve().parent;f=p/'proxy_holdout_profile.json';d=json.loads(f.read_text());docs=json.loads((p.parent/'anchor_compete75/manifest64.json').read_text());out=[]
for kind in ['K','V']:
 for name in ['sampled_residual_proxy','sampled_headaware_proxy']+(['sampled_scalar_squared_proxy','sampled_scalar_linear_proxy'] if kind=='V' else []):
  rows=[r for r in d['rows'] if r['kind']==kind and r['token']<=max(0,len(docs[r['manifest_index']]['context_ids'])-32)];captures=[]
  for idx in d['indices']:
   x=[r for r in rows if r['manifest_index']==idx];n=len(x)//4;oracle=sum(r['local_normalized_output_error'] for r in sorted(x,key=lambda r:r['local_normalized_output_error'],reverse=True)[:n]);captures.append(sum(r['local_normalized_output_error'] for r in sorted(x,key=lambda r:r[name],reverse=True)[:n])/oracle)
  out.append({'kind':kind,'proxy':name,'n':len(rows),'spearman':float(spearmanr([r[name] for r in rows],[r['local_normalized_output_error'] for r in rows]).statistic),'mean_top_quarter_error_capture_vs_oracle':statistics.mean(captures),'per_prompt':captures})
report={'scope':'All compared proxies use the SAME first four query probes, predicting final four probes, on tokens causally visible to all training probes. Eight new prompts. Local prefill error only; no final-logit or generation claims. Full-prompt legacy score is intentionally excluded to prevent unequal-information comparison.','source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'summary':out};(p/'proxy_holdout_fair_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(out,indent=2))
