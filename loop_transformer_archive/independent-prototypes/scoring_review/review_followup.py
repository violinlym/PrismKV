import sys,json,pickle,time
from pathlib import Path
P=Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes'); R=P/'scoring_review'
if sys.argv[1]=='code':
 from evalplus.evaluate import check_correctness
 from evalplus.data.mbpp import mbpp_deserialize_inputs
 t=json.loads((P/'marginal_gain50/code_targets.json').read_text())['Mbpp/599']
 for part in ['base','plus']:t[part+'_input']=mbpp_deserialize_inputs('Mbpp/599',t[part+'_input'])
 o=pickle.loads((R/'fresh_oracles/Mbpp_599.pkl').read_bytes())
 rec=next(r for r in json.loads((R/'inventory.json').read_text())['records'] if r['doc_id']=='Mbpp/599' and r['method']=='marginal_gain50');s=json.loads(Path(rec['score_path']).read_text())['solution'];out=[]
 for i in range(3):
  v=check_correctness('mbpp',0,t,s,o,base_only=False,fast_check=True,min_time_limit=1.,gt_time_limit_factor=4.)
  out.append({'base':v['base'][0],'plus':v['plus'][0],'plus_details':list(map(bool,v['plus'][1]))});print(out[-1],flush=True)
 (R/'code_599_repeats.json').write_text(json.dumps({'rows':out,'oracle_plus_times':o['plus_time']},indent=2))
else:
 sys.path.insert(0,str(R/'vendor'));sys.path.insert(0,str(P/'math_scoring_audit'))
 from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
 from scorer_v2 import normalize_wrapper
 out=[]
 for r in json.loads((R/'numeric_review.json').read_text())['rows']:
  if r['task']!='math500' or r['corrected_correct']:continue
  raw=json.loads(Path(r['source']).read_text())['text']
  g=parse('$'+normalize_wrapper(str(r['gold']))+'$',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback')
  pred=parse(raw,extraction_config=[LatexExtractionConfig(try_extract_without_anchor=False),ExprExtractionConfig(try_extract_without_anchor=False)],fallback_mode='no_fallback',parsing_timeout=3)
  ok=bool(g and pred and verify(g,pred,allow_set_relation_comp=True,timeout_seconds=3))
  out.append(dict(method=r['method'],index=r['index'],source=r['source'],answer=r['answer'],gold=r['gold'],full_parse=str(pred),full_parse_correct=ok))
 (R/'math_extraction_review.json').write_text(json.dumps(out,indent=2));print('checked',len(out),'flags',[r for r in out if r['full_parse_correct']])
