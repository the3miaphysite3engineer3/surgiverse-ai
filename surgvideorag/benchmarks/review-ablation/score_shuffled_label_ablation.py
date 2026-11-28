#!/usr/bin/env python3
"""Score the shuffled-label control against matched full and top-1 results."""
import importlib.util, json
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/paper-benchmark/review-ablation'
OUT=BASE/'shuffled-labels'
spec=importlib.util.spec_from_file_location('review_ablation',ROOT/'tools/run_cholec80_review_ablation.py')
ab=importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
ab.PREDICTIONS_FILE=ROOT/'results/paper-benchmark/evaluation/predictions.jsonl'
manifest=json.loads((OUT/'shuffled_label_manifest.json').read_text())
base=json.loads((BASE/'ablation_manifest.json').read_text())
truth={r['query_id']:r['expected_phase'] for r in ab.load_queries() if r['query_id'] in set(manifest['queries'])}
shuf=defaultdict(dict); full=defaultdict(dict)
for p in (OUT/'responses'/manifest['protocol'][:12]).glob('rep*/batch*.json'):
 rec=json.loads(p.read_text()); shuf[rec['repeat']].update(dict(zip(rec['queries'],rec['phases'])))
for p in (BASE/'responses'/base['protocol'][:12]/'full').glob('rep*/batch*.json'):
 rec=json.loads(p.read_text()); full[rec['repeat']].update(dict(zip(rec['queries'],rec['phases'])))
if len(shuf)!=3 or any(len(v)!=len(truth) for v in shuf.values()):
 raise SystemExit('shuffled-label responses are incomplete')
per={rep:sum(shuf[rep][q]==truth[q] for q in truth)/len(truth)*100 for rep in shuf}
perfull={rep:sum(full[rep][q]==truth[q] for q in truth)/len(truth)*100 for rep in full}
g=defaultdict(list); gf=defaultdict(list)
for q in truth:
 vid=q.split('|')[0]
 g[vid].append(sum(shuf[rep][q]==truth[q] for rep in shuf)/len(shuf))
 gf[vid].append(sum(int(shuf[rep][q]==truth[q])-int(full[rep][q]==truth[q]) for rep in shuf)/len(shuf))
ci=ab.boot_mean(g,20000); dci=ab.boot_mean(gf,20000)
correct=sum(sum(shuf[rep][q]==truth[q] for rep in shuf) for q in truth)/(len(truth)*len(shuf))
fullcorrect=sum(sum(full[rep][q]==truth[q] for rep in full) for q in truth)/(len(truth)*len(full))
delta=100*(correct-fullcorrect)
res={'protocol':manifest['protocol'],'n':len(truth),'per_repeat_accuracy_pct':{str(k):round(v,2) for k,v in per.items()},'repeat_spread_pp':round(max(per.values())-min(per.values()),2),'mean_accuracy_pct':round(100*correct,2),'accuracy_video_bootstrap_ci95_pct':[round(100*x,2) for x in ci],'matched_full_accuracy_pct':round(100*fullcorrect,2),'shuffled_minus_full_pp':round(delta,2),'paired_video_bootstrap_ci95_pp':[round(100*x,2) for x in dci]}
(OUT/'shuffled_label_scores.json').write_text(json.dumps(res,indent=2)+'\n')
(OUT/'shuffled_label_REPORT.md').write_text('# Shuffled-label ablation\n\n'+json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
