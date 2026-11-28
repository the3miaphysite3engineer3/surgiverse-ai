#!/usr/bin/env python3
"""Run the shuffled-reference-label control on the frozen review-ablation cases."""
import argparse, hashlib, importlib.util, json, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/paper-benchmark/review-ablation'
RUNNER = ROOT / 'tools/run_cholec80_review_ablation.py'
spec = importlib.util.spec_from_file_location('review_ablation', RUNNER)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

SEEDS = {11: 731, 22: 997, 33: 1301}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--limit-calls', type=int, default=0)
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--out', default=str(BASE / 'shuffled-labels'))
    args = ap.parse_args()
    base_manifest = json.loads((BASE / 'ablation_manifest.json').read_text())
    keep = set(base_manifest['queries'])
    rows = [r for r in ab.load_queries() if r['query_id'] in keep]
    rows.sort(key=lambda r: r['query_id'])
    if len(rows) != base_manifest['n_queries']:
        raise SystemExit('could not recover exact frozen query population')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_payload = {
        'base_protocol': base_manifest['protocol'],
        'condition': 'shuffled_labels',
        'definition': 'full condition; reference phase labels permuted across all query-reference slots per repeat',
        'model': base_manifest['model'], 'reviewer_cli': base_manifest['reviewer_cli'],
        'decoding': base_manifest['decoding'], 'effort': base_manifest['effort'],
        'repeats': base_manifest['repeats'], 'batch': base_manifest['batch'],
        'queries': base_manifest['queries'], 'permutation_seeds': SEEDS,
        'runner_sha256': hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
    }
    protocol = hashlib.sha256(json.dumps(protocol_payload, sort_keys=True).encode()).hexdigest()
    manifest = {**protocol_payload, 'protocol': protocol,
                'n_queries': len(rows), 'calls': len(SEEDS) * ((len(rows) + base_manifest['batch'] - 1) // base_manifest['batch']),
                'source_manifest': 'ablation_manifest.json',
                'note': 'No frame pixels or prediction dataset copied into this artifact.'}
    (out / 'shuffled_label_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not args.run:
        print(json.dumps({'protocol': protocol, 'queries': len(rows), 'calls': manifest['calls'], 'output': str(out)}, indent=2))
        return
    response_root = out / 'responses' / protocol[:12]
    done = 0
    batch_size = base_manifest['batch']
    for rep in base_manifest['repeats']:
        rng = random.Random(SEEDS[int(rep)])
        label_pool = [t['phase'] for r in rows for t in r['top5']]
        rng.shuffle(label_pool)
        shuffled = {r['query_id']: label_pool[i*5:(i+1)*5] for i, r in enumerate(rows)}
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start+batch_size]
            batch_num = start // batch_size + 1
            target = response_root / ('rep' + str(rep)) / ('batch' + format(batch_num, '04d') + '.json')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                try:
                    json.loads(target.read_text()); done += 1; continue
                except ValueError:
                    pass
            if args.limit_calls and done >= args.limit_calls:
                print('call limit reached at ' + str(done)); return
            lines, images = [], []
            for local_id, r in enumerate(batch, 1):
                images.append(BASE / 'frames' / ab.frame_name(r['query_id']))
                query_no = len(images)
                ref_nos = []
                for t in r['top5']:
                    images.append(BASE / 'frames' / ab.frame_name(t['bank_id']))
                    ref_nos.append(len(images))
                labels = shuffled[r['query_id']]
                lines.append('id ' + str(local_id) + ': query frame = attachment ' + str(query_no)
                             + '; reference frames = attachments ' + ','.join(map(str, ref_nos))
                             + ' with reference phases ' + '; '.join(labels) + '.')
            prompt = ab.PROMPTS['full'] + '\n\n' + '\n'.join(lines) + '\n' + ab.INSTRUCTION
            payload = ab.run_codex(prompt, images, args.timeout)
            answers = ab.parse_answers(payload, len(batch))
            record = {'condition': 'shuffled_labels', 'repeat': int(rep),
                      'batch': batch_num, 'queries': [r['query_id'] for r in batch],
                      'phases': [answers[i] for i in range(1, len(batch)+1)]}
            target.write_text(json.dumps(record, indent=2) + '\n')
            done += 1
            print('completed call ' + str(done) + '/' + str(manifest['calls']) + ' ('
                  + str(rep) + ', batch ' + str(batch_num) + ')', flush=True)

if __name__ == '__main__':
    main()
