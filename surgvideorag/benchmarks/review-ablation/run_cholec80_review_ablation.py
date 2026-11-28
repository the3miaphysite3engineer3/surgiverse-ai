#!/usr/bin/env python3
"""Cholec80 image-assisted review ablation -- preregistered four-condition protocol.

Settles the largest stated review gap: no query-only / labels-only /
image-only / full control under a frozen reviewer. Conditions per
query, one frozen model identity and prompt set, R repeats per condition:

  query_only    query still only
  image_only    query + 5 frozen retrieved stills, reference labels withheld
  labels_only   query still + the 5 retrieved reference phase labels as text
  full          query + 5 retrieved stills with their reference labels

Reference selection is the frozen selected-DINOv3 top-5, identical across
conditions. Scoring: exact 7-phase match, per-condition accuracy, repeat
spread, paired deltas against top-1 retrieval and full, video-cluster bootstrap
CIs, and the preregistered gates G1-G2.

Gates, declared before any model call and frozen into the manifest:
  G1  full - query_only > 0 and CI lower bound > 0     evidence adds information
  G2  |full - image_only| < EQUIV_PP and CI inside the margin
                                                      full is equivalent to image-only

Modes:
  --dry-run               stage batches, print call counts, write the manifest
  --run                   execute missing calls with the frozen reviewer
  --score                 score cached responses into scores.json, per_query.csv
                          and REPORT.md
  --self-test             exercise staging and gates on synthetic data
  --emit-stills-request   write every still the run needs, at the corrected
                          convention (source frame == second)

Runner contract: one JSON file per call, {answers: [{id, phase}]}, cached under
responses/<protocol>/<condition>/rep<seed>/batch<NNNN>.json so a run can be
interrupted, resumed, and audited call by call. Model identity, prompts,
batch composition and this file hash are folded into the protocol hash, so a
changed prompt or model cannot silently mix with an earlier run.
"""
import argparse, hashlib, json, random, shutil, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'results/paper-benchmark/evaluation'
OUT = ROOT / 'results/paper-benchmark/review-ablation'
DEFAULT_FRAMES = ROOT / 'results/paper-benchmark/rag-luna-pilot-100pct/frames'
PREDICTIONS_FILE = EVAL / 'predictions.jsonl'
MODEL = 'gpt-6-luna'
EFFORT = 'low'
REVIEWER_CLI = subprocess.run(['codex', '--version'], capture_output=True, text=True).stdout.strip()
DECODING = {'reasoning_effort': EFFORT, 'temperature': 'Codex CLI default (not configurable)',
            'response_format': 'JSON Schema constrained'}
REPEATS = (11, 22, 33)
PHASES = ['Preparation', 'CalotTriangleDissection', 'ClippingCutting',
          'GallbladderDissection', 'GallbladderPackaging',
          'CleaningCoagulation', 'GallbladderRetraction']
CONDITIONS = ('query_only', 'labels_only', 'image_only', 'full')
ALIASES = {}
EQUIV_PP = 2.0
BOOT_REPS = 20000
BOOT_SEED = 271828
QUOTE = chr(34)

ANSWER_TAIL = ' Answer with exactly one of: ' + ', '.join(PHASES) + '.'
PROMPTS = {
    'query_only': ('For each id, the named attachment is one query frame from a laparoscopic '
                   'cholecystectomy. Name the single workflow phase shown in it.' + ANSWER_TAIL),
    'image_only': ('For each id, the attachments listed for it are the query frame followed by '
                     'frames retrieved from earlier operations, with their reference phases withheld. '
                     'Name the single workflow phase of the query frame.' + ANSWER_TAIL),
    'labels_only': ('For each id, the named attachment is a query frame from a laparoscopic '
                    'cholecystectomy. The five closest retrieved reference frames are represented '
                    'only by their workflow phase labels listed below; no reference images are shown. '
                    'Name the single workflow phase shown in the query frame.' + ANSWER_TAIL),
    'full': ('For each id, the attachments listed for it are the query frame followed by reference '
             'frames from earlier operations, each with its known workflow phase. Name the single '
             'workflow phase of the query frame.' + ANSWER_TAIL),
}
INSTRUCTION = ('Return one JSON object with an answers array; each entry has an integer id and a '
               'phase string. Answer every supplied id exactly once.')
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['answers'],
          'properties': {'answers': {'type': 'array', 'items': {
              'type': 'object', 'additionalProperties': False,
              'required': ['id', 'phase'],
              'properties': {'id': {'type': 'integer'},
                             'phase': {'type': 'string'}}}}}}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_queries():
    rows = [json.loads(line) for line in open(PREDICTIONS_FILE) if line.strip()]
    rows = [r for r in rows if r['encoder'] == 'dinov3' and r['method'] == 'adapted']
    rows.sort(key=lambda r: r['query_id'])
    return rows


def sample_rows(rows, sample, seed):
    if not sample or sample >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_phase = defaultdict(list)
    for r in rows:
        by_phase[r['expected_phase']].append(r)
    picked = []
    for phase in sorted(by_phase):
        group = by_phase[phase]
        k = round(sample * len(group) / len(rows))
        picked.extend(rng.sample(group, min(k, len(group))))
    return sorted(picked, key=lambda r: r['query_id'])


def chunk(rows, size):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def frame_name(key):
    return key.replace('|', '_') + '.jpg'


def required_stills(rows):
    queries = [r['query_id'] for r in rows]
    refs = sorted({t['bank_id'] for r in rows for t in r['top5']})
    return queries, refs


def stills_state(frames, rows):
    have = {p.name for p in frames.glob('*.jpg')}
    queries, refs = required_stills(rows)
    return ([q for q in queries if frame_name(q) not in have],
            [r for r in refs if frame_name(r) not in have])


def frame_convention(frames):
    manifest = frames / 'frames.json'
    if not manifest.exists():
        return None
    offsets = Counter()
    for entry in json.loads(manifest.read_text()).values():
        offsets[int(entry['source_frame_number']) - int(entry['second'])] += 1
    return offsets.most_common(1)[0][0] if offsets else None


def protocol(frames, rows, batch, sample, seed):
    payload = {'model': MODEL, 'reviewer_cli': REVIEWER_CLI, 'decoding': DECODING,
               'effort': EFFORT, 'phases': PHASES, 'prompts': PROMPTS,
               'instruction': INSTRUCTION, 'schema': SCHEMA, 'conditions': list(CONDITIONS),
               'repeats': list(REPEATS), 'batch': batch, 'sample': sample, 'seed': seed,
               'queries': [r['query_id'] for r in rows],
               'frame_convention': frame_convention(frames),
               'tool_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return digest(json.dumps(payload, sort_keys=True))


def build_call(cond, rows, frames):
    lines, images = [], []
    for i, r in enumerate(rows, 1):
        query = frames / frame_name(r['query_id'])
        refs = [frames / frame_name(t['bank_id']) for t in r['top5']]
        labels = [t['phase'] for t in r['top5']]
        if cond == 'query_only':
            images.append(query)
            lines.append('id ' + str(i) + ': query frame = attachment ' + str(len(images)) + '.')
        elif cond in ('image_only', 'full'):
            images.append(query)
            query_no = len(images)
            ref_nos = []
            for ref in refs:
                images.append(ref)
                ref_nos.append(len(images))
            if cond == 'full':
                lines.append('id ' + str(i) + ': query frame = attachment ' + str(query_no)
                             + '; reference frames = attachments ' + ','.join(map(str, ref_nos))
                             + ' with reference phases ' + '; '.join(labels) + '.')
            else:
                lines.append('id ' + str(i) + ': query frame = attachment ' + str(query_no)
                             + '; reference frames = attachments ' + ','.join(map(str, ref_nos))
                             + ' (reference phases withheld).')
        else:
            images.append(query)
            query_no = len(images)
            lines.append('id ' + str(i) + ': query frame = attachment ' + str(query_no)
                         + '; retrieved reference phases = ' + '; '.join(labels) + '.')
    return PROMPTS[cond] + chr(10) + chr(10).join(lines) + chr(10) + INSTRUCTION, images


def parse_answers(payload, n):
    answers = payload.get('answers')
    if not isinstance(answers, list) or len(answers) != n:
        raise ValueError('answer count mismatch')
    out = {}
    for entry in answers:
        i, phase = entry.get('id'), entry.get('phase')
        if type(i) is not int or not 1 <= i <= n or i in out:
            raise ValueError('invalid or duplicate id')
        out[i] = phase if phase in PHASES else None
    if set(out) != set(range(1, n + 1)):
        raise ValueError('missing ids')
    return out


def run_codex(prompt, images, timeout):
    with tempfile.TemporaryDirectory(prefix='review-ablation-') as tmpdir:
        tmp = Path(tmpdir)
        (tmp / 'schema.json').write_text(json.dumps(SCHEMA))
        cmd = ['codex', 'exec', '-m', MODEL, '--ignore-user-config', '--ignore-rules',
               '--ephemeral', '--skip-git-repo-check', '-s', 'read-only',
               '-c', 'web_search=' + QUOTE + 'disabled' + QUOTE,
               '-c', 'model_reasoning_effort=' + QUOTE + EFFORT + QUOTE,
               '--output-schema', 'schema.json', '-o', 'response.json']
        for feature in ('shell_tool', 'unified_exec', 'apps', 'plugins', 'multi_agent'):
            cmd += ['--disable', feature]
        for i, image in enumerate(images, 1):
            name = 'attachment-' + str(i) + '.jpg'
            shutil.copyfile(image, tmp / name)
            cmd += ['-i', name]
        result = subprocess.run(cmd + ['-'], cwd=tmp, input=prompt, text=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                timeout=timeout)
        if result.returncode:
            msg = result.stderr.lower()
            reason = next((s for s in ('unauthorized', 'authentication', '401', '403',
                          'usage limit', 'rate limit', '429', 'model is not supported',
                          'stream disconnected', 'timeout') if s in msg), 'CLI error')
            raise RuntimeError('codex exec exited ' + str(result.returncode) + ' (' + reason + ')')
        return json.loads((tmp / 'response.json').read_text())


def prepare(args, strict):
    frames = Path(args.frames)
    rows = sample_rows(load_queries(), args.sample, args.seed)
    missing_q, missing_r = stills_state(frames, rows)
    excluded = []
    if missing_q or missing_r:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'missing_frames.json').write_text(json.dumps(
            {'query_stills': missing_q, 'reference_stills': missing_r}, indent=1) + chr(10))
        blocked = set(missing_q)
        missing_refs = {frame_name(r) for r in missing_r}
        for r in rows:
            if any(frame_name(t['bank_id']) in missing_refs for t in r['top5']):
                blocked.add(r['query_id'])
        if strict:
            raise SystemExit(str(len(missing_q)) + ' query stills and ' + str(len(missing_r))
                             + ' reference stills are missing under ' + str(frames)
                             + '; list written to ' + str(OUT / 'missing_frames.json')
                             + '. Stage them or pass --allow-missing.')
        excluded = sorted(blocked)
        rows = [r for r in rows if r['query_id'] not in blocked]
    proto = protocol(frames, rows, args.batch, args.sample, args.seed)
    return rows, frames, proto, excluded, missing_q, missing_r


def build_manifest(rows, frames, proto, excluded, missing_q, missing_r, args):
    calls = ((len(rows) + args.batch - 1) // args.batch) * len(CONDITIONS) * len(REPEATS)
    return {'protocol': proto, 'model': MODEL, 'reviewer_cli': REVIEWER_CLI,
            'decoding': DECODING, 'effort': EFFORT,
            'conditions': list(CONDITIONS), 'aliases': ALIASES,
            'repeats': list(REPEATS), 'batch': args.batch,
            'sample': args.sample, 'seed': args.seed,
            'queries': [r['query_id'] for r in rows], 'n_queries': len(rows),
            'calls': calls, 'frames_dir': str(frames),
            'frame_convention_offset_s': frame_convention(frames),
            'coverage': {'population': 1515, 'included': len(rows),
                         'excluded_queries': len(excluded),
                         'missing_query_stills': len(missing_q),
                         'missing_reference_stills': len(missing_r)},
            'equivalence_margin_pp': EQUIV_PP,
            'gates': {
                'G1': 'full - query_only > 0 and CI lower bound > 0',
                'G2': '|full - image_only| < equivalence margin and CI inside the margin'}}


def write_manifest(rows, frames, proto, excluded, missing_q, missing_r, args):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(rows, frames, proto, excluded, missing_q, missing_r, args)
    (OUT / 'ablation_manifest.json').write_text(json.dumps(manifest, indent=2) + chr(10))
    return manifest


def run(args):
    if not shutil.which('codex'):
        raise SystemExit('no codex CLI on PATH. Live runs execute on a host with the frozen '
                         'reviewer; see the runner contract in this file docstring.')
    rows, frames, proto, excluded, missing_q, missing_r = prepare(args, not args.allow_missing)
    manifest = write_manifest(rows, frames, proto, excluded, missing_q, missing_r, args)
    root = OUT / 'responses' / proto[:12]
    print('protocol ' + proto[:12] + ' | queries ' + str(len(rows)) + ' | calls ' + str(manifest['calls']))
    done = 0
    for cond in CONDITIONS:
        batches = chunk(rows, args.batch)
        for rep in REPEATS:
            for i, batch in enumerate(batches, 1):
                target = root / cond / ('rep' + str(rep)) / ('batch' + format(i, '04d') + '.json')
                if target.exists():
                    try:
                        json.loads(target.read_text())
                        done += 1
                        continue
                    except ValueError:
                        pass
                if args.limit_calls and done >= args.limit_calls:
                    print('limit reached after ' + str(done) + ' calls')
                    return
                prompt, images = build_call(cond, batch, frames)
                payload = None
                for attempt in range(3):
                    try:
                        payload = run_codex(prompt, images, args.timeout)
                        break
                    except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
                        print('retry ' + cond + ' rep' + str(rep) + ' batch' + str(i) + ': ' + str(exc))
                        time.sleep(5 * (attempt + 1))
                if payload is None:
                    raise SystemExit('call failed three times; cache is intact, rerun to resume')
                answers = parse_answers(payload, len(batch))
                record = {'protocol': proto, 'model': MODEL, 'effort': EFFORT,
                          'condition': cond, 'repeat': rep, 'batch': i,
                          'queries': [r['query_id'] for r in batch],
                          'phases': [answers[k] for k in range(1, len(batch) + 1)]}
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix('.tmp')
                tmp.write_text(json.dumps(record, indent=1) + chr(10))
                tmp.replace(target)
                done += 1
                print('done ' + str(done) + '/' + str(manifest['calls']) + ' ' + cond + ' rep' + str(rep))


def boot_mean(groups, reps=BOOT_REPS, seed=BOOT_SEED):
    vids = sorted(groups)
    if not vids:
        return [None, None]
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        total, n = 0.0, 0
        for _ in range(len(vids)):
            g = groups[vids[rng.randrange(len(vids))]]
            total += sum(g)
            n += len(g)
        vals.append(total / n)
    vals.sort()
    return [vals[int(0.025 * reps)], vals[min(reps - 1, int(0.975 * reps))]]


def evaluate(preds, truth, videos, margin_pp=EQUIV_PP, reps=BOOT_REPS, top1=None):
    result = {'conditions': {}, 'paired_vs_full': {}, 'paired_vs_top1': {}, 'gates': {}}
    accuracy = {}
    for cond in sorted(preds):
        by_rep = preds[cond]
        rep_list = sorted(by_rep)
        per_rep = {}
        for rep in rep_list:
            ok = [int(by_rep[rep].get(q) == truth[q]) for q in truth if q in by_rep[rep]]
            per_rep[str(rep)] = round(100 * sum(ok) / len(ok), 2) if ok else None
        pooled = {}
        for q in truth:
            votes = Counter(by_rep[rep].get(q) for rep in rep_list if q in by_rep[rep])
            pooled[q] = votes.most_common(1)[0][0] if votes else None
        ok = [int(pooled[q] == truth[q]) for q in truth]
        pooled_accuracy = sum(ok) / len(ok)
        values = [v for v in per_rep.values() if v is not None]
        accuracy[cond] = sum(values) / (100 * len(values))
        score = {}
        for q in truth:
            marks = [int(by_rep[rep][q] == truth[q]) for rep in rep_list if q in by_rep[rep]]
            score[q] = sum(marks) / len(marks) if marks else 0.0
        groups = defaultdict(list)
        for q in truth:
            groups[videos[q]].append(score[q])
        per_phase = {}
        for phase in PHASES:
            idx = [q for q in truth if truth[q] == phase]
            per_phase[phase] = (round(100 * sum(score[q] for q in idx) / len(idx), 2)
                                if idx else None)
        recall = [v for v in per_phase.values() if v is not None]
        agree = 0
        for q in truth:
            seen = {by_rep[rep].get(q) for rep in rep_list if q in by_rep[rep]}
            agree += int(len(seen) == 1 and len(seen & {None}) == 0)
        ci = boot_mean(groups, reps)
        spread = max(per_rep.values()) - min(per_rep.values()) if per_rep else None
        result['conditions'][cond] = {
            'n': len(ok), 'accuracy': round(100 * accuracy[cond], 2),
            'accuracy_ci_95': [round(100 * ci[0], 2), round(100 * ci[1], 2)],
            'pooled_majority_accuracy': round(100 * pooled_accuracy, 2),
            'per_repeat_accuracy': per_rep,
            'repeat_spread_pp': round(spread, 2) if spread is not None else None,
            'repeat_agreement_pct': round(100 * agree / len(truth), 2),
            'macro_phase_recall': round(sum(recall) / len(recall), 2),
            'per_phase_recall': per_phase}

    if top1 is not None:
        for cond, by_rep in preds.items():
            groups = defaultdict(list)
            for q in truth:
                marks = [int(by_rep[rep].get(q) == truth[q]) - int(top1[q] == truth[q])
                         for rep in by_rep if q in by_rep[rep] and q in top1]
                if marks:
                    groups[videos[q]].append(sum(marks) / len(marks))
            ci = boot_mean(groups, reps)
            total = sum(sum(g) for g in groups.values())
            count = sum(len(g) for g in groups.values())
            result['paired_vs_top1'][cond] = {
                'delta_pp': round(100 * total / count, 2) if count else None,
                'ci_95_pp': [round(100 * ci[0], 2), round(100 * ci[1], 2)],
                'repeats_paired': sorted(by_rep)}

    if 'full' in preds:
        for cond in sorted(preds):
            if cond == 'full':
                continue
            common = sorted(set(preds['full']) & set(preds[cond]))
            if not common:
                continue
            groups = defaultdict(list)
            wins = losses = 0
            for q in truth:
                diffs = []
                for rep in common:
                    a = preds['full'][rep].get(q)
                    b = preds[cond][rep].get(q)
                    if a is None or b is None:
                        continue
                    diffs.append(int(a == truth[q]) - int(b == truth[q]))
                if not diffs:
                    continue
                groups[videos[q]].append(sum(diffs) / len(diffs))
                wins += sum(1 for x in diffs if x > 0)
                losses += sum(1 for x in diffs if x < 0)
            ci = boot_mean(groups, reps)
            total = sum(sum(g) for g in groups.values())
            count = sum(len(g) for g in groups.values())
            result['paired_vs_full'][cond] = {
                'delta_pp': round(100 * total / count, 2) if count else None,
                'ci_95_pp': [round(100 * ci[0], 2), round(100 * ci[1], 2)],
                'full_wins': wins, 'full_losses': losses,
                'repeats_paired': common}

        if 'query_only' in result['paired_vs_full']:
            p = result['paired_vs_full']['query_only']
            result['gates']['G1_evidence_adds_information'] = {
                'definition': 'full - query_only > 0 and CI lower bound > 0',
                'delta_pp': p['delta_pp'], 'ci_95_pp': p['ci_95_pp'],
                'pass': p['delta_pp'] > 0 and p['ci_95_pp'][0] > 0}
        if 'image_only' in result['paired_vs_full']:
            p = result['paired_vs_full']['image_only']
            result['gates']['G2_full_equivalent_to_image_only'] = {
                'definition': '|full - image_only| < margin and CI inside the margin',
                'delta_pp': p['delta_pp'], 'ci_95_pp': p['ci_95_pp'],
                'margin_pp': margin_pp,
                'pass': (abs(p['delta_pp']) < margin_pp
                         and p['ci_95_pp'][0] > -margin_pp
                         and p['ci_95_pp'][1] < margin_pp)}
    return result


def score(args):
    manifest_path = OUT / 'ablation_manifest.json'
    if not manifest_path.exists():
        raise SystemExit('no manifest; run --dry-run first so the population is frozen')
    manifest = json.loads(manifest_path.read_text())
    keep = set(manifest['queries'])
    rows = [r for r in load_queries() if r['query_id'] in keep]
    truth = {r['query_id']: r['expected_phase'] for r in rows}
    videos = {q: q.split('|')[0] for q in truth}
    root = OUT / 'responses' / manifest['protocol'][:12]
    preds = defaultdict(lambda: defaultdict(dict))
    for path in sorted(root.glob('*/*/batch*.json')):
        rec = json.loads(path.read_text())
        for q, phase in zip(rec['queries'], rec['phases']):
            preds[rec['condition']][rec['repeat']][q] = phase
    if not preds:
        raise SystemExit('no cached responses under ' + str(root))
    top1 = {r['query_id']: r['top5'][0]['phase'] for r in rows}
    result = evaluate(preds, truth, videos, manifest['equivalence_margin_pp'], args.reps, top1)
    result['protocol'] = manifest['protocol']
    result['manifest'] = {k: manifest[k] for k in ('model', 'reviewer_cli', 'decoding', 'effort', 'batch', 'repeats',
                                                  'n_queries', 'coverage', 'frames_dir',
                                                  'frame_convention_offset_s')}
    top_groups = defaultdict(list)
    for q in truth:
        top_groups[videos[q]].append(int(top1[q] == truth[q]))
    top_ci = boot_mean(top_groups, args.reps)
    phase_recall = [100 * sum(top1[q] == truth[q] for q in truth if truth[q] == phase)
                    / sum(truth[q] == phase for q in truth) for phase in PHASES
                    if any(truth[q] == phase for q in truth)]
    result['top1_retrieval'] = {
        'accuracy': round(100 * sum(top1[q] == truth[q] for q in truth) / len(truth), 2),
        'accuracy_ci_95': [round(100 * top_ci[0], 2), round(100 * top_ci[1], 2)],
        'macro_phase_recall': round(sum(phase_recall) / len(phase_recall), 2)}
    (OUT / 'scores.json').write_text(json.dumps(result, indent=2) + chr(10))
    cols = ['query_id', 'video', 'expected_phase'] + list(CONDITIONS)
    lines = [','.join(cols)]
    for q in sorted(truth):
        cells = [q, videos[q], truth[q]]
        for cond in CONDITIONS:
            phase = None
            for rep in sorted(preds.get(cond, {})):
                phase = preds[cond][rep].get(q)
            cells.append((phase or 'missing') + ('*' if phase == truth[q] else ''))
        lines.append(','.join(cells))
    (OUT / 'per_query.csv').write_text(chr(10).join(lines) + chr(10))
    (OUT / 'REPORT.md').write_text(report(result, manifest))
    if args.latex:
        Path(args.latex).write_text(latex_table(result, manifest))
        print('wrote ' + args.latex)
    print(json.dumps(result['gates'], indent=2))
    return result


COND_LABELS = {'query_only': 'Query only',
               'image_only': 'Query + reference images',
               'labels_only': 'Query + reference labels',
               'full': 'Query + images + labels'}

LATEX_TEMPLATE = r'''\begin{table}[t]
\caption{Matched review ablation on %N% phase-stratified Cholec80 query centers across the 40 held-out operations. Percentages; intervals are 95\% video-cluster bootstrap. The frozen selected-DINOv3 top-five references are identical across conditions.}
\label{tab:review_ablation}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrr}\toprule
Condition & Top-1 & 95\% CI & Macro recall\\\midrule
%ROWS%
\bottomrule
\end{tabular}
\end{table}
'''


def latex_table(result, manifest):
    rows = []
    base = result.get('top1_retrieval')
    if base:
        ci = base['accuracy_ci_95']
        rows.append('DINOv3 retrieved top-1 & %.1f & %.1f--%.1f & %.1f' % (
            base['accuracy'], ci[0], ci[1], base['macro_phase_recall']) + chr(92) * 2)
    for cond in CONDITIONS:
        c = result['conditions'].get(cond)
        if not c:
            continue
        ci = c['accuracy_ci_95']
        rows.append(COND_LABELS[cond] + ' & %.1f & %.1f--%.1f & %.1f' % (
            c['accuracy'], ci[0], ci[1], c['macro_phase_recall']) + chr(92) * 2)
    gates = result['gates']
    verdict = []
    for name in ('G1_evidence_adds_information', 'G2_full_equivalent_to_image_only'):
        g = gates.get(name)
        if g:
            verdict.append(name.split('_')[0] + (' pass' if g['pass'] else ' fail'))
    rows.append('%' + ' | '.join(verdict) + '; protocol ' + result['protocol'][:12])
    return LATEX_TEMPLATE.replace('%ROWS%', chr(10).join(rows)).replace('%N%', str(manifest['n_queries']))

def report(result, manifest):
    out = ['# Review ablation -- four-condition result', '',
           'Protocol `' + result['protocol'][:12] + '`, model `' + manifest['model'] + '` via `'
           + manifest['reviewer_cli'] + '`, decoding ' + json.dumps(manifest['decoding'])
           + ', batch ' + str(manifest['batch']) + ', repeats '
           + str(manifest['repeats']) + '.', '',
           'Coverage: ' + str(manifest['coverage']['included']) + '/'
           + str(manifest['coverage']['population']) + ' queries; missing stills '
           + str(manifest['coverage']['missing_query_stills']) + ' query, '
           + str(manifest['coverage']['missing_reference_stills']) + ' reference; frame convention offset '
           + str(manifest['frame_convention_offset_s']) + ' s.',
           'Top-1 baseline: ' + str(result['top1_retrieval']['accuracy']) + '% (95% video-bootstrap CI '
           + str(result['top1_retrieval']['accuracy_ci_95'][0]) + '--'
           + str(result['top1_retrieval']['accuracy_ci_95'][1]) + '%).', '',
           '## Conditions', '',
           '| condition | accuracy | 95% CI | macro recall | repeat spread | agreement |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for cond in CONDITIONS:
        c = result['conditions'].get(cond)
        if not c:
            continue
        out.append('| ' + cond + ' | ' + str(c['accuracy']) + '% | ' + str(c['accuracy_ci_95'][0])
                   + '-' + str(c['accuracy_ci_95'][1]) + '% | ' + str(c['macro_phase_recall'])
                   + '% | ' + str(c['repeat_spread_pp']) + ' pp | ' + str(c['repeat_agreement_pct']) + '% |')
    out += ['', '## Paired differences against top-1 retrieval', '',
            '| comparison | delta | 95% CI |', '| --- | ---: | ---: |']
    for cond, p in result['paired_vs_top1'].items():
        out.append('| ' + cond + ' - top-1 | ' + str(p['delta_pp']) + ' pp | '
                   + str(p['ci_95_pp'][0]) + ' to ' + str(p['ci_95_pp'][1]) + ' pp |')
    out += ['', '## Paired differences against full', '',
            '| comparison | delta | 95% CI | full wins | full losses |',
            '| --- | ---: | ---: | ---: | ---: |']
    for cond, p in result['paired_vs_full'].items():
        out.append('| full - ' + cond + ' | ' + str(p['delta_pp']) + ' pp | ' + str(p['ci_95_pp'][0])
                   + ' to ' + str(p['ci_95_pp'][1]) + ' pp | ' + str(p['full_wins']) + ' | '
                   + str(p['full_losses']) + ' |')
    out += ['', '## Preregistered gates', '']
    for name, gate in result['gates'].items():
        verdict = 'not scored' if gate['pass'] is None else ('PASS' if gate['pass'] else 'FAIL')
        out.append('- **' + name + '**: ' + verdict + ' -- ' + gate['definition']
                   + ' (delta ' + str(gate['delta_pp']) + ' pp, CI ' + str(gate['ci_95_pp'][0])
                   + ' to ' + str(gate['ci_95_pp'][1]) + ' pp).')
    out += ['', '## Reading', '',
            'G1 asks whether retrieved evidence adds anything over the query frame alone.',
            'G2 tests whether full and image-only are equivalent within the preregistered',
            '2-point margin. A failure means the conditions differ; the paired estimates show',
            'whether adding reference labels improves performance. The labels-only and image-only',
            'conditions isolate each evidence type, while full combines both. Repeat spread',
            'and agreement bound reviewer nondeterminism and are reported next to accuracy.',
            '']
    return chr(10).join(out)


def self_test():
    videos = {'VID' + str(n) + '|x': 'VID' + str(n) for n in range(41, 81)}
    truth = {}
    for v in sorted(set(videos.values())):
        for j in range(38):
            truth[v + '|' + str(j * 64 + 32)] = PHASES[j % 7]
    qs = sorted(truth)
    vids = {q: q.split('|')[0] for q in qs}

    def make(k, reps=REPEATS):
        preds = {}
        for rep in reps:
            preds[rep] = {}
            for q in qs:
                rank = qs.index(q) % 38
                wrong = PHASES[(PHASES.index(truth[q]) + 1) % 7]
                preds[rep][q] = truth[q] if rank < k else wrong
        return preds

    baseline = evaluate({'full': make(32), 'query_only': make(20),
                         'image_only': make(32), 'labels_only': make(28)},
                        truth, vids, margin_pp=2.0, reps=2000)
    assert baseline['gates']['G1_evidence_adds_information']['pass']
    assert baseline['gates']['G2_full_equivalent_to_image_only']['pass']
    negative = evaluate({'full': make(32), 'image_only': make(26),
                         'query_only': make(20), 'labels_only': make(28)},
                        truth, vids, margin_pp=2.0, reps=2000)
    assert not negative['gates']['G2_full_equivalent_to_image_only']['pass']
    assert abs(baseline['conditions']['full']['accuracy'] - 84.21) < 0.1
    assert baseline['conditions']['full']['repeat_agreement_pct'] == 100.0
    rows = sample_rows(load_queries(), 200, 7)
    batches = chunk(rows, 25)
    assert sum(len(b) for b in batches) == len(rows)
    assert len({r['query_id'] for r in rows}) == len(rows)
    prompt, images = build_call('image_only', rows[:3], DEFAULT_FRAMES)
    assert len(images) == 3 * 6 and 'withheld' in prompt
    prompt, images = build_call('labels_only', rows[:3], DEFAULT_FRAMES)
    assert len(images) == 3 and 'query frame = attachment' in prompt and 'reference phases =' in prompt
    print('self-test passed: staging, gates, bootstrap, repeat agreement')


def emit_stills(args):
    rows = load_queries()
    queries, refs = required_stills(rows)
    phases = {r['query_id']: r['expected_phase'] for r in rows}
    payload = {'convention': 'source_frame_number == second (retrieval convention)',
               'note': ('stage at frame == second and pass --frames <dir>; if the 1-fps dump is '
                        '1-based (file n = second n-1), stage n = second+1 instead and record which '
                        'convention was used'),
               'queries': [{'id': q, 'video': q.split('|')[0], 'second': int(q.split('|')[1]),
                            'source_frame_number': int(q.split('|')[1]),
                            'phase': phases[q]} for q in queries],
               'references': [{'id': r, 'video': r.split('|')[0],
                               'second': int(r.split('|')[1]),
                               'source_frame_number': int(r.split('|')[1])} for r in refs]}
    target = Path(args.emit_stills_request)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + chr(10))
    print(str(len(queries)) + ' query and ' + str(len(refs)) + ' reference stills -> ' + str(target))


def main():
    global OUT, PREDICTIONS_FILE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sample', type=int, default=0, help='stratified sample size (0 = all 1,515)')
    ap.add_argument('--seed', type=int, default=20261128)
    ap.add_argument('--batch', type=int, default=20, help='queries per reviewer call (max 120 images)')
    ap.add_argument('--frames', default=str(DEFAULT_FRAMES))
    ap.add_argument('--predictions', default=str(PREDICTIONS_FILE),
                    help='retrieval predictions.jsonl used to freeze query IDs and top-5 references')
    ap.add_argument('--out', default=str(OUT), help='protocol and result artifact directory')
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--reps', type=int, default=BOOT_REPS)
    ap.add_argument('--limit-calls', type=int, default=0)
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--score', action='store_true')
    ap.add_argument('--latex', metavar='PATH', help='also write a booktabs table for the paper')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--emit-stills-request', metavar='PATH')
    args = ap.parse_args()

    OUT = Path(args.out)
    PREDICTIONS_FILE = Path(args.predictions)

    if args.self_test:
        return self_test()
    if args.emit_stills_request:
        return emit_stills(args)
    if args.score:
        return score(args)
    if args.run:
        return run(args)
    rows, frames, proto, excluded, missing_q, missing_r = prepare(args, strict=False)
    manifest = write_manifest(rows, frames, proto, excluded, missing_q, missing_r, args)
    batches = (len(rows) + args.batch - 1) // args.batch
    print('protocol ' + proto[:12] + ' | queries ' + str(len(rows)) + '/' + str(manifest['coverage']['population'])
          + ' | batches per condition-run ' + str(batches)
          + ' | calls ' + str(manifest['calls']) + ' (' + str(len(CONDITIONS))
          + ' conditions x ' + str(len(REPEATS)) + ' repeats x ' + str(batches) + ' batches)')
    if excluded:
        print('coverage: ' + str(len(excluded)) + ' queries excluded for missing stills; '
              + str(len(missing_q)) + ' query / ' + str(len(missing_r)) + ' reference stills missing')
    print('frames ' + str(frames) + ' (convention offset ' + str(frame_convention(frames)) + ' s)')
    if args.batch * 6 > 120:
        print('note: image conditions send up to ' + str(args.batch * 6)
              + ' attachments per call; lower --batch before the live run if the reviewer rejects that')


if __name__ == '__main__':
    main()
