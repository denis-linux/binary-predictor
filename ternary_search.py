#!/usr/bin/env python3
"""Historical ternary random-seed experiment; no live betting or money handling."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

MODES = ('ternary_skip_event', 'ternary_drop_zero', 'binary_control')
VERSION = 1
BASE = Path(__file__).resolve().parent


def load_bits(path):
    s = ''.join(path.read_text().split())
    if len(s) < 40 or set(s) - {'0', '1'}:
        raise ValueError('Expected a whitespace-separated or contiguous 0/1 sequence with at least 40 bits')
    return np.frombuffer(s.encode('ascii'), dtype=np.uint8) - 48, hashlib.sha256(s.encode('ascii')).hexdigest()


def predictions(seed, n):
    # Raw symbols 0,1,2 encode -1,0,+1. Rejection preserves a binary stream.
    # Fixed multiples of 4096 make train/long-stream prefixes reproducible.
    rng = np.random.Generator(np.random.PCG64(seed))
    raw = rng.integers(0, 3, size=((2*n + 4095)//4096)*4096, dtype=np.uint8)
    selected = raw[raw != 1]
    while selected.size < n:
        selected = np.concatenate((selected, (chunk := rng.integers(0, 3, size=4096, dtype=np.uint8))[chunk != 1]))
    skip = raw[:n].astype(np.int8) - 1
    # Predictions: -1 is abstention, 0 is No, 1 is Yes.
    skip = np.where(skip == 0, -1, (skip == 1).astype(np.int8))
    compressed = (selected[:n] == 2).astype(np.int8)
    binary = np.random.Generator(np.random.PCG64(seed)).integers(0, 2, size=((n+4095)//4096)*4096, dtype=np.uint8)[:n]
    return skip, compressed, binary


def counts(pred, actual):
    mask = pred != -1
    return int(np.count_nonzero((pred == actual) & mask)), int(np.count_nonzero(mask))


def details(pred, actual, majority):
    hits, total = counts(pred, actual)
    mask = pred != -1
    p = hits/total if total else None
    if total:
        z = 1.959963984540054
        denom = 1 + z*z/total
        center = (p+z*z/(2*total))/denom
        radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
        ci = [100*(center-radius), 100*(center+radius)]
    else:
        ci = None
    return {'events': len(actual), 'predictions': total, 'skipped': len(actual)-total,
            'correct': hits, 'accuracy_pct': None if p is None else 100*p,
            'coverage_pct': 100*total/len(actual), 'baseline_same_events_pct': None if not total else 100*float(np.mean(actual[mask] == majority)),
            'baseline_all_events_pct': 100*float(np.mean(actual == majority)), 'wilson_95_pct': ci}


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', nargs='?', default=BASE/'nba_results_01.txt', type=Path)
    p.add_argument('--seeds', type=int, default=100_000, help='fixed number of candidates; evaluate once after completion')
    p.add_argument('--forever', action='store_true', help='continue search on training data only, until Ctrl+C')
    p.add_argument('--walk-forward', action='store_true', help='refit on each quarter, then test on the next quarter')
    p.add_argument('--state', type=Path, default=BASE/'ternary_search_state.json')
    p.add_argument('--report', type=Path, default=BASE/'ternary_search_report.json')
    p.add_argument('--checkpoint', type=int, default=1000)
    a = p.parse_args()
    if a.seeds < 1 or a.checkpoint < 1:
        p.error('seeds and checkpoint must be positive')
    bits, digest = load_bits(a.input)
    if a.walk_forward and a.forever:
        p.error('Walk-forward needs a fixed seed budget per quarter.')
    bounds = [len(bits)*i//4 for i in range(5)]
    if a.walk_forward:
        base_state, base_report = a.state, a.report
        results = []
        for i in range(3):
            a.state = base_state.with_name(f'{base_state.stem}.q{i+1}{base_state.suffix}')
            a.report = base_report.with_name(f'{base_report.stem}.q{i+1}{base_report.suffix}')
            result = run(a, bits[bounds[i]:bounds[i+2]], digest, bounds[i+1]-bounds[i], i+1)
            if result is None:
                return
            results.append(result)
        aggregate = {}
        for mode in MODES:
            rows = [r['modes'][mode]['test'] for r in results]
            total = sum(r['predictions'] for r in rows)
            events = sum(r['events'] for r in rows)
            aggregate[mode] = {'events': events, 'predictions': total, 'correct': sum(r['correct'] for r in rows),
                               'accuracy_pct': 100*sum(r['correct'] for r in rows)/total,
                               'coverage_pct': 100*total/events,
                               'baseline_same_events_pct': sum(r['baseline_same_events_pct']*r['predictions'] for r in rows)/total}
        combined = {'protocol': 'reset PRNG at each quarter; fit quarter i only, score quarter i+1; fixed budget per refit',
                    'input_sha256': digest, 'quarter_boundaries': bounds, 'seeds_per_fit': a.seeds,
                    'aggregate': aggregate, 'stages': results,
                    'note': 'Historical walk-forward replay, not fresh prospective evidence.'}
        out = base_report.with_name(f'{base_report.stem}.walk{base_report.suffix}')
        write_json(out, combined)
        print(json.dumps(combined, indent=2, ensure_ascii=False))
    else:
        run(a, bits, digest, bounds[1])


def run(a, bits, digest, n, quarter=None):
    train = bits[:n]
    majority = int(np.mean(train) >= .5)
    meta = {'version': VERSION, 'input_sha256': digest, 'input_events': len(bits), 'train_events': n,
            'numpy_version': np.__version__, 'minimum_skip_coverage': .60, 'train_majority': majority}
    if quarter is not None:
        meta['fit_quarter'] = quarter
    if a.state.exists():
        state = json.loads(a.state.read_text())
        if state['meta'] != meta:
            raise SystemExit('Checkpoint configuration or input differs; use a new --state path.')
    else:
        state = {'meta': meta, 'next_seed': 0, 'best': {}, 'audited_budgets': []}
    if not a.forever and state['next_seed'] > a.seeds:
        raise SystemExit('Checkpoint is beyond that fixed budget; use a new state.')
    if not a.forever and state['audited_budgets'] and a.seeds not in state['audited_budgets']:
        raise SystemExit('Holdout already evaluated; use new future data for independent confirmation. --forever still searches train only.')
    start = time.monotonic()
    try:
        while a.forever or state['next_seed'] < a.seeds:
            seed = state['next_seed']
            found = {}
            for mode, pred in zip(MODES, predictions(seed, n)):
                hits, total = counts(pred, train)
                if total < .60*n:
                    continue
                old = state['best'].get(mode)
                # Exact fractional comparison; first seed wins ties.
                if old is None or hits*old['predictions'] > old['correct']*total:
                    found[mode] = {'seed': seed, 'correct': hits, 'predictions': total, 'accuracy_pct': 100*hits/total}
            state['best'].update(found)
            state['next_seed'] = seed + 1
            if state['next_seed'] % a.checkpoint == 0:
                write_json(a.state, state)
                if state['next_seed'] % (10*a.checkpoint) == 0:
                    print(f"seeds={state['next_seed']} elapsed={time.monotonic()-start:.1f}s train_best=" + ', '.join(f"{m}:{v['accuracy_pct']:.2f}%" for m,v in state['best'].items()), flush=True)
    except KeyboardInterrupt:
        write_json(a.state, state)
        print('\nInterrupted; search checkpoint saved. No holdout evaluation.', flush=True)
        return
    write_json(a.state, state)
    report = {'meta': meta, 'searched_seeds': state['next_seed'], 'seed_range': [0, state['next_seed']-1],
              'quartile_boundaries': [len(bits)*i//4 for i in range(5)], 'modes': {},
              'note': 'Fixed-budget seed selection used the first 25% only; two ternary alignments and binary control. The historical data have been explored in previous studies; future unseen data are required for confirmation.'}
    if quarter is not None:
        report['quarter_fit'] = quarter
        report['quarter_test'] = quarter+1
        report['quartile_boundaries'] = [0, n, len(bits)]
        report['note'] = 'Training confined to one quarter; evaluated on following quarter. Historical replay.'
    for i, mode in enumerate(MODES):
        best = state['best'][mode]
        pred = predictions(best['seed'], len(bits))[i]
        # Guard against differing RNG prefixes between search and audit.
        assert counts(pred[:n], train) == (best['correct'], best['predictions'])
        bounds = report['quartile_boundaries']
        report['modes'][mode] = {'seed': best['seed'], 'train': details(pred[:n], train, majority),
                                 'test': details(pred[n:], bits[n:], majority),
                                 'quartiles': [details(pred[l:r], bits[l:r], majority) for l,r in zip(bounds,bounds[1:])]}
    if a.seeds not in state['audited_budgets']:
        state['audited_budgets'].append(a.seeds)
    write_json(a.report, report)
    write_json(a.state, state)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == '__main__':
    main()
