#!/usr/bin/env python3
"""Run the frozen BSW candidate against the completed 5L r=0.5 hard arm."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HARD = 'FCNv2_C_base'
BSW = 'FCNv2_C_bsw_b045'
PARAMS = 16532562
BSW_ONLY = {'tri_bce_mode': 'bsw', 'tri_bce_alpha': 1.0,
            'tri_bce_beta': 0.45, 'tri_bce_bsw_relative': True}
CONFIG_ID = ('Criteo_x4_10_h5', 2025)


def resolved_pair(path):
    import yaml

    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    hard = config[HARD]
    candidate = dict(config[BSW])
    # The scan injects these operational fields into the hard block.
    for key in ('seed', 'epochs', 'dataset_id', 'model_root'):
        candidate[key] = hard[key]
    if hard['tri_bce_mode'] != 'hard' or candidate != dict(hard, **BSW_ONLY):
        raise ValueError('Resolved arm configuration differs beyond fixed BSW settings')
    if (hard['dataset_id'], hard['seed']) != CONFIG_ID or hard['model'] != 'FCNv2Soft' or hard['lca_compress_ratio'] != 0.5:
        raise ValueError('Hard arm is not the intended 5L r=0.5 baseline')
    return config['Base'], candidate


def load_result(path, expid):
    d = json.loads(path.read_text(encoding='utf-8'))
    identity = (d['expid'], d['dataset_id'], d['seed'], d['model_identity'], d['n_params'])
    expected = (expid, *CONFIG_ID, 'src.fcn_v2_soft.FCNv2Soft', PARAMS)
    if identity != expected or (d['exp_num_layers'], d['lin_num_layers']) != (4, 1):
        raise ValueError(f'Unexpected result identity in {path}: {identity}')
    for split in ('valid', 'test'):
        if not all(math.isfinite(d[split][m]) for m in ('AUC', 'logloss')):
            raise ValueError(f'Missing/non-finite metrics: {path} {split}')
    return d


def main():
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workdir', type=Path, required=True)
    args = ap.parse_args()
    root = args.workdir.resolve()
    repo = root / 'code' / 'FCN_repo'
    hard = root / 'runs' / 'lca_5L' / 'r05'
    base, candidate = resolved_pair(hard / 'config' / 'model_config.yaml')
    status = json.loads((hard / 'result.json').read_text(encoding='utf-8'))
    if status.get('rc') != 0 or status.get('n_params_ok') is not True:
        raise ValueError('Hard arm did not complete and pass its parameter gate')
    hard_result = load_result(hard / 'result_fixed.json', HARD)
    parent = root / 'runs' / 'e3'
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.prepare_', dir=parent) as staging:
        # Only allocate a new run directory after all hard-arm checks pass.
        here = Path(staging)
        import shutil
        shutil.copyfile(hard / 'config' / 'dataset_config.yaml', here / 'dataset_config.yaml')
        out = parent / 'bsw_b045_seed2025'
        candidate['model_root'] = str(out / 'checkpoints') + '/'
        (here / 'model_config.yaml').write_text(yaml.safe_dump({'Base': base, BSW: candidate}), encoding='utf-8')
        out.mkdir(exist_ok=False)
        shutil.copytree(here, out / 'config')
    result = out / 'result_fixed.json'
    cmd = [sys.executable, '-X', 'utf8', str(root / 'tools' / 'run_expid_fixed.py'),
           '--config', str(out / 'config'), '--expid', BSW, '--gpu', '0', '--repo', str(repo),
           '--result-json', str(result), '--expected-params', str(PARAMS), '--expect-bsw-b045']
    with (out / 'train.log').open('w', encoding='utf-8') as log:
        subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
    bsw = load_result(result, BSW)
    pair = {'seed': CONFIG_ID[1], 'hard_result': (hard / 'result_fixed.json').relative_to(root).as_posix(),
            'bsw_result': result.relative_to(root).as_posix(),
            'delta_bsw_minus_hard': {s: {m: bsw[s][m]-hard_result[s][m] for m in ('AUC', 'logloss')}
                                     for s in ('valid', 'test')}}
    (out / 'pair_result.json').write_text(json.dumps(pair, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(pair), flush=True)


if __name__ == '__main__':
    main()
