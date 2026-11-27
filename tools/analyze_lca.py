#!/usr/bin/env python3
"""Build within-group, single-seed LCA trade-off tables from completed runs."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import median

from run_lca_scan import EXPECT, GROUPS

RATIOS = ('0.25', '0.5', '0.75', '1.0')
MIB = 1024 ** 2
EVENT = re.compile(
    r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) P(\d+) INFO .*?'
    r'(?:Epoch=(\d+) (start|end)|Train loss:)'
)
BATCH = re.compile(r'\|\s*(\d+)/(\d+)\s*\[')


def training_rates(text):
    """Per-round batches/s up to Train loss, excluding the first and unclosed rounds."""
    proc = prior = loss = None
    batches = None
    rates = []
    for line in text.splitlines():
        event = EVENT.search(line)
        if not event:
            continue
        stamp, pid, epoch, kind = event.groups()
        at = datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f')
        if kind == 'start' and epoch == '1':
            proc, prior, loss, batches = pid, None, None, None
            rates.clear()
        elif pid == proc and kind is None:
            loss = at
            batches = None
        elif pid == proc and kind == 'end':
            # FuxiCTR's final training-bar count is printed just before Epoch end.
            batch = BATCH.search(line[:event.start()])
            if batch and batch[1] == batch[2]:
                batches = int(batch[2])
            if int(epoch) > 1 and batches and prior and loss and prior < loss <= at:
                rates.append(batches / (loss - prior).total_seconds())
            prior, loss, batches = at, None, None
    return rates


def load_row(root, group, ratio):
    run = Path('runs') / f'lca_{group}' / ('r' + ratio.replace('.', ''))
    row = {'r': ratio, 'run': run.as_posix(), 'status': '待补：尚无完整结果'}
    path = root / run / 'result.json'
    if not path.is_file():
        return row
    try:
        info = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return dict(row, status='待补：结果文件尚不可读')
    expected = EXPECT[group][ratio]
    if (info.get('group'), info.get('ratio'), info.get('expid')) != (
        group, float(ratio), GROUPS[group]['ratios'][ratio]
    ):
        return dict(row, status='不纳入：结果身份不符')
    if info.get('rc') != 0 or info.get('n_params') != expected or info.get('n_params_ok') is not True:
        return dict(row, status='不纳入：运行失败或参数未过闸门')
    if type(info.get('seed')) is not int or not all(
        isinstance(info.get(k), (int, float)) and math.isfinite(info[k])
        for k in ('valid_auc', 'test_auc', 'valid_logloss', 'test_logloss')
    ):
        return dict(row, status='待补：种子或最终评估不完整')
    log = root / run / 'train.log'
    text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
    # Reject a stale result.json left beside a fresh or interrupted train.log.
    if re.findall(r'^PARAMS (\d+)\s*$', text, re.M) != [str(expected)]:
        return dict(row, status='待补：最终日志缺失或参数未对齐')
    for label, split in (('VALID', 'valid'), ('TEST', 'test')):
        records = re.findall(rf'^{label} +(\{{[^\r\n]+\}})\s*$', text, re.M)
        try:
            logged = json.loads(records[0]) if len(records) == 1 else {}
            matches = all(logged.get(m) == info[f'{split}_{m.lower()}'] for m in ('AUC', 'logloss'))
        except (ValueError, AttributeError):
            matches = False
        if not matches:
            return dict(row, status='待补：最终评估与日志未对齐')
    row.update({k: info[k] for k in ('seed', 'n_params', 'valid_auc', 'test_auc', 'valid_logloss', 'test_logloss')})
    mem = info.get('fit_memory') or {}
    logged_mem = re.findall(r'^FIT_MEMORY (\{[^\r\n]+\})\s*$', text, re.M)
    a, b = mem.get('peak_allocated_bytes'), mem.get('peak_reserved_bytes')
    if (mem.get('scope') == 'fit_including_inline_validation' and type(a) is int
            and type(b) is int and 0 < a <= b and len(logged_mem) == 1):
        try:
            if json.loads(logged_mem[0]) == mem:
                row.update(allocated=a, reserved=b)
        except ValueError:
            pass
    rates = training_rates(text)
    if rates:
        row.update(rate=median(rates), n_rates=len(rates))
    missing = [label for key, label in [('allocated', '显存'), ('rate', '吞吐')] if key not in row]
    row['status'] = '待补：' + '、'.join(missing) if missing else '已齐'
    return row


def matched_configs(root, group, rows):
    """Check the snapshots used by the runner, not the current config template."""
    import yaml

    signatures = []
    for row in rows:
        directory = root / row['run'] / 'config'
        try:
            models = yaml.safe_load((directory / 'model_config.yaml').read_text(encoding='utf-8'))
            datasets = yaml.safe_load((directory / 'dataset_config.yaml').read_text(encoding='utf-8'))
            config = dict(models['Base'], **models[GROUPS[group]['ratios'][row['r']]])
            if (config['lca_compress_ratio'], config['seed'], config['model'], config['tri_bce_mode']) != (
                float(row['r']), row['seed'], 'FCNv2Soft', 'hard'
            ):
                return False
            config.pop('lca_compress_ratio')
            config.pop('model_root', None)  # separate checkpoints are intentional
            signatures.append((config, datasets[config['dataset_id']]))
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            return False
    return bool(signatures) and all(s == signatures[0] for s in signatures)


def frontier(rows):
    def key(x):
        return x['n_params'], -x['valid_auc'], x['allocated'], -x['rate']

    def dominates(a, b):
        ka, kb = key(a), key(b)
        return ka != kb and all(i <= j for i, j in zip(ka, kb))

    return [x for x in rows if not any(dominates(y, x) for y in rows)]


def build_report(root):
    lines = [
        '# LCA 压缩率四维对比', '',
        '同组比较：总参数和峰值实际分配显存越低越好，验证 AUC 和训练吞吐越高越好。',
        '显存覆盖训练和轮内验证（不含最终评估）；另列 PyTorch 预留峰值，不作为第五个维度。',
        '吞吐为去首轮后的完整轮次中位数：训练批数 ÷ 上轮结束至本轮训练损失打印的用时。',
        '前沿仅描述本次实测，不代表精度等效、跨种子优势或作者的选型动机。', '',
    ]
    for group in ('5L', '9L'):
        rows = [load_row(root, group, r) for r in RATIOS]
        lines.extend([
            f'## {group}', '',
            '| r | 种子 | 总参数 | 验证 AUC / LogLoss | 测试 AUC / LogLoss | 分配 / 预留峰值 (MiB) | 训练批/秒（纳入轮数） | 状态 |',
            '|---|---|---|---|---|---|---|---|',
        ])
        for x in rows:
            metrics = [f'{x[f"{s}_auc"]:.6f} / {x[f"{s}_logloss"]:.6f}' if f'{s}_auc' in x else '—' for s in ('valid', 'test')]
            mem = f'{x["allocated"]/MIB:.2f} / {x["reserved"]/MIB:.2f}' if 'allocated' in x else '—'
            rate = f'{x["rate"]:.2f}（{x["n_rates"]}）' if 'rate' in x else '—'
            lines.append(f'| {x["r"]} | {x.get("seed", "—")} | {x.get("n_params", "—")} | {metrics[0]} | {metrics[1]} | {mem} | {rate} | {x["status"]} |')
        lines.append('')
        for x in rows:
            if 'n_params' in x:
                lines.append(f'- r={x["r"]} 来源：`{x["run"]}/result.json`、`{x["run"]}/train.log`。')
        low, ref = rows[:2]
        if all(x['status'] == '已齐' for x in (low, ref)) and matched_configs(root, group, (low, ref)):
            lines.extend([
                '', 'r=0.25 相对 r=0.50（同组、同种子，以下均为 0.25 减 0.50）：',
                f'- 总参数变化 {(low["n_params"]/ref["n_params"]-1):+.2%}；'
                f'分配峰值差 {(low["allocated"]-ref["allocated"])/MIB:+.2f} MiB；'
                f'训练吞吐差 {low["rate"]-ref["rate"]:+.2f} 批/秒。',
                f'- 验证 AUC / LogLoss 差 {low["valid_auc"]-ref["valid_auc"]:+.6f} / {low["valid_logloss"]-ref["valid_logloss"]:+.6f}；'
                f'测试 AUC / LogLoss 差 {low["test_auc"]-ref["test_auc"]:+.6f} / {low["test_logloss"]-ref["test_logloss"]:+.6f}。',
            ])
        if all(x['status'] == '已齐' for x in rows) and matched_configs(root, group, rows):
            lines.extend(['', '四维非支配档位：' + '、'.join(x['r'] for x in frontier(rows)) + '。'])
        elif all(x['status'] == '已齐' for x in rows):
            lines.extend(['', '不计算四维前沿：同组运行的配置缺失或不匹配。'])
        else:
            lines.extend(['', '待补：四档指标齐备后检查同组运行配置，再计算四维前沿。'])
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True, type=Path)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    text = build_report(args.workdir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
