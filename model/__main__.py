"""Train or evaluate the full GDSCv2 BreastOmicsDR model."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .common import write_json
from .data import bundle, read_json
from .features import DrugStore
from .training import evaluate_checkpoint, run_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--dataset-dir', type=Path, default=Path('datasets/gdscv2'))
    parser.add_argument('--mode', nargs='+', choices=('LCO', 'LPO', 'LDO'), default=['LCO'])
    parser.add_argument('--task', nargs='+', choices=('regression', 'binary_pic50'), default=['regression'])
    parser.add_argument('--fold', nargs='+', type=int, choices=range(5), default=[0])
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    torch.set_num_threads(2)
    if torch.device(args.device).type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    store = DrugStore(args.dataset_dir)
    if args.action == 'evaluate':
        if args.checkpoint is None:
            parser.error('evaluate requires --checkpoint')
        folder = args.checkpoint.parent if args.checkpoint.name == 'checkpoint.pt' else args.checkpoint
        print(json.dumps(evaluate_checkpoint(folder, store, args.dataset_dir, args.device), indent=2))
        return
    if any(len(items) != len(set(items)) for items in (args.mode, args.task, args.fold)):
        parser.error('Mode, task and fold selections must be unique')
    config = read_json(Path(__file__).with_name('config.json'))
    seed = config['seeds'][0]
    results = []
    for mode in args.mode:
        for fold in args.fold:
            if args.action == 'audit':
                data = bundle('ic50', 'coderdata', config, mode, seed, fold, args.dataset_dir)
                store.aligned(data, 'molformer')
                print(json.dumps({'mode': mode, 'fold': fold, 'split': data['audit']}, ensure_ascii=False))
                continue
            for task in args.task:
                job = dict(endpoint='ic50', route='coderdata', mode=mode, seed=seed, fold=fold,
                           task=task, representation='molformer', dataset='GDSCv2')
                results.append(run_job(job, config, store, args.output, args.dataset_dir, args.device,
                                       smoke=args.action == 'smoke'))
    if results:
        write_json(args.output / 'summary.json', results)
        pd.DataFrame([{**{k: row[k] for k in ('dataset', 'mode', 'seed', 'fold', 'task', 'smoke')},
                       **row['metrics']} for row in results]).to_csv(args.output / 'test_metrics.csv', index=False)


if __name__ == '__main__':
    main()
