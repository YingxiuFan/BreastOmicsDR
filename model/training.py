"""Non-BRCA source supervised training, then BRCA fine-tuning and held-out test."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit

from .splits import source_weights

from .data import bundle, role_manifest, smoke_roles
from .targets import labels
from .metrics import metrics
from .common import code_contract, digest, row_hash, signature, write_json
from .model import BreastOmicsDR, OmicsBatch, cove_objective


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def create_model(config, representation, dimensions):
    cove = config['cove']
    if representation != "molformer":
        raise ValueError("BON uses MoLFormer")
    return BreastOmicsDR(dimensions=dimensions, hidden_dim=config['hidden_dim'], dropout=config['dropout'],
                 latent_dim=cove['latent_dim'], encoder_hidden=cove['encoder_hidden'],
                 kl_weight=cove['kl_weight'],
                 **config['flexpert'])


class BatchData:
    def __init__(self, b, store, representation, task, threshold, device):
        self.frame = b['frame']
        self.device = torch.device(device)
        self.values = torch.as_tensor(b['values'], dtype=torch.float32, device=device)
        self.gene_masks = torch.as_tensor(b['observed'], dtype=torch.bool, device=device)
        self.cancer_ids = torch.as_tensor(b['cancer_ids'], dtype=torch.long, device=device)
        base, self.drug_spec = store.aligned(b, representation)
        self.base = torch.as_tensor(base, dtype=torch.float32, device=device)
        self.cells = torch.as_tensor(self.frame.cell_index.to_numpy(dtype=np.int64), device=device)
        self.drugs = torch.as_tensor(self.frame.drug_index.to_numpy(dtype=np.int64), device=device)
        self.y = torch.as_tensor(labels(self.frame, 'coderdata', task, threshold), device=device)

    def batch(self, ix):
        return self.base[self.drugs[ix]], self.omics(self.cells[ix])

    def omics(self, cells):
        values = tuple(self.values[cells, :, i] for i in range(3))
        observed = tuple(self.gene_masks[cells, :, i] for i in range(3))
        return OmicsBatch(values, observed)


def cove_phase(model, tensors, b, config, folder, seed, smoke=False):
    """Alternate discriminator/generator updates on unique non-BRCA cells."""
    set_seed(seed)
    cfg = copy.deepcopy(config['representation_pretrain'])
    train = b['cove_train_cells']
    validation = b['cove_validation_cells']
    if smoke:
        train, validation = train[:32], validation[:32]
        cfg.update(max_epochs=1, min_epochs=1, batch_size=16)
    cove = model.cove
    discriminators = cove.discriminator_parameters()
    discriminator_ids = {id(p) for p in discriminators}
    generator = [p for p in cove.parameters() if id(p) not in discriminator_ids]
    generator_optimizer = torch.optim.AdamW(generator, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    discriminator_optimizer = torch.optim.AdamW(discriminators, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(seed)
    best, best_state, stale, best_epoch = float('inf'), None, 0, 0
    started = time.monotonic()
    with (folder / 'cove_pretrain.jsonl').open('w') as log:
        for epoch in range(cfg['max_epochs']):
            cove.train()
            training = []
            for start in range(0, len(train), cfg['batch_size']):
                if start == 0:
                    order = rng.permutation(train)
                cells = order[start:start + cfg['batch_size']]
                features = tensors.omics(cells)
                discriminator_optimizer.zero_grad(set_to_none=True)
                stats, cross, _ = cove.statistics(features)
                modal, infer = cove.adversarial_losses(stats, cross, detach=True)
                discriminator_loss = modal + infer
                discriminator_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminators, cfg['clip_grad_norm'])
                discriminator_optimizer.step()
                for p in discriminators:
                    p.requires_grad_(False)
                generator_optimizer.zero_grad(set_to_none=True)
                parts = cove.pretraining_losses(features, tensors.cancer_ids[cells])
                loss = cove_objective(parts, config['cove'])
                if not torch.isfinite(loss) or not torch.isfinite(discriminator_loss):
                    raise FloatingPointError('Nonfinite COVE pretraining loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(generator, cfg['clip_grad_norm'])
                generator_optimizer.step()
                for p in discriminators:
                    p.requires_grad_(True)
                training.append((len(cells), {**{k: float(v.detach()) for k, v in parts.items()}, 'generator': float(loss.detach())}))
            cove.eval()
            validation_scores = []
            with torch.no_grad():
                for start in range(0, len(validation), cfg['batch_size']):
                    cells = validation[start:start + cfg['batch_size']]
                    parts = cove.pretraining_losses(tensors.omics(cells), tensors.cancer_ids[cells], stochastic=False)
                    score = cove_objective(parts, config['cove'], include_adversarial=False)
                    validation_scores.append((len(cells), float(score)))
            score = sum(n * s for n, s in validation_scores) / len(validation)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite COVE validation loss')
            if score < best - cfg['min_delta']:
                best, best_epoch, stale = score, epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in cove.state_dict().items()}
            else:
                stale += 1
            entry = {'phase': 'cove_pretrain', 'epoch': epoch + 1,
                'train': {k: sum(n * values[k] for n, values in training) / len(train) for k in training[0][1]},
                'validation_loss': score, 'best_epoch': best_epoch,
                'training_cells': len(train), 'validation_cells': len(validation)}
            log.write(json.dumps(entry) + '\n'); log.flush()
            print(json.dumps(entry), flush=True)
            if epoch + 1 >= cfg['min_epochs'] and stale >= cfg['patience']:
                break
    if best_state is None:
        raise RuntimeError('No valid COVE checkpoint')
    cove.load_state_dict(best_state, strict=True)
    return {'epochs': epoch + 1, 'best_epoch': best_epoch, 'best_validation_loss': best,
        'selection_objective': 'deterministic self/cross ELBO + consistency + cancer contrastive; no adversarial term',
        'training_cells': len(train), 'validation_cells': len(validation), 'seconds': time.monotonic() - started}


@torch.inference_mode()
def predict(model, tensors, indices, batch_size):
    model.eval()
    return np.concatenate([model(*tensors.batch(indices[i:i+batch_size])).cpu().numpy()
                           for i in range(0, len(indices), batch_size)])


def task_loss(output, target, task):
    if task == 'binary_pic50':
        return F.binary_cross_entropy_with_logits(output, target, reduction='none')
    if task == 'regression':
        return (output - target).square()
    raise ValueError('Unsupported target task')


def phase(model, tensors, roles, cfg, lr, seed, task, folder, name, smoke):
    set_seed(seed)
    cfg = copy.deepcopy(cfg)
    if smoke:
        cfg.update(max_epochs=1, min_epochs=1, batch_size=min(16, cfg['batch_size']), effective_batch_size=64)
    train_ix = roles['pretrain' if name == 'pretrain' else 'train']
    validation_ix = roles['pretrain_es' if name == 'pretrain' else 'validation']
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    weights = torch.ones(len(tensors.frame), device=tensors.device)
    weights[train_ix] = torch.as_tensor(source_weights(tensors.frame.loc[train_ix, 'source']), device=tensors.device)
    val_weights = source_weights(tensors.frame.loc[validation_ix, 'source'])
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, stale = float('inf'), None, 0, 0
    start = time.monotonic()
    with (folder / (name + '.jsonl')).open('w') as stream:
        for epoch in range(cfg['max_epochs']):
            model.train()
            order = rng.permutation(train_ix)
            total_task = 0.
            for begin in range(0, len(order), cfg['effective_batch_size']):
                logical = order[begin:begin + cfg['effective_batch_size']]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(logical), cfg['batch_size']):
                    ix = logical[offset:offset + cfg['batch_size']]
                    output = model(*tensors.batch(ix))
                    supervised = (task_loss(output, tensors.y[ix], task) * weights[ix]).sum()
                    loss = supervised / len(logical)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite BON training loss')
                    loss.backward()
                    total_task += float(supervised.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip_grad_norm'])
                optimizer.step()
            prediction = predict(model, tensors, validation_ix, cfg['batch_size'])
            truth = tensors.y[validation_ix].cpu().numpy()
            errors = np.logaddexp(0., prediction) - truth * prediction if task == 'binary_pic50' else (prediction - truth) ** 2
            score = float(np.average(errors, weights=val_weights))
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite validation loss')
            if score < best - cfg['min_delta']:
                best, best_epoch, stale = score, epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            entry = {'phase': name, 'epoch': epoch + 1, 'train_task_loss': total_task / len(train_ix),
                     'validation_loss': score,
                     'best_epoch': best_epoch, 'rows_seen': len(order),
                     'query_order_sha256': row_hash(tensors.frame.loc[order, 'row_id'])}
            stream.write(json.dumps(entry) + '\n'); stream.flush()
            print(json.dumps(entry), flush=True)
            if epoch + 1 >= cfg['min_epochs'] and stale >= cfg['patience']:
                break
    if best_state is None:
        raise RuntimeError('No valid validation checkpoint')
    model.load_state_dict(best_state, strict=True)
    return {'epochs': epoch + 1, 'best_epoch': best_epoch, 'best_validation_loss': best,
            'selection_objective': 'BCE' if task == 'binary_pic50' else 'MSE',
            'seconds': time.monotonic() - start}


def run_job(job, config, store, output, data_directory, device='cpu', smoke=False):
    endpoint, route, mode, seed, fold, task, representation = (job[k] for k in
        ('endpoint', 'route', 'mode', 'seed', 'fold', 'task', 'representation'))
    if (endpoint, route) != ('ic50', 'coderdata') or task not in ('binary_pic50', 'regression'):
        raise ValueError('BON supports CoderData IC50 classification and regression only')
    folder = Path(output) / endpoint / task / representation / route / mode / f'seed_{seed}' / f'fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    b = bundle(endpoint, route, config, mode, seed, fold, data_directory)
    threshold = b['threshold'] if task == 'binary_pic50' else None
    roles = smoke_roles(b['frame'], b['roles']) if smoke else b['roles']
    tensors = BatchData(b, store, representation, task, threshold, device)
    lineage = {'data_signature': b['manifest']['signature'], 'target_contract': b['manifest']['target_contract'],
               'omics_spec': b['omics_spec'],
               'preprocessor_sha256': signature(b['preprocessor'].state()), 'split_sha256': signature(b['audit']),
               'gene_panel_sha256': b['panel_sha256'], 'drug_feature_spec': tensors.drug_spec,
               'label_threshold_sha256': signature(threshold) if threshold else None}
    contract = {'job': job, 'config': config, 'smoke': smoke, 'lineage': lineage,
                'roles': role_manifest(b['frame'], roles), 'code': code_contract()}
    complete = folder / 'COMPLETE.json'
    if complete.exists():
        previous = json.loads(complete.read_text())
        if previous['job_sha256'] != signature(contract):
            raise ValueError('Existing job contract changed; choose another output')
        for file, key in [('checkpoint.pt', 'checkpoint_sha256'), ('test_predictions.parquet', 'predictions_sha256')]:
            if digest(folder / file) != previous[key]:
                raise ValueError('Completed job file changed: ' + file)
        return previous
    if (folder / 'checkpoint.pt').exists():
        raise ValueError('Incomplete checkpoint exists; choose another output')
    write_json(folder / 'job.json', contract)
    write_json(folder / 'split_manifest.json', b['audit'])
    write_json(folder / 'preprocessor.json', b['preprocessor'].state())
    write_json(folder / 'omics_manifest.json', b['omics_spec'])
    write_json(folder / 'gene_vocabulary.json', b['genes'])
    if threshold is not None:
        write_json(folder / 'label_threshold.json', threshold)
    init_seed = (seed + fold * 1009 + 714) % (2**31)
    set_seed(init_seed)
    model = create_model(config, representation, b['dimensions']).to(device)
    cove_pretrain = cove_phase(model, tensors, b, config, folder, init_seed, smoke)
    pretrain = phase(model, tensors, roles, config['pretrain'], config['pretrain']['learning_rate'],
                     init_seed + 1, task, folder, 'pretrain', smoke)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    choices = []
    for index, lr in enumerate(config['finetune']['learning_rates']):
        model.load_state_dict(state, strict=True)
        detail = phase(model, tensors, roles, config['finetune'], lr, init_seed + 2, task, folder,
                       'finetune_' + str(index), smoke)
        choices.append((detail['best_validation_loss'], lr, detail,
                        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
    choice = min(choices, key=lambda c: c[0])
    model.load_state_dict(choice[3], strict=True)
    test_ix = roles['test']
    outputs = predict(model, tensors, test_ix, config['finetune']['batch_size'])
    target = tensors.y[test_ix].cpu().numpy()
    predictions = b['frame'].loc[test_ix].copy()
    predictions['label'] = target
    predictions['prediction'] = expit(outputs) if task == 'binary_pic50' else outputs
    if task == 'binary_pic50':
        predictions['logit'] = outputs
    checkpoint = {'state_dict': choice[3], 'config': config, 'job': job, 'contract': contract,
                  'threshold': threshold, 'preprocessor': b['preprocessor'].state(), 'full_split': b['audit'],
                  'selection': {'cove_pretrain': cove_pretrain, 'pretrain': pretrain, 'finetune': choice[2], 'learning_rate': choice[1]},
                  'test_used_for_selection': False, 'smoke': smoke}
    tmp = folder / 'checkpoint.pt.tmp'
    torch.save(checkpoint, tmp); tmp.replace(folder / 'checkpoint.pt')
    saved = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    restored = create_model(config, representation, b['dimensions']).to(device)
    restored.load_state_dict(saved['state_dict'], strict=True)
    replay = predict(restored, tensors, test_ix, config['finetune']['batch_size'])
    if not np.allclose(outputs, replay, rtol=1e-6, atol=1e-7):
        raise AssertionError('Checkpoint replay differs from original prediction')
    predictions.to_parquet(folder / 'test_predictions.parquet', index=False)
    result = {**job, 'smoke': smoke, 'metrics': metrics(target, outputs, task),
              'evaluation_scope': 'smoke subset' if smoke else 'held-out BRCA test',
              'test_used_for_selection': False, 'checkpoint_round_trip': True,
              'cove_initialization': 'random; no original pretrained checkpoint',
              'cove_pretrain': cove_pretrain, 'pretrain': pretrain, 'finetune': choice[2], 'job_sha256': signature(contract),
              'checkpoint_sha256': digest(folder / 'checkpoint.pt'),
              'predictions_sha256': digest(folder / 'test_predictions.parquet'), 'output': str(folder)}
    write_json(folder / 'test_metrics.json', result)
    write_json(complete, result)
    return result


def evaluate_checkpoint(folder, store, data_directory, device='cpu'):
    folder = Path(folder)
    completion = json.loads((folder / 'COMPLETE.json').read_text())
    if digest(folder / 'checkpoint.pt') != completion['checkpoint_sha256']:
        raise ValueError('Saved checkpoint hash changed')
    saved = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if saved['contract']['code'] != code_contract():
        raise ValueError('Model code differs from the code that produced this checkpoint')
    job, cfg = saved['job'], saved['config']
    b = bundle(job['endpoint'], job['route'], cfg, job['mode'], job['seed'], job['fold'], data_directory)
    if b['audit'] != saved['full_split'] or signature(b['preprocessor'].state()) != saved['contract']['lineage']['preprocessor_sha256']:
        raise ValueError('Split or preprocessing contract changed')
    if b['omics_spec'] != saved['contract']['lineage']['omics_spec']:
        raise ValueError('Omics inputs or source-only preprocessing changed')
    threshold = saved['threshold']
    if threshold is not None and b['threshold'] != threshold:
        raise ValueError('Binary threshold differs from source training rows')
    tensors = BatchData(b, store, job['representation'], job['task'], threshold, device)
    if tensors.drug_spec != saved['contract']['lineage']['drug_feature_spec']:
        raise ValueError('Molecular feature contract changed')
    ids = saved['contract']['roles']['test']['row_ids']
    lookup = dict(zip(b['frame'].row_id.astype(str), b['frame'].index))
    indices = np.asarray([lookup[i] for i in ids])
    model = create_model(cfg, job['representation'], b['dimensions']).to(device)
    model.load_state_dict(saved['state_dict'], strict=True)
    output = predict(model, tensors, indices, cfg['finetune']['batch_size'])
    prediction = expit(output) if job['task'] == 'binary_pic50' else output
    prediction_file = folder / 'test_predictions.parquet'
    if digest(prediction_file) != completion['predictions_sha256']:
        raise ValueError('Saved predictions hash changed')
    recorded = pd.read_parquet(prediction_file)
    if not np.array_equal(recorded.row_id.astype(str).to_numpy(), np.asarray(ids, dtype=str)):
        raise ValueError('Saved test identity order changed')
    if not np.allclose(prediction, recorded.prediction.to_numpy(), rtol=1e-5, atol=1e-6):
        raise AssertionError('Reloaded predictions differ')
    result = {'metrics': metrics(tensors.y[indices].cpu().numpy(), output, job['task']),
              'prediction_match': True, 'device': str(device)}
    write_json(folder / 'reevaluation.json', result)
    return result
