"""Load the frozen GDSCv2 cohort and verify its published folds."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import digest, row_hash, signature, verify_files
from .preprocessing import FoldPreprocessor
from .splits import keys, transfer_split_v2
from .targets import fit_threshold, labels


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(maxsize=2)
def load_cohort(folder):
    manifest = read_json(folder / 'manifest.json')
    verify_files(folder, manifest)
    frame = pd.read_parquet(folder / 'responses.parquet').reset_index(drop=True)
    with np.load(folder / 'cells.npz', allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    with np.load(folder / 'drugs.npz', allow_pickle=False) as f:
        drug_ids = f['ids']
    frame['cell_index'] = frame.cell_id.map({str(k): i for i, k in enumerate(raw['ids'])})
    frame['drug_index'] = frame.drug_id.map({str(k): i for i, k in enumerate(drug_ids)})
    if (frame.row_id.duplicated().any() or not frame.is_brca.any()
            or not np.isfinite(frame.response).all()
            or frame[['cell_index', 'drug_index']].isna().any().any()):
        raise ValueError('Invalid GDSCv2 response or identity table')
    return frame, raw, drug_ids, manifest


def verify_split(frame, roles, folder, mode, seed, fold):
    path = folder / 'splits' / f'{mode}_seed{seed}_fold{fold}'
    frozen = pd.read_parquet(path / 'roles_and_labels.parquet').set_index('row_id', verify_integrity=True)
    if set(frozen.index) != set(frame.row_id):
        raise ValueError('Frozen fold row IDs differ from cohort')
    frozen = frozen.loc[frame.row_id]
    for column in ('cell_id', 'drug_id'):
        if not np.array_equal(frozen[column], frame[column]):
            raise ValueError(f'Frozen fold {column} order changed')
    for role, indices in roles.items():
        if set(frame.loc[indices, 'row_id']) != set(frozen.index[frozen.role.eq(role)]):
            raise ValueError(f'Frozen fold role changed: {role}')
    threshold = read_json(path / 'threshold.json')
    computed = fit_threshold(frame, roles, 'coderdata')
    old, new = threshold['threshold_pic50_by_drug'], computed['threshold_pic50_by_drug']
    if (set(threshold['fit_row_ids']) != set(computed['fit_row_ids'])
            or old.keys() != new.keys() or any(abs(old[k] - new[k]) >= 1e-12 for k in old)
            or abs(threshold['threshold_pic50'] - computed['threshold_pic50']) >= 1e-12
            or not np.array_equal(labels(frame, 'coderdata', 'binary_pic50', threshold), frozen.binary_pic50)):
        raise ValueError('Frozen thresholds or labels changed')
    return threshold


def bundle(endpoint, route, config, mode, seed, fold, data_directory):
    if (endpoint, route) != ('ic50', 'coderdata'):
        raise ValueError('BON uses GDSCv2 CoderData IC50')
    folder = Path(data_directory).resolve()
    original, raw, drug_ids, manifest = load_cohort(folder)
    if (manifest['scope'].lower() != 'gdscv2'
            or manifest['features']['source_filter'] != config['omics_source']
            or manifest['target_contract'] != config['target_contracts']['coderdata']):
        raise ValueError('Cohort does not match the GDSCv2 training configuration')
    vocabulary = pd.read_csv(folder / 'gene_vocabulary.tsv', sep='\t')
    genes = vocabulary.gene_symbol.astype(str).tolist()
    gene_spec = manifest['gene_vocabulary']
    if len(genes) != 19811 or len(set(genes)) != len(genes) or genes != list(raw['genes'].astype(str)):
        raise ValueError('Frozen gene order or dimensions changed')
    frame = original.loc[raw['masks'][original.cell_index].all(axis=1)].reset_index(drop=True)
    roles, audit = transfer_split_v2(frame, mode, fold, config['folds'], seed, config['validation_ratio'])
    threshold = verify_split(frame, roles, folder, mode, seed, fold)
    cancer_file = folder / 'cancer_types.csv'
    cancer = pd.read_csv(cancer_file, dtype=str).set_index('cell_id', verify_integrity=True).cancer_type.to_dict()
    representatives = frame.loc[roles['pretrain'], ['cell_group', 'cell_id', 'cell_index']].drop_duplicates()
    representatives = representatives.sort_values(['cell_group', 'cell_id']).drop_duplicates('cell_group')
    order = np.random.default_rng(seed + 20000 + fold).permutation(len(representatives))
    n_validation = max(1, int(np.ceil(.1 * len(order))))
    if n_validation >= len(order):
        raise ValueError('Too few independent source cells for COVE validation')
    validation = representatives.iloc[order[:n_validation]].cell_index.to_numpy(dtype=int)
    fit = representatives.iloc[order[n_validation:]].cell_index.to_numpy(dtype=int)
    fit_ids = raw['ids'][fit].astype(str).tolist()
    prep = FoldPreprocessor().fit(raw['values'][fit], raw['masks'][fit], fit_ids)
    values, masks = prep.transform(raw['values'], raw['masks'])
    observed = np.isfinite(raw['values']) & masks[:, None, :]
    names = sorted({cancer[i] for i in fit_ids if i in cancer})
    if len(names) < 2:
        raise ValueError('COVE requires at least two known source cancer types')
    codes = {name: i for i, name in enumerate(names)}
    cancer_ids = np.asarray([codes.get(cancer.get(str(i)), -1) for i in raw['ids']], dtype=np.int64)
    omics_spec = {
        'identity_metadata_sha256': digest(cancer_file),
        'gene_vocabulary': gene_spec, 'modalities': ['MUT', 'EXP', 'CNV'],
        'cancer_type_vocabulary': names, 'cove_training_cells': len(fit),
        'cove_validation_cells': raw['ids'][validation].astype(str).tolist(),
    }
    return {'frame': frame, 'drug_ids': drug_ids, 'roles': roles, 'audit': audit,
            'manifest': manifest, 'values': values, 'observed': observed,
            'omics_spec': omics_spec, 'cancer_ids': cancer_ids, 'cove_train_cells': fit,
            'cove_validation_cells': validation, 'threshold': threshold, 'genes': genes,
            'preprocessor': prep, 'molecules': pd.read_csv(folder / 'drugs.csv', dtype=str),
            'panel_sha256': gene_spec['ordered_genes_sha256'], 'dimensions': (len(genes),) * 3}


def smoke_roles(frame, roles, max_rows=64):
    if not 0 < max_rows <= 64:
        raise ValueError('Smoke roles must contain at most 64 rows')
    return {role: frame.loc[ix].sort_values('row_id', kind='stable').head(max_rows).index.to_numpy()
            for role, ix in roles.items()}


def role_manifest(frame, roles):
    return {role: {'rows': len(ix), 'row_ids_sha256': row_hash(frame.loc[ix, 'row_id']),
                   'row_ids': frame.loc[ix, 'row_id'].astype(str).tolist()} for role, ix in roles.items()}
