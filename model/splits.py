"""Group-aware partitions and source-balanced weights."""
import hashlib
import itertools
import json

import numpy as np


SPLIT_PROTOCOL_V2 = "brca_validation_union_nonbrca_first_v2"


def group_partitions(keys, n_splits=5, seed=42, validation_ratio=.2):
    if not 0 < validation_ratio < .5: raise ValueError("validation_ratio must be between 0 and .5")
    unique = np.asarray(sorted(set(keys)), dtype=str)
    if n_splits < 2 or len(unique) < max(n_splits, 5):
        raise ValueError(f"Insufficient groups ({len(unique)}) for train/validation/early-stop/test")
    rng = np.random.default_rng(seed)
    chunks = np.array_split(rng.permutation(unique), n_splits)
    result = []
    for i, test in enumerate(chunks):
        remaining = rng.permutation(np.setdiff1d(unique, test))
        nv = max(2, int(np.ceil(len(remaining)*validation_ratio)))
        if nv >= len(remaining): raise ValueError("Too few groups left for training")
        validation = remaining[:nv]
        ne = max(1, nv//2)
        groups = {"train": set(remaining[nv:]), "test": set(test), "validation": set(validation),
                  "early_stopping": set(validation[:ne]), "validation_es": set(validation[ne:])}
        for a, b in itertools.combinations(("train", "validation_es", "early_stopping", "test"), 2):
            if groups[a] & groups[b]: raise AssertionError(f"Biological group leakage: {a}/{b}")
        masks = {role: np.asarray([k in g for k in keys]) for role, g in groups.items()}
        if any(not m.any() for m in masks.values()): raise ValueError("Empty split role")
        result.append(masks)
    return result


def keys(frame, mode):
    if mode == 'LCO':
        return frame.cell_group.astype(str).to_numpy()
    if mode == 'LDO':
        return frame.drug_group.astype(str).to_numpy()
    if mode == 'LPO':
        return np.asarray([json.dumps([str(c), str(d)], separators=(',', ':'))
                           for c, d in zip(frame.cell_group, frame.drug_group)], dtype=str)
    raise ValueError(f'Unsupported mode: {mode}')


def source_weights(sources):
    sources = np.asarray(sources, dtype=str)
    if not len(sources):
        raise ValueError('Empty weighted population')
    names, counts = np.unique(sources, return_counts=True)
    weights = dict(zip(names, len(sources) / (len(names) * counts)))
    return np.asarray([weights[s] for s in sources], dtype=np.float32)


def transfer_split_v2(frame, mode, fold, folds, seed, validation_ratio=.2):
    """Preserve BRCA outer folds; filter the source cohort BEFORE its grouped split."""
    brca = frame.loc[frame.is_brca].copy()
    masks = group_partitions(keys(brca, mode), folds, seed, validation_ratio)[fold]
    roles = {name: brca.loc[masks[name]].index.to_numpy() for name in ('train', 'validation', 'test')}
    held = set(keys(brca.loc[~masks['train']], mode))
    brca_groups = set(brca.cell_group)
    if brca_groups & set(frame.loc[~frame.is_brca, 'cell_group']):
        raise ValueError('BRCA/non-BRCA aliases overlap')
    source = frame.loc[~frame.is_brca].copy()
    source_keys = keys(source, mode)
    source = source.loc[~np.isin(source_keys, list(held))]
    source_keys = keys(source, mode)
    unique = np.asarray(sorted(set(source_keys)), dtype=str)
    rng = np.random.default_rng(seed + 10000 + fold)
    rng.shuffle(unique)
    n = max(1, int(np.ceil(len(unique) * .1)))
    if n >= len(unique):
        raise ValueError('Insufficient source groups after cohort filtering')
    es = np.isin(source_keys, unique[:n])
    roles['pretrain'] = source.loc[~es].index.to_numpy()
    roles['pretrain_es'] = source.loc[es].index.to_numpy()
    if any(not len(ix) for ix in roles.values()):
        raise ValueError('Empty transfer split role')
    if set(source_keys) & held:
        raise AssertionError('Held-out supervised group in source cohort')
    records = {}
    for name, ix in roles.items():
        part = frame.loc[ix]
        identifiers = part.row_id.astype(str) if 'row_id' in part else part.index.astype(str)
        records[name] = {'rows': len(ix), 'groups': len(set(keys(part, mode))),
            'brca_rows': int(part.is_brca.sum()),
            'row_ids_sha256': hashlib.sha256('\n'.join(identifiers).encode()).hexdigest(),
            'sources': part.source.value_counts().astype(int).to_dict()}
    return roles, {'mode': mode, 'fold': fold, 'seed': seed, 'folds': folds,
        'split_protocol': SPLIT_PROTOCOL_V2, 'roles': records,
        'pretrain_cohort_policy': 'exclude_all_brca',
        'source_split_order': ['filter_BRCA_cohort', 'exclude_target_holdout_groups', 'split_source_groups_90_10'],
        'source_cohort_filter_applied': True,
        'pretrain_validation_group_fraction': .1,
        'excluded_pretrain_rows': len(frame) - len(source), 'heldout_groups': len(held),
        'supervised_overlap_with_holdouts': 0,
        'brca_training_included_in_allowed_pretrain_pool': False,
        'non_brca_original_role_membership_preserved': False,
        'brca_training_and_test_membership_unchanged': True,
        'brca_validation_from_legacy_union': True,
        'validation_usage': 'shared BRCA validation for early stopping and hyperparameter selection'}
