"""Load the frozen, structure-aligned MoLFormer outputs."""
import hashlib
from pathlib import Path

import numpy as np

from .data import read_json


class DrugStore:
    def __init__(self, folder):
        self.folder = Path(folder)

    def aligned(self, bundle, representation):
        if representation != 'molformer':
            raise ValueError('BON uses the frozen MoLFormer representation')
        spec = read_json(self.folder / 'drug_spec.json')
        with np.load(self.folder / 'molformer.npz', allow_pickle=False) as cache:
            ids, values = cache['ids'], cache['values']
        if not np.array_equal(ids, bundle['drug_ids']) or values.shape != (len(ids), 768):
            raise ValueError('Frozen molecular vector IDs or shape changed')
        if not np.isfinite(values).all() or hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest() != spec['aligned_sha256']:
            raise ValueError('Frozen molecular vector checksum changed')
        smiles = bundle['molecules'].set_index('drug_id', verify_integrity=True).canonical_smiles
        for identity in ids:
            if identity != 'STRUCT:' + hashlib.sha256(smiles[identity].encode()).hexdigest():
                raise ValueError(f'Molecular structure identity changed: {identity}')
        return values, spec
