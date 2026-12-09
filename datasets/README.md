# GDSCv2 reproduction data

The extracted data are available under `gdscv2/`. This directory also includes the portable archive `breastomicsdr-gdscv2.tar.gz` and its SHA-256 checksum. To verify the archive and restore the dataset, run these commands from this directory:

```bash
sha256sum -c SHA256SUMS
tar -xzf breastomicsdr-gdscv2.tar.gz
```

| Input | Contents |
| --- | --- |
| `gdscv2/responses.parquet` | Retained IC₅₀ records on the log₁₀(µM) scale, stable row IDs, cancer cohort flag, and split group IDs |
| `gdscv2/cells.npz` | Raw tensor in cell × gene × modality order (mutation, expression, copy number), cell IDs, genes, and modality availability |
| `gdscv2/gene_vocabulary.tsv` | The ordered 19,811-gene vocabulary |
| `gdscv2/cells.csv`, `cancer_types.csv` | Cell identity metadata and uniquely mapped cancer-type labels used by COVE |
| `gdscv2/drugs.csv`, `drugs.npz` | Structure identities, canonical SMILES, and cohort drug order |
| `gdscv2/molformer.npz`, `drug_spec.json` | Frozen 768-dimensional vectors and their cache lineage |
| `gdscv2/splits/<mode>_seed20261008_fold<n>/` | Frozen row roles, binary labels, and source-trained thresholds for each protocol and fold |
| `gdscv2/manifest.json` | Frozen cohort provenance and SHA-256 checksums for included cohort artifacts |
| `gdscv2/SHA256SUMS` | SHA-256 checksums for every payload file |

GDSCv2 data were harmonized from CODERData 2.1.0. The package uses the Sanger-preferred expression cohort used in the BON main results. Its cohort manifest preserves the original cohort signature and lists the files retained in this distribution. [CODERData 2.1.0 on Figshare](https://doi.org/10.6084/m9.figshare.28823159) · [GDSC data downloads](https://cellmodelpassports.sanger.ac.uk/downloads/gdsc)
