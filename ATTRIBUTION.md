# Attribution

- **COVE** is BON's three-modality adaptation of self/cross variational encoding, Gaussian product-of-experts fusion, and representation objectives from Wang et al. The BON implementation uses cell-line source pretraining and its own fold-local preprocessing and downstream drug-response architecture. [TMO-Net paper](https://doi.org/10.1186/s13059-024-03293-9) · [TMO-Net source](https://github.com/FengAoWang/TMO-Net)
- **FlexPert** adapts the sliding-window perturbation attention described by UniCure to BON's drug and cell representations and scalar endpoint. [UniCure source at the reference revision](https://github.com/ZexiChen502/UniCure/blob/0ff81773d2b1ac3747e511ea27a1de8c587c58c4/model.py) · [UniCure paper](https://www.sciencedirect.com/science/article/abs/pii/S153561082600348X)
- **MoLFormer** supplies the frozen pooled molecular vectors. The archived cache uses IBM MoLFormer-XL-both-10pct with the BON project's compat-v4 settings. [MoLFormer paper](https://doi.org/10.1038/s42256-022-00580-7) · [IBM model card and license](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct)
- **Binary sensitivity** uses the drug-wise pIC₅₀ mean rule from THERAPI, adapted to fit thresholds solely on source training records, with a global source-training fallback. [THERAPI paper](https://doi.org/10.1038/s41698-026-01491-1)
- **Data** are derived from GDSCv2 via CODERData 2.1.0, with the cell-line expression sources and alignment identified in the cohort manifest. [CODERData 2.1.0](https://doi.org/10.6084/m9.figshare.28823159) · [GDSC](https://cellmodelpassports.sanger.ac.uk/downloads/gdsc)

The applicable upstream code license texts are included for [TMO-Net (MIT)](licenses/TMO-Net-MIT.txt) and [UniCure (Apache-2.0)](licenses/UniCure-Apache-2.0.txt).
