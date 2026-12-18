# RQA of the ECG for Ventricular Fibrillation — SDDB

Reproducibility code for the CBEB 2026 manuscript:

> **A Short-Scale Transition into Ventricular Fibrillation: Recurrence Quantification and the Limits of Minute-Scale Anticipation**
> F. G. Papani, H. H. B. Nunes, D. C. Soriano, F. J. R. Sales.

This repository contains the analysis pipeline that applies Recurrence
Quantification Analysis (RQA) to electrocardiographic recordings from the
Sudden Cardiac Death Holter Database (SDDB), plus the reviewer-requested
control analyses.

## What is here

- `Code_reproducibility.ipynb` — the full pipeline, from raw ECG to the figures
  and effect sizes reported in the paper, saved with all cell outputs (about 20 MB).
- `Code_reproducibility_clean.ipynb` — the same pipeline without the saved outputs.
  It is lighter and easier to read or rerun; open the full notebook to see the
  results without running anything.
- `R4_contraste_mesmos_7.py` — recomputes the amplitude-domain paired Cohen's *d*
  restricted to the seven HRV-arm patients (control for the domain contrast).
- `R5_verificar_ritmo.py` — reads the rhythm annotations in the final 30 s before
  the fibrillation onset (checks for ventricular tachycardia).
- `R6_analises_revisores.py` — the six complementary reviewer analyses (A–F)
  described below: multiplicity correction, prospective detector, leak-free
  hyperparameter selection, negative controls, onset-annotation robustness, and
  the HRV/Takens vs amplitude contrast.
- `CITATION.cff` — citation metadata (also read by Zenodo and GitHub).
- `requirements.txt` — Python dependencies.

## What is NOT here

The **raw SDDB signals are not redistributed**. The database is publicly
available from PhysioNet under the Open Data Commons Attribution License (ODC-BY):

- https://physionet.org/content/sddb/1.0.0/

Download it from PhysioNet and point the notebook's `DATA_DIR` / Drive paths to
your local copy.

## Pipeline overview

1. Load results already saved to disk (Part 0)
2. Data acquisition — SDDB (Parts 1-2)
3. Core functions: NaN-robust filter, RQA (15 metrics), percentile binarization (Part 3)
4. Filter-selection test (Part 4)
5. Main RQA extraction over thresholds p05-p50 (Part 5)
6. Threshold and feature comparison (Part 6)
7. Predictive test — far (-60 to -30 min) vs near (-30 to 0 min) (Part 7)
8. Per-patient paired statistics (Part 8)
9. HRV / Takens recurrence arm (Part 9)
10. Reviewer analyses — R-4, R-5, gate coverage, bootstrap CIs (Part 10)
11. Figure regeneration with English labels (Part 11)

## Reviewer analyses (`R6_analises_revisores.py`)

Six analyses that answer the methodological objections raised in review:

| Section | Question it answers |
| --- | --- |
| **A** Multiplicity | Paired far/near `d_z` with bootstrap 95% CI and Holm / Benjamini-Hochberg correction over the 15 RQA metrics. |
| **B** Detector | Operating characteristics of a per-patient prospective detector: sensitivity, false alarms per hour, lead time. Shows that pre-onset flags come from the heavy tail of the baseline distribution, not from genuine anticipation. |
| **C** LOPO | Leave-one-patient-out selection of threshold and detector configuration, i.e. no hyperparameter leakage into the reported sensitivity. |
| **D** Negatives | False-alarm rate on records without VF, with pacemakers, and with atrial fibrillation (specificity in non-terminal rhythm). |
| **E** Robustness | Shifts the annotated onset by ±3 windows and recomputes the far/near contrast, since the `vfon` annotation is uncertain. |
| **F** HRV | Amplitude (m = 1) vs phase-space reconstruction (Takens) vs linear HRV **on the same records**, separating a domain effect from a sample effect. |

Sections A, B, C and E only read the manifests already written to
`{DRIVE_TCC}/csvs/manifesto_pXX.csv` — they do not reprocess signal.
Sections D and F reprocess signal and therefore need the SDDB files under
`SDDB_DIR` plus the core functions from Part 3 of the notebook
(`filtrar_ecg`, `calcular_rqa_completo`, `binarizar`). Run it either as

```bash
python R6_analises_revisores.py
```

or, inside the notebook after the main processing:

```python
exec(open('R6_analises_revisores.py').read())
main(recs_vfc=['30','31','34','41','45','46','52'])
```

Adjust `DRIVE_TCC` and `SDDB_DIR` at the top of the script to your local paths.

## Method summary

- Recurrence threshold: percentile of the positive pairwise distances per window
  (swept p05-p50; p40 adopted).
- Amplitude arm: embedding dimension m = 1, Euclidean distance, l_min = v_min = 2,
  5-second windows.
- HRV arm: NN series from audited sinus beats; Takens embedding with tau from the
  first minimum of average mutual information and m from the false-nearest-neighbors
  criterion; 256-beat windows, 32-beat step; 80% NN-density quality gate.
- Effect size: paired Cohen's d_z (far vs near), one value per patient per phase.

## Environment

```bash
pip install -r requirements.txt
```

Python 3.10+. The notebook was developed on Google Colab.

## Citation

If you use this code, please cite the CBEB 2026 paper and this repository.
Machine-readable metadata is in `CITATION.cff`; the Zenodo DOI badge will appear
here once the first release is archived.

To archive a release: enable the repository in Zenodo, then publish a GitHub
release (tag `v1.0.0`). Zenodo picks up `CITATION.cff` for the deposit metadata
and mints the DOI — keep the `version` and `date-released` fields in that file in
sync with the tag.

## License

Code: MIT (see `LICENSE`). Data: not included; SDDB is ODC-BY via PhysioNet.
