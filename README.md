# aperiodic-ecog-stn

Reproducible analysis and figure-generation code for:

> **Cortico-Subthalamic Dissociation of Periodic Beta and Aperiodic (1/f) Spectral Dynamics During Continuous Grip Force in Parkinson's Disease**  
> Benjamin Goodluck Otuya — Department of Human Physiology, Ahmadu Bello University, Zaria, Nigeria

## Key Findings (NEMAR nm000405; 16 PD Patients, 73 Runs, 266 MNI ECoG Contacts)

- **Cortico-subthalamic dissociation (12/12 simultaneous patients):** Sensorimotor ECoG encodes continuous grip force via both periodic beta (r = -0.247, p = 3.1e-5) and rapid aperiodic 1/f flattening (r = -0.232, p = 3.1e-5), whereas STN LFPs rely solely on periodic beta (r = -0.113, p = 0.0049) with zero dynamic aperiodic encoding (R2 = -0.011, p = 0.34; ECoG > STN in 12/12 patients, p = 0.00049).
- **Decoding & cross-patient transfer:** Separating periodic beta from aperiodic 1/f increases multi-contact ECoG decoding by 41.5% over raw beta (R2 = 0.240 vs. 0.170, p = 0.00015; 14/16 patients improved) and doubles zero-calibration LOPO transfer (R2 = 0.099 vs. 0.047, +108%).
- **Cortical topography:** Aperiodic force encoding follows a posterior-to-anterior gradient peaking in postcentral S1 and parietal cortex (r = -0.334, p = 2.3e-8 across 266 contacts), whereas periodic beta is uniform across M1 and S1 (p = 0.98).

## Reproduction

Download raw CC0 human intracranial recordings from NEMAR (https://nemar.org/dataset/nm000405) or Harvard Dataverse (https://doi.org/10.7910/DVN/IO2FLM), then run:

\\\ash
pip install numpy pandas scipy scikit-learn matplotlib
export NM000405_DIR=/path/to/nm000405
python analysis/run_clin_neurophys_analysis.py
python analysis/make_figures_clin_neurophys.py
\\\

## License
MIT License.
