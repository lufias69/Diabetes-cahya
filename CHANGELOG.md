# Changelog

All notable changes to this project will be documented in this file.

## [2025-12-26]

### Added
- Initialized project structure for Diabetes Data Analysis.
- Dataset `Data/diabetes.csv`.
- `task.md` and `implementation_plan.md` for project tracking.
- `eda.py` script for Exploratory Data Analysis.
- Automated generation of visualizations in `plots/` directory:
    - Correlation heatmap.
    - Feature histograms.
    - Outcome distribution.
    - BMI vs Outcome boxplot.
- `walkthrough.md` summarizing initial EDA findings.
- `CHANGELOG.md` to track project progress.
- `deep_eda.py` for advanced analysis (Deep EDA).
- New advanced visualizations in `plots/deep_eda/`:
    - Outliers boxplots.
    - PCA visualization.
    - Pairplots for selective features.
    - Feature importance ranking.
- Advanced statistical reporting (Normality & Mann-Whitney U tests).
- Created `ANALISIS_EDA.md` as a comprehensive final report.
- Developed `RESEARCH_IDEAS.md` providing IT research roadmap based on findings.
- Implemented `imputation_study_advanced.py` with MissForest and optimization.
- Published `RESEARCH_REPORT_ADVANCED.md` detailing the ROC-AUC boost from MissForest.
- Generated high-quality scientific figures for formal reporting (`plots/report_figures/`).
- Published `HASIL_DAN_PEMBAHASAN.md` with in-depth visual analysis.
- Organized final reports into the `Hasil/` folder (e.g., `Bab 4 Hasil dan Pembahasan.md`).
- Developed `RENCANA_PENULISAN_BAB4.md` for a comprehensive research structure.
- Enhanced `Bab 4 Hasil dan Pembahasan.md` with formal captions, intuitive explanations, and data interpretations.
- Drafted `Bab 2 Tinjauan Pustaka.md` with high-impact international references (2020-2025) and a comparative research matrix.
- Enhanced `Bab 3 Metodologi Penelitian.md` with a specific section on research novelty ("Perbedaan dengan Penelitian Sebelumnya").
- Updated `Daftar Pustaka.md` to include latest Q1/Q2 journal publications from 2024 and 2025.
- Converted all research chapters (Bab 2, 3, 4) and a consolidated report to `.docx` format using Pandoc.
- Added 12 international references to the Literature Review (Bab 2) and comparative matrix.
- Integrated mathematical formulas and detailed explanations in the Methodology (Bab 3).

### Fixed
- Fixed missing artifact metadata in initial `task.md` creation attempt.
- Corrected table rendering issues in DOCX output by adding required spacing for Pandoc.
- Fixed section numbering consistency in `Bab 3 Metodologi Penelitian.md`.
