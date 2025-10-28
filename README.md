# HDP: High Definition Phasing of Single-Cell DNA Sequencing Data
This repository contains a Python implementation of a **HDP: High Definition Phasing of Single-Cell DNA Sequencing
Data** framework for inferring discrete state sequences from count data (e.g., copy-number profiles) and performing **model selection** using the **Integrated Completed Likelihood (ICL–BIC)** criterion.

The pipeline supports:

- Haplotype specific copy number calls for single cell DNA sequencing
- GC and mappability bias correction
- Automatic refinement of baseline and dispersion parameters (`v`)
- Parallel preprocessing and HMM fitting across many cells
- ICL–BIC–based ranking of models
- Export of the most probable (Viterbi) state path for each model

---

## 🔍 Overview

Given read-count data for many genomic bins and multiple candidate baseline copy numbers (`lb`), the pipeline:

1. **Preprocesses** the data using https://github.com/yqkiuo/HapCount and the scripts in preprocessing folder creates two folders each with one .tsv file per cell.  One contains binned counts for haplotype specific reads and another with binned counts for all the reads.
   
2. **Run** cli.py
   
3. **Outputs** for each cell:
   - Corrected counts table  
   - Baseline/v estimates  
   - Ranked model scores  
   - Best model summary and Viterbi segmentation  
   

---

## 🚀 Usage

Prepare a CSV listing all cells and their count files:

```csv
cell,tst_path
CELL_A,/path/to/CELL_A.tsv.gz
CELL_B,/path/to/CELL_B.tsv.gz
```

Run the full pipeline:

```bash
python -m cli.py   --cells-csv /path/to/cells.csv   --summary-df /path/to/summary_df.tsv   --loh-bed /path/to/LOH_segments.bed   --map-gc /path/to/mappability_and_gc_bias.tsv   --out-root ./pipeline_out   --workers 8   --epsilon 0.05 --k 25 --max-ploidy 10 --count-param 30   --paired-end --l1-penalty 0.01 --v-multiplier 2.0 --min-mapp 0.85   --max-refine-iters 3 --K-cap 40 --em-max-iter 200 --em-tol 1e-6 --seed 0
```

Outputs are saved to:

```
pipeline_out/
  preprocess/<cell>/
  process/<cell>/
```

Each folder contains the corrected counts, per-model results, and the final ICL-BIC ranking.

---

## 🧠 ⚙️ License

MIT License © 2025 Your Name  
Free for research and educational use.
