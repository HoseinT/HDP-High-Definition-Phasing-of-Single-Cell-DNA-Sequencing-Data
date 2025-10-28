
import os
import json
import argparse
import pandas as pd
from joblib import Parallel, delayed

from .preprocessing import preprocess_one_cell
from .processing import process_one_cell

def main():
    ap = argparse.ArgumentParser(description="HMM pipeline (builtin funcs): preprocess -> ICL-BIC processing (parallel).")
    ap.add_argument("--cells-csv", required=True, help="CSV with columns: cell,tst_path")
    ap.add_argument("--summary-df", required=True, help="Path to summary_df (with columns 'cell','parameter')")
    ap.add_argument("--loh-bed", required=True, help="LOH BED file path")
    ap.add_argument("--map-gc", required=True, help="Mappability+GC tsv path (needs 'value' and 'gc')")

    ap.add_argument("--out-root", default="./pipeline_out", help="Root output directory")
    ap.add_argument("--workers", type=int, default=-1, help="Parallel workers for both stages")

    # Preprocessing params
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--max-ploidy", type=float, default=10.0)
    ap.add_argument("--count-param", type=float, default=30.0)
    ap.add_argument("--paired-end", action="store_true")
    ap.add_argument("--l1-penalty", type=float, default=0.01)
    ap.add_argument("--v-multiplier", type=float, default=2.0)
    ap.add_argument("--min-mapp", type=float, default=0.85)
    ap.add_argument("--max-refine-iters", type=int, default=3)

    # Processing params
    ap.add_argument("--bic-epsilon", type=float, default=1e-3)
    ap.add_argument("--K-cap", type=int, default=40)
    ap.add_argument("--em-max-iter", type=int, default=200)
    ap.add_argument("--em-tol", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    pre_dir = os.path.join(args.out_root, "preprocess")
    post_dir = os.path.join(args.out_root, "process")
    os.makedirs(pre_dir, exist_ok=True)
    os.makedirs(post_dir, exist_ok=True)

    cells = pd.read_csv(args.cells_csv)
    if not {"cell","tst_path"}.issubset(set(cells.columns)):
        raise ValueError("--cells-csv must have columns: cell,tst_path")

    pre_results = Parallel(n_jobs=args.workers, prefer="processes")(
        delayed(preprocess_one_cell)(
            row["cell"], row["tst_path"], args.summary_df, args.loh_bed, args.map_gc,
            epsilon=args.epsilon, k=args.k, max_ploidy_allowed=args.max_ploidy,
            count_param=args.count_param, paired_end_sequencing=args.paired_end,
            l1_penalty=args.l1_penalty, v_multiplier=args.v_multiplier,
            min_mapp=args.min_mapp, max_refine_iters=args.max_refine_iters,
            out_dir=pre_dir
        )
        for _, row in cells.iterrows()
    )

    pre_manifest = os.path.join(pre_dir, "manifest.json")
    with open(pre_manifest, "w") as f:
        json.dump(pre_results, f, indent=2)

    post_results = Parallel(n_jobs=args.workers, prefer="processes")(
        delayed(process_one_cell)(
            r["cell"], os.path.join(pre_dir, r["cell"]), post_dir,
            epsilon=args.bic_epsilon, K_cap=args.K_cap,
            max_iter=args.em_max_iter, tol=args.em_tol,
            random_state=args.seed, n_jobs=1
        )
        for r in pre_results
    )

    post_manifest = os.path.join(post_dir, "manifest.json")
    with open(post_manifest, "w") as f:
        json.dump(post_results, f, indent=2)

    print("All done.")
    print("Preprocess manifest:", pre_manifest)
    print("Process manifest:   ", post_manifest)

if __name__ == "__main__":
    main()
