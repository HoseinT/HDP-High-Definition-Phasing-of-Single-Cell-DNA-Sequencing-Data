
import os
import json
import pandas as pd

from .hmm_beta_binomial_iclbic_oneparam_fast import rank_models_iclbic_oneparam

def process_one_cell(cell_name: str, cell_dir: str, out_dir: str,
                     epsilon: float = 1e-3, K_cap: int = 40,
                     max_iter: int = 200, tol: float = 1e-6,
                     random_state: int = 0, n_jobs: int = -1):
    print(f'process for cell {cell_name} started')
    os.makedirs(out_dir, exist_ok=True)
    tsv = os.path.join(cell_dir, f"{cell_name}__corrected.tsv")
    meta_path = os.path.join(cell_dir, f"{cell_name}__meta.json")
    if not (os.path.exists(tsv) and os.path.exists(meta_path)):
        raise FileNotFoundError(f"Missing {tsv} or {meta_path} for cell {cell_name}")

    tst = pd.read_csv(tsv, sep="\t")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    v = float(meta["v_final"])
    lb_list = [float(x) for x in meta["lb_list"]]

    ranking_df, models = rank_models_iclbic_oneparam(
        tst=tst[["icounts"]],
        v=v,
        lb_list=lb_list,
        epsilon=epsilon,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        K_cap=K_cap,
        init_s=0.99,
        n_jobs=n_jobs
    )

    cell_out = os.path.join(out_dir, cell_name)
    os.makedirs(cell_out, exist_ok=True)
    rank_csv = os.path.join(cell_out, f"{cell_name}__ranking.csv")
    ranking_df.to_csv(rank_csv, index=False)

    from joblib import dump
    models_pkl = os.path.join(cell_out, f"{cell_name}__models.joblib")
    dump(models, models_pkl)

    best_lb = ranking_df.loc[0, "lb"]
    best_meta = {
        "cell": cell_name,
        "best_lb": float(best_lb),
        "K_states": int(models[best_lb].states.shape[0]),
        "stay_s": float(models[best_lb].s),
        "loglik": float(models[best_lb].loglik),
        "BIC": float(models[best_lb].bic),
        "ICL_BIC": float(models[best_lb].icl),
    }
    best_json = os.path.join(cell_out, f"{cell_name}__best.json")
    with open(best_json, "w") as f:
        json.dump(best_meta, f, indent=2)

    return {"cell": cell_name, "ranking_csv": rank_csv, "models": models_pkl, "best": best_json}
