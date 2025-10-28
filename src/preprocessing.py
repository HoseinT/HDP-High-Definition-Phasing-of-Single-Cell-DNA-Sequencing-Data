
import os
import json
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from . import user_funcs as uf

def _load_tst_counts(tst_path: str) -> pd.DataFrame:
    df = pd.read_csv(tst_path, sep="\t")
    if df.columns[0] != "cell":
        df = pd.read_csv(tst_path, sep="\t", header=None, skiprows=1)
        df = df.rename(columns={i: x for i, x in enumerate(["cell","Chromosome","bin_number","counts"])})
    if "bin_500" in df.columns and "bin_number" not in df.columns:
        df = df.rename(columns={"bin_500":"bin_number"})
    if "counts" not in df.columns and "icounts" in df.columns:
        df = df.rename(columns={"icounts":"counts"})
    df = df.groupby(["cell","Chromosome","bin_number"], as_index=False).agg({"counts":"sum"})
    df = df.assign(Chromosome = df.Chromosome.astype(str))
    df = df[(df.Chromosome.str.len()<6)&(df.Chromosome!='MT')&(df.Chromosome!='chrM')]
    df["Chromosome"] = (df["Chromosome"].astype(str)
                        .str.replace("^chr","",regex=True)
                        .str.replace("^0+","",regex=True)
                        .replace({"X":"23","Y":"24"})).astype(int)
    return df

def _merge_mapp_gc(tst: pd.DataFrame, map_and_gc_bias_file: str, min_mapp: float = 0.85) -> pd.DataFrame:
    aux = pd.read_csv(map_and_gc_bias_file, sep="\t")
    if "chrom" in aux.columns and "Chromosome" not in aux.columns:
        aux = aux.rename(columns={"chrom":"Chromosome"})
    if "bin_500" in aux.columns and "bin_number" not in aux.columns:
        aux = aux.rename(columns={"bin_500":"bin_number"})
    need = [c for c in ["Chromosome","bin_number","value","gc"] if c in aux.columns]
    if not set(["Chromosome","bin_number"]).issubset(need):
        raise ValueError("map_and_gc_bias_file must have Chromosome and bin_number.")
    aux = aux[need].drop_duplicates()
    aux["Chromosome"] = (aux["Chromosome"].astype(str)
                         .str.replace("^chr","",regex=True)
                         .str.replace("^0+","",regex=True)
                         .replace({"X":"23","Y":"24"})).astype(int)
    out = tst.merge(aux, on=["Chromosome","bin_number"], how="left")
    if "value" not in out.columns:
        raise ValueError("'value' (mappability) missing in map/GC file.")
    out = out[out["value"] > min_mapp].copy()
    if "gc" not in out.columns:
        raise ValueError("'gc' column missing in map/GC file.")
    return out

def _ploidy_sweep_candidates(tst_counts_only: pd.DataFrame, k: int, epsilon: float, v: float,
                             max_ploidy_allowed: float = 10.0, step: float = 0.1,
                             l1_penalty: float = 0.01) -> pd.DataFrame:
    icounts = np.round(tst_counts_only["counts"]).astype(int)
    R = icounts.value_counts().sort_index().to_dict()
    N = int(icounts.sum())
    avg_counts = round(icounts.mean())
    rows = []
    for p in np.arange(1.0 + step, float(max_ploidy_allowed), step):
        c = avg_counts / p
        C = uf.generate_C_array(c, k, epsilon)
        Y, A, C, X, Z = uf.solve_sparse_system_from_dict(C, k, epsilon, R, N, v, l1_penalty=l1_penalty)
        if Y is None:
            continue
        pred = A @ Y
        weighted_error = np.sum(Z * (pred - Z) ** 2)
        total_obs = float(np.sum(Z))
        if total_obs <= 0:
            continue
        mse = weighted_error / total_obs
        k_used = int(np.count_nonzero(Y))
        bic = total_obs * np.log(mse + 1e-300) + k_used * np.log(total_obs)
        rows.append({"baseline": c, "ploidy": p, "MSE": mse, "BIC": bic})
    return pd.DataFrame(rows).sort_values(["ploidy","baseline"], ignore_index=True)

def _select_local_minima(mse_df: pd.DataFrame, band_width: float = 0.5,
                         ploidy_min: float = 1.0, ploidy_max: float = 10.0) -> pd.DataFrame:
    selected = []
    for low in np.arange(ploidy_min, ploidy_max, band_width):
        high = min(low + band_width, ploidy_max)
        band = mse_df[(mse_df["ploidy"] >= low) & (mse_df["ploidy"] < high)].copy()
        if band.empty:
            continue
        band = band.sort_values("baseline").reset_index(drop=True)
        idx = argrelextrema(band["MSE"].to_numpy(), np.less)[0]
        sel = band.iloc[idx] if len(idx) else band.loc[[band["MSE"].idxmin()]]
        selected.append(sel)
    if not selected:
        return pd.DataFrame(columns=mse_df.columns)
    out = pd.concat(selected, ignore_index=True)
    out = out.sort_values("MSE", ascending=True, kind="mergesort").reset_index(drop=True)
    return out

def preprocess_one_cell(
    cell_name: str,
    tst_path: str,
    summary_df_path: str,
    loh_bed_path: str,
    map_and_gc_bias_file: str,
    *,
    epsilon: float = 0.05,
    k: int = 25,
    max_ploidy_allowed: float = 10.0,
    count_param: float = 30.0,
    paired_end_sequencing: bool = True,
    l1_penalty: float = 0.01,
    v_multiplier: float = 2.0,
    min_mapp: float = 0.85,
    max_refine_iters: int = 3,
    out_dir: str = "./preprocess_out",
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tst = _load_tst_counts(tst_path)
    summary_df = pd.read_csv(summary_df_path, sep="\t")
    v0 = float(summary_df.loc[summary_df["cell"] == cell_name, "parameter"].iloc[0]) * v_multiplier

    tst = uf.annotate_loh_bins(tst, loh_bed_path=loh_bed_path)
    tst = tst[~tst["is_loh"]].copy()
    tst = tst[tst["Chromosome"].isin(list(range(1,24)))].copy()

    # Mappability first
    tst = _merge_mapp_gc(tst, map_and_gc_bias_file, min_mapp=min_mapp)
    tst["counts"] = tst["counts"] / tst["value"]
    if paired_end_sequencing:
        tst["counts"] = tst["counts"] / 2.0
    tst["counts"] = np.round(tst["counts"]).astype(float)
    #tst = tst[tst["counts"] > 0].copy()

    print(tst.head(), len(tst))

    tst_work = tst.copy()
    gc_global_done = False

    mse_df = _ploidy_sweep_candidates(
        tst_work[["counts"]], k=k, epsilon=epsilon, v=v0,
        max_ploidy_allowed=max_ploidy_allowed, l1_penalty=l1_penalty
    )
    local_minima_df = _select_local_minima(mse_df)

    refined_rows = []
    print(local_minima_df)
    for _, row in local_minima_df.iterrows():
        c = float(row["baseline"])
        new_v = float(v0)

        tst_work = tst_work.sort_values(by='Chromosome bin_number'.split())
        for it in range(1, max_refine_iters + 1):
            seq = np.round(tst_work["counts"]).astype(int).to_numpy()
            #seq = seq[seq > 0]
            if len(seq) == 0:
                break
            N = int(seq.sum())
            avg_counts = seq.mean()
            sorted_counts = np.sort(seq)
            idx = max(0, len(sorted_counts) - 100)
            top_ref = sorted_counts[idx]
            k_dyn = max(int(np.round(top_ref / max(c, 1e-6))) + 1, 2)

            C = uf.generate_C_array(c, k_dyn, epsilon)
            log_trans_mat, _ = uf.build_log_trans_from_truncated_bb(
                C=C, N=N, avg_counts=avg_counts, v=new_v, param=count_param
            )
            log_emiss = uf.compute_log_emissions(seq, C, N, new_v)
            states, log_lik, _ = uf.viterbi_decode(log_emiss, log_trans_mat)

            nz_mask = states > 0
            if not np.any(nz_mask):
                break
            c_hat, _, _ = uf.newton_c_beta_binomial(
                x=seq[nz_mask].tolist(),
                C=C[states[nz_mask]].tolist(),
                N=N, v=new_v, c0=1.0, max_iter=1
            )
            c *= float(c_hat)
            err = abs(c_hat - 1.0)

            if it<3:
                tst_work = tst_work.copy()
                tst_work["total_state"] = states
                if not gc_global_done:
                    uf.gc_correct_counts(
                        tst_work, gc_col="gc", counts_col="counts", state_col="total_state",
                        frac=0.3, eligible_mask=None, use_mode_state=True,
                        round_counts=True, drop_nonpositive=True, inplace=True
                    )
                    tst_work = tst_work.copy()
                    gc_global_done = True
                    seq = np.round(tst_work["counts"]).astype(int).to_numpy()
                    #seq = seq[seq > 0]
                    if len(seq) == 0:
                        break
                N = int(seq.sum())
                avg_counts = seq.mean()
                sorted_counts = np.sort(seq)
                idx = max(0, len(sorted_counts) - 100)
                top_ref = sorted_counts[idx]
                k_dyn = max(int(np.round(top_ref / max(c, 1e-6))) + 1, 2)

                C = uf.generate_C_array(c, k_dyn, epsilon)
                log_trans_mat, _ = uf.build_log_trans_from_truncated_bb(
                    C=C, N=N, avg_counts=avg_counts, v=new_v, param=count_param
                )
                log_emiss = uf.compute_log_emissions(seq, C, N, new_v)
                states, log_lik, _ = uf.viterbi_decode(log_emiss, log_trans_mat)

                nz_mask = states > 0
                if not np.any(nz_mask):
                    break
                tst_work["total_state"] = states
#                tst_work.to_csv('tst_state.tsv',sep='\t', index=False)
                new_mask = seq[nz_mask]>-1

                new_v = float(uf.update_v_newton(
                sequence=seq[nz_mask][new_mask], states=states[nz_mask][new_mask], C=C,
                N=int(seq[nz_mask].sum()), v0=0.01, max_iter=20, tol=1e-3
                ))
            if (err <= 0.02) and (it >= 2):
                break


        refined_rows.append({"baseline_refined": c, "v_refined": new_v})

    refined_df = pd.DataFrame(refined_rows)
    if refined_df.empty:
        raise RuntimeError(f"No refined baselines for cell {cell_name}")

    out_cell_dir = os.path.join(out_dir, cell_name)
    os.makedirs(out_cell_dir, exist_ok=True)

    tst_out = tst_work.copy()
    tst_out["icounts"] = np.round(tst_out["counts"]).astype(int)
    tst_out = tst_out[tst_out["icounts"] > 0].copy()
    tsv_path = os.path.join(out_cell_dir, f"{cell_name}__corrected.tsv")
    tst_out[["cell","Chromosome","bin_number","icounts","gc"]].to_csv(tsv_path, sep="\t", index=False)

    v_final = float(refined_df["v_refined"].median())
    print(v_final)
    lb_list = refined_df["baseline_refined"].tolist()

    meta = {"cell": cell_name, "v_final": v_final, "lb_list": lb_list}
    json_path = os.path.join(out_cell_dir, f"{cell_name}__meta.json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    cand_path = os.path.join(out_cell_dir, f"{cell_name}__candidates.csv")
    refined_df.to_csv(cand_path, index=False)

    return {"cell": cell_name, "tsv": tsv_path, "meta": json_path, "candidates": cand_path}
