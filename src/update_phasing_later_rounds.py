import pandas as pd
import numpy as np
import os
import re
from scipy.special import gammaln
import plotly_express as px


def switch_probs_adjacent(shpt: pd.DataFrame, PSs, model: str = "haldane"):
    """
    Compute switch probability only between each block and its *next* block.

    Parameters
    ----------
    shpt : DataFrame
        Columns must include:
          - 'POS' (int)
          - 'INFO' containing 'CM=<float>' (e.g., 'AC=1;AF=0.5;CM=0.00601124')
    PSs : sequence of int
        Sorted list of block-start positions (first SNP POS per block).
    model : {'haldane','linear'}
        'haldane': r = 0.5 * (1 - exp(-2 * d)), where d in Morgans (cM/100)
        'linear' : r ≈ d  (good for small distances)

    Returns
    -------
    edges_df : DataFrame indexed by (block_start, next_block_start) with:
        ['CM_last_curr','CM_first_next','gap_cM','switch_prob']
    probs : np.ndarray
        Switch probabilities for consecutive pairs, shape (len(PSs)-1,),
        aligned with pairs (PSs[i] -> PSs[i+1]); NaN where not computable.
    """
    PSs = np.asarray(PSs, dtype=np.int64)
    if not np.all(PSs[:-1] <= PSs[1:]):
        raise ValueError("PSs must be sorted ascending")

        # Extract CM from INFO
    _float_pat = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'

    def extract_cm(s):
        if not isinstance(s, str):
            return np.nan
        m = re.search(rf'(?:^|;)CM=({_float_pat})(?:;|$)', s)
        try:
            return float(m.group(1)) if m else np.nan
        except Exception:
            return np.nan

    df = shpt[['POS','INFO']].copy()
    df['CM'] = df['INFO'].map(extract_cm)
    if df['CM'].isna().any():
        # You can relax this if you want to drop missing-CM rows instead
        raise ValueError("Some rows missing CM in INFO; please verify input.")

    # Assign each POS to a block: [PSs[i], PSs[i+1]) and last is [PSs[-1], +inf)
    bins = list(PSs) + [np.inf]
    labels = list(PSs)
    df['block_start'] = pd.cut(df['POS'], bins=bins, right=False, labels=labels)
    df = df[~df['block_start'].isna()].copy()
    df['block_start'] = df['block_start'].astype(np.int64)

    # Sort and take per-block first/last CM
    df_sort = df.sort_values(['block_start','POS'])
    last_cm = df_sort.groupby('block_start', sort=True)['CM'].last().reindex(PSs)
    first_cm = df_sort.groupby('block_start', sort=True)['CM'].first().reindex(PSs)

    # Build adjacent pairs only
    rows = []
    probs = np.full(len(PSs) - 1, np.nan, dtype=float)

    for i in range(len(PSs) - 1):
        curr = PSs[i]
        nxt = PSs[i+1]
        cm_last = last_cm.loc[curr]
        cm_first_next = first_cm.loc[nxt]

        if pd.isna(cm_last) or pd.isna(cm_first_next):
            # leave NaN
            continue

        gap_cM = max(cm_first_next - cm_last, 0.0)
        d = gap_cM / 100.0
        if model == "haldane":
            r = 0.5 * (1.0 - np.exp(-2.0 * d))
        elif model == "linear":
            r = d
        else:
            raise ValueError("model must be 'haldane' or 'linear'")

        probs[i] = r
        rows.append((curr, nxt, cm_last, cm_first_next, gap_cM, r))

    edges_df = pd.DataFrame(
        rows,
        columns=['block_start','next_block_start','CM_last_curr','CM_first_next','gap_cM','switch_prob']
    ).set_index(['block_start','next_block_start'])

    return edges_df, probs

# ---------- numerically stable Beta-Binomial ----------
def betabinom_logpmf(k, n, alpha, beta):
    # log C(n,k) + ln B(k+alpha, n-k+beta) - ln B(alpha, beta)
    return (
        (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) +
        (gammaln(k + alpha) + gammaln(n - k + beta) - gammaln(n + alpha + beta)) -
        (gammaln(alpha) + gammaln(beta) - gammaln(alpha + beta))
    )

# ---------- Viterbi for 2-state chain with per-step symmetric transitions ----------
def viterbi_2s_global(log_emit, p_switch):
    """
    log_emit: (T,2) block-level log emissions (state 0/1)
    p_switch: length T-1 array; transition matrix is [[1-p, p],[p, 1-p]] at each step
    Initial state fixed to 0.
    """
    T = log_emit.shape[0]
    log_p_flip = np.log(np.clip(p_switch, 1e-12, 1.0))
    log_p_stay = np.log(np.clip(1.0 - p_switch, 1e-12, 1.0))

    dp = np.full((T,2), -np.inf, dtype=np.float64)
    bt = np.zeros((T,2), dtype=np.int8)

    dp[0,0] = log_emit[0,0]
    dp[0,1] = -np.inf

    for t in range(1, T):
        s, f = log_p_stay[t-1], log_p_flip[t-1]
        # -> state 0
        c0 = np.array([dp[t-1,0] + s, dp[t-1,1] + f])
        bt[t,0] = c0.argmax()
        dp[t,0] = c0[bt[t,0]] + log_emit[t,0]
        # -> state 1
        c1 = np.array([dp[t-1,0] + f, dp[t-1,1] + s])
        bt[t,1] = c1.argmax()
        dp[t,1] = c1[bt[t,1]] + log_emit[t,1]

    path = np.zeros(T, dtype=np.int8)
    path[-1] = dp[-1].argmax()
    for t in range(T-2, -1, -1):
        path[t] = bt[t+1, path[t+1]]
    return path, float(dp[-1, path[-1]])

# ---------- Build p_switch by rank from edges_df (optional helper) ----------
def switch_by_rank_from_edges(edges_df, ps_to_rank):
    """
    edges_df: index (block_start, next_block_start) with 'switch_prob'
    ps_to_rank: dict PS -> rank (int)
    Returns p_switch_rank (len = max_rank).
    """
    max_rank = max(ps_to_rank.values())
    p = np.zeros(max_rank, dtype=np.float64)  # for transitions rank i -> i+1, length T-1
    for (a, b), row in edges_df.iterrows():
        ra, rb = ps_to_rank.get(int(a)), ps_to_rank.get(int(b))
        if ra is None or rb is None: 
            continue
        if rb == ra + 1:
            p[ra] = float(row['switch_prob'])
    return p

# ---------- Main (vectorized) ----------
def infer_global_assignment_vectorized(
    rest: pd.DataFrame,         # columns: cell, PS_rank, 0, 1, M_copy, m_copy
    summary_df: pd.DataFrame,   # columns: cell, parameter (nu)
    n_blocks: int,              # max PS_rank + 1 for this chromosome
    p_switch_rank: np.ndarray,  # shape (n_blocks-1,)
    eps: float = 1e-4,
    dtype_counts=np.int32,
    dtype_float=np.float32,
):
    # Map cells to row indices (ordered by summary_df to align with nu)
    cells = summary_df['cell'].astype('category')
    cell_to_idx = {c: i for i, c in enumerate(cells.cat.categories)}
    nu = np.zeros(len(cells.cat.categories), dtype=dtype_float)
    nu[:] = summary_df.set_index('cell').loc[cells.cat.categories, 'parameter'].astype(dtype_float).values

    # Prepare arrays
    C = len(cell_to_idx)
    T = n_blocks
    A0 = np.zeros((C, T), dtype=dtype_counts)
    A1 = np.zeros((C, T), dtype=dtype_counts)
    # For CN, build read-weighted averages: sum(M * n), sum(m * n), and sum(n)
    M_num = np.zeros((C, T), dtype=np.float64)  # use higher precision for accumulation
    m_num = np.zeros((C, T), dtype=np.float64)
    Nsum  = np.zeros((C, T), dtype=np.float64)

    # Convert rest to index arrays (ignoring rows with unseen cells)
    valid = rest['cell'].isin(cell_to_idx.keys())
    r = rest.loc[valid, :]
    ridx = r['cell'].map(cell_to_idx).to_numpy()
    cidx = r['PS_rank'].astype(np.int64).to_numpy()
    v0   = r['0'].to_numpy(dtype=dtype_counts)
    v1   = r['1'].to_numpy(dtype=dtype_counts)
    n    = (v0.astype(np.float64) + v1.astype(np.float64))
    Mv   = r['M_copy'].to_numpy(dtype=np.float64)
    mv   = r['m_copy'].to_numpy(dtype=np.float64)

    # Accumulate counts
    np.add.at(A0, (ridx, cidx), v0)
    np.add.at(A1, (ridx, cidx), v1)

    # Accumulate read-weighted CN numerators & denominators
    np.add.at(M_num, (ridx, cidx), Mv * n)
    np.add.at(m_num, (ridx, cidx), mv * n)
    np.add.at(Nsum,  (ridx, cidx), n)

    # Compute per-cell×block CN as read-weighted averages; if Nsum==0, leave zeros for now
    with np.errstate(divide='ignore', invalid='ignore'):
        M = np.divide(M_num, Nsum, out=np.zeros_like(M_num), where=Nsum>0)
        m = np.divide(m_num, Nsum, out=np.zeros_like(m_num), where=Nsum>0)
    M = M.astype(dtype_float, copy=False)
    m = m.astype(dtype_float, copy=False)

    # Total counts and mask for covered entries
    N = (A0.astype(np.float64) + A1.astype(np.float64))
    covered = N > 0  # ignore cells with both 0 and 1 equal to zero

    # Build per-block log emissions by summing over cells with coverage
    # We compute only at covered positions using sparse-style indexing
    rows, cols = np.nonzero(covered)   # arrays of length nnz

    k0 = A0[rows, cols].astype(np.int64)
    k1 = A1[rows, cols].astype(np.int64)
    nn = N[rows, cols].astype(np.int64)

    # Per-entry CN fractions with epsilon handling
    Mv = M[rows, cols].astype(np.float64)
    mv = m[rows, cols].astype(np.float64)

    fracM = np.empty_like(Mv)
    fracm = np.empty_like(mv)
    # cases
    both_zero = (Mv <= 0) & (mv <= 0)
    only_M0   = (Mv <= 0) & (mv > 0)
    only_m0   = (mv <= 0) & (Mv > 0)
    mid       = ~(both_zero | only_M0 | only_m0)

    fracM[both_zero] = 0.5
    fracm[both_zero] = 0.5
    fracM[only_M0]   = eps
    fracm[only_M0]   = 1.0 - eps
    fracM[only_m0]   = 1.0 - eps
    fracm[only_m0]   = eps
    tot = (Mv[mid] + mv[mid])
    fracM[mid] = np.clip(Mv[mid] / tot, eps, 1.0 - eps)
    fracm[mid] = np.clip(mv[mid] / tot, eps, 1.0 - eps)

    # Alpha/Beta using per-cell nu
    nu_rows = nu[rows].astype(np.float64)
    alpha = np.maximum(nu_rows * fracM * nn, eps)
    beta  = np.maximum(nu_rows * fracm * nn, eps)

    # Log emissions per covered entry
    log_e0_cov = betabinom_logpmf(k0, nn, alpha, beta)  # state 0 uses allele0 counts
    log_e1_cov = betabinom_logpmf(k1, nn, alpha, beta)  # state 1 uses allele1 counts

    # Sum per block (column) using bincount
    log_emit0 = np.bincount(cols, weights=log_e0_cov, minlength=T).astype(np.float64)
    log_emit1 = np.bincount(cols, weights=log_e1_cov, minlength=T).astype(np.float64)
    log_emit  = np.stack([log_emit0, log_emit1], axis=1)  # (T,2)

    # Viterbi over blocks
    path, total_ll = viterbi_2s_global(log_emit, p_switch_rank)

    assignment_df = pd.DataFrame({
        'PS_rank': np.arange(T, dtype=int),
        'state': path.astype(int),
        'log_emit_state0': log_emit[:,0],
        'log_emit_state1': log_emit[:,1],
    })
    return assignment_df, total_ll, {'A0': A0, 'A1': A1, 'M': M, 'm': m, 'nu': nu}

for chrom in []:#['X']:  #+[str(x) for x in range(1,24)]:

    if chrom not in ['X','Y']:
        int_chrom = int(chrom)
    elif chrom =='X':
        int_chrom = 23
    elif chrom =='Y':
        int_chrom =24
    else:
        raise ValueError('chrom must be in 1 ...X Y')

    model_selection_results_folder = 'model_selection_results_20'
    files = [x for x in os.listdir(model_selection_results_folder) if x.endswith('_chosen_allelic_viterbi.tsv')]
    hap_copies = pd.DataFrame()
    for file in files:
        tst3 = pd.read_csv(f'{model_selection_results_folder}/{file}',sep='\t').loc[:,'cell  Chromosome  bin_500  total_state  allele_state'.split()]
        tst3 = tst3[tst3.Chromosome==int_chrom]
        if len(hap_copies)==0:
            hap_copies = tst3
        else:
            hap_copies = pd.concat((hap_copies,tst3))
    if chrom in ['X','Y']:
        hap_copies = hap_copies.assign(Chromosome = chrom)
    #pre-process the counts table
    rest = pd.read_csv(f'10X_scBC/2.count/aggregated/phased_level_2/{chrom}_phased_level2.tsv', sep='\t')
    rest = rest[rest.PS//50000 == rest.bin_number]
    rest = rest.assign(PS_rank = rest.PS.rank(method='dense'))
    rest = rest.assign(PS_rank = rest.PS_rank.astype(int)-1)
    rest = rest.assign(cell = rest.new_cell)
    rest = rest.assign(bin_500 = rest.bin_number //10)

    # load the overdispersion parameters

    summary_df = pd.read_csv('summary_df.tsv',sep='\t')
    summary_df = summary_df.assign(parameter = 2 * summary_df.parameter)


    # dtermine the poulation major and minor copies
    hap_copies = hap_copies.assign(allele_state = [x if not pd.isna(x) else 0 for x in hap_copies.allele_state])
    hap_copies = hap_copies.assign(Z_copy = hap_copies.allele_state)
    hap_copies = hap_copies.assign(O_copy = hap_copies.total_state - hap_copies.allele_state)
    hap_summary = hap_copies.groupby('bin_500').agg({'Z_copy':'sum','O_copy':'sum'}).reset_index()
    hap_summary = hap_summary.assign(O_is_major = (hap_summary.O_copy > hap_summary.Z_copy).astype(int))
    hap_copies = hap_copies.merge(hap_summary.loc[:,'bin_500 O_is_major'.split()], on = 'bin_500')
    hap_copies = hap_copies.assign(M_copy = (hap_copies.Z_copy + hap_copies.O_is_major *(hap_copies.O_copy - hap_copies.Z_copy).astype(int)))
    hap_copies = hap_copies.assign(m_copy = hap_copies.total_state - hap_copies.M_copy)


    # merge copy numbers to the dataframe

    rest = rest.merge(hap_copies.loc[:,'cell Chromosome bin_500  m_copy M_copy'.split()], on = 'cell Chromosome bin_500'.split())
    PSs = sorted(rest.PS.unique())

    # read shapeit results

    shp = pd.read_csv(f'10X_scBC/1.hpt/breast_tissue_A_2k_possorted_bam/{chrom}/{chrom}.shapeit.vcf.gz', sep='\t', comment='#', header=None)
    columns = 'Chromosome POS ID REF ALT Score FILTER INFO FORMAT Sample'.split()
    shp = shp.rename(columns={i: x for i, x in enumerate(columns)})
        # Process shapeit VCF
    shpt = shp.loc[:, 'Chromosome POS Sample INFO'.split()].rename(columns={'Sample': 'ShapeitGT'})


    # find the switch error probabilities

    edges_df, probs = switch_probs_adjacent(shpt=shpt, PSs = PSs[:10])

    ps_to_rank = rest.groupby('PS').agg({'PS_rank':lambda x:x.iloc[0]})['PS_rank'].to_dict()
    p_switch_rank = switch_by_rank_from_edges(edges_df, ps_to_rank)
    n_blocks = rest['PS_rank'].max() + 1
    assignment_df, total_ll, extra = infer_global_assignment_vectorized(
        rest=rest,
        summary_df=summary_df,
        n_blocks=n_blocks,                # inferred from PS_rank
        p_switch_rank=p_switch_rank,
        eps=0.03
    )
    PS_inferred = assignment_df.set_index('PS_rank')['state'].to_dict()
    rest = rest.assign(ml_state = [PS_inferred[x] for x in rest.PS_rank])
    rest = rest.assign(new_0 = (rest['0'] + rest.ml_state * (rest['1']-rest['0'])))
    rest = rest.assign(new_1 = (rest['0'] + rest.ml_state * (rest['1']-rest['0'])))
    rest = rest.assign(new_0 = (rest['1'] + rest.ml_state * (rest['0']-rest['1'])))
    rr = rest.groupby('bin_number Region'.split()).agg({'new_0':'sum', 'new_1':'sum'}).reset_index()
    rr = rr.assign(AF = rr.new_1/(rr.new_1+rr.new_0))
    px.scatter(rr, x='bin_number' , y = 'AF' , color = 'Region').write_html(f'{chrom}_newestest.html')
    rr = rest.groupby('cell bin_number Region'.split()).agg({'new_0':'sum', 'new_1':'sum'}).reset_index()
    rr.to_csv(f'{chrom}_newestest.tsv',sep='\t', index=False)

