
import numpy as np
import pandas as pd
import cvxpy as cp
import math
from typing import Sequence, Tuple
from math import lgamma, isfinite

from scipy.stats import betabinom
from scipy.special import digamma, polygamma, betaln, gammaln, logsumexp

# Alias for compatibility with user's code that references psi
psi = digamma

# ----------------------
# Provided functions
# ----------------------

def update_v_newton(sequence, states, C, N, v0=10.0, max_iter=30, tol=1e-8):
    """
    Update v by Newton's method, exploiting concavity of the log-likelihood.
    """
    sequence = np.asarray(sequence)
    states = np.asarray(states)
    C = np.asarray(C, dtype=float)
    k = len(C)

    # Precompute per-state histograms to exploit repeats
    uniq_x, counts, T_per_state = [], [], np.zeros(k, dtype=int)
    for i in range(k):
        x_i = sequence[states == i]
        T_per_state[i] = len(x_i)
        if len(x_i) > 0:
            u, cnt = np.unique(x_i, return_counts=True)
            uniq_x.append(u); counts.append(cnt)
        else:
            uniq_x.append(np.array([], dtype=int)); counts.append(np.array([], dtype=int))

    v = float(v0)

    for _ in range(max_iter):
        ll, g, H = 0.0, 0.0, 0.0
        for i in range(k):
            if T_per_state[i] == 0:
                continue
            Ci, Bi = C[i], N - C[i]
            a0, b0, s0 = v*Ci, v*Bi, v*N

            u, cnt = uniq_x[i], counts[i]

            # Grad/Hess contributions
            psi_z   = digamma(u + a0)
            psi_w   = digamma((N - u) + b0)
            psi_sum = digamma(N + s0)
            psi_a0  = digamma(a0)
            psi_b0  = digamma(b0)
            psi_s0  = digamma(s0)

            g += np.sum(cnt * (Ci*(psi_z - psi_sum) + Bi*(psi_w - psi_sum)))
            g -= T_per_state[i]*(Ci*(psi_a0 - psi_s0) + Bi*(psi_b0 - psi_s0))

            psi1_z   = polygamma(1, u + a0)
            psi1_w   = polygamma(1, (N - u) + b0)
            psi1_sum = polygamma(1, N + s0)
            psi1_a0  = polygamma(1, a0)
            psi1_b0  = polygamma(1, b0)
            psi1_s0  = polygamma(1, s0)

            H += np.sum(cnt * (Ci**2*psi1_z + Bi**2*psi1_w - (N**2)*psi1_sum))
            H -= T_per_state[i]*(Ci**2*psi1_a0 + Bi**2*psi1_b0 - (N**2)*psi1_s0)

        step = -g / H  # concavity ⇒ H < 0
        v_new = v + step

        # enforce positivity
        if v_new <= 0:
            v_new = v / 2.0

        if abs(v_new - v)/max(v,1) < tol:
            return v_new
        v = v_new
        if not math.isfinite(v) or v > 10:
            v = 10

    return v


def compute_log_emissions(sequence, C, N, v):
    """
    Compute log emission probabilities (log PMF) for each time t and each state i,
    exploiting repeated sequence items.

    Returns:
        log_probs: shape (T, k)
    """
    sequence = np.asarray(sequence)
    T = len(sequence)
    k = len(C)

    # Step 1: unique values and inverse index mapping
    unique_x, inverse = np.unique(sequence, return_inverse=True)

    # Step 2: compute emissions only for unique values
    log_probs_unique = np.zeros((len(unique_x), k))

    for i in range(k):
        a = v * C[i]
        b = v * (N - C[i])
        log_probs_unique[:, i] = betabinom.logpmf(unique_x, N, a, b)

    # Step 3: map back to full sequence
    log_probs = log_probs_unique[inverse, :]
    return log_probs


def construct_matrix_A(X, C, N, v):
    X = np.asarray(X)
    C = np.asarray(C)
    alpha = v * C
    beta = v * (N - C)
    A = np.zeros((len(X), len(C)))
    for i, x in enumerate(X):
        A[i, :] = betabinom.pmf(x, N, alpha, beta)
    return A


def solve_sparse_system_from_dict(C, k, epsilon, R, N, v, l1_penalty=0.01):
    X = np.array(sorted(R.keys()))
    Z = np.array([R[x] for x in X], dtype=float)

    A = construct_matrix_A(X, C, N, v)

    Y = cp.Variable(k)

    # Ignore Y[0] in L1 penalty
    objective = cp.Minimize(cp.sum_squares(A @ Y - Z) + l1_penalty * cp.norm1(Y[1:]))

    constraints = [Y >= 0]

    prob = cp.Problem(objective, constraints)
    prob.solve()

    return Y.value, A, C, X, Z


def viterbi_decode(log_emissions, log_trans):
    """
    Viterbi decoding with support for stationary and time-varying transition matrices.

    Parameters:
    - log_emissions: (T, k) log emission probabilities
    - log_trans: (k, k) or (T-1, k, k) log transition matrix/matrices

    Returns:
    - best_path: most probable state sequence (T,)
    - log_likelihood: log prob of best path
    - log_emission_sum: sum of emission log-probs along best path
    """
    n_obs, n_states = log_emissions.shape
    time_varying = log_trans.ndim == 3 and log_trans.shape[0] == n_obs - 1

    dp = np.full((n_obs, n_states), -np.inf)
    backpointer = np.zeros((n_obs, n_states), dtype=int)

    # Assume uniform prior over initial states
    dp[0] = log_emissions[0]

    for t in range(1, n_obs):
        for j in range(n_states):
            trans_probs = log_trans[t - 1][:, j] if time_varying else log_trans[:, j]
            transition_scores = dp[t - 1] + trans_probs
            best_prev_state = np.argmax(transition_scores)
            dp[t, j] = transition_scores[best_prev_state] + log_emissions[t, j]
            backpointer[t, j] = best_prev_state

    # Backtrace to get best path
    best_path = np.zeros(n_obs, dtype=int)
    best_path[-1] = np.argmax(dp[-1])
    for t in reversed(range(1, n_obs)):
        best_path[t - 1] = backpointer[t, best_path[t]]

    # Compute total log-likelihood of best path
    log_likelihood = np.max(dp[-1])

    # Compute emission and transition log-probs for best path
    log_emission_sum = log_emissions[np.arange(n_obs), best_path].sum()

    return best_path, log_likelihood, log_emission_sum


def generate_C_array(c, k, epsilon, custom_last_item=-1):
    C = np.zeros(k, dtype=float)
    C[0] = epsilon * c
    for i in range(1,k):
        C[i] = (i) * c
    if custom_last_item>0:
        C[-1] = custom_last_item
    return C


def annotate_loh_bins(
    tst: pd.DataFrame,
    loh_bed_path: str,
    bin_size: int = 50_000,
    chrom_col: str = "Chromosome",
    bin_col: str = "bin_number",
    out_col: str = "is_loh",
) -> pd.DataFrame:
    """
    Add a boolean column marking whether each (Chromosome, bin_number) bin
    overlaps any LOH interval from a BED file (assumed 0-based, half-open [start,end)).
    """
    def _norm_chr(s: pd.Series) -> pd.Series:
        s = s.astype(str).str.strip()
        s = s.str.replace(r"^chr", "", regex=True)
        s = s.str.replace(r"^0+", "", regex=True)
        return s.replace({"X": "23", "Y": "24"})

    loh = pd.read_csv(
        loh_bed_path,
        sep=r"\s+",
        usecols=[0, 1, 2],
        names=["Chromosome", "start", "end"],
        header=None,
        comment="#",
        engine="python",
        dtype={"Chromosome": "string", "start": "int64", "end": "int64"},
    )
    loh["Chromosome"] = _norm_chr(loh["Chromosome"])

    bins = tst[[chrom_col, bin_col]].drop_duplicates().copy()
    bins[chrom_col] = _norm_chr(bins[chrom_col]).astype(int)
    bins["bin_start"] = bins[bin_col].astype("int64") * int(bin_size)
    bins["bin_end"]   = bins["bin_start"] + int(bin_size)

    out_chunks = []
    for chrom, sub in bins.groupby(chrom_col, group_keys=False):
        loh_chr = loh.loc[loh["Chromosome"] == chrom, ["start", "end"]]
        if loh_chr.empty:
            sub[out_col] = False
        else:
            starts_sorted = np.sort(loh_chr["start"].to_numpy("int64"))
            ends_sorted   = np.sort(loh_chr["end"].to_numpy("int64"))
            bstart = sub["bin_start"].to_numpy("int64")
            bend   = sub["bin_end"].to_numpy("int64")
            left_counts  = np.searchsorted(starts_sorted, bend, side="left")
            right_counts = np.searchsorted(ends_sorted,   bstart, side="right")
            sub[out_col] = (left_counts - right_counts) > 0

        out_chunks.append(sub[[chrom_col, bin_col, out_col]])

    loh_flags = pd.concat(out_chunks, ignore_index=True)
    out = tst.merge(loh_flags, on=[chrom_col, bin_col], how="left")
    out[out_col] = out[out_col].fillna(False).astype(bool)
    return out


def truncated_bb_divergence(
    N: int,
    avg_counts: float,
    v: float,
    *,
    alt_scale: float = 0.75,
    max_mult: float = 10.0,
    eps: float = 1e-12,
) -> float:
    """
    Compute D = sum_k p_trunc(k) * (log p(k) - log q(k))
    """
    avg_counts = float(np.clip(avg_counts, 0.0, float(N)))
    alt_counts = float(np.clip(avg_counts * alt_scale, 0.0, float(N)))

    alpha1 = max(v * avg_counts, eps)
    beta1  = max(v * (N - avg_counts), eps)
    alpha2 = max(v * alt_counts, eps)
    beta2  = max(v * (N - alt_counts), eps)

    Kmax = int(min(N, np.round(avg_counts * max_mult)))
    ks = np.arange(Kmax + 1, dtype=int)

    logp = betabinom.logpmf(ks, N, alpha1, beta1)
    logq = betabinom.logpmf(ks, N, alpha2, beta2)
    #logq = np.where(np.isfinite(logq), np.log(np.finfo(float).tiny), logq)  # guard not needed if finite

    lse_p = logsumexp(logp)
    p_trunc = np.exp(logp - lse_p)

    D = float(np.sum(p_trunc * (logp - logq)))
    return D


def build_log_trans_from_truncated_bb(
    C,
    N: int,
    avg_counts: float,
    v: float,
    *,
    param: float = 3.0,
    alt_scale: float = 0.75,
    max_mult: float = 10.0,
    eps: float = 1e-12,
):
    """
    Construct an unnormalized log transition matrix using the truncated-BB divergence D:
      off-diagonal = -param * D, diagonal = 0.
    """
    C = np.asarray(C)
    K = int(C.size)
    if K == 0:
        return np.zeros((0, 0), dtype=float), {'D': 0.0, 'leave_penalty': 0.0}
    if K == 1:
        return np.zeros((1, 1), dtype=float), {'D': 0.0, 'leave_penalty': 0.0}

    D = truncated_bb_divergence(
        N=N, avg_counts=avg_counts, v=v,
        alt_scale=alt_scale, max_mult=max_mult, eps=eps
    )
    leave_penalty = -param * D
    log_trans = np.full((K, K), leave_penalty, dtype=float)
    np.fill_diagonal(log_trans, 0.0)
    return log_trans, {'D': D, 'leave_penalty': leave_penalty}


def _log_beta(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)

def _log_choose(n: int, k: int) -> float:
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

def _ll(c: float, x: Sequence[int], C: Sequence[float], N: int, v: float) -> float:
    s = 0.0
    for xi, Ci in zip(x, C):
        a = v * c * Ci
        b = v * (N - c * Ci)
        if a <= 0.0 or b <= 0.0:
            return float("-inf")
        s += _log_choose(N, xi)
        s += _log_beta(xi + a, (N - xi) + b) - _log_beta(a, b)
    return s

def newton_c_beta_binomial(
    x: Sequence[int],
    C: Sequence[float],
    N: int,
    v: float,
    c0: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 1,
    backtrack_steps: int = 60,
    backtrack_shrink: float = 0.5,
) -> Tuple[float, float, int]:
    """
    Maximize sum log Beta-Binomial(x_i | N, alpha_i=v*c*C_i, beta_i=v*(N-c*C_i))
    using Newton steps with backtracking line search.
    """
    if N <= 0 or v <= 0:
        raise ValueError("Require N>0 and v>0.")
    if len(x) != len(C):
        raise ValueError("x and C must have the same length.")
    if any((xi < 0 or xi > N) for xi in x):
        raise ValueError("Each x_i must satisfy 0 <= x_i <= N.")
    if any(Ci == 0 for Ci in C):
        raise ValueError("C_i=0 makes alpha_i=0 for any c; drop those rows or reparameterize.")
    sgns = {1 if Ci > 0 else -1 for Ci in C}
    if len(sgns) > 1:
        raise ValueError("Mixed-sign C not supported with a single c (positivity fails).")

    trigamma = lambda z: polygamma(1, z)

    c = float(c0)
    ll = _ll(c, x, C, N, v)
    if ll == float("-inf"):
        step_dir = 1.0 if next(iter(sgns)) > 0 else -1.0
        for _ in range(200):
            c += 0.01 * step_dir
            ll = _ll(c, x, C, N, v)
            if ll != float("-inf"):
                break
        if ll == float("-inf"):
            raise ValueError("Could not find a feasible starting point near c0.")

    for it in range(1, max_iter + 1):
        # Compute gradient g and Hessian H (H <= 0 for concave objective)
        g = 0.0
        H = 0.0
        feasible = True
        for xi, Ci in zip(x, C):
            a = v * c * Ci
            b = v * (N - c * Ci)
            if a <= 0.0 or b <= 0.0:
                feasible = False
                break
            dpsi_a = psi(a + xi) - psi(a)
            dpsi_b = psi(b + (N - xi)) - psi(b)
            g += v * Ci * (dpsi_a - dpsi_b)

            t1 = polygamma(1, a + xi) - polygamma(1, a)
            t2 = polygamma(1, b + (N - xi)) - polygamma(1, b)
            H += (v * Ci) ** 2 * (t1 + t2)  # should be <= 0

        if not feasible or not np.isfinite(g) or not np.isfinite(H) or H >= 0.0:
            break

        step = g / H
        t = 1.0
        improved = False
        for _ in range(backtrack_steps):
            c_try = c - t * step
            ll_try = _ll(c_try, x, C, N, v)
            if ll_try > ll and ll_try != float("-inf"):
                c, ll = c_try, ll_try
                improved = True
                break
            t *= backtrack_shrink

        if not improved or abs(t * step) <= tol * (1.0 + abs(c)):
            return c, ll, it

    return c, ll, it


def gc_correct_counts(
    tst: pd.DataFrame,
    gc_col: str = "gc",
    counts_col: str = "counts",
    state_col: str = "total_state",
    frac: float = 0.3,
    eligible_mask: pd.Series  = None,
    use_mode_state: bool = True,
    round_counts: bool = True,
    drop_nonpositive: bool = False,
    inplace: bool = True,
):
    """
    GC-correct read counts via LOESS (statsmodels.lowess).
    """
    import statsmodels.api as sm

    df = tst if inplace else tst.copy()

    # Determine eligible rows
    if eligible_mask is None:
        if use_mode_state:
            if state_col not in df.columns:
                raise KeyError(f"Column '{state_col}' not found but use_mode_state=True.")
            mode_vals = df[state_col].mode(dropna=True)
            if mode_vals.empty:
                raise ValueError("No mode state available for GC correction.")
            C = mode_vals.iat[0]
            eligible_mask = (df[state_col] == C)
        else:
            eligible_mask = pd.Series(True, index=df.index)

    elig = df.loc[eligible_mask].dropna(subset=[gc_col, counts_col])
    if elig.empty:
        raise ValueError("No eligible rows available for LOESS fitting.")

    # Fit LOESS on eligible rows
    lowess = sm.nonparametric.lowess
    pairs = lowess(elig[counts_col].to_numpy(), elig[gc_col].to_numpy(),
                   frac=frac, return_sorted=True)
    x_fit = pairs[:, 0]
    y_fit = pairs[:, 1]

    if len(np.unique(x_fit)) < 2:
        raise ValueError("LOESS fit failed: not enough unique GC values in eligible rows.")

    # Predict smooth for ALL rows via 1D interpolation over GC
    x_all = df[gc_col].to_numpy()
    y_pred = np.interp(x_all, x_fit, y_fit)  # uses edge values outside range

    eps = np.finfo(float).eps
    y_pred_safe = np.where(y_pred <= 0, eps, y_pred)

    scale = float(np.mean(y_fit))
    corrected = df[counts_col].to_numpy() / y_pred_safe * scale

    if round_counts:
        corrected = np.round(corrected)

    df[counts_col] = corrected

    if drop_nonpositive:
        to_keep = df[counts_col] > 0
        if inplace:
            tst.drop(index=df.index[~to_keep], inplace=True)
            return None
        else:
            return df.loc[to_keep].copy()

    return None if inplace else df
