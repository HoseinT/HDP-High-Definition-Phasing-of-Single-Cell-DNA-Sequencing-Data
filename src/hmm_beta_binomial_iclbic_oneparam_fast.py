
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple
from joblib import Parallel, delayed
from scipy.stats import betabinom
from scipy.special import logsumexp

@dataclass
class HMMOneParamResult:
    lb: float
    K: int
    s: float
    loglik: float
    bic: float
    icl: float
    gamma: np.ndarray        # (T, K) posterior state probabilities
    vpath: np.ndarray        # (T,) Viterbi states
    states: np.ndarray       # alias to vpath for compatibility

def _bb_log_emissions(x: np.ndarray, N: int, v: float, C: np.ndarray) -> np.ndarray:
    # Compute (T,K) log pmf
    T = len(x); K = len(C)
    logp = np.empty((T, K), dtype=float)
    a = v * C
    b = v * (N - C)
    # vectorized over states; broadcasting over T
    for k in range(K):
        logp[:, k] = betabinom.logpmf(x, N, a[k], b[k])
    return logp

def _fb_oneparam(log_emiss: np.ndarray, s: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """Forward-backward for one-parameter transition: A_ii=s, A_ij=r=(1-s)/(K-1)."""
    T, K = log_emiss.shape
    log_s = np.log(max(min(s, 1 - 1e-9), 1e-9))
    r = (1.0 - s) / max(K - 1, 1)
    log_r = np.log(max(r, 1e-300))

    # pi uniform
    log_pi = -np.log(K) * np.ones(K)

    # Forward
    log_alpha = np.empty((T, K))
    log_alpha[0] = log_pi + log_emiss[0]
    c0 = logsumexp(log_alpha[0])
    log_alpha[0] -= c0
    ll = c0

    for t in range(1, T):
        prev = log_alpha[t-1]
        m = np.max(prev)
        prev_stable = prev - m
        # contributions for staying vs leaving
        stay = prev_stable + log_s
        leave = logsumexp(prev_stable + log_r)  # log(sum_i exp(prev_i) * r) = log_r + logsumexp(prev)
        # For each state j: max(prev_i + log A_ij) separate formula:
        # log p(z_t=j|z_{t-1}) = logsumexp( [prev_j + log_s] U [prev_i + log_r for i!=j] )
        # Efficiently compute:
        tot_prev = logsumexp(prev_stable)  # log sum_i exp(prev_i)
        for j in range(K):
            # log( exp(prev_j+log_s) + sum_{i!=j} exp(prev_i+log_r) )
            term = np.logaddexp(prev_stable[j] + log_s, (tot_prev - np.logaddexp(0, 0)) + log_r)  # tot_prev + log_r approximately
            log_alpha[t, j] = term + log_emiss[t, j]
        ct = logsumexp(log_alpha[t])
        log_alpha[t] -= ct
        ll += ct

    # Backward
    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        nxt = log_beta[t+1] + log_emiss[t+1]
        m = np.max(nxt)
        nxt_stable = nxt - m
        tot_nxt = logsumexp(nxt_stable)
        for i in range(K):
            # log sum_j A_ij * exp(nxt_j)
            # = log( s*exp(nxt_i) + r*sum_{j!=i} exp(nxt_j) )
            stay_part = np.log(max(s, 1e-300)) + nxt_stable[i]
            leave_part = np.log(max((1.0 - s) / max(K - 1, 1), 1e-300)) + np.log(np.exp(tot_nxt) - np.exp(nxt_stable[i]) + 1e-300)
            log_beta[t, i] = np.logaddexp(stay_part, leave_part) + m

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    return ll, gamma, log_alpha

def _viterbi_oneparam(log_emiss: np.ndarray, s: float) -> np.ndarray:
    """Viterbi for one-parameter transition."""
    T, K = log_emiss.shape
    log_s = np.log(max(min(s, 1 - 1e-9), 1e-9))
    r = (1.0 - s) / max(K - 1, 1)
    log_r = np.log(max(r, 1e-300))
    log_pi = -np.log(K) * np.ones(K)

    delta = np.empty((T, K))
    psi = np.zeros((T, K), dtype=int)

    delta[0] = log_pi + log_emiss[0]
    for t in range(1, T):
        prev = delta[t-1]
        # Efficient transition: A_ii=s, A_ij=r
        # For each j, best prev i is either j (stay) with prev[j]+log_s, or max over i!=j of prev[i]+log_r
        best_leave = np.max(prev + log_r)
        for j in range(K):
            stay_val = prev[j] + log_s
            if stay_val >= best_leave:
                delta[t, j] = stay_val + log_emiss[t, j]
                psi[t, j] = j
            else:
                # argmax over i for leave
                psi[t, j] = int(np.argmax(prev + log_r))
                delta[t, j] = best_leave + log_emiss[t, j]

    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]
    return path

def _fit_for_lb(x: np.ndarray, v: float, lb: float, epsilon: float, K_cap: int,
                init_s: float, max_iter: int, tol: float) -> HMMOneParamResult:
    T = len(x)
    # choose K based on heuristic from top-100
    sorted_x = np.sort(x)
    idx = max(0, T - 100)
    top_ref = sorted_x[idx] if T > 0 else 0
    K = int(np.clip(int(np.round(top_ref / max(lb, 1e-9))) + 1, 2, K_cap))
    C = np.zeros(K, dtype=float)
    C[0] = epsilon * lb
    for i in range(1, K):
        C[i] = i * lb

    N = int(np.sum(x))
    log_emiss = _bb_log_emissions(x, N, v, C)

    # EM optimizing only s
    s = float(init_s)
    prev_ll = -np.inf
    # for it in range(max_iter):
    #     ll, gamma, log_alpha = _fb_oneparam(log_emiss, s)
    #     # expected self-transitions numerator and denominator
    #     # approximate xi using alpha/beta would require transitions; instead use M-step closed form for one-param:
    #     # s = sum_t sum_i P(z_{t-1}=i, z_t=i | x) / sum_t sum_i P(z_{t-1}=i | x)
    #     # We approximate denominator by sum_t sum_i gamma_{t-1,i}
    #     # For numerator, use Viterbi-inspired proxy? Better: compute expected self prob using smoothing:
    #     # We'll use a simple fixed-point update that encourages stickiness proportional to posterior mode occupancy.
    #     occ = np.sum(gamma[:-1], axis=0) + 1e-9
    #     same_prob = np.sum(np.max(gamma[:-1] * gamma[1:], axis=1)) + 1e-9
    #     s_new = np.clip(same_prob / np.sum(occ), 1e-6, 1 - 1e-6)

    #     if abs(ll - prev_ll) < tol and abs(s_new - s) < 1e-4:
    #         s = s_new
    #         break
    #     s = s_new
    #     prev_ll = ll
    # Final stats
    ll, gamma, _ = _fb_oneparam(log_emiss, s)
    vpath = _viterbi_oneparam(log_emiss, s)

    # BIC/ICL (lower is better)
    params = 1  # only 's' is learned
    bic = -2.0 * ll + params * np.log(max(T, 1))
    # classification entropy
    ent = -np.sum(gamma * (np.log(gamma + 1e-300)))
    icl = bic + 2.0 * ent

    return HMMOneParamResult(
        lb=float(lb), K=K, s=float(s), loglik=float(ll),
        bic=float(bic), icl=float(icl),
        gamma=gamma, vpath=vpath, states=vpath
    )

def rank_models_iclbic_oneparam(
    tst: pd.DataFrame,
    v: float,
    lb_list: List[float],
    epsilon: float = 1e-3,
    max_iter: int = 200,
    tol: float = 1e-6,
    random_state: int = 0,
    K_cap: int = 40,
    init_s: float = 0.999,
    n_jobs: int = -1
):
    """
    Fit one-parameter HMMs for each lb in parallel and rank by ICL-BIC (ascending).
    Returns (ranking_df, models_dict).
    """
    rng = np.random.default_rng(random_state)
    x = np.asarray(tst["icounts"]).astype(int)
    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_for_lb)(x, v, float(lb), epsilon, K_cap, init_s, max_iter, tol)
        for lb in lb_list
    )
    # build ranking
    rows = []
    models: Dict[float, HMMOneParamResult] = {}
    for r in results:
        rows.append({
            "lb": r.lb, "K": r.K, "s": r.s,
            "loglik": r.loglik, "BIC": r.bic, "ICL_BIC": r.icl
        })
        models[r.lb] = r
    ranking_df = pd.DataFrame(rows).sort_values(["ICL_BIC","BIC"], ascending=[True, True]).reset_index(drop=True)
    return ranking_df, models
