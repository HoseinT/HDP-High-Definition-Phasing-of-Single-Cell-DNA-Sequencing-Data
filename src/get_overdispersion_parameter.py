import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln
import os

"""input data frame is the result of counting phased reads, it has columns 0 and 1 for the allelic
counts and Chromosome and bin_500 columns for chromosome and bin"""

res = pd.read_csv('10X_scBC/2.count/aggregated/500k/merged_latest.tsv.gz', sep='\t', compression='gzip')




def compute_af_stable_params_median_with_count(df, window=10, threshold=0.06):                                                                                                                                    
    results = []                                                                                                                                                                                                  
    for cell, group in df.groupby("cell"):                                                                                                                                                                        
        group = group.sort_values(["Chromosome", "bin_500c"]).copy()                                                                                                                                              
                                                                                                                                                                                                                  
        # Compute rolling sums for AF_sliding per Chromosome                                                                                                                                                      
        group["A_sum"] = (                                                                                                                                                                                        
            group.groupby("Chromosome")["0"]                                                                                                                                                                      
            .transform(lambda x: x.rolling(window=window, center=True, min_periods=1).sum())                                                                                                                      
        )                                                                                                                                                                                                         
        group["B_sum"] = (                                                                                                                                                                                        
            group.groupby("Chromosome")["1"]                                                                                                                                                                      
            .transform(lambda x: x.rolling(window=window, center=True, min_periods=1).sum())                                                                                                                      
        )                                                                                                                                                                                                         
                                                                                                                                                                                                                  
        group["AF_sliding"] = group["B_sum"] / (group["A_sum"] + group["B_sum"])                                                                                                                                  
                                                                                                                                                                                                                  
        # Compute deviation from 0.5                                                                                                                                                                              
        group["AF_dev"] = np.abs(group["AF_sliding"] - 0.5)                                                                                                                                                       
                                                                                                                                                                                                                  
        # Compute median deviation over sliding window                                                                                                                                                            
        group["AF_dev_median"] = (                                                                                                                                                                                
            group.groupby("Chromosome")["AF_dev"]                                                                                                                                                                 
            .transform(lambda x: x.rolling(window=window, center=True, min_periods=1).median())                                                                                                                   
        )                                           

        # Define AF_stable using median deviation                                                        
        group["AF_stable"] = (group["AF_dev_median"] < threshold).astype(int)                            

        # Count number of stable bins               
        num_stable_bins = group["AF_stable"].sum()                                                       

        # Extract X for parameter estimation        
        X = group[group["AF_stable"] > 0].loc[:, ["0", "1"]].values.T                                    
        if X.shape[1] == 0:                         
            result = np.nan                         
        else:                                       
            x1, x2 = X[0], X[1]                     

            def neg_log_likelihood(c):              
                if c <= 0:                          
                    return np.inf                   
                alpha = c * (x1 + x2)/2.0               
                beta = c * (x1 + x2)/2.0                
                term1 = betaln(x1 + alpha, x2 + beta)                                                    
                term2 = betaln(alpha, beta)         
                return -np.sum(term1 - term2)       

            result = minimize_scalar(neg_log_likelihood, bounds=(1e-5, 100000), method='bounded').x                                                                                                               

        results.append({"cell": cell, "parameter": result, "num_stable_bins": num_stable_bins})          
    return pd.DataFrame(results)     


summary_df = compute_af_stable_params_median_with_count(res)


def get_parameter(new_counts, pervious_allelic_results, previous_total_results):
    rr = new_counts
    tst3 = pervious_allelic_results
    tst2 = previous_total_results
    #tst3 =  tst3.merge(tst2.loc[:,'cell Chromosome bin_500 icounts'.split()], on = 'cell Chromosome bin_500'.split())
    #threshold = sorted(tst3.icounts)[-50]
    #tst3 = tst3[tst3.icounts>threshold]
    rr = rr.assign(bin_500 = rr.bin_number//10)  
    rr = rr.groupby('Chromosome bin_500'.split()).agg({'new_1':'sum', 'new_0':'sum'}).reset_index() 
    df = rr.merge(tst3.rename(columns ={'new_0':'old_0','new_1':'old_1'}), on ='Chromosome bin_500'.split()) 
    #print(df.columns)
    shall_swap = df.groupby('Chromosome seg_id allele_state'.split()).apply(lambda x:(x.new_1.sum()>x.new_0.sum()).astype(int), include_groups = False).reset_index().rename(columns={0:'shall_swap'})
    df = df.merge(shall_swap, on  = 'Chromosome seg_id allele_state'.split())
    df = df.rename(columns = {'new_1':'n1','new_0':'n0'})
    df = df.assign(new_1 = df.n1 - df.shall_swap * (df.n0 - df.n1))
    df = df.assign(new_0 = df.n0 - df.shall_swap * (df.n1 - df.n0))
    df = df.assign(C0 = [0 if pd.isna(x) else x for x in df.allele_state])
    df = df.assign(C1 = df.total_state - df.allele_state)
    df = df[(df.C0>0) & (df.C1>0)]
    X = df.loc[:, ["new_0", "new_1"]].values.T
    C = df.loc[:, ["C0", "C1"]].values.T
    c1,c2 = C[0],C[1]
    x1, x2 = X[0], X[1]
    def neg_log_likelihood(c):              
        if c <= 0:                           
            return np.inf                    
        alpha = c * (x1 + x2)*c1/(c1+c2)               
        beta = c * (x1 + x2)*c2/(c1+c2)                
        term1 = betaln(x1 + alpha, x2 + beta)                                                     
        term2 = betaln(alpha, beta)         
        return -np.sum(term1 - term2)
    result = minimize_scalar(neg_log_likelihood, bounds=(1e-4, 1000), method='bounded').x    
    return result

def update_overdisp_parameters_later_rounds(summary_df, model_selection_folder,per_cell_counts_folder):
    results = []
    for tst_cell in summary_df.cell:
        if os.path.exists(f'{model_selection_folder}/{tst_cell}_chosen_allelic_viterbi.tsv'
                          ) and os.path.exists(f'{per_cell_counts_folder}/{tst_cell}.tsv.gz'
                        ) and os.path.exists(f'{model_selection_folder}/{tst_cell}_chosen_total_viterbi.tsv'):
            new_counts = pd.read_csv(f'{per_cell_counts_folder}/{tst_cell}.tsv.gz', sep='\t')
            pervious_allelic_results = pd.read_csv(f'{model_selection_folder}/{tst_cell}_chosen_allelic_viterbi.tsv',sep='\t')
            previous_total_results = pd.read_csv(f'{model_selection_folder}/{tst_cell}_chosen_total_viterbi.tsv',sep='\t')
            try:
                parameter = get_parameter(new_counts, pervious_allelic_results, previous_total_results)
                results.append({'cell':tst_cell, 'parameter':parameter})
            except:
                print(f"error occured when findin parameter for cell {tst_cell}")
                continue
    return pd.DataFrame(results)


def dirichlet_multinomial_log_likelihood_simple(x, s, c, baseline):
    """
    Log-likelihood of X ~ DirMult(alpha = c * baseline * s)
    
    Parameters
    ----------
    x : array-like
        Observed counts (length n)
    s : array-like
        Total state values (length n), matched to x
    c : float
        Scalar concentration multiplier (c > 0)
    baseline : float
        Scalar baseline = sum(x) / sum(s)
    
    Returns
    -------
    float
        Log-likelihood
    """
    x = np.asarray(x, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    alpha = c * baseline * s
    alpha0 = np.sum(alpha)
    N = np.sum(x)

    ll = gammaln(alpha0) - gammaln(N + alpha0)
    ll += np.sum(gammaln(x + alpha) - gammaln(alpha))
    return ll

def optimize_c_dirichlet_multinomial(x, s, bounds=(1e-3, 100)):
    """
    Find c maximizing the DirMult log-likelihood.
    
    Returns:
    - best_c : float
    - best_log_likelihood : float
    - baseline : float
    """
    baseline = np.sum(x) / np.sum(s)

    def neg_ll(c):
        return -dirichlet_multinomial_log_likelihood_simple(x, s, c, baseline)

    result = minimize_scalar(neg_ll, bounds=bounds, method='bounded')
    best_c = result.x
    best_ll = -result.fun
    return best_c, best_ll, baseline

                
def get_parameter_new(new_all_counts):
    tst2 = new_all_counts
    filtered = tst2[(tst2['icounts'] > 0) & (tst2['total_state'] > 0)]
    best_c, best_ll, baseline = optimize_c_dirichlet_multinomial(filtered.icounts, filtered.total_state)
    return best_c

def update_overdisp_parameters_later_rounds_new(summary_df, model_selection_folder):
    results = []
    for tst_cell in summary_df.cell:
        if os.path.exists(f'{model_selection_folder}/{tst_cell}_chosen_total_viterbi.tsv'):
            new_counts = pd.read_csv(f'{model_selection_folder}/{tst_cell}_chosen_total_viterbi.tsv',sep='\t')
            try:
                parameter = get_parameter_new(new_counts)
                results.append({'cell':tst_cell, 'parameter':parameter})
            except:
                print(f"error occured when findin parameter for cell {tst_cell}")
                continue
    return pd.DataFrame(results)



