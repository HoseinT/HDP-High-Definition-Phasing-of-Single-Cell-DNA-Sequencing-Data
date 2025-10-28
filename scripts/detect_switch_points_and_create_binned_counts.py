from itertools import product
import pandas as pd
import plotly_express as px
import numpy as np

def generate_unique_binary_arrays(n):
    result = []
    for bits in product([1, -1], repeat=n):
        if bits[0] == 1:  # Only include if the first element is +1
            result.append(list(bits))
    return result

def generate_arrays(N, two_changes_allowed=False, min_window = 3):
    result = []

    # Always include the base config: all 1s
    result.append([1] * N)

    # One-level change: flip a tail segment to -1 (still starts with 1)
    for i in range(1, N):  # start from index 1 so it always begins with 1
        arr = [1 if j < i else -1 for j in range(N)]
        arr_sum = np.sum(arr)
        if (np.abs(arr_sum) < (N- 2*(min_window-1))) or (arr_sum==N):
            result.append(arr)

    if two_changes_allowed:
        # Two-level change: flip middle segment to -1, then back to 1
        for i in range(1, N - 1):         # start of -1 segment
            for j in range(i + 1, N):     # end of -1 segment
                arr = [1] * N
                arr[i:j] = [-1] * (j - i)  # middle flipped
                # Make sure it still starts with 1
                if arr[0] == 1:
                    arr_sum = np.sum(arr)
                    if (np.abs(arr_sum) < (N- 2*(min_window-1))) or (arr_sum==N):
                        result.append(arr)
                    

    return result

def get_overal_config(tst, max_iterations=1):
    ps_ranks = sorted(tst.ps_rank.unique())
    iterations_done = 0
    num_ps = len(ps_ranks)
    init_ps = ps_ranks[0]

    overall_conf = np.ones(num_ps)
    configs = generate_arrays(num_ps)
    switches = [lambda x, config=config: config[x - init_ps] for config in configs]

    converged = False
    num_iters = 0

    while not converged:
        num_iters += 1
        print(f'Iteration {num_iters}')

        tst = tst.assign(zero_one_diff=tst['1'] - tst['0'])

        # Apply each config
        new_cols = {
            f'sswitch_{i}': tst['ps_rank'].apply(switch) * tst['zero_one_diff']
            for i, switch in enumerate(switches)
        }
        new_col_names = [f'sswitch_{i}' for i, _ in enumerate(switches)]

        tst = tst.drop(columns=[x for x in tst.columns if x in new_col_names])
        tst = pd.concat([tst, pd.DataFrame(new_cols)], axis=1)

        agg_cols = [col for col in tst.columns if col.startswith('sswitch_')]
        tstt = tst.groupby('cell')[agg_cols].sum().values * (
            tst.groupby('cell')['cell_score'].mean().values.reshape(-1, 1)
        )

        sums = np.abs(tstt).sum(axis=0)
        best_idx = np.argmax(sums)

        print(f'Max sum: {max(sums)}  Best config index: {best_idx} first_ps: {init_ps}')

        iterations_done += 1

        if best_idx == 0:  # Converged to original config
            converged = True
        else:
            if not iterations_done < max_iterations:
                converged = True
            print(best_idx, len(configs))

            chosen = configs[best_idx]
            tst['config'] = tst['ps_rank'].apply(lambda x: chosen[x - init_ps])

            mid = (tst['0'] + tst['1']) / 2.0
            diff = (tst['1'] - tst['0']) / 2.0

            tst['0'] = mid - tst['config'] * diff
            tst['1'] = mid + tst['config'] * diff
            overall_conf *= chosen

    return dict(zip(ps_ranks, overall_conf))

def assign_ps_sign_older(res, block_size=50, step_if_no_switch=25, min_distance=4):
    ps_sign = {}
    ps_ranks = sorted(res['ps_rank'].dropna().unique())
    start_idx = 0
    block_sign = 1

    while start_idx < len(ps_ranks):
        block = ps_ranks[start_idx:start_idx + block_size]
        tmp = res[res['ps_rank'].isin(block)]
        config = get_overal_config(tmp)

        # Attempt to find a valid switch point
        switch = None
        items = list(config.items())
        for i in range(min_distance, len(items) - min_distance):
            if items[i][1] != items[i - 1][1]:
                switch = items[i][0]
                break

        if switch:
            for psr in block:
                if psr < switch:
                    ps_sign[psr] = block_sign * 1
                else:
                    ps_sign[psr] = block_sign * -1
            start_idx = ps_ranks.index(switch)
            block_sign *= -1
        else:
            # No valid switch, assign full block and move forward
            for psr in block:
                if psr not in ps_sign:
                    ps_sign[psr] = block_sign
            start_idx += step_if_no_switch

    return ps_sign

def assign_ps_sign(res, block_size=100):
    ps_sign = {}
    ps_ranks = sorted(res['ps_rank'].dropna().unique())
    total_blocks = len(ps_ranks)
    block_sign = 1
    m_idx = 0
    skip_first_n = 0

    while m_idx < total_blocks:
        window_blocks = ps_ranks[m_idx: m_idx + block_size]
        if len(window_blocks) < block_size:
            # Not enough blocks for a full window
            for psr in window_blocks:
                if psr not in ps_sign:
                    ps_sign[psr] = block_sign
            break

        # Optionally skip first 26 blocks if backtracked
        eval_blocks = window_blocks[skip_first_n:]
        tmp = res[res['ps_rank'].isin(eval_blocks)]

        config = get_overal_config(tmp)  # dict {ps_rank: 1 or -1}
        config_items = list(config.items())

        # Find first switch point (where value flips)
        switch_ps_rank = None
        for i in range(1, len(config_items)):
            if config_items[i][1] != config_items[i - 1][1]:
                switch_ps_rank = config_items[i][0]
                break

        if switch_ps_rank is not None and switch_ps_rank in window_blocks:
            k_global_index = window_blocks.index(switch_ps_rank)

            if 25 < k_global_index < 75:
                # Valid switch point
                for psr in window_blocks[:k_global_index]:
                    if psr not in ps_sign:
                        ps_sign[psr] = block_sign
                for psr in window_blocks[k_global_index:]:
                    if psr not in ps_sign:
                        ps_sign[psr] = -block_sign
                block_sign *= -1
                m_idx = ps_ranks.index(window_blocks[k_global_index])
                skip_first_n = 0

            elif k_global_index <= 25:
                backtrack_ps_rank = window_blocks[max(0, k_global_index - 25)]
                m_idx = ps_ranks.index(backtrack_ps_rank)
                skip_first_n = 25

            else:  # k_global_index >= 75
                for psr in window_blocks:
                    if psr not in ps_sign:
                        ps_sign[psr] = block_sign
                m_idx += 49
                skip_first_n = 0

        else:
            # No switch found — assign entire window and move forward
            for psr in window_blocks:
                if psr not in ps_sign:
                    ps_sign[psr] = block_sign
            m_idx += 49
            skip_first_n = 0

    return ps_sign



def get_overal_config_matrix(D):
    """
    D: array of shape (num_cells, num_ps), where D = A1 - A0
    Returns: config vector of shape (num_ps,), with values ±1
    """
    num_cells, num_ps = D.shape
    scores = np.empty(num_ps)

    for k in range(num_ps):
        left = D[:, :k+1].sum(axis=1)
        right = D[:, k+1:].sum(axis=1)
        imbalance = np.abs(left - right)
        scores[k] = imbalance.sum()

    best_k = np.argmax(scores)

    config = np.ones(num_ps, dtype=int)
    config[best_k + 1:] = -1

    return config
def df_to_matrices_fast(df):
    """
    Convert a DataFrame with columns ['cell', 'ps_rank', '0', '1']
    into two dense matrices A0, A1 of shape (num_cells, num_ps)
    Assumes ps_rank is already integer-encoded.
    """
    df = df.copy()
    df['cell'] = df['cell'].astype('category')

    # Encode cell as categorical index
    cell_idx = df['cell'].cat.codes.to_numpy()
    ps_idx = df['ps_rank'].to_numpy().astype(int)

    num_cells = df['cell'].nunique()
    num_ps = df['ps_rank'].max() + 1  # assuming dense ranks

    A0 = np.zeros((num_cells, num_ps), dtype=np.float32)
    A1 = np.zeros((num_cells, num_ps), dtype=np.float32)

    np.add.at(A0, (cell_idx, ps_idx), df['0'].to_numpy())
    np.add.at(A1, (cell_idx, ps_idx), df['1'].to_numpy())

    # Get ps_ranks in correct order and cell IDs
    ps_ranks = np.arange(num_ps)
    cell_ids = df['cell'].cat.categories.to_numpy()

    return A0, A1, cell_ids, ps_ranks

def assign_ps_sign_numpy(A0, A1, ps_ranks, window_size=100):
    """
    Sliding-window phasing using difference matrix D = A1 - A0.
    window_size: must be divisible by 4 (i.e., 4k)
    Returns: dict {ps_rank: ±1}
    """
    assert window_size % 4 == 0, "Window size must be a multiple of 4 (4k)"
    
    num_cells, total_blocks = A0.shape
    ps_sign = np.ones(total_blocks, dtype=int)
    block_sign = 1
    m_idx = 0
    skip_first_n = 0

    # Derived parameters
    center_low = window_size // 4       # e.g., 25 for W=100
    center_high = 3 * window_size // 4  # e.g., 75
    backtrack_offset = center_low   # e.g., 26
    advance_step = window_size // 2 - 1 # e.g., 49

    while m_idx < total_blocks:
        end_idx = m_idx + window_size
        if end_idx > total_blocks:
            break  # not enough blocks left for full window

        idx_range = np.arange(m_idx, end_idx)
        eval_range = idx_range[skip_first_n:]

        A0_block = A0[:, eval_range]
        A1_block = A1[:, eval_range]
        D_block = A1_block - A0_block
        config = get_overal_config_matrix(D_block)

        # Find switch point
        switch_idx = None
        for i in range(1, len(config)):
            if config[i] != config[i - 1]:
                switch_idx = i
                break

        if switch_idx is not None:
            switch_global_idx = eval_range[switch_idx]
            switch_window_pos = switch_global_idx - m_idx

            if center_low < switch_window_pos < center_high:
                # Valid switch
                ps_sign[m_idx:switch_global_idx] = block_sign
                ps_sign[switch_global_idx:end_idx] = -block_sign
                block_sign *= -1
                m_idx = switch_global_idx
                skip_first_n = 0

            elif switch_window_pos <= center_low:
                m_idx = max(0, switch_global_idx - backtrack_offset)
                skip_first_n = backtrack_offset

            else:  # switch_window_pos >= center_high
                ps_sign[m_idx:end_idx] = block_sign
                m_idx += advance_step
                skip_first_n = 0
        else:
            # No switch found
            ps_sign[m_idx:end_idx] = block_sign
            m_idx += advance_step
            skip_first_n = 0

    return dict(zip(ps_ranks, ps_sign))


def assign_switch_block_codes(res, block_size=50, step_if_no_switch=25, min_distance=4):
    ps_block_code = {}
    ps_ranks = sorted(res['ps_rank'].dropna().unique())
    start_idx = 0
    block_id = 0

    while start_idx < len(ps_ranks):
        block = ps_ranks[start_idx:start_idx + block_size]
        tmp = res[res['ps_rank'].isin(block)]
        config = get_overal_config(tmp)

        # Attempt to find valid switch point
        switch = None
        items = list(config.items())
        for i in range(min_distance, len(items) - min_distance):
            if items[i][1] != items[i - 1][1]:
                switch = items[i][0]
                break

        # Assign block code
        for psr in block:
            if psr not in ps_block_code:
                ps_block_code[psr] = block_id

        if switch:
            start_idx = ps_ranks.index(switch)
        else:
            start_idx += step_if_no_switch

        block_id += 1

    return ps_block_code
def get_level2_votes(tst):
    tst = tst.assign(zero_one_diff=tst['new_1'] - tst['new_0'])
    num_groups = tst.ps_group.nunique()
    init_gr = min(tst.ps_group)
    configs = generate_arrays(num_groups)
    configs = generate_unique_binary_arrays(num_groups)
    switches = [lambda x, config=config: config[x - init_gr] for config in configs]
    new_cols = {
                f'sswitch_{i}': tst['ps_group'].apply(switch) * tst['zero_one_diff']
                for i, switch in enumerate(switches)
            }
    new_col_names = [f'sswitch_{i}' for i, _ in enumerate(switches)]

    tst = tst.drop(columns=[x for x in tst.columns if x in new_col_names])
    tst = pd.concat([tst, pd.DataFrame(new_cols)], axis=1)

    agg_cols = [col for col in tst.columns if col.startswith('sswitch_')]
    tstt = tst.groupby('cell')[agg_cols].sum()

    sums = np.abs(tstt).sum(axis=0)
    best_idx = np.argmax(sums)
    chosen = configs[best_idx]
    tst['config'] = tst['ps_group'].apply(lambda x: chosen[x - init_gr])
    tst = tst.drop(columns=[x for x in tst.columns if x in new_col_names])
    return {x:chosen[x-init_gr] for x in tst.ps_group.unique()}


def generate_unique_binary_arrays(n):
    result = []
    for bits in product([1, -1], repeat=n):
        if bits[0] == 1:  # Only include if the first element is +1
            result.append(list(bits))
    return result


def get_switch_votes(neighbors, tmp1):
    tmp2 = tmp1[tmp1.ps_big_group.isin(neighbors)]
    valc = tmp2.groupby('cell ps_big_group'.split()).agg({'newer_0':'sum','newer_1':'sum'}).reset_index()
    cells = set(valc.cell.value_counts().pipe(lambda x:x[x==2].index))
    valc = valc[valc.cell.isin(cells)]
    valc = valc.assign(same = valc.newer_0 - valc.newer_1)
    valc = valc.assign(switch = 2*(0.5 - (valc.ps_big_group % 2)) * (valc.newer_0 - valc.newer_1))
    valc = valc.groupby('cell').agg({'same':lambda x:np.abs(x.sum()),'switch':lambda x:np.abs(x.sum())}).reset_index().drop(columns = 'cell').sum()
    if valc.loc['switch']>valc.loc['same']:
        return -1.0
    else:
        return 1.0


for chrom in [str(x) for x in range(1,23)]+['X']:
    if True
        rest = pd.read_csv(f'10X_scBC/2.count/aggregated/phased_level_2/{chrom}_phased_level2.tsv', sep='\t')
        rest = rest[rest.PS//50000==rest.bin_number]
        rest = rest.assign(ps_rank = rest.PS.rank(method='dense'))
        rest = rest.assign(ps_rank = rest.ps_rank.astype(int)-1)
        rest = rest.drop(columns='cell').rename(columns ={'new_cell':'cell'})
        #rest = rest.assign(cell_score =1)
        A0, A1, cell_ids, ps_ranks = df_to_matrices_fast(rest)
        ps_sign = assign_ps_sign_numpy(A0, A1, ps_ranks, window_size=52)
        ps_blocks = {}
        ps_blocks[0] = 0
        for x in ps_sign:
            if x+1 in ps_sign:
                if ps_sign[x] != ps_sign[x+1]:
                    ps_blocks[x+1]= ps_blocks[x]+1
                else:
                    ps_blocks[x+1] = ps_blocks[x]
        rest = rest.assign(ps_sign = [ps_sign[x] for x in rest.ps_rank])
        rest = rest.assign(ps_group = [ps_blocks[x] for x in rest.ps_rank])
        rest = rest.assign(new_1 = rest['1'] + (rest.ps_sign +1)/2*(rest['0'] - rest['1']))
        rest = rest.assign(new_0 = rest['0'] + (rest.ps_sign +1)/2*(rest['1'] - rest['0']))
        tmp = rest.groupby('cell ps_group'.split()).agg({'new_0':'sum', 'new_1':'sum'}).reset_index()
        tmp = tmp.assign(ps_big_group = tmp.ps_group//5)

        level2_conf  = tmp.groupby('ps_big_group').apply(get_level2_votes)
        res_dict = dict()
        _ = [res_dict.update(x) for x in level2_conf]
        tmp = tmp.assign(level_2_conf = [res_dict[x] for x in tmp.ps_group])
        tmp = tmp.assign(newer_1 = 0.5*((tmp.new_0+tmp.new_1) - tmp.level_2_conf*(tmp.new_0 - tmp.new_1)))
        tmp = tmp.assign(newer_0 = 0.5*((tmp.new_0+tmp.new_1) + tmp.level_2_conf*(tmp.new_0 - tmp.new_1)))
        tmpp = tmp.groupby('cell ps_big_group'.split()).agg({'newer_1':'sum','newer_0':'sum'}).reset_index()

        switch = {0:1}
        for i in range(tmpp.ps_big_group.max()):
            rr = get_switch_votes([i,i+1],tmpp)
            switch[i+1] = switch[i] * rr
        rest = rest.assign(level_2_conf = [res_dict[x] for x in rest.ps_group])
        rest = rest.assign(ps_big_group = rest.ps_group//5)
        rest = rest.assign(level_3_conf = [switch[x] for x in rest.ps_big_group])
        rest = rest.assign(new_1 = (rest['0']+rest['1'])/2.0 + rest.ps_sign * rest.level_2_conf * rest.level_3_conf * (rest['1']-rest['0'])/2.0)
        rest = rest.assign(new_0 = (rest['0']+rest['1'])/2.0 - rest.ps_sign * rest.level_2_conf * rest.level_3_conf * (rest['1']-rest['0'])/2.0)
        rr = rest.groupby('bin_number Region'.split()).agg({'new_0':'sum', 'new_1':'sum'}).reset_index()
        rr = rr.assign(AF = rr.new_1/(rr.new_1+rr.new_0))
        px.scatter(rr, x='bin_number' , y = 'AF' , color = 'Region').write_html(f'{chrom}_newest.html')
        rr = rest.groupby('cell Chromosome bin_number Region'.split()).agg({'new_0':'sum', 'new_1':'sum'}).reset_index()
        rr.to_csv(f'{chrom}_newester.tsv',sep='\t', index=False)


