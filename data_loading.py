# Necessary packages
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# loading and custom dataset-ish operation
def data_loading_twin(train_data_split_rate = 0.8, use_psm = False, ps_clip = 0.01):
    """Load twins data.

    Args:
        - train_data_split_rate: the proportion of training data in all data
        - use_psm: whether to estimate propensity scores for PSM
        - ps_clip: clipping value for propensity scores to avoid extreme values

    Returns:
        - train_x: features in training data
        - train_t: treatments in training data
        - train_y: observed outcomes in training data
        - train_potential_y: potential outcomes in training data
        - test_x: features in testing data
        - test_potential_y: potential outcomes in testing data
        - train_ps: propensity scores for training data (if use_psm=True)
        - test_ps: propensity scores for testing data (if use_psm=True)
    """

    # Load original data (11400 patients, 30 features, 2 dimensional potential outcomes)
    ori_data = np.loadtxt("data/Twin_data.csv", delimiter=",",skiprows=1)

    # Define features
    x = ori_data[:,:30]
    no, dim = x.shape

    # Define potential outcomes
    potential_y = ori_data[:, 30:]

    # Die within 1 year = 1, otherwise = 0
    potential_y = np.array(potential_y < 9999, dtype=float)

    ## Assign treatment
    coef = np.random.uniform(-0.01, 0.01, size = [dim,1])
    prob_temp = expit(np.matmul(x, coef) + np.random.normal(0,0.01, size = [no,1]))
    # 11400 サンプル分できた

    prob_t = prob_temp/(2*np.mean(prob_temp))
    prob_t[prob_t>1] = 1

    t = np.random.binomial(1,prob_t,[no,1])
    t = t.reshape([no,])
    print(t)
    print(t.shape)

    ## Define observable outcomes
    y = np.zeros([no,1])
    y = np.transpose(t) * potential_y[:,1] + np.transpose(1-t) * potential_y[:,0]
    y = np.reshape(np.transpose(y), [no, ])

    ## Train/test division
    idx = np.random.permutation(no)
    train_idx = idx[:int(train_data_split_rate * no)]
    test_idx = idx[int(train_data_split_rate * no):]

    train_x = x[train_idx,:]
    train_t = t[train_idx]
    train_y = y[train_idx]
    train_potential_y = potential_y[train_idx,:]

    test_x = x[test_idx,:]
    test_potential_y = potential_y[test_idx,:]

    # Estimate propensity scores if PSM is enabled
    train_ps = None
    test_ps = None
    if use_psm:
        # Standardize features for better logistic regression performance
        scaler = StandardScaler()
        train_x_scaled = scaler.fit_transform(train_x)
        test_x_scaled = scaler.transform(test_x)
        
        # Fit logistic regression to estimate propensity scores
        ps_model = LogisticRegression(max_iter=2000, random_state=42)
        ps_model.fit(train_x_scaled, train_t)
        
        # Predict propensity scores
        train_ps = ps_model.predict_proba(train_x_scaled)[:, 1]
        test_ps = ps_model.predict_proba(test_x_scaled)[:, 1]
        
        # Clip propensity scores to avoid extreme values
        train_ps = np.clip(train_ps, ps_clip, 1 - ps_clip)
        test_ps = np.clip(test_ps, ps_clip, 1 - ps_clip)
        
        print(f"Propensity scores estimated. Train PS range: [{train_ps.min():.4f}, {train_ps.max():.4f}]")
        print(f"Test PS range: [{test_ps.min():.4f}, {test_ps.max():.4f}]")

    if use_psm:
        return train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, train_ps, test_ps
    else:
        return train_x, train_t, train_y, train_potential_y, test_x, test_potential_y


def data_loading_custom(
        csv_path="data/selected_columns.csv",
        train_data_split_rate=0.8,
        use_psm=False,
        ps_clip=0.01,
        t_col_name=None,
        y_col_name=None):
    """Load custom observational data.
    
    Data structure:
    - Last column: Outcome (Y)
    - Second to last column: Treatment (T)
    - All previous columns: Covariates (X)
    
    Args:
        - csv_path: path to the CSV file
        - train_data_split_rate: the proportion of training data in all data
        - use_psm: whether to estimate propensity scores for PSM
        - ps_clip: clipping value for propensity scores to avoid extreme values
    
    Returns:
        - train_x: features in training data
        - train_t: treatments in training data
        - train_y: observed outcomes in training data
        - train_potential_y: None (no ground truth counterfactuals)
        - test_x: features in testing data
        - test_potential_y: None (no ground truth counterfactuals)
        - train_ps: propensity scores for training data (if use_psm=True)
        - test_ps: propensity scores for testing data (if use_psm=True)
        - all_x: all features (for ITE prediction)
        - all_t: all treatments (for ITE prediction)
        - all_y: all outcomes (for ITE prediction)
    """
    # Load CSV file
    df = pd.read_csv(csv_path)
    print(f"原始数据行数: {len(df)}")

    all_columns = list(df.columns)
    candidate_t_cols = []
    candidate_y_cols = []

    # Outcome column selection
    if y_col_name and y_col_name in df.columns:
        y_col = y_col_name
    elif 'y' in df.columns:
        y_col = 'y'
    else:
        candidate_y_cols.append(df.columns[-1])
        y_col = candidate_y_cols[0]

    # Treatment column selection
    if t_col_name and t_col_name in df.columns:
        t_col = t_col_name
    else:
        default_t_candidates = ['t', 'treatment', 'treatment_binary', 'term_binary']
        for cand in default_t_candidates:
            if cand in df.columns and cand != y_col:
                candidate_t_cols.append(cand)
                break
        if not candidate_t_cols:
            candidate_t_cols.append(df.columns[-2])
        t_col = candidate_t_cols[0]

    feature_cols = [col for col in all_columns if col not in {t_col, y_col}]
    n_cols = len(feature_cols) + 2

    # Check missing values
    print(f"缺失值统计:")
    print(f"  特征列 (X) 缺失值总数: {df[feature_cols].isna().sum().sum()}")
    print(f"  包含缺失值的行数: {df[feature_cols].isna().any(axis=1).sum()}")
    print(f"  Treatment (T) 缺失值: {df[t_col].isna().sum()}")
    print(f"  Outcome (Y) 缺失值: {df[y_col].isna().sum()}")

    # Handle missing values: fill features with median, drop rows where T or Y is missing
    df_clean = df.copy()

    # Fill missing values in feature columns with median
    for col in feature_cols:
        if df_clean[col].isna().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"  列 {col}: 用中位数 {median_val:.2f} 填充了 {df[col].isna().sum()} 个缺失值")

    # Drop rows where Treatment or Outcome is missing (these are critical)
    df_clean = df_clean.dropna(subset=[t_col, y_col])
    print(f"删除 T 或 Y 缺失的行后: {len(df_clean)} 行")
    print(f"删除了 {len(df) - len(df_clean)} 行（因为 T 或 Y 缺失）")

    # Extract data
    x = df_clean[feature_cols].values.astype(np.float32)
    t = df_clean[t_col].values.astype(np.float32)
    y = df_clean[y_col].values.astype(np.float32)

    # Ensure binary targets/treatments when expected
    if y.min() < 0 or y.max() > 1:
        print(f"WARNING: Outcome column '{y_col}' has values outside [0,1]. Auto-normalizing to binary (threshold 0.5).")
        y = (y > np.median(y)).astype(np.float32)
    if t.min() < 0 or t.max() > 1:
        print(f"WARNING: Treatment column '{t_col}' has values outside [0,1]. Auto-normalizing to binary (threshold 0.5).")
        t = (t > np.median(t)).astype(np.float32)
    
    no, dim = x.shape
    print(f"Loaded {no} samples with {dim} features")
    print(f"Treatment distribution: T=0: {np.sum(t==0)}, T=1: {np.sum(t==1)}")
    print(f"Outcome range: [{y.min():.4f}, {y.max():.4f}]")
    
    # Train/test division
    idx = np.random.permutation(no)
    train_idx = idx[:int(train_data_split_rate * no)]
    test_idx = idx[int(train_data_split_rate * no):]
    
    train_x = x[train_idx, :]
    train_t = t[train_idx]
    train_y = y[train_idx]
    
    test_x = x[test_idx, :]
    test_t = t[test_idx]
    test_y = y[test_idx]
    
    # Store all data for ITE prediction
    all_x = x
    all_t = t
    all_y = y
    
    # No ground truth counterfactuals
    train_potential_y = None
    test_potential_y = None
    
    # Estimate propensity scores if PSM is enabled
    train_ps = None
    test_ps = None
    if use_psm:
        # Standardize features for better logistic regression performance
        scaler = StandardScaler()
        train_x_scaled = scaler.fit_transform(train_x)
        test_x_scaled = scaler.transform(test_x)
        
        # Fit logistic regression to estimate propensity scores
        ps_model = LogisticRegression(max_iter=2000, random_state=42)
        ps_model.fit(train_x_scaled, train_t)
        
        # Predict propensity scores
        train_ps = ps_model.predict_proba(train_x_scaled)[:, 1]
        test_ps = ps_model.predict_proba(test_x_scaled)[:, 1]
        
        # Clip propensity scores to avoid extreme values
        train_ps = np.clip(train_ps, ps_clip, 1 - ps_clip)
        test_ps = np.clip(test_ps, ps_clip, 1 - ps_clip)
        
        print(f"Propensity scores estimated. Train PS range: [{train_ps.min():.4f}, {train_ps.max():.4f}]")
        print(f"Test PS range: [{test_ps.min():.4f}, {test_ps.max():.4f}]")
    
    if use_psm:
        return train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, train_ps, test_ps, all_x, all_t, all_y
    else:
        return train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, all_x, all_t, all_y
