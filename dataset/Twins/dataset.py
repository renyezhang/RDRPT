import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def real_data():
    import os
    dir_path = os.path.dirname(os.path.abspath(__file__))
    x = pd.read_csv(os.path.join(dir_path, "twin_pairs_X_3years_samesex.csv"))
    t = pd.read_csv(os.path.join(dir_path, "twin_pairs_T_3years_samesex.csv"))
    y = pd.read_csv(os.path.join(dir_path, "twin_pairs_Y_3years_samesex.csv"))

    # ===== 筛选 =====
    mask = (t['dbirwt_0'] < 2000) & (t['dbirwt_1'] < 2000)
    X_raw = x.loc[mask].drop(columns=['Unnamed: 0']).values.astype(float)

    # ===== 缺失值填充 =====
    col_means = np.nanmean(X_raw, axis=0)
    inds = np.where(np.isnan(X_raw))
    X_raw[inds] = col_means[inds[1]]

    # ===== 标准化 =====
    X_mean = X_raw.mean(axis=0)
    X_std  = X_raw.std(axis=0) + 1e-8
    X = (X_raw - X_mean) / X_std

    # ===== 用前5个主成分构造半合成奖励（参考论文合成实验设计）=====
    pca = PCA(n_components=5)
    Z = pca.fit_transform(X)   # shape: (n, 5)
    z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

    B = np.sum(np.abs(Z), axis=1)   # 共享基础项
    # A=1 依赖 (z1,z2) 和 (z3,z4) 的乘积
    Y1 = B + 6 * np.sqrt(np.abs(z1 * z2)) + 4 * np.sqrt(np.abs(z3 * z4)) \
         + np.random.normal(0, 2, len(X))
    # A=0 依赖 (z2,z3) 和 (z4,z5) 的乘积
    Y0 = B + 4 * np.sqrt(np.abs(z2 * z3)) + 6 * np.sqrt(np.abs(z4 * z5)) \
         + np.random.normal(0, 2, len(X))

    # ===== 行为策略：pi=0.5 =====
    n = X.shape[0]
    A = np.random.binomial(1, 0.5, size=n)

    # ===== Source/Target 划分（按 brstate）=====
    col_names = x.drop(columns=['Unnamed: 0']).columns.tolist()
    brstate_idx = col_names.index('brstate')
    brstate = X[:, brstate_idx]
    source_mask = brstate <= 0
    target_mask = brstate > 0

    X_source  = X[source_mask]
    A_source  = A[source_mask]
    Y_source  = np.stack([Y0[source_mask], Y1[source_mask]], axis=1)   # 全部潜在输出
    pi_source = np.full((source_mask.sum(), 2), 0.5)
    X_target  = X[target_mask]
    Y_target  = np.stack([Y0[target_mask], Y1[target_mask]], axis=1)

    return X_source, Y_source, A_source, pi_source, X_target, Y_target


if __name__ == '__main__':
    real_data()