import os
import numpy as np
from sklearn.decomposition import PCA


def real_data(seed=0):
    """Load JOBS covariates and construct semi-synthetic outcomes (Twins-style).

    Pipeline:
        1. Load covariates from the JOBS dataset (only X).
        2. Standardize X.
        3. PCA(5) -> construct non-linear Y0, Y1 (same formula as Twins).
        4. Random treatment A ~ Bernoulli(0.5).
        5. Split source / target by median of first feature.

    Args:
        seed: repetition index (0-9).

    Returns:
        X_source: (n_s, 17)  standardised covariates.
        Y_source: (n_s, 2)   potential outcomes [Y(0), Y(1)].
        A_source: (n_s,)     treatment (0/1).
        pi_source: (n_s, 2)  behaviour policy [0.5, 0.5].
        X_target: (n_t, 17)  target covariates.
        Y_target: (n_t, 2)   target potential outcomes.
    """
    rng = np.random.RandomState(seed)

    # --- Load covariates only ---
    dir_path = os.path.dirname(os.path.abspath(__file__))
    data = np.load(os.path.join(dir_path, 'jobs_DW_bin.new.10.all.npz'),
                   allow_pickle=True)
    X_raw = data['x'][:, :, seed]    # (3212, 17)

    # --- Standardize ---
    X_mean = X_raw.mean(axis=0)
    X_std  = X_raw.std(axis=0) + 1e-8
    X = (X_raw - X_mean) / X_std

    # --- Semi-synthetic outcomes (Twins-style) ---
    pca = PCA(n_components=5, random_state=seed)
    Z = pca.fit_transform(X)
    z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

    B  =  np.sum(np.abs(Z), axis=1)
    Y1 = B + 6 * np.sqrt(np.abs(z1 * z2)) + 4 * np.sqrt(np.abs(z3 * z4)) \
         + rng.normal(0, 2, len(X))
    Y0 = B + 4 * np.sqrt(np.abs(z2 * z3)) + 6 * np.sqrt(np.abs(z4 * z5)) \
         + rng.normal(0, 2, len(X))

    # --- Treatment ---
    A = rng.binomial(1, 0.5, size=len(X))

    # --- Source / target split by median of first feature ---
    median_val = np.median(X[:, 9])
    src = X[:, 9] < median_val
    tgt = ~src

    X_source  = X[src]
    Y_source  = np.stack([Y0[src], Y1[src]], axis=1)
    A_source  = A[src]
    pi_source = np.full((src.sum(), 2), 0.5)
    X_target  = X[tgt]
    Y_target  = np.stack([Y0[tgt], Y1[tgt]], axis=1)

    return X_source, Y_source, A_source, pi_source, X_target, Y_target


if __name__ == '__main__':
    X_s, Y_s, A_s, pi_s, X_t, Y_t = real_data(seed=0)
    print(f'X_source: {X_s.shape}, Y_source: {Y_s.shape}, A_source: {A_s.shape}')
    print(f'X_target: {X_t.shape}, Y_target: {Y_t.shape}')
    print(f'Source treatment ratio: {A_s.mean():.3f}')
