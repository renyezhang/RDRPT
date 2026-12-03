import numpy as np


def conditional_mean_rewards(X):
    """Return E[Y(a)|X] for the four actions, without outcome noise."""
    m = 1
    base = np.abs(X[:, 0]) + np.abs(X[:, 1]) + np.abs(X[:, 2]) + np.abs(X[:, 3]) + np.abs(X[:, 4])
    y0 = m*(2.0 * base + 10 * np.abs(X[:, 0] * X[:, 1])**0.5)
    y1 = m*(2.0 * base + 6 * np.abs(X[:, 1] * X[:, 2])**0.5)
    y2 = m*(2.0 * base + 14 * np.abs(X[:, 2] * X[:, 3])**0.5)
    y3 = m*(2.0 * base + 8 * np.abs(X[:, 3] * X[:, 4])**0.5)
    return np.column_stack([y0, y1, y2, y3])


def generate_data(n_source=1024, n_target=500, q=2, assignment_basis="mean"):
    """Generate noisy outcomes; default assignment depends only on E[Y(a)|X].

    assignment_basis="noisy" reproduces the original DGP for paired audits.
    Both modes consume identical random draws for covariates and outcomes.
    """
    if assignment_basis not in {"mean", "noisy"}:
        raise ValueError("assignment_basis must be mean or noisy")

    K = 4

    def non_linear_transform_X2Y(X, n):
        return conditional_mean_rewards(X) + np.random.normal(0, 1, (n, 4))

    def behavior_policy(rewards):
        best_action = rewards.argmax(axis=1)
        n = rewards.shape[0]
        pi = np.full((n, K), 1 / (2 * (K - 1)))
        pi[np.arange(n), best_action] = 0.5
        return pi

    def sample_action(pi):
        return np.array([np.random.choice(K, p=pi[i]) for i in range(len(pi))])

    mu_source = np.array([q*2, q*1, q*3, q*1, q*2])
    Sigma_source = np.array([[2**(-abs(i-j)) for j in range(5)] for i in range(5)])
    X_source = np.random.multivariate_normal(mu_source, Sigma_source, size=n_source)
    Y_source = non_linear_transform_X2Y(X_source, n_source)
    pi_source = behavior_policy(conditional_mean_rewards(X_source)
                                if assignment_basis == "mean" else Y_source)
    A_source = sample_action(pi_source)

    mu_target = np.array([3, 0, 1, 2, 4])
    Sigma_target = np.array([[2**(-abs(i-j)+1) for j in range(5)] for i in range(5)])
    X_target = np.random.multivariate_normal(mu_target, Sigma_target, size=n_target)
    Y_target = non_linear_transform_X2Y(X_target, n_target)
    return X_source, Y_source, A_source, pi_source, X_target, Y_target
