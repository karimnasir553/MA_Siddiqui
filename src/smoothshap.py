"""KernelSHAP with a temporal-smoothness prior on the underdetermined solve.

Motivation
----------
At a practitioner budget the flat KernelSHAP system is wildly underdetermined.
Explaining a (60, 26) window as 1560 independent players from 60 sampled
coalitions leaves 1500 degrees of freedom unconstrained, and the `shap`
library says so out loud:

    Linear regression equation is singular, Moore-Penrose pseudoinverse is
    used instead of the regular inverse.

The pseudoinverse returns the minimum-norm solution, the one with the smallest
||phi||_2 among all that fit the sampled coalitions. The ablation in
Section 5.6 shows that this tie-break is what produces a single leading channel
for every class: it is dominated by the highest-variance direction and barely
moves with the class being explained. Nothing about Shapley values requires
that choice. It is an arbitrary way to close an open system.

The idea
--------
Choose the tie-break using what we know about the input. For a window sampled
at 10 Hz, a channel's attribution at timestep t should resemble its attribution
at t+1, because the underlying signal does. So replace

    min ||phi||^2                     (minimum norm, the library's choice)

with

    min  lambda_t * sum_j sum_t (phi_{t+1,j} - phi_{t,j})^2
       + lambda_r * ||phi||^2         (smooth in time, ridge for stability)

subject to fitting the sampled coalitions in the Shapley-kernel weighted sense.
This is generalised Tikhonov regularisation with a first-difference operator
along the time axis.

Three properties make it the right fix here rather than a generic one.

1. It costs no extra model evaluations. The expensive part of KernelSHAP is
   evaluating f on masked inputs; that is unchanged. Only the linear solve
   differs, and that is microseconds.

2. It keeps full temporal resolution. Grouping into B blocks buys conditioning
   by discarding resolution: B = 6 yields six time points. This keeps all 60.

3. It generalises the windowed variant. Blocking constrains phi to be exactly
   constant within a block, which is the hard, piecewise version of a
   smoothness prior. Letting lambda_t -> infinity drives the smooth solution
   toward a constant profile; finite lambda_t interpolates. So windowed SHAP
   is the limiting case of this construction, not a separate trick.

Formulation
-----------
Let z in {0,1}^M index sampled coalitions, pi(z) the Shapley kernel, and
v(z) = f_c(x_z || b_zbar) - f_c(b). Write A for the n_s x M design matrix of
coalition indicators, w for the kernel weights, and y for the centred values.
The efficiency axiom fixes sum_i phi_i = v(1) - v(0), which is imposed as a
hard linear constraint rather than approximated.

The solve is

    minimise   (A phi - y)^T W (A phi - y) + phi^T R phi
    subject to 1^T phi = e

with R = lambda_t * D^T D + lambda_r * I, D the first-difference operator
applied within each channel along time. The KKT system is

    [ A^T W A + R    1 ] [ phi ]   [ A^T W y ]
    [ 1^T            0 ] [ mu  ] = [    e    ]

which is (M+1) x (M+1) and solved directly. At M = 1560 that is a 1561-square
dense solve, well under a second.

Setting lambda_t = lambda_r = 0 recovers the ordinary minimum-norm behaviour,
so the same code produces the baseline and the treatment, and any difference
between them is the tie-break alone.

Usage
-----
    from src.smoothshap import explain_window
    phi = explain_window(predict, x, baseline, cls, n_samples=60,
                         lambda_t=1.0, lambda_r=1e-6)
"""

import numpy as np


def shapley_kernel_weights(z_sum, M):
    """pi(z) for coalitions of size |z|, with the infinite endpoints clipped.

    pi(z) = (M - 1) / (C(M, |z|) * |z| * (M - |z|)). Sizes 0 and M carry
    infinite weight in the exact formulation; they are handled by the
    efficiency constraint instead, so they are never sampled here.
    """
    z_sum = np.asarray(z_sum, dtype=np.float64)
    out = np.zeros_like(z_sum)
    ok = (z_sum > 0) & (z_sum < M)
    s = z_sum[ok]
    # log C(M, s) for numerical stability at M = 1560
    from scipy.special import gammaln
    log_c = gammaln(M + 1) - gammaln(s + 1) - gammaln(M - s + 1)
    out[ok] = np.exp(np.log(M - 1) - log_c - np.log(s) - np.log(M - s))
    return out


def sample_coalitions(M, n_samples, rng, antithetic=True):
    """Sample coalition indicators from the Shapley kernel over sizes.

    The kernel puts almost all mass on very small and very large coalitions,
    which are the ones that identify individual contributions. Sizes are drawn
    from that distribution and members uniformly within a size.

    With antithetic=True each draw is paired with its complement, which is free
    (it is one extra model evaluation either way) and removes the leading
    variance term, since a coalition and its complement give anti-correlated
    marginal contributions.
    """
    sizes = np.arange(1, M)
    from scipy.special import gammaln
    log_c = gammaln(M + 1) - gammaln(sizes + 1) - gammaln(M - sizes + 1)
    logw = np.log(M - 1) - log_c - np.log(sizes) - np.log(M - sizes)
    w = np.exp(logw - logw.max())
    w /= w.sum()

    n_draw = n_samples // 2 if antithetic else n_samples
    Z = np.zeros((n_samples, M), dtype=np.int8)
    k = 0
    for _ in range(n_draw):
        s = rng.choice(sizes, p=w)
        idx = rng.choice(M, size=int(s), replace=False)
        Z[k, idx] = 1
        k += 1
        if k >= n_samples:
            break
        if antithetic:
            Z[k] = 1 - Z[k - 1]
            k += 1
            if k >= n_samples:
                break
    while k < n_samples:                      # odd budget, top up
        s = rng.choice(sizes, p=w)
        idx = rng.choice(M, size=int(s), replace=False)
        Z[k, idx] = 1
        k += 1
    return Z


def time_difference_operator(T, F):
    """D such that (D phi)_{t,j} = phi_{t+1,j} - phi_{t,j}, phi flattened (T, F).

    Returned as the Gram matrix D^T D, which is what the solve needs. D^T D is
    the 1-D graph Laplacian along time, applied independently per channel, so
    it is block structured and cheap to build.
    """
    # Laplacian of a path graph on T nodes.
    L = np.zeros((T, T))
    for t in range(T - 1):
        L[t, t] += 1.0
        L[t + 1, t + 1] += 1.0
        L[t, t + 1] -= 1.0
        L[t + 1, t] -= 1.0
    # phi is flattened as (t, j) row-major, so index = t * F + j.
    return np.kron(L, np.eye(F))


def solve(Z, v, weights, e, R, enforce_efficiency=True):
    """Kernel-weighted least squares with prior R and an efficiency constraint.

    Z        (n_s, M) coalition indicators
    v        (n_s,)   centred values, v(z) - v(empty)
    weights  (n_s,)   Shapley kernel weights
    e        scalar   v(full) - v(empty), the efficiency target
    R        (M, M)   prior, 0 recovers minimum-norm least squares
    """
    M = Z.shape[1]
    A = Z.astype(np.float64)
    W = weights / weights.sum()
    AtW = A.T * W
    H = AtW @ A + R
    g = AtW @ v

    if not enforce_efficiency:
        # No constraint: this is the library's situation. With R = 0 the system
        # is singular and lstsq returns the minimum-norm solution, which is
        # exactly what shap falls back to.
        try:
            return np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(H, g, rcond=None)[0]

    K = np.zeros((M + 1, M + 1))
    K[:M, :M] = H
    K[:M, M] = 1.0
    K[M, :M] = 1.0
    rhs = np.concatenate([g, [e]])
    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    return sol[:M]


def explain_window(predict_fn, x, baseline, cls, n_samples=60,
                   lambda_t=0.0, lambda_r=0.0, rng=None, antithetic=True,
                   enforce_efficiency=True, batch=256):
    """Shapley values for one window, one class, on the flat (T*F) partition.

    predict_fn  callable (n, T, F) -> (n, C) class probabilities
    x           (T, F) the window being explained
    baseline    (T, F) reference for absent cells
    cls         int, the class whose probability is explained
    lambda_t    weight on the temporal-smoothness prior; 0 reproduces the
                library's minimum-norm tie-break
    lambda_r    small ridge, for numerical stability of the solve

    Returns phi with shape (T, F).
    """
    T, F = x.shape
    M = T * F
    rng = rng or np.random.default_rng(0)

    Z = sample_coalitions(M, n_samples, rng, antithetic=antithetic)

    xf = x.reshape(-1)
    bf = baseline.reshape(-1)

    def value_of(masks):
        out = np.where(masks.astype(bool), xf[None, :], bf[None, :])
        out = out.reshape(-1, T, F).astype(np.float32)
        vals = []
        for i in range(0, len(out), batch):
            vals.append(predict_fn(out[i:i + batch])[:, cls])
        return np.concatenate(vals)

    v_empty = float(predict_fn(baseline[None].astype(np.float32))[0, cls])
    v_full = float(predict_fn(x[None].astype(np.float32))[0, cls])
    v = value_of(Z) - v_empty
    e = v_full - v_empty

    w = shapley_kernel_weights(Z.sum(axis=1), M)
    w[w <= 0] = np.finfo(float).tiny

    if lambda_t > 0 or lambda_r > 0:
        R = np.zeros((M, M))
        if lambda_t > 0:
            R += lambda_t * time_difference_operator(T, F)
        if lambda_r > 0:
            R += lambda_r * np.eye(M)
    else:
        # Exactly the library's situation: no prior, singular system.
        R = np.zeros((M, M))

    phi = solve(Z, v, w, e, R, enforce_efficiency)
    return phi.reshape(T, F)
