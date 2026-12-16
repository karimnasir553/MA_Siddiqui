"""Patch one term in shap's solver: the prior that closes an underdetermined fit.

Motivation. At a practitioner budget the flat KernelSHAP system is wildly
underdetermined: 1560 unknowns from 60 sampled coalitions. shap's own solver
says so out loud, falling back to the Moore-Penrose pseudoinverse, which among
the infinitely many fitting solutions returns the one of smallest norm. The
ablation attributes the degeneracy to that: the minimum-norm solution is
dominated by the highest-variance direction and barely moves with the class.
Nothing in Shapley attribution requires that tie-break. It is an arbitrary way
to close an open system.

A window is not an unordered bag of features. At 10 Hz, a channel's attribution
at timestep t should resemble its attribution at t+1, because the signal does.
So replace the minimum-norm tie-break with a prior that says so.

The intervention. shap.explainers._kernel.Kernel.solve ends with

    etmp_dot = tmp.T @ etmp
    try:    tmp2 = np.linalg.inv(etmp_dot)
    except: tmp2 = np.linalg.pinv(etmp_dot)
    w = tmp2 @ (tmp.T @ eyAdj2)

and this module replaces exactly one term:

    tmp2 = inv(etmp_dot + lam * R)

with R the graph Laplacian of the time axis, applied per channel, restricted to
the features the solver retained. Everything else stays on the library's own
code path: the coalition sampling, the kernel weights, the elimination that
enforces efficiency, the rounding cleanup.

That matters for one reason above all. With lam = 0 the added term vanishes and
the function is the library's, instruction for instruction, so the control is
exact by construction rather than by reimplementation. An earlier attempt at
this idea rewrote KernelSHAP from scratch; its control did not reproduce shap
(distinct 4 against 1, precision@5 0.20 against 0.45) and nothing could be
attributed to the prior. This version cannot have that failure.

Usage:
    from src.shap_smooth_patch import smooth_solve
    with smooth_solve(T=60, F=26, lam=1e-3):
        sv = explainer.shap_values(X, nsamples=60, l1_reg=0)
"""

import contextlib

import numpy as np


def temporal_laplacian(T, F):
    """Gram matrix D^T D of the first difference along time, per channel.

    phi is indexed as the flattened (t, j) grid in row-major order, so cell
    (t, j) sits at t * F + j. Penalising sum_j sum_t (phi_{t+1,j} - phi_{t,j})^2
    is therefore kron(L_path(T), I_F), with L_path the Laplacian of a path
    graph on T nodes.
    """
    L = np.zeros((T, T))
    for t in range(T - 1):
        L[t, t] += 1.0
        L[t + 1, t + 1] += 1.0
        L[t, t + 1] -= 1.0
        L[t + 1, t] -= 1.0
    return np.kron(L, np.eye(F))


@contextlib.contextmanager
def smooth_solve(T, F, lam, ridge=0.0, verbose=False):
    """Patch Kernel.solve to close the system with a temporal prior.

    T, F    window shape, so the Laplacian matches the flattening
    lam     weight on the temporal smoothness prior; 0 leaves shap untouched
    ridge   optional small diagonal, for conditioning only
    """
    from shap.explainers._kernel import Kernel

    original = Kernel.solve
    if lam == 0.0 and ridge == 0.0:
        # Nothing to do: hand back the untouched library so the control is
        # the library, not an imitation of it.
        yield original
        return

    full_R = lam * temporal_laplacian(T, F)
    if ridge:
        full_R = full_R + ridge * np.eye(T * F)
    stats = {"calls": 0, "patched": 0, "fell_back": 0}

    def patched(self, fraction_evaluated, dim):
        # Reproduce the library up to the point where the prior enters, then
        # add one term. Anything unexpected falls back to the original.
        try:
            import warnings as _w

            eyAdj = self.linkfv(self.ey[:, dim]) - self.link.f(self.fnull[dim])
            s = np.sum(self.maskMatrix, 1)
            if self.l1_reg != 0 or self.M != full_R.shape[0]:
                stats["fell_back"] += 1
                return original(self, fraction_evaluated, dim)

            nonzero_inds = np.arange(self.M)
            eyAdj2 = eyAdj - self.maskMatrix[:, nonzero_inds[-1]] * (
                self.link.f(self.fx[dim]) - self.link.f(self.fnull[dim]))
            etmp = np.transpose(
                np.transpose(self.maskMatrix[:, nonzero_inds[:-1]])
                - self.maskMatrix[:, nonzero_inds[-1]])
            tmp = np.transpose(
                np.transpose(etmp) * np.transpose(self.kernelWeights))
            etmp_dot = np.dot(np.transpose(tmp), etmp)

            # The one changed term. R is restricted to the retained features,
            # which here are all but the eliminated last one.
            keep = nonzero_inds[:-1]
            R = full_R[np.ix_(keep, keep)]
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                try:
                    tmp2 = np.linalg.inv(etmp_dot + R)
                except np.linalg.LinAlgError:
                    tmp2 = np.linalg.pinv(etmp_dot + R)
            w = np.dot(tmp2, np.dot(np.transpose(tmp), eyAdj2))

            phi = np.zeros(self.M)
            phi[keep] = w
            phi[nonzero_inds[-1]] = (self.link.f(self.fx[dim])
                                     - self.link.f(self.fnull[dim])) - sum(w)
            phi[np.abs(phi) < 1e-10] = 0.0
            stats["patched"] += 1
            return phi, np.ones(len(phi))
        except Exception:
            stats["fell_back"] += 1
            return original(self, fraction_evaluated, dim)

    Kernel.solve = patched
    try:
        yield stats
    finally:
        Kernel.solve = original
        if verbose:
            print("   solve: %d patched, %d fell back"
                  % (stats["patched"], stats["fell_back"]))
