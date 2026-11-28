"""Additive-model (GAM) significance tests for CAM pruning, ported from R's mgcv.

Reproduces what ``mgcv::gam(y ~ s(x1, k=10) + ... + s(xq, k=10))`` followed by
``summary.gam(...)$s.pv`` computes for a Gaussian response (mgcv 1.9 defaults):

* thin plate regression spline basis per covariate (``bs="tp"``, ``m=2``), with
  the same knot subsampling as mgcv when there are more than 2000 unique values
  (R's ``set.seed(1); sample(...)`` is reproduced exactly);
* sum-to-zero identifiability constraints and an intercept;
* smoothing parameters chosen by GCV (``method="GCV.Cp"``, unknown scale);
* p-values from Wood (2013), "On p-values for smooth components of an extended
  generalized additive model", Biometrika 100(1), as in ``mgcv:::testStat``.
"""
import math

import numpy as np
from scipy import integrate, linalg, optimize, stats
from scipy.sparse.linalg import eigsh

_EPS = np.finfo(float).eps


# --------------------------------------------------------------------------- R's sample()

class _RMersenneTwister:
    """R's default RNG (Mersenne-Twister) as initialised by ``set.seed(seed)``."""
    N, M = 624, 397

    def __init__(self, seed):
        s = seed & 0xFFFFFFFF
        for _ in range(50):  # initial scrambling (RNG_Init)
            s = (69069 * s + 1) & 0xFFFFFFFF
        state = []
        for _ in range(625):  # mti slot + 624 state words
            s = (69069 * s + 1) & 0xFFFFFFFF
            state.append(s)
        self.mt = state[1:]
        self.mti = self.N

    def _genrand(self):
        N, M, mt = self.N, self.M, self.mt
        if self.mti >= N:
            for kk in range(N):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % N] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + M) % N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.mti = 0
        y = mt[self.mti]
        self.mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y * 2.3283064365386963e-10

    def unif_rand(self):
        v = self._genrand()
        half = 0.5 * 2.328306437080797e-10
        if v <= 0.0:
            return half
        if 1.0 - v <= 0.0:
            return 1.0 - half
        return v

    def unif_index(self, dn):
        """R_unif_index with sample.kind = "Rejection" (R >= 3.6)."""
        if dn <= 0:
            return 0
        bits = int(math.ceil(math.log2(dn)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(math.floor(self.unif_rand() * 65536))
            v &= (1 << bits) - 1
            if dn > v:
                return v


def r_sample(n, size, seed):
    """0-based equivalent of R's ``set.seed(seed); sample(1:n, size)``."""
    rng = _RMersenneTwister(seed)
    pool = list(range(n))
    out = []
    for _ in range(size):
        j = rng.unif_index(n)
        out.append(pool[j])
        n -= 1
        pool[j] = pool[n]
    return np.asarray(out, dtype=int)


# --------------------------------------------------------------------------- basis

def _eta(r):
    """Thin plate spline radial basis for d=1, m=2 (mgcv's constant: r^3 / 12)."""
    return r ** 3 / 12.0


def tprs_basis(x, k=10, max_knots=2000, seed=1):
    """Thin plate regression spline basis for one covariate, with sum-to-zero constraint.

    Returns (X, S): the centred n x (k-1) model matrix of the smooth and its
    (k-1) x (k-1) penalty matrix.
    """
    x = np.asarray(x, dtype=float)
    xs = x - x.mean()
    knots = np.unique(xs)  # sorted, as mgcv::uniquecombs(..., ordered=TRUE)
    if len(xs) > max_knots and len(knots) > max_knots:
        knots = knots[r_sample(len(knots), max_knots, seed)]
    nk = len(knots)
    n_null = 2  # null space {1, x}
    k = int(min(max(k, n_null + 1), nk))

    E = _eta(np.abs(knots[:, None] - knots[None, :]))
    if nk <= 400:
        vals, vecs = linalg.eigh(E)
    else:
        vals, vecs = eigsh(E, k=k, which="LM")
    order = np.argsort(-np.abs(vals))[:k]
    D, U = vals[order], vecs[:, order]

    # constrain T' U delta = 0 (orthogonality to the polynomial null space)
    T = np.column_stack([np.ones(nk), knots])
    Q, _ = linalg.qr(U.T @ T)  # k x k
    Z = Q[:, n_null:]
    UZ = U @ Z
    S_w = Z.T @ (D[:, None] * Z)
    S_w = (S_w + S_w.T) / 2

    X_w = np.empty((len(xs), k - n_null))
    for start in range(0, len(xs), 2000):  # chunked to limit memory
        block = _eta(np.abs(xs[start:start + 2000, None] - knots[None, :]))
        X_w[start:start + 2000] = block @ UZ

    # sum-to-zero constraint: centre columns; the constant column drops out
    X = np.column_stack([X_w, xs])
    X = X - X.mean(axis=0)
    S = np.zeros((k - 1, k - 1))
    S[:k - n_null, :k - n_null] = S_w
    return X, S


# --------------------------------------------------------------------------- fitting

def _initial_sp(X, Ss, offsets):
    """mgcv:::initial.sp (non-expensive branch)."""
    ldxx = np.sum(X * X, axis=0)
    ldss = np.zeros_like(ldxx)
    pen = np.zeros(len(ldxx), dtype=bool)
    sp = np.zeros(len(Ss))
    for i, (S, off) in enumerate(zip(Ss, offsets)):
        aS = np.abs(S)
        thresh = _EPS ** 0.8 * aS.max()
        ind = (aS.mean(axis=1) > thresh) & (aS.mean(axis=0) > thresh) & (np.diag(aS) > thresh)
        sl = slice(off, off + S.shape[0])
        sp[i] = ldxx[sl][ind].mean() / np.diag(S)[ind].mean()
        ldss[sl] += sp[i] * np.diag(S)
        pen[sl] |= ind
    ind = (ldss > 0) & pen & (ldxx > 0)
    lx, ls = ldxx[ind], ldss[ind]
    while np.mean(lx / (lx + ls)) > 0.4:
        sp *= 10
        ls *= 10
    while np.mean(lx / (lx + ls)) < 0.4:
        sp /= 10
        ls /= 10
    return sp


class GAMFit:
    """Penalised least-squares fit of y ~ 1 + sum_j f_j(x_j) with GCV smoothing selection."""

    def __init__(self, y, bases):
        y = np.asarray(y, dtype=float)
        n = len(y)
        self.n = n
        blocks = [np.ones((n, 1))] + [X for X, _ in bases]
        X = np.hstack(blocks)
        offsets = np.cumsum([1] + [b.shape[1] for b in blocks[1:]])[:-1]
        p = X.shape[1]
        # terms whose penalty is zero (e.g. a covariate with only 2 unique values) are unpenalised
        penalised = [(S, off) for (_, S), off in zip(bases, offsets) if np.any(S)]
        Ss = []
        for S, off in penalised:
            full = np.zeros((p, p))
            full[off:off + S.shape[0], off:off + S.shape[0]] = S
            Ss.append(full)
        self.term_slices = [slice(off, off + b.shape[1]) for off, b in zip(offsets, blocks[1:])]

        sp0 = _initial_sp(X, [S for S, _ in penalised], [off for _, off in penalised]) if penalised else np.zeros(0)

        # rescale columns for numerical stability (a reparametrisation; fit unchanged)
        scale = np.sqrt(np.sum(X * X, axis=0))
        scale[scale == 0] = 1.0
        self.X = X / scale
        self.Ss = [S / np.outer(scale, scale) for S in Ss]
        self.col_scale = scale

        Qx, self.R = linalg.qr(self.X, mode="economic")
        self.qty = Qx.T @ y
        self.rss_out = max(float(y @ y - self.qty @ self.qty), 0.0)
        self.XtX = self.R.T @ self.R
        # square roots of each penalty, computed once: root_j' root_j = S_j
        self.roots = []
        for S in self.Ss:
            w, V = linalg.eigh((S + S.T) / 2)
            keep = w > w.max() * 1e-14
            self.roots.append((V[:, keep] * np.sqrt(w[keep])).T)

        if self.Ss:
            self.rho = self._minimise_gcv(np.log(sp0))
        else:
            self.rho = np.zeros(0)
        self._finish(np.exp(self.rho))

    def _minimise_gcv(self, rho0):
        """Minimise GCV over log smoothing parameters.

        GCV is flat where a term approaches its linear limit (very large smoothing
        parameter), where a single local search can stall. So L-BFGS-B is started from
        mgcv's initial values and a few shifted copies, then each coordinate is pushed
        towards its bounds and the search restarted while that keeps improving GCV.
        """
        lo, hi = rho0 - 25.0, rho0 + 25.0
        bounds = list(zip(lo, hi))
        options = {"maxiter": 500, "ftol": 1e-13, "gtol": 1e-10}

        def search(start):
            return optimize.minimize(self._gcv_and_grad, np.clip(start, lo, hi), jac=True,
                                     method="L-BFGS-B", bounds=bounds, options=options)

        best = min((search(rho0 + shift) for shift in (0.0, 5.0, -5.0, 12.0)), key=lambda r: r.fun)
        improved = True
        while improved:
            improved = False
            for j in range(len(rho0)):
                for target in (lo[j] + 1, hi[j] - 1, best.x[j] + 4, best.x[j] - 4):
                    start = best.x.copy()
                    start[j] = target
                    res = search(start)
                    if res.fun < best.fun - 1e-12 * abs(best.fun):
                        best, improved = res, True
        return best.x

    def _solve(self, sp):
        # stable penalised least squares: QR of [R; sqrt(S_lambda)]
        aug = np.vstack([self.R] + [math.sqrt(s) * r for s, r in zip(sp, self.roots)])
        Qa, Ra = linalg.qr(aug, mode="economic")
        rhs = Qa[:self.R.shape[0]].T @ self.qty
        try:
            Rinv = linalg.solve_triangular(Ra, np.eye(Ra.shape[0]))
        except linalg.LinAlgError:
            Rinv = linalg.pinv(Ra)
        beta = Rinv @ rhs
        return beta, Rinv

    def _gcv(self, rho):
        return self._gcv_and_grad(rho)[0]

    def _gcv_and_grad(self, rho):
        """GCV score n * rss / (n - tr(A))^2 and its gradient w.r.t. log smoothing parameters."""
        sp = np.exp(rho)
        beta, Rinv = self._solve(sp)
        resid = self.qty - self.R @ beta
        rss = float(resid @ resid) + self.rss_out
        tr_a = float(np.sum((self.R @ Rinv) ** 2))
        n, denom = self.n, self.n - tr_a
        gcv = n * rss / denom ** 2

        # B = X'X + S_lambda;  d beta / d rho_j = -lambda_j B^-1 S_j beta
        # d rss / d rho_j = 2 lambda_j beta' S_lambda B^-1 S_j beta
        # d tr(A) / d rho_j = -lambda_j tr(B^-1 S_j B^-1 X'X)
        B_inv = Rinv @ Rinv.T
        S_beta = [S @ beta for S in self.Ss]
        Sl_beta = sum((s * sb for s, sb in zip(sp, S_beta)), np.zeros_like(beta))
        M = B_inv @ self.XtX @ B_inv
        grad = np.empty(len(sp))
        for j, (s, S) in enumerate(zip(sp, self.Ss)):
            d_rss = 2 * s * float(Sl_beta @ (B_inv @ S_beta[j]))
            d_tr = -s * float(np.sum(S * M))
            grad[j] = n * (d_rss / denom ** 2 + 2 * rss * d_tr / denom ** 3)
        return gcv, grad

    def _finish(self, sp):
        beta, Rinv = self._solve(sp)
        resid = self.qty - self.R @ beta
        rss = float(resid @ resid) + self.rss_out
        B_inv = Rinv @ Rinv.T                      # (X'X + S_lambda)^-1
        F = B_inv @ (self.R.T @ self.R)
        self.edf = np.diag(F)
        self.edf1 = 2 * self.edf - np.sum(F.T * F, axis=1)
        self.residual_df = self.n - self.edf.sum()
        self.scale = rss / self.residual_df
        self.Vp = B_inv * self.scale
        self.beta = beta
        self.sp = sp

    def term_pvalues(self):
        out = []
        for sl in self.term_slices:
            Xt = self.X[:, sl]
            rank = min(Xt.shape[1], float(self.edf1[sl].sum()))
            out.append(_test_stat(self.beta[sl], Xt, self.Vp[sl, sl], rank, self.residual_df))
        return np.array(out)


# --------------------------------------------------------------------------- Wood (2013) test

def _prob_weighted_chisq_positive(lam, dof):
    """P(sum_j lam_j * chi2_{dof_j} > 0), by Imhof's (1961) inversion formula."""
    lam = np.asarray(lam, dtype=float)
    dof = np.asarray(dof, dtype=float)

    def integrand(u):
        if u == 0.0:
            return 0.5 * float(np.sum(dof * lam))
        theta = 0.5 * np.sum(dof * np.arctan(lam * u))
        log_rho = 0.25 * np.sum(dof * np.log1p((lam * u) ** 2))
        return math.sin(theta) * math.exp(-log_rho) / u  # exp(-x) underflows to 0 safely

    # characteristic scale of the integrand; integrate piecewise for robustness
    scale = 1.0 / max(np.max(np.abs(lam) * np.sqrt(dof)), 1e-300)
    edges = [0.0] + [scale * f for f in (0.5, 1, 2, 4, 8, 16, 64, 256)] + [np.inf]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(integrand, a, b, limit=200, epsabs=1e-13, epsrel=1e-10)
        total += val
    p = 0.5 + total / math.pi
    return min(max(p, 0.0), 1.0)


def _test_stat(p, X, V, rank, res_df):
    """Port of mgcv:::testStat(p, X, V, rank, type=0, res.df) -> p-value."""
    # R's qr(X, tol = 0) does not reorder columns here, so no pivoting
    R = linalg.qr(X, mode="r")[0][:X.shape[1]]
    V = R @ V @ R.T
    V = (V + V.T) / 2
    vals, vecs = linalg.eigh(V)
    vals, vecs = vals[::-1], vecs[:, ::-1]           # decreasing, as R's eigen()
    siv = np.sign(vecs[0])
    siv[siv == 0] = 1
    vecs = vecs * siv

    k = max(0, math.floor(rank))
    nu = abs(rank - k)
    k1 = k + 1 if nu > 0 else k
    r_est = int(np.sum(vals > vals.max() * _EPS ** 0.9))
    if r_est < k1:
        k1 = k = r_est
        nu = 0
        rank = r_est
    vec = vecs[:, :max(k1, 1)].copy()
    if nu > 0 and k > 0:
        if k > 1:
            vec[:, :k - 1] = vec[:, :k - 1] / np.sqrt(vals[:k - 1])
        b12 = math.sqrt(max(0.5 * nu * (1 - nu), 0.0))
        B = np.array([[1.0, b12], [b12, nu]])
        ev = np.diag(vals[k - 1:k1] ** -0.5)
        B = ev @ B @ ev
        w, W = linalg.eigh(B)
        rB = W @ np.diag(np.sqrt(w)) @ W.T
        vec1 = vec.copy()
        vec1[:, k - 1:k1] = (rB @ np.diag([-1.0, 1.0]) @ vec[:, k - 1:k1].T).T
        vec[:, k - 1:k1] = (rB @ vec[:, k - 1:k1].T).T
    else:
        vec = vec * math.sqrt(1 / vals[0]) if k == 0 else vec / np.sqrt(vals[:k])
        vec1 = vec
        if k == 1:
            rank = 1
    Rp = R @ p
    d = float(np.sum((vec.T @ Rp) ** 2))
    d1 = float(np.sum((vec1.T @ Rp) ** 2))
    rank1 = rank
    if nu > 0:
        if k1 == 1:
            rank1 = 1
            val = np.array([1.0])
        else:
            val = np.ones(k1)
            rp = nu + 1
            val[k - 1] = (rp + math.sqrt(rp * (2 - rp))) / 2
            val[k1 - 1] = rp - val[k - 1]
        if res_df <= 0:
            raise NotImplementedError("known-scale case is not used for Gaussian GAMs")
        k0 = max(1, round(res_df))
        dof = np.append(np.ones(len(val)), k0)
        pval = (_prob_weighted_chisq_positive(np.append(val, -d / k0), dof)
                + _prob_weighted_chisq_positive(np.append(val, -d1 / k0), dof)) / 2
    else:
        pval = 2.0
    if pval > 1:
        pval = (stats.f.sf(d / rank1, rank1, res_df) + stats.f.sf(d1 / rank1, rank1, res_df)) / 2
    return min(1.0, pval)


# --------------------------------------------------------------------------- pruning

def n_basis_functions(n, q, n_basis=10):
    """Basis size per smooth, reduced to keep >= 3 samples per basis function (CAM's train_gam)."""
    if n / q < 3 * n_basis:
        return math.ceil(n / (3 * q))
    return n_basis


def gam_pvalues(y, parents, n_basis=10):
    """p-values of each smooth term in y ~ s(parent_1) + ... (as CAM's train_gam + selGam)."""
    parents = np.asarray(parents, dtype=float)
    if parents.ndim == 1:
        parents = parents[:, None]
    n, q = parents.shape
    k = n_basis_functions(n, q, n_basis)
    bases = [tprs_basis(parents[:, j], k) for j in range(q)]
    return GAMFit(y, bases).term_pvalues()
