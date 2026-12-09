"""
Four evolutionary optimisers sharing one genome, one fitness function
(simulated lap time, lower is better) and one evaluation budget.

    GA     - real-coded Genetic Algorithm (tournament, BLX-alpha, gaussian mutation, elitism)
    ES     - (mu/rho + lambda) Evolution Strategy with self-adaptive step size
    CMAES  - Covariance Matrix Adaptation Evolution Strategy (Hansen 2016 tutorial)
    DE     - Differential Evolution, DE/rand/1/bin with dithered F

Every optimiser calls `log(pop, fits)` once per generation, so the logger can
record best-so-far, generation statistics and snapshots against the number of
fitness evaluations used.
"""
import numpy as np
from sim import N_CTRL, GENOME_LEN


def initial_population(rng, n):
    """Common starting distribution: racing line near the centre line,
    random drift switches, random mushroom timings."""
    P = np.empty((n, GENOME_LEN))
    P[:, :N_CTRL] = rng.normal(0, 0.05, (n, N_CTRL))
    P[:, N_CTRL:] = rng.uniform(-1, 1, (n, GENOME_LEN - N_CTRL))
    return np.clip(P, -1, 1)


class Logger:
    def __init__(self, ev, budget, snap_every):
        self.ev, self.budget, self.snap_every = ev, budget, snap_every
        self.best_f, self.best_g = np.inf, None
        self.rows, self.snaps = [], []
        self.next_snap = 0
        self.gen = 0

    def evaluate(self, pop):
        f = self.ev.batch(pop)
        return f

    def log(self, pop, fits):
        i = int(np.argmin(fits))
        if fits[i] < self.best_f:
            self.best_f, self.best_g = float(fits[i]), pop[i].copy()
        n = self.ev.n_evals
        finished = fits < 75
        self.rows.append(dict(gen=self.gen, evals=n, best=self.best_f,
                              gen_best=float(fits[i]),
                              gen_median=float(np.median(fits)),
                              gen_mean_finishers=float(fits[finished].mean()) if finished.any() else None,
                              finish_rate=float(finished.mean()),
                              diversity=float(np.mean(np.std(pop[:, :N_CTRL], axis=0)))))
        while n >= self.next_snap:
            self.snaps.append(dict(gen=self.gen, evals=n, best=self.best_f, genome=self.best_g.copy()))
            self.next_snap = self.next_snap + self.snap_every if self.next_snap else self.snap_every
        self.gen += 1

    @property
    def done(self):
        return self.ev.n_evals >= self.budget


# ------------------------------------------------------------------- GA
def run_ga(ev, budget, rng, log, pop_size=60, elite=2, tour=3, pc=0.9, alpha=0.3,
           pm=None, sigma=0.12):
    n = GENOME_LEN
    pm = pm or 3.0 / n
    P = initial_population(rng, pop_size)
    F = log.evaluate(P); log.log(P, F)
    while not log.done:
        order = np.argsort(F)
        children = [P[i].copy() for i in order[:elite]]
        while len(children) < pop_size:
            def pick():
                c = rng.integers(0, pop_size, tour)
                return P[c[np.argmin(F[c])]]
            a, b = pick(), pick()
            if rng.random() < pc:                                  # BLX-alpha crossover
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                d = hi - lo
                child = rng.uniform(lo - alpha * d, hi + alpha * d)
            else:
                child = a.copy()
            m = rng.random(n) < pm                                 # gaussian mutation
            child[m] += rng.normal(0, sigma, m.sum())
            children.append(np.clip(child, -1, 1))
        P = np.array(children)
        F = log.evaluate(P); log.log(P, F)


# ------------------------------------------------------------------- ES
def run_es(ev, budget, rng, log, mu=12, lam=60, rho=2, sigma0=0.15):
    n = GENOME_LEN
    tau = 1.0 / np.sqrt(n)
    P = initial_population(rng, lam)
    S = np.full(lam, sigma0)
    F = log.evaluate(P); log.log(P, F)
    idx = np.argsort(F)[:mu]
    P, S, F = P[idx], S[idx], F[idx]
    while not log.done:
        kids, ks = [], []
        for _ in range(lam):
            par = rng.choice(mu, rho, replace=False)
            x = P[par].mean(0)                                     # intermediate recombination
            s = np.exp(np.log(S[par]).mean()) * np.exp(tau * rng.normal())
            s = float(np.clip(s, 1e-4, 0.6))
            kids.append(np.clip(x + s * rng.normal(size=n), -1, 1)); ks.append(s)
        K, KS = np.array(kids), np.array(ks)
        KF = log.evaluate(K); log.log(K, KF)
        allP = np.vstack([P, K]); allS = np.concatenate([S, KS]); allF = np.concatenate([F, KF])
        idx = np.argsort(allF)[:mu]                                # plus-selection
        P, S, F = allP[idx], allS[idx], allF[idx]


# ------------------------------------------------------------------- CMA-ES
def run_cmaes(ev, budget, rng, log, sigma0=0.1, lam=None):
    n = GENOME_LEN
    lam = lam or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = initial_population(rng, 1)[0] * 0.0
    m[:N_CTRL] = 0.0
    sigma = sigma0
    pc_, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    invsqrtC = np.eye(n)
    eigeneval, counteval = 0, 0
    while not log.done:
        Z = rng.normal(size=(lam, n))
        Y = Z * D @ B.T
        X = m + sigma * Y
        Xc = np.clip(X, -1, 1)
        F = log.evaluate(Xc) + 0.5 * np.sum((X - Xc) ** 2, axis=1)   # boundary penalty
        log.log(Xc, F)
        counteval += lam
        idx = np.argsort(F)
        xold = m
        m = X[idx[:mu]].T @ w
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ (m - xold) / sigma
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * counteval / lam)) / chiN < 1.4 + 2 / (n + 1)
        pc_ = (1 - cc) * pc_ + hsig * np.sqrt(cc * (2 - cc) * mueff) * (m - xold) / sigma
        artmp = (X[idx[:mu]] - xold) / sigma
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc_, pc_) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * artmp.T @ np.diag(w) @ artmp)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sigma = min(sigma, 1.0)
        if counteval - eigeneval > lam / (c1 + cmu) / n / 10:
            eigeneval = counteval
            C = np.triu(C) + np.triu(C, 1).T
            D2, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(D2, 1e-20))
            invsqrtC = B @ np.diag(1 / D) @ B.T


# ------------------------------------------------------------------- DE
def run_de(ev, budget, rng, log, NP=60, CR=0.9):
    n = GENOME_LEN
    P = initial_population(rng, NP)
    F = log.evaluate(P); log.log(P, F)
    while not log.done:
        T = np.empty_like(P)
        for i in range(NP):
            r0, r1, r2 = rng.choice([j for j in range(NP) if j != i], 3, replace=False)
            Fw = rng.uniform(0.4, 0.9)                             # dithered scale factor
            v = P[r0] + Fw * (P[r1] - P[r2])                       # DE/rand/1
            cross = rng.random(n) < CR
            cross[rng.integers(n)] = True
            T[i] = np.clip(np.where(cross, v, P[i]), -1, 1)
        TF = log.evaluate(T)
        better = TF <= F
        P[better], F[better] = T[better], TF[better]
        log.log(T, TF)


ALGOS = {
    'GA':    dict(fn=run_ga,    name='Genetic Algorithm',            color='#e4572e'),
    'ES':    dict(fn=run_es,    name='(μ+λ) Evolution Strategy', color='#2e86ab'),
    'CMAES': dict(fn=run_cmaes, name='CMA-ES',                       color='#8a4fbe'),
    'DE':    dict(fn=run_de,    name='Differential Evolution',       color='#3bb273'),
}
