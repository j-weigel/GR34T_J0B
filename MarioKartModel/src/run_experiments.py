"""
Run every optimiser for several seeds with the same evaluation budget and save
raw results to results/runs/<ALGO>_seed<k>.pkl

    python run_experiments.py --budget 40000 --seeds 5 --workers 2
"""
import argparse, os, pickle, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'runs')


def one_run(job):
    algo, seed, budget, snap_every = job
    from track import Track
    from sim import Evaluator
    from algorithms import ALGOS, Logger
    tr = Track()
    ev = Evaluator(tr)
    log = Logger(ev, budget, snap_every)
    t0 = time.time()
    ALGOS[algo]['fn'](ev, budget, np.random.default_rng(1000 + seed), log)
    res = dict(algo=algo, seed=seed, budget=budget, evals=ev.n_evals, wall=time.time() - t0,
               best_f=log.best_f, best_g=log.best_g, rows=log.rows, snaps=log.snaps)
    with open(os.path.join(OUT, f'{algo}_seed{seed}.pkl'), 'wb') as f:
        pickle.dump(res, f)
    return f'{algo} seed {seed}: {log.best_f:.3f}s in {res["wall"]:.0f}s wall'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=40000)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--snap', type=int, default=500)
    ap.add_argument('--algos', default='GA,ES,CMAES,DE')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from track import Track
    from sim import Evaluator, GENOME_LEN
    Evaluator(Track()).fitness(np.zeros(GENOME_LEN))      # warm the numba cache once
    jobs = [(al, s, a.budget, a.snap) for s in range(a.seeds) for al in a.algos.split(',')]
    with Pool(a.workers) as p:
        for msg in p.imap_unordered(one_run, jobs):
            print(msg, flush=True)
