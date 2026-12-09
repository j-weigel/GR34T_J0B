"""
Kart physics + fitness evaluation (numba-accelerated).

Kart: Yoshi + Teddy Buggy + Roller + Cloud Glider, 150cc.
MK8DX stat points (driver+body+tires+glider) -> menu value = (points+3)/4
    Speed 8 -> 2.75   Accel 16 -> 4.75   Weight 6 -> 2.25
    Handling 14 -> 4.25   Off-road 11 -> 3.5   Mini-Turbo 18 -> 5.25
These menu values are mapped to the physical constants below (low top speed,
very high acceleration and mini-turbo, good handling, mid off-road).

GENOME (all genes in [-1, 1]), N = number of racing-line control points:
    g[0:N]       lateral offset of the racing line at N evenly spaced stations
                 (scaled by MAX_OFFSET metres; can leave the road -> grass)
    g[N:2N]      drift switch for each segment (drift allowed when gene > 0)
    g[2N:2N+3]   mushroom arming points: lap fraction (g+1)/2 for each of the 3 mushrooms
    g[2N+3:2N+6] mushroom mode: <=0 fire immediately when armed,
                 >0 'shortcut mode' - fire on the first grass contact after arming
                 (or after a 5 s fuse if the kart never leaves the road)

DRIVER: a pure-pursuit controller follows the racing line encoded by the genome;
the physics decide how well the kart can actually follow it.
"""
import numpy as np
try:
    from numba import njit
except ImportError:                       # graceful (slow) fallback
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

# ---------------------------------------------------------------- kart stats
STATS = dict(speed=2.75, accel=4.75, weight=2.25, handling=4.25, offroad=3.5, miniturbo=5.25)

DT = 1.0 / 60.0
T_MAX = 75.0
VMAX = 21.0 + 1.2 * (STATS['speed'] - 2.75)          # m/s, 150cc top speed for this build
ACCEL = 9.0 + 1.0 * STATS['accel']                     # m/s^2 at standstill
GRASS_CAP = 0.30 + 0.035 * STATS['offroad']            # fraction of VMAX on grass
GRASS_DECEL = 32.0
OVERSPEED_DECEL = 6.0
STEER_KMAX = 1.0 / (13.0 - STATS['handling'])          # tightest non-drift curvature
A_SLIDE = 10.0 + 1.2 * STATS['handling']               # lateral accel limit (grip)
A_SCRUB = 0.65 * A_SLIDE                               # above this, cornering scrubs speed
SCRUB_K = 0.45
DRIFT_KMIN = 1.0 / 70.0                                # drifts must keep turning
DRIFT_KMAX = 1.0 / 7.5
A_DRIFT = 20.0 + 1.6 * STATS['handling']               # drifting holds much more lateral accel
DRIFT_SPEED_FACTOR = 0.94
DRIFT_MIN_SPEED = 9.0
# Mini-turbo charge thresholds (s of drifting on road) and boost lengths (s)
MT_SCALE = 1.0 - 0.06 * (STATS['miniturbo'] - 3.0)     # better MT stat -> faster charge
MT_T1, MT_T2, MT_T3 = 0.55 * MT_SCALE, 1.15 * MT_SCALE, 1.95 * MT_SCALE
MT_B1, MT_B2, MT_B3 = 0.45, 0.95, 1.45
MT_CAP = 1.15
MT_PUSH = 40.0
MUSH_TIME = 1.35
MUSH_CAP = 1.38
MUSH_PUSH = 60.0
SPIN_TIME = 0.8
KART_R = 1.2
MAX_JUMP = 300.0     # progress bookkeeping: fences (not this) decide which cuts are legal
N_CTRL = 36
SPS = 20             # path samples per control segment
MAX_OFFSET = 55.0    # m
GENOME_LEN = 2 * N_CTRL + 6
MUSH_FUSE = 5.0


# ------------------------------------------------------------- racing line
@njit(cache=True)
def build_path(offsets, center, normal, n_ctrl, sps, max_off):
    nc = center.shape[0]
    cps = np.empty((n_ctrl, 2))
    for i in range(n_ctrl):
        j = (i * nc) // n_ctrl
        o = offsets[i] * max_off
        cps[i, 0] = center[j, 0] + normal[j, 0] * o
        cps[i, 1] = center[j, 1] + normal[j, 1] * o
    M = n_ctrl * sps
    path = np.empty((M, 2))
    for i in range(n_ctrl):
        p0 = cps[(i - 1) % n_ctrl]; p1 = cps[i]
        p2 = cps[(i + 1) % n_ctrl]; p3 = cps[(i + 2) % n_ctrl]
        for k in range(sps):
            t = k / sps; t2 = t * t; t3 = t2 * t
            for d in range(2):
                path[i * sps + k, d] = 0.5 * (2 * p1[d] + (-p0[d] + p2[d]) * t
                                              + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2
                                              + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)
    cum = np.empty(M + 1)
    cum[0] = 0.0
    for k in range(M):
        a = path[k]; b = path[(k + 1) % M]
        cum[k + 1] = cum[k] + np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
    return path, cum


@njit(cache=True)
def wrap_pi(a):
    while a > np.pi:
        a -= 2 * np.pi
    while a < -np.pi:
        a += 2 * np.pi
    return a


@njit(cache=True)
def cow_pos(cows, k, t):
    c = cows[k]
    n = np.sqrt(c[2] * c[2] + c[3] * c[3])
    off = c[4] * np.sin(c[5] * t + c[6])
    return c[0] + c[2] / n * off, c[1] + c[3] / n * off


# ------------------------------------------------------------- simulation
@njit(cache=True)
def simulate(genome, center, normal, terrain, s_field, x0, y0, cell, L, cows, cow_r,
             record, rec):
    """Returns (fitness, lap_time, progress, finished, stats[8]).
    rec (n_steps x 10) is filled when record=True:
      t, x, y, heading, speed, drift_dir, mt_tier_charged, boost_kind, terrain, progress
    stats: [drift_count, purple_mts, orange_mts, blue_mts, grass_time, wall_hits, cow_hits, mush_used]
    """
    N = N_CTRL
    path, cum = build_path(genome[0:N], center, normal, N, SPS, MAX_OFFSET)
    M = path.shape[0]
    ptotal = cum[M]
    # mushroom trigger points (sorted lap fractions)
    order = np.argsort(genome[2 * N:2 * N + 3])
    mush = (genome[2 * N:2 * N + 3][order] + 1.0) * 0.5
    mmode = genome[2 * N + 3:2 * N + 6][order]
    armed_t = 0.0

    ny, nx = terrain.shape
    # start on the start line, facing along the track
    x = center[0, 0]; y = center[0, 1]
    tx = center[1, 0] - center[0, 0]; ty = center[1, 1] - center[0, 1]
    h = np.arctan2(ty, tx)
    v = 0.0
    t = 0.0
    ci = 0
    s_prev = 0.0
    progress = 0.0
    drift = 0           # -1/0/+1 direction
    charge = 0.0
    boost_t = 0.0       # mini-turbo boost remaining
    mush_t = 0.0        # mushroom boost remaining
    spin_t = 0.0
    mi = 0
    cow_cd = 0.0
    stats = np.zeros(8)
    nsteps = int(T_MAX / DT)
    finished = False
    lap_time = T_MAX
    last_boost_kind = 0
    for step in range(nsteps):
        # ---- locate on racing line (local search forward)
        best = 1e18; bi = ci
        for k in range(-6, 40):
            j = (ci + k) % M
            dx = path[j, 0] - x; dy = path[j, 1] - y
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2; bi = j
        ci = bi
        # ---- terrain lookup
        gx = int((x - x0) / cell); gy = int((y - y0) / cell)
        if gx < 0: gx = 0
        if gy < 0: gy = 0
        if gx >= nx: gx = nx - 1
        if gy >= ny: gy = ny - 1
        ter = terrain[gy, gx]
        # ---- mushrooms
        if mi < 3 and progress >= mush[mi] * L:
            fire = False
            if mmode[mi] <= 0.0:
                fire = True
            else:
                armed_t += DT
                if (ter == 1 and mush_t <= 0.0) or armed_t > MUSH_FUSE:
                    fire = True
            if fire:
                mush_t = MUSH_TIME
                mi += 1
                armed_t = 0.0
                stats[7] += 1
        # ---- pure pursuit target
        Ld = 5.0 + 0.5 * v
        target = cum[ci] + Ld
        tj = ci
        while True:
            nj = tj + 1
            dist_n = cum[nj] if nj <= M else cum[M] + cum[nj - M]
            if dist_n >= target or nj - ci > M // 2:
                break
            tj = nj
        tj = tj % M
        dx = path[tj, 0] - x; dy = path[tj, 1] - y
        dd = np.sqrt(dx * dx + dy * dy) + 1e-6
        alpha = wrap_pi(np.arctan2(dy, dx) - h)
        k_des = 2.0 * np.sin(alpha) / dd
        seg = ci // SPS
        drift_gene = genome[N + seg] > 0.0
        # ---- drift state machine
        if drift == 0:
            if drift_gene and v > DRIFT_MIN_SPEED and abs(k_des) > 1.0 / 120.0 and spin_t <= 0:
                drift = 1 if k_des > 0 else -1
                charge = 0.0
                stats[0] += 1
        else:
            release = (not drift_gene) or (drift * k_des < -0.004) or v < 6.0
            if release:
                if charge >= MT_T3:
                    boost_t = MT_B3; stats[1] += 1; last_boost_kind = 3
                elif charge >= MT_T2:
                    boost_t = MT_B2; stats[2] += 1; last_boost_kind = 2
                elif charge >= MT_T1:
                    boost_t = MT_B1; stats[3] += 1; last_boost_kind = 1
                drift = 0
                charge = 0.0
        # ---- curvature actually achieved
        v2 = max(v * v, 1.0)
        if drift != 0:
            kmax = min(DRIFT_KMAX, A_DRIFT / v2)
            kk = drift * k_des
            if kk < DRIFT_KMIN: kk = DRIFT_KMIN
            if kk > kmax: kk = kmax
            kappa = drift * kk
            if ter == 0:
                charge += DT
        else:
            kmax = min(STEER_KMAX, A_SLIDE / v2)
            kappa = k_des
            if kappa > kmax: kappa = kmax
            if kappa < -kmax: kappa = -kmax
        # ---- longitudinal dynamics
        boosting = (boost_t > 0) or (mush_t > 0)
        cap = VMAX
        if drift != 0:
            cap *= DRIFT_SPEED_FACTOR
        if mush_t > 0:
            cap = VMAX * MUSH_CAP
        elif boost_t > 0:
            cap = VMAX * MT_CAP
        if ter == 1 and not boosting:
            cap = VMAX * GRASS_CAP
        if spin_t > 0:
            v -= 25.0 * DT
            if v < 0: v = 0.0
            spin_t -= DT
        elif v < cap:
            if mush_t > 0:
                v += MUSH_PUSH * DT
            elif boost_t > 0:
                v += MT_PUSH * DT
            else:
                v += ACCEL * (1.0 - v / cap) * DT + 0.0
            if v > cap: v = cap
        else:
            dec = GRASS_DECEL if ter == 1 else OVERSPEED_DECEL
            v -= dec * DT
            if v < cap: v = cap
        if drift == 0:
            alat = v * v * abs(kappa)
            if alat > A_SCRUB:
                v -= SCRUB_K * (alat - A_SCRUB) * DT
        if ter == 1 and not boosting:
            stats[4] += DT
        if boost_t > 0: boost_t -= DT
        if mush_t > 0: mush_t -= DT
        # ---- integrate pose
        h = wrap_pi(h + v * kappa * DT)
        nxp = x + v * np.cos(h) * DT
        nyp = y + v * np.sin(h) * DT
        gx2 = int((nxp - x0) / cell); gy2 = int((nyp - y0) / cell)
        hit = gx2 < 0 or gy2 < 0 or gx2 >= nx or gy2 >= ny
        if not hit:
            hit = terrain[gy2, gx2] == 2
        if hit:
            stats[5] += 1
            if stats[5] > 90:          # wedged against a fence: give up (DNF)
                break
            v *= 0.3
            drift = 0; charge = 0.0
            h = wrap_pi(h + 0.5 * alpha)
        else:
            x = nxp; y = nyp
        # ---- cows
        if cow_cd > 0:
            cow_cd -= DT
        else:
            for k in range(cows.shape[0]):
                cx, cy = cow_pos(cows, k, t)
                if (cx - x) ** 2 + (cy - y) ** 2 < (cow_r + KART_R) ** 2:
                    v *= 0.25
                    spin_t = SPIN_TIME
                    drift = 0; charge = 0.0; boost_t = 0.0
                    cow_cd = 1.5
                    stats[6] += 1
                    break
        t += DT
        # ---- lap progress (anti-skip rule)
        gx = int((x - x0) / cell); gy = int((y - y0) / cell)
        if gx >= 0 and gy >= 0 and gx < nx and gy < ny:
            s_now = s_field[gy, gx]
            ds = s_now - s_prev
            if ds > L / 2: ds -= L
            if ds < -L / 2: ds += L
            if abs(ds) < MAX_JUMP:
                progress += ds
                s_prev = s_now
        if record:
            rec[step, 0] = t; rec[step, 1] = x; rec[step, 2] = y; rec[step, 3] = h
            rec[step, 4] = v; rec[step, 5] = drift
            tier = 0
            if drift != 0:
                if charge >= MT_T3: tier = 3
                elif charge >= MT_T2: tier = 2
                elif charge >= MT_T1: tier = 1
            rec[step, 6] = tier
            bk = 0
            if mush_t > 0: bk = 4
            elif boost_t > 0: bk = last_boost_kind
            rec[step, 7] = bk
            rec[step, 8] = terrain[min(max(int((y - y0) / cell), 0), ny - 1), min(max(int((x - x0) / cell), 0), nx - 1)]
            rec[step, 9] = progress
        if progress >= L:
            # sub-step interpolation of the finish crossing
            over = progress - L
            lap_time = t - over / max(v, 1.0)
            finished = True
            if record:
                rec[step + 1, 0] = -1.0
            break
    if finished:
        fit = lap_time
    else:
        fit = T_MAX + 100.0 * (1.0 - max(progress, 0.0) / L)
    return fit, lap_time, progress, finished, stats


class Evaluator:
    """Holds the baked track arrays and evaluates genomes."""
    def __init__(self, track):
        from track import COWS, COW_RADIUS
        self.tr = track
        self.args = (track.center, track.normal, track.terrain, track.s_field,
                     track.x0, track.y0, 0.5, track.length, COWS, COW_RADIUS)
        self.dummy = np.zeros((1, 10))
        self.n_evals = 0

    def fitness(self, g):
        self.n_evals += 1
        return simulate(np.clip(g, -1, 1), *self.args, False, self.dummy)[0]

    def batch(self, pop):
        return np.array([self.fitness(g) for g in pop])

    def detail(self, g):
        rec = np.zeros((int(T_MAX / DT) + 2, 10))
        fit, lap, prog, fin, stats = simulate(np.clip(g, -1, 1), *self.args, True, rec)
        n = int(np.argmax(rec[:, 0] < 0)) if (rec[:, 0] < 0).any() else int(np.argmax(rec[:, 0] == 0) or len(rec))
        return dict(fitness=fit, lap=lap, progress=prog, finished=fin, stats=stats, rec=rec[:n])

    def path(self, g):
        p, _ = build_path(np.clip(g, -1, 1)[:N_CTRL], self.tr.center, self.tr.normal, N_CTRL, SPS, MAX_OFFSET)
        return p
