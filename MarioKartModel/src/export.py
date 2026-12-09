"""
Aggregate the raw runs into:
    results/summary.json        - numbers for the report
    results/convergence.png     - median best lap vs evaluations (IQR band)
    results/champions.png       - each algorithm's champion racing line
    web/data.js                 - everything the website needs (window.MMM = {...})
"""
import glob, json, os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from track import _track, COWS, COW_RADIUS, CELL
from sim import Evaluator, N_CTRL, GENOME_LEN, STATS, DT
import sim
from algorithms import ALGOS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
WEB = os.path.join(HERE, '..', 'web')
os.makedirs(WEB, exist_ok=True)

tr = _track()
ev = Evaluator(tr)
runs = {k: [] for k in ALGOS}
for f in sorted(glob.glob(os.path.join(RES, os.environ.get('RUNS', 'runs'), '*.pkl'))):
    r = pickle.load(open(f, 'rb'))
    runs[r['algo']].append(r)
budget = max(r['budget'] for v in runs.values() for r in v)
grid = np.arange(0, budget + 1, 400)
grid[0] = 60


def curve(rows):
    e = np.array([r['evals'] for r in rows]); b = np.array([r['best'] for r in rows])
    out = []
    for g in grid:
        i = np.searchsorted(e, g, side='right') - 1
        out.append(b[max(i, 0)])
    return np.array(out)


def r2(a, d=2):
    return np.round(np.asarray(a, float), d).tolist()


def traj_codes(rec):
    # code: bit0 drift, bits1-2 MT boost tier, bit3 mushroom, bit4 grass, bits5-6 charge tier
    drift = rec[:, 5] != 0
    bk = rec[:, 7].astype(int)
    code = drift.astype(int) | (np.where(bk == 4, 0, bk) << 1) | ((bk == 4).astype(int) << 3) \
        | ((rec[:, 8] == 1).astype(int) << 4) | (rec[:, 6].astype(int) << 5)
    return code


def mush_points(rec):
    """[x, y, t_fire, lap_fraction_at_fire, fraction_of_boost_spent_on_grass] per mushroom fired.
    Chained mushrooms (fired while one is still burning) are split by the 1.35 s duration."""
    m = rec[:, 7] == 4
    out = []
    starts = np.where(m & ~np.r_[False, m[:-1]])[0]
    for i in starts:
        j = i
        while j < len(rec) and m[j]:
            j += 1
        n_sub = max(1, int(round((j - i) * DT / sim.MUSH_TIME)))
        for k in range(n_sub):
            a = i + (j - i) * k // n_sub; b = i + (j - i) * (k + 1) // n_sub
            out.append([round(float(rec[a, 1]), 1), round(float(rec[a, 2]), 1), round(float(rec[a, 0]), 2),
                        round(float(rec[a, 9] / tr.length), 3), round(float((rec[a:b, 8] == 1).mean()), 2)])
    return out


def detail_summary(d):
    rec = d['rec']; st = d['stats']
    grass = rec[:, 8] == 1; mush = rec[:, 7] == 4
    return dict(lap=round(float(d['lap']), 3), finished=bool(d['finished']),
                drifts=int(st[0]), purple=int(st[1]), orange=int(st[2]), blue=int(st[3]),
                grass_boosted=round(float((grass & mush).sum() * DT + (grass & (rec[:, 7] > 0) & ~mush).sum() * DT), 2),
                grass_slow=round(float((grass & (rec[:, 7] == 0)).sum() * DT), 2),
                wall_hits=int(st[5]), cow_hits=int(st[6]), mushrooms=int(st[7]),
                mush_on_grass=round(float((grass & mush).sum() / max(mush.sum(), 1)), 2),
                top_speed=round(float(rec[:, 4].max()), 2), avg_speed=round(float(tr.length / d['lap']), 2))


data = dict(algos={}, order=list(ALGOS.keys()), budget=int(budget), grid=grid.tolist())
summary = {}
fig, ax = plt.subplots(figsize=(9, 5))
for k, a in ALGOS.items():
    rs = sorted(runs[k], key=lambda r: r['seed'])
    C = np.array([curve(r['rows']) for r in rs])
    med, q1, q3 = np.median(C, 0), np.percentile(C, 25, 0), np.percentile(C, 75, 0)
    ax.plot(grid, med, color=a['color'], label=a['name'], lw=2)
    ax.fill_between(grid, q1, q3, color=a['color'], alpha=0.15)
    finals = [r['best_f'] for r in rs]
    champ = min(rs, key=lambda r: r['best_f'])
    d = ev.detail(champ['best_g'])
    # evals needed to beat thresholds (median over seeds)
    def evals_to(th):
        out = []
        for c in C:
            i = np.where(c <= th)[0]
            out.append(int(grid[i[0]]) if len(i) else None)
        return out
    # evolution snapshots for the champion's run (deduplicated)
    snaps, last = [], None
    for s in champ['snaps']:
        key = s['genome'].tobytes()
        if key == last:
            snaps.append(dict(evals=int(s['evals']), gen=int(s['gen']), same=True)); continue
        last = key
        sd = ev.detail(s['genome']); rec = sd['rec'][::8]
        snaps.append(dict(evals=int(s['evals']), gen=int(s['gen']), lap=round(float(sd['fitness']), 3),
                          finished=bool(sd['finished']),
                          x=r2(rec[:, 1], 1), y=r2(rec[:, 2], 1), c=traj_codes(rec).tolist(),
                          mush=mush_points(sd['rec'])))
    rows = champ['rows']
    rec = d['rec'][::2]
    data['algos'][k] = dict(
        name=a['name'], color=a['color'],
        median=r2(med, 3), q1=r2(q1, 3), q3=r2(q3, 3),
        seeds=[dict(seed=r['seed'], best=round(r['best_f'], 3), curve=r2(curve(r['rows']), 3),
                    gens=len(r['rows'])) for r in rs],
        champ_seed=champ['seed'],
        champ_gens=[dict(gen=r['gen'], evals=r['evals'], best=round(r['best'], 3), med=round(r['gen_median'], 3),
                         div=round(r['diversity'], 4), fin=round(r['finish_rate'], 3))
                    for r in rows[::max(1, len(rows) // 300)]],
        summary=detail_summary(d),
        evals_to_36=evals_to(36.0), evals_to_35=evals_to(35.0),
        snaps=snaps,
        race=dict(t=r2(rec[:, 0], 3), x=r2(rec[:, 1], 2), y=r2(rec[:, 2], 2), h=r2(rec[:, 3], 3),
                  v=r2(rec[:, 4], 2), p=r2(rec[:, 9] / tr.length, 4), c=traj_codes(rec).tolist(), mush=mush_points(d['rec'])),
        genome=r2(champ['best_g'], 4))
    summary[k] = dict(name=a['name'], finals=[round(f, 3) for f in finals], median=round(float(np.median(finals)), 3),
                      best=round(min(finals), 3), worst=round(max(finals), 3), mean=round(float(np.mean(finals)), 3),
                      std=round(float(np.std(finals)), 3), champion=detail_summary(d),
                      generations=[len(r['rows']) for r in rs])
    print(k, summary[k]['finals'], summary[k]['champion'])

ax.set_xlabel('fitness evaluations'); ax.set_ylabel('best lap time so far (s)')
ax.grid(alpha=.3); ax.legend(); ax.set_title(f'Moo Moo Meadows - median of {len(rs)} seeds (IQR shaded)')
fig.tight_layout(); fig.savefig(os.path.join(RES, 'convergence.png'), dpi=130)

# baseline: centre line, no drifting, mushrooms fired on the start straight
base = np.zeros(GENOME_LEN); base[N_CTRL:2 * N_CTRL] = -1
base[2 * N_CTRL:2 * N_CTRL + 3] = [-1, -0.99, -0.98]; base[2 * N_CTRL + 3:] = -1
bd = ev.detail(base); rec = bd['rec'][::2]
data['baseline'] = dict(name='Centre-line driver', color='#9aa0a6', summary=detail_summary(bd),
                        race=dict(t=r2(rec[:, 0], 3), x=r2(rec[:, 1], 2), y=r2(rec[:, 2], 2), h=r2(rec[:, 3], 3),
                                  v=r2(rec[:, 4], 2), p=r2(rec[:, 9] / tr.length, 4), c=traj_codes(rec).tolist(), mush=mush_points(bd['rec'])))
summary['baseline'] = detail_summary(bd)
print('baseline', summary['baseline'])

# track geometry for drawing ---------------------------------------------------
import base64, io
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure
cls = tr.classes
bounds = [tr.x0, tr.y0, tr.x0 + tr.nx * CELL, tr.y0 + tr.ny * CELL]


def png_uri(arr, mode='L'):
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def contours(mask, tol=0.6, min_len=8):
    out = []
    for c in measure.find_contours(np.pad(mask.astype(float), 1), 0.5):
        c = measure.approximate_polygon(c, tol)
        if len(c) < min_len // 2:
            continue
        xs = tr.x0 + (c[:, 1] - 1 + 0.5) * CELL
        ys = tr.y0 + (c[:, 0] - 1 + 0.5) * CELL
        if np.hypot(np.diff(xs), np.diff(ys)).sum() < min_len:
            continue
        out.append(np.round(np.stack([xs, ys], 1), 1).tolist())
    return out


inside = np.isin(cls, [0, 1, 4, 5, 6, 7])
# display copy: drop specks of road-coloured map art lying in the meadow (a few m2, never driven over)
disp_cls = cls.copy()
lab_r, n_r = ndi.label(cls == 0)
if n_r > 1:
    sz_r = ndi.sum(cls == 0, lab_r, range(1, n_r + 1))
    keep = np.argmax(sz_r) + 1
    disp_cls[(lab_r != keep) & (cls == 0)] = 1
fences = contours(inside, 0.8, 20)
pen_props = [p for p in tr.props if p['kind'] == 'pen']
pen_fence = []
for p in pen_props:
    lab, n = ndi.label(cls == 7)
    gx, gy = int((p['x'] - tr.x0) / CELL), int((p['y'] - tr.y0) / CELL)
    if lab[gy, gx]:
        pen_fence += contours(lab == lab[gy, gx], 0.8, 20)
road_edges = contours(disp_cls == 0, 0.5, 6)
# cosmetic height map (does not affect the physics)
HS = 4.0
PADH = 260.0
hx0, hy0 = bounds[0] - PADH, bounds[1] - PADH
hnx = int((bounds[2] - bounds[0] + 2 * PADH) / HS) + 1
hny = int((bounds[3] - bounds[1] + 2 * PADH) / HS) + 1
HX, HY = np.meshgrid(hx0 + np.arange(hnx) * HS, hy0 + np.arange(hny) * HS)
gx = ((HX - tr.x0) / CELL).astype(int)
gy = ((HY - tr.y0) / CELL).astype(int)
ok = (gx >= 0) & (gy >= 0) & (gx < tr.nx) & (gy < tr.ny)
C = np.full(HX.shape, 2, np.int8)
C[ok] = cls[gy[ok], gx[ok]]
ins = np.isin(C, [0, 1, 4, 5, 6, 7])
void = C == 3
d_out = ndi.distance_transform_edt(~ins & ~void) * HS
d_void = ndi.distance_transform_edt(void) * HS
h = 1.1 * np.sin(HX / 47 + 0.6) * np.cos(HY / 39 - 0.3) + 0.35 * np.sin((HX + HY) / 23)
h += np.clip((d_out - 8) / 160, 0, 1) ** 2 * 30 * (0.65 + 0.35 * np.sin(HX / 61 + HY / 53))
h += 13 * np.clip(d_void / 30, 0, 1) ** 1.3
for (mx, my, mr) in tr.mounds:
    h += 2.2 * np.exp(-((HX - mx) ** 2 + (HY - my) ** 2) / (mr * 0.9) ** 2)
h = ndi.gaussian_filter(h, 1.2)
hmin = float(h.min())
hq = np.clip(np.round((h - hmin) / 0.15), 0, 255).astype(np.uint8)
start_i = 0
cen = tr.center[::8]
data['track'] = dict(
    center=r2(cen, 2), normal=r2(tr.normal[::8], 4), half_width=r2(tr.half_width[::8], 2),
    length=round(float(tr.length), 1), bounds=r2(bounds, 2), cell=CELL,
    raster=dict(w=int(tr.nx), h=int(tr.ny), png=png_uri((np.flipud(disp_cls) * 28).astype(np.uint8))),
    heights=dict(x0=hx0, y0=hy0, step=HS, nx=hnx, ny=hny, min=round(hmin, 3), q=0.15,
                 png=png_uri(np.flipud(hq))),
    fences=fences, pen_fence=pen_fence, road_edges=road_edges,
    props=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items()} for p in tr.props],
    mounds=r2(tr.mounds, 2), cows=r2(COWS, 3), cow_r=COW_RADIUS,
    road=round(float(np.median(tr.half_width)), 2),
    stations=[r2(tr.center[(i * len(tr.center)) // N_CTRL], 1) for i in range(N_CTRL)])
data['kart'] = dict(stats=STATS, vmax=round(sim.VMAX, 2), mush_cap=sim.MUSH_CAP, mt_cap=sim.MT_CAP,
                    grass_cap=round(sim.GRASS_CAP, 3), mt_thresholds=r2([sim.MT_T1, sim.MT_T2, sim.MT_T3], 2),
                    mt_boosts=[sim.MT_B1, sim.MT_B2, sim.MT_B3], mush_time=sim.MUSH_TIME)
data['genome'] = dict(n_ctrl=N_CTRL, length=GENOME_LEN, max_offset=sim.MAX_OFFSET)
with open(os.path.join(WEB, 'data.js'), 'w') as f:
    f.write('window.MMM = ' + json.dumps(data, separators=(',', ':')) + ';\n')
json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w'), indent=2)

# champions figure
fig, axs = plt.subplots(2, 2, figsize=(14, 9))
for axx, k in zip(axs.ravel(), ALGOS):
    A = data['algos'][k]; r = A['race']
    axx.imshow(np.where(tr.terrain == 0, 0.55, np.where(tr.terrain == 1, 0.8, 0.2)), origin='lower', cmap='Greens_r',
               extent=[bounds[0], bounds[2], bounds[1], bounds[3]])
    c = np.array(r['c']); x = np.array(r['x']); y = np.array(r['y'])
    axx.scatter(x, y, s=2, c=np.where(c & 8, 'red', np.where(c & 6, 'orange', np.where(c & 1, 'royalblue', 'k'))))
    axx.set_title(f"{A['name']} - {A['summary']['lap']:.2f}s"); axx.set_xticks([]); axx.set_yticks([])
fig.tight_layout(); fig.savefig(os.path.join(RES, 'champions.png'), dpi=110)
print('wrote', os.path.getsize(os.path.join(WEB, 'data.js')) // 1024, 'KB data.js')
