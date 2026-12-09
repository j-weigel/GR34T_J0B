"""
Moo Moo Meadows, traced from the course map (ref/moo_moo_map.png).

The map image is segmented by colour into terrain classes, the road's centre line is
extracted with a skeleton, and everything is scaled so one lap of the centre line is
TARGET_LENGTH metres. The result is cached in ref/track_cache.npz.

Physics terrain (Track.terrain), 0.5 m cells:
    0 = road
    1 = grass (drivable off-road: the meadow, the grassy hills, the verges)
    2 = wall  (map edge, central void, trees/bushes, barn, sheds, cow pen, hut)

Detailed classes for drawing (Track.classes):
    0 road, 1 grass, 2 outside map, 3 central void, 4 tree/bush, 5 barn, 6 shed,
    7 pen / hut, 8 map border

Driving direction follows the real course: from the start line the kart heads
north, takes the gradual left past the farm and silo, turns left into the meadow
where the Moo Moo herds graze, weaves through the serpentine, takes a slight right
over the ramp, turns left into the Monty Mole stretch, crosses the grassy hills and
takes a slight left to the finish.
"""
import os
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, '..', 'ref', 'moo_moo_map.png')
CACHE = os.path.join(HERE, '..', 'ref', 'track_cache.npz')
TARGET_LENGTH = 880.0      # m, centre line lap length
CELL = 0.5                 # m, raster resolution
START_PX = (370, 239)      # (x, y) of the chequered start line on the map image

COW_RADIUS = 2.3
# Herds (image px): middle of the meadow, the turn leaving the meadow, plus strays
COW_SPOTS_PX = [(205, 186), (214, 194), (198, 199), (104, 171), (116, 180), (265, 118), (150, 252)]


# ----------------------------------------------------------------- image work
def _segment():
    from PIL import Image
    im = np.array(Image.open(IMG).convert('RGB')).astype(int)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    white = (R > 225) & (G > 225) & (B > 225)
    road = (R > 185) & (G > 165) & (B > 90) & (R - B > 40) & ~white
    black = (R < 40) & (G < 40) & (B < 40)
    bush = (G > 165) & (R > 70) & (R < 190) & (B < 110)
    brown = (R > 90) & (R < 200) & (G < 150) & (R - G > 25) & (G - B >= 0) & ~road
    red = (R > 170) & (G < 90) & (B < 110)
    blue = (B > 150) & (R < 120)
    return dict(white=white, road=road, black=black, bush=bush, brown=brown, red=red, blue=blue), im.shape[:2]


def _comps(mask, min_px):
    lab, n = ndi.label(mask)
    out = []
    for i in range(1, n + 1):
        sz = (lab == i).sum()
        if sz >= min_px:
            out.append(lab == i)
    return out


def _order_loop(sk):
    """Order skeleton pixels into a loop by nearest-neighbour chaining."""
    P = np.argwhere(sk).astype(float)
    tree = cKDTree(P)
    used = np.zeros(len(P), bool)
    cur = int(np.argmin(P[:, 0] * 10000 + P[:, 1]))
    order = [cur]
    used[cur] = True
    for _ in range(len(P) - 1):
        d, idx = tree.query(P[cur], k=min(12, len(P)))
        nxt = next((j for j in idx if not used[j]), None)
        if nxt is None or np.hypot(*(P[nxt] - P[cur])) > 4:
            dd = np.hypot(*(P[~used] - P[cur]).T)
            if dd.min() > 4:
                break
            nxt = np.flatnonzero(~used)[np.argmin(dd)]
        used[nxt] = True
        order.append(nxt)
        cur = nxt
    return P[order]


def _build():
    from skimage.morphology import skeletonize, disk, binary_closing
    from skimage import measure
    M, (H, W) = _segment()
    road = M['road']
    # map regions
    lab, n = ndi.label(M['white'])
    sizes = ndi.sum(M['white'], lab, range(1, n + 1))
    order = np.argsort(-sizes)
    outside = lab == order[0] + 1
    void = lab == order[1] + 1
    big_black = np.zeros_like(M['black'])
    for c in _comps(M['black'], 500):
        big_black |= c
    border = big_black | (ndi.binary_dilation(outside, iterations=1) & ~outside)
    # road with cows / start line / ramp painted on it filled back in (but not the grass mounds)
    road_f = binary_closing(road, footprint=disk(2))
    holes = ndi.binary_fill_holes(road_f) & ~road_f
    hl, hn = ndi.label(holes)
    hs = ndi.sum(holes, hl, range(1, hn + 1))
    for i, sz in enumerate(hs):
        if sz < 140:
            road_f |= hl == i + 1
    # the chequered start line is road too
    sx_, sy_ = START_PX
    box = np.zeros_like(road_f)
    box[sy_ - 7:sy_ + 8, sx_ - 16:sx_ + 17] = True
    G_ = np.array(__import__('PIL.Image', fromlist=['Image']).open(IMG).convert('RGB')).astype(int)
    greenish = (G_[..., 1] > G_[..., 0] + 30) & (G_[..., 1] > G_[..., 2])
    road_f |= box & ~greenish & ~M['brown']
    # corridor for the centre line: road with the grassy-hill mounds filled
    corr = binary_closing(road, footprint=disk(7))
    holes = ndi.binary_fill_holes(corr) & ~corr
    hl, hn = ndi.label(holes)
    hs = ndi.sum(holes, hl, range(1, hn + 1))
    mounds_px = []
    for i, sz in enumerate(hs):
        if sz < 3000:
            corr |= hl == i + 1
            if sz > 150:
                cy, cx = ndi.center_of_mass(hl == i + 1)
                mounds_px.append((cx, cy, np.sqrt(sz / np.pi)))
    lab, n = ndi.label(corr)
    corr = lab == (np.argmax(ndi.sum(corr, lab, range(1, n + 1))) + 1)
    sk = skeletonize(corr)
    k = np.ones((3, 3), int)
    for _ in range(500):
        nb = ndi.convolve(sk.astype(int), k, mode='constant') - sk
        ends = sk & (nb <= 1)
        if not ends.any():
            break
        sk &= ~ends
    loop = _order_loop(sk)[:, ::-1]                    # -> (x_px, y_px)
    # periodic smoothing + resample
    from scipy.ndimage import gaussian_filter1d
    sm = np.stack([gaussian_filter1d(loop[:, 0], 5, mode='wrap'), gaussian_filter1d(loop[:, 1], 5, mode='wrap')], 1)
    seg = np.diff(np.vstack([sm, sm[:1]]), axis=0)
    Lpx = np.hypot(seg[:, 0], seg[:, 1]).sum()
    scale = TARGET_LENGTH / Lpx                        # metres per pixel

    def to_m(xp, yp):                                  # image px -> metres (y up)
        return np.asarray(xp) * scale, (H - np.asarray(yp)) * scale

    cx, cy = to_m(sm[:, 0], sm[:, 1])
    poly = np.stack([cx, cy], 1)
    # route the reference line around the grassy-hill mounds (they are grass, not road)
    for it in range(8):
        for (mx, my, mr) in mounds_px:
            Mx, My = to_m(mx, my)
            R_ = mr * scale + 3.0
            d = np.hypot(poly[:, 0] - Mx, poly[:, 1] - My)
            inside = d < R_
            if inside.any():
                poly[inside, 0] = Mx + (poly[inside, 0] - Mx) / d[inside] * R_
                poly[inside, 1] = My + (poly[inside, 1] - My) / d[inside] * R_
        if it < 7:
            poly = np.stack([gaussian_filter1d(poly[:, 0], 2, mode='wrap'), gaussian_filter1d(poly[:, 1], 2, mode='wrap')], 1)
    # rotate so index 0 is at the start line and the loop runs north from it
    sx, sy = to_m(*START_PX)
    i0 = int(np.argmin(np.hypot(poly[:, 0] - sx, poly[:, 1] - sy)))
    poly = np.roll(poly, -i0, axis=0)
    if poly[5, 1] < poly[0, 1]:
        poly = np.roll(poly[::-1], 1, axis=0)
    # ---- detailed classes on the image grid
    cls_px = np.full((H, W), 1, np.int8)                # grass by default
    cls_px[outside] = 2
    cls_px[void] = 3
    for c in _comps(M['bush'], 40):
        cls_px[ndi.binary_dilation(c, iterations=1)] = 4
    for c in _comps(M['red'], 200):
        cls_px[ndi.binary_fill_holes(ndi.binary_closing(c, iterations=3))] = 5
    sheds = [c for c in _comps(M['blue'] | M['white'] & ~outside & ~void, 150)
             if ndi.center_of_mass(c)[0] < 120]
    for c in sheds:
        cls_px[ndi.binary_fill_holes(ndi.binary_closing(c, iterations=3))] = 6
    pens = [c for c in _comps(M['brown'], 500)]
    for c in pens:
        cls_px[ndi.binary_fill_holes(ndi.binary_closing(c, iterations=4))] = 7
    banner = [c for c in _comps(M['blue'], 60) if ndi.center_of_mass(c)[0] > 400]
    for c in banner:
        cls_px[ndi.binary_dilation(c, iterations=1)] = 7
    cls_px[road_f & (cls_px == 1)] = 0
    cls_px[border] = 8
    # ---- resample to the physics raster
    pad = 4.0
    x0, y0 = -pad, -pad
    nx = int(np.ceil((W * scale + 2 * pad) / CELL))
    ny = int(np.ceil((H * scale + 2 * pad) / CELL))
    xs = x0 + (np.arange(nx) + 0.5) * CELL
    ys = y0 + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(xs, ys)
    px = X / scale
    py = H - Y / scale
    # smooth class boundaries: vote with blurred one-hot masks
    best = np.full(X.shape, -1.0)
    classes = np.full(X.shape, 2, np.int8)
    for c in range(9):
        f = ndi.gaussian_filter((cls_px == c).astype(float), 0.7)
        v = ndi.map_coordinates(f, [py - 0.5, px - 0.5], order=1, mode='constant', cval=1.0 if c == 2 else 0.0)
        upd = v > best
        best[upd] = v[upd]
        classes[upd] = c
    # ---- props
    props = []
    for c in _comps(M['bush'], 40):
        yy, xx = ndi.center_of_mass(c)
        r = np.sqrt(c.sum() / np.pi)
        X_, Y_ = to_m(xx, yy)
        props.append(('tree', float(X_), float(Y_), float(r * scale), 0.0, 0.0))

    def box_prop(kind, c):
        ys_, xs_ = np.nonzero(c)
        X_, Y_ = to_m(xs_, ys_)
        P = np.stack([X_, Y_], 1)
        m = P.mean(0)
        u, s, vt = np.linalg.svd(P - m, full_matrices=False)
        ang = np.arctan2(vt[0, 1], vt[0, 0])
        proj = (P - m) @ vt.T
        w, h = np.ptp(proj[:, 0]), np.ptp(proj[:, 1])
        return (kind, float(m[0]), float(m[1]), float(w), float(h), float(ang))
    for c in _comps(M['red'], 200):
        props.append(box_prop('barn', c))
    for c in sheds:
        props.append(box_prop('shed', c))
    for c in pens:
        props.append(box_prop('pen' if c.sum() > 2000 else 'hut', c))
    for c in banner:
        props.append(box_prop('banner', c))
    ramp = [c for c in _comps(M['blue'], 15) if 300 < ndi.center_of_mass(c)[0] < 380 and ndi.center_of_mass(c)[1] < 200]
    for c in ramp:
        p = box_prop('ramp', c)
        props.append(p)
    mounds = []
    for (mx, my, mr) in mounds_px:
        X_, Y_ = to_m(mx, my)
        mounds.append((float(X_), float(Y_), float(mr * scale)))
    # pen / hut outlines for fencing
    return dict(center=poly, scale=scale, x0=x0, y0=y0, classes=classes, H=H, W=W,
                props=np.array([(p[1], p[2], p[3], p[4], p[5]) for p in props]),
                prop_kinds=np.array([p[0] for p in props]), mounds=np.array(mounds))


def resample_closed(poly, step):
    seg = np.diff(np.vstack([poly, poly[:1]]), axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seglen)])
    L = cum[-1]
    s = np.arange(0, L, step)
    closed = np.vstack([poly, poly[:1]])
    return np.stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])], 1), L


def _load():
    if os.path.exists(CACHE) and os.path.getmtime(CACHE) > max(os.path.getmtime(IMG), os.path.getmtime(__file__)):
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    d = _build()
    np.savez_compressed(CACHE, **{k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in d.items()})
    return d


_D = _load()


def _cows(center, normal, half_width):
    out = []
    tree = cKDTree(center)
    H = float(_D['H']); sc = float(_D['scale'])
    for k, (xp, yp) in enumerate(COW_SPOTS_PX):
        p = np.array([xp * sc, (H - yp) * sc])
        _, i = tree.query(p)
        c, n = center[i], normal[i]
        omega = 0.35 + 0.07 * (k % 4)
        out.append([c[0] + n[0] * 1.0, c[1] + n[1] * 1.0, n[0], n[1], half_width * 0.95, omega, 1.3 * k])
    return np.array(out)


class Track:
    def __init__(self):
        self.center, self.length = resample_closed(_D['center'], 0.25)
        c = self.center
        tang = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        self.tangent = tang
        self.normal = np.stack([-tang[:, 1], tang[:, 0]], 1)      # left normal
        self.s = np.arange(len(c)) * (self.length / len(c))
        self.scale = float(_D['scale'])
        self.x0, self.y0 = float(_D['x0']), float(_D['y0'])
        self.classes = _D['classes']
        self.ny, self.nx = self.classes.shape
        terr = np.full(self.classes.shape, 2, np.int8)
        terr[self.classes == 0] = 0
        terr[self.classes == 1] = 1
        self.terrain = terr
        xs = self.x0 + (np.arange(self.nx) + 0.5) * CELL
        ys = self.y0 + (np.arange(self.ny) + 0.5) * CELL
        X, Y = np.meshgrid(xs, ys)
        d, idx = cKDTree(self.center).query(np.stack([X.ravel(), Y.ravel()], 1))
        self.s_field = self.s[idx.reshape(X.shape)].astype(np.float32)
        self.dist_field = d.reshape(X.shape).astype(np.float32)
        # road half width along the centre line
        road = terr == 0
        edt = ndi.distance_transform_edt(road) * CELL
        gx = ((c[:, 0] - self.x0) / CELL).astype(int).clip(0, self.nx - 1)
        gy = ((c[:, 1] - self.y0) / CELL).astype(int).clip(0, self.ny - 1)
        self.half_width = ndi.median_filter(edt[gy, gx], size=81, mode='wrap')
        self.props = [dict(kind=str(k), x=float(p[0]), y=float(p[1]), a=float(p[2]), b=float(p[3]), ang=float(p[4]))
                      for k, p in zip(_D['prop_kinds'], _D['props'])]
        self.mounds = _D['mounds']
        self.cows = _cows(self.center, self.normal, float(np.median(self.half_width)))

    def summary(self):
        return dict(length=round(float(self.length), 1), cells=(self.nx, self.ny), scale=round(self.scale, 3),
                    road_fraction=round(float((self.terrain == 0).mean()), 3),
                    road_width_median=round(2 * float(np.median(self.half_width)), 1))


_T = None


def _track():
    global _T
    if _T is None:
        _T = Track()
    return _T


# module-level cow table used by the simulator
COWS = _track().cows


if __name__ == '__main__':
    t = _track()
    print(t.summary())
    print([p['kind'] for p in t.props])
