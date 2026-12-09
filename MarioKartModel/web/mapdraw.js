/* Shared course drawing for index.html (2D) and race3d.html (3D).
   Decodes the terrain raster + cosmetic height map exported by src/export.py and
   paints the meadow, road, verges, mud pen and road-edge markings. */
window.MapDraw = (function () {
  const COL = { 0: [222, 200, 142], 1: [100, 166, 62], 2: [58, 118, 42], 3: [44, 98, 34], 4: [100, 166, 62],
    5: [100, 166, 62], 6: [100, 166, 62], 7: [139, 98, 56], 8: [72, 96, 44] };
  const load = uri => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = uri; });
  function pixels(img) {
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const x = c.getContext('2d'); x.drawImage(img, 0, 0); return x.getImageData(0, 0, c.width, c.height).data;
  }
  async function init(D) {
    const T = D.track;
    const [ri, hi] = await Promise.all([load(T.raster.png), load(T.heights.png)]);
    const rp = pixels(ri), w = T.raster.w, h = T.raster.h, cls = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) cls[i] = Math.round(rp[i * 4] / 28);
    const hp = pixels(hi), H = T.heights, hv = new Float32Array(H.nx * H.ny);
    for (let i = 0; i < H.nx * H.ny; i++) hv[i] = H.min + hp[i * 4] * H.q;
    return { D, T, cls, w, h, hv, B: T.bounds, cell: T.cell };
  }
  // class at a world position
  function classAt(M, x, y) {
    const gx = Math.floor((x - M.B[0]) / M.cell), gy = M.h - 1 - Math.floor((y - M.B[1]) / M.cell);
    if (gx < 0 || gy < 0 || gx >= M.w || gy >= M.h) return 2;
    return M.cls[gy * M.w + gx];
  }
  // bilinear cosmetic height
  function heightAt(M, x, y) {
    const H = M.T.heights, fx = (x - H.x0) / H.step, fy = (y - H.y0) / H.step;
    const ix = Math.max(0, Math.min(H.nx - 2, Math.floor(fx))), iy = Math.max(0, Math.min(H.ny - 2, Math.floor(fy)));
    const ax = Math.min(1, Math.max(0, fx - ix)), ay = Math.min(1, Math.max(0, fy - iy));
    const at = (i, j) => M.hv[(H.ny - 1 - j) * H.nx + i];
    return (at(ix, iy) * (1 - ax) + at(ix + 1, iy) * ax) * (1 - ay) + (at(ix, iy + 1) * (1 - ax) + at(ix + 1, iy + 1) * ax) * ay;
  }
  // paint the ground at k pixels per raster cell
  function paintGround(M, k, opt = {}) {
    const { w, h, cls } = M;
    const base = document.createElement('canvas'); base.width = w; base.height = h;
    const bx = base.getContext('2d'), img = bx.createImageData(w, h), d = img.data;
    let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const c = cls[j * w + i], col = COL[c], p = (j * w + i) * 4;
      let f = 1 + (rnd() - 0.5) * 0.08;
      if (c === 1 || c >= 4 && c <= 6) f += (Math.floor((i + j) / 14) % 2) * 0.05;   // mowing stripes
      if (c === 0) f += (Math.sin(i * 0.9) * Math.sin(j * 0.7)) * 0.02;
      if (c === 7) f += (Math.sin(i * 0.31 + j * 0.17) * 0.06);
      d[p] = col[0] * f; d[p + 1] = col[1] * f; d[p + 2] = col[2] * f; d[p + 3] = 255;
    }
    bx.putImageData(img, 0, 0);
    const out = document.createElement('canvas'); out.width = Math.round(w * k); out.height = Math.round(h * k);
    const x = out.getContext('2d'); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
    x.drawImage(base, 0, 0, out.width, out.height);
    const X = v => (v - M.B[0]) / M.cell * k, Y = v => (M.B[3] - v) / M.cell * k, S = m => m / M.cell * k;
    // flowers in the meadow
    if (opt.flowers !== false) {
      const cols = ['#ffffff', '#ffe14d', '#ff9ec7', '#c7a6ff'];
      for (let n = 0; n < 5000; n++) {
        const i = Math.floor(rnd() * w), j = Math.floor(rnd() * h);
        if (cls[j * w + i] !== 1) continue;
        x.fillStyle = cols[n % 4]; x.beginPath(); x.arc((i + 0.5) * k, (j + 0.5) * k, Math.max(0.6, k * 0.35), 0, 7); x.fill();
      }
    }
    // worn racing grooves along the centre line
    const T = M.T, C = T.center, N = T.normal;
    x.save();
    x.globalAlpha = 0.16; x.strokeStyle = '#6d5a35'; x.lineCap = 'round'; x.lineJoin = 'round';
    for (const off of [-0.35, 0.3]) {
      x.lineWidth = S(1.6); x.beginPath();
      C.forEach((p, i) => { const hw = T.half_width[i] * off * 2; const px = X(p[0] + N[i][0] * hw), py = Y(p[1] + N[i][1] * hw); i ? x.lineTo(px, py) : x.moveTo(px, py); });
      x.closePath(); x.stroke();
    }
    x.restore();
    // brown dashed road edges, like the course map
    x.save(); x.strokeStyle = '#8a5a2c'; x.lineWidth = S(0.55); x.setLineDash([S(1.3), S(0.9)]); x.lineCap = 'butt';
    (T.road_edges || []).forEach(l => { x.beginPath(); l.forEach((p, i) => i ? x.lineTo(X(p[0]), Y(p[1])) : x.moveTo(X(p[0]), Y(p[1]))); x.closePath(); x.stroke(); });
    x.restore();
    return out;
  }
  // 2D map extras (fences, buildings, trees, ramp, start line) drawn in a view transform v
  function draw2D(c, v, D) {
    const T = D.track, s = v.s;
    const poly = (l, close) => { c.beginPath(); l.forEach((p, i) => i ? c.lineTo(v.X(p[0]), v.Y(p[1])) : c.moveTo(v.X(p[0]), v.Y(p[1]))); if (close) c.closePath(); };
    c.save(); c.lineJoin = 'round';
    c.strokeStyle = '#efe6cf'; c.lineWidth = Math.max(1, 0.6 * s);
    [...T.fences, ...T.pen_fence].forEach(l => { poly(l, true); c.stroke(); });
    c.restore();
    const rect = (p, fill, roof) => {
      c.save(); c.translate(v.X(p.x), v.Y(p.y)); c.rotate(-p.ang);
      c.fillStyle = '#0004'; c.fillRect(-p.a / 2 * s + 2, -p.b / 2 * s + 2, p.a * s, p.b * s);
      c.fillStyle = fill; c.fillRect(-p.a / 2 * s, -p.b / 2 * s, p.a * s, p.b * s);
      if (roof) { c.fillStyle = roof; c.fillRect(-p.a / 2 * s, -p.b * 0.08 * s, p.a * s, p.b * 0.16 * s); }
      c.restore();
    };
    T.props.forEach(p => {
      if (p.kind === 'barn') rect(p, '#c8352a', '#7a1f14');
      else if (p.kind === 'shed') rect(p, '#3b6fd1', '#e9eef7');
      else if (p.kind === 'banner') rect(p, '#2f5fc4', '#ffffff');
      else if (p.kind === 'hut') { c.fillStyle = '#7a4a24'; c.beginPath(); c.arc(v.X(p.x), v.Y(p.y), Math.min(p.a, p.b) / 2 * s, 0, 7); c.fill(); c.fillStyle = '#a8683a'; c.beginPath(); c.arc(v.X(p.x), v.Y(p.y), Math.min(p.a, p.b) / 2 * 0.7 * s, 0, 7); c.fill(); }
      else if (p.kind === 'ramp') rect({ ...p, a: Math.max(p.a, 4), b: Math.max(p.b, 3) }, '#3d7de0', '#bcd6ff');
    });
    T.props.filter(p => p.kind === 'tree').forEach(p => {
      const X = v.X(p.x), Y = v.Y(p.y), r = p.a * s;
      c.fillStyle = '#1c3a14'; c.beginPath(); c.arc(X + 2, Y + 2, r, 0, 7); c.fill();
      c.fillStyle = '#8fd34f'; c.beginPath(); c.arc(X, Y, r, 0, 7); c.fill();
      c.fillStyle = '#b6ec74'; c.beginPath(); c.arc(X - r * 0.3, Y - r * 0.3, r * 0.5, 0, 7); c.fill();
    });
    // start line
    const p = T.center[0], n = T.normal[0], hw = T.half_width[0], cs = 1.4, cnt = Math.round(2 * hw / cs);
    for (let i = 0; i < cnt; i++) for (let j = 0; j < 2; j++) {
      const o = -hw + (i + 0.5) * cs, t = [-n[1], n[0]];
      const x = p[0] + n[0] * o + t[0] * j * cs * -1, y = p[1] + n[1] * o + t[1] * j * cs * -1;
      c.fillStyle = (i + j) % 2 ? '#111' : '#fff'; c.fillRect(v.X(x) - cs * s / 2, v.Y(y) - cs * s / 2, cs * s, cs * s);
    }
  }
  return { init, classAt, heightAt, paintGround, draw2D };
})();
