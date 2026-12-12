/* MeterDigit int8 engine — цілочисельний інференс моделі CNN-mini (Edge Impulse, Quantized int8)
 * Архітектура: Conv2D 3×3×8 (ReLU) → MaxPool 2×2 → Conv2D 3×3×16 (ReLU) → MaxPool 2×2 → Dense 784→10 → Softmax.
 * Арифметика повторює референсні ядра TensorFlow Lite (int8 × int8 → int32, повторне квантування
 * фіксованою комою), тому логіти побітово збігаються з TFLite. Працює в браузері та Node.js. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.MeterDigitEngine = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const B31 = 1n << 31n, NUDGE_POS = 1n << 30n, NUDGE_NEG = 1n - (1n << 30n);

  // SaturatingRoundingDoublingHighMul + RoundingDivideByPOT (подвійне округлення, ядро CONV_2D)
  function mbqmDouble(x, mult, shift) {
    const left = shift > 0 ? shift : 0, right = shift > 0 ? 0 : -shift;
    const ab = BigInt(x * (1 << left)) * BigInt(mult);
    const t = ab + (ab >= 0n ? NUDGE_POS : NUDGE_NEG);
    let hi = Number(t >= 0n ? t / B31 : -((-t) / B31));        // ділення з відкиданням дробової частини
    if (right === 0) return hi;
    const mask = (1 << right) - 1, rem = hi & mask, th = (mask >> 1) + (hi < 0 ? 1 : 0);
    return (hi >> right) + (rem > th ? 1 : 0);
  }
  // 64-бітне множення з одним округленням (ядро FULLY_CONNECTED)
  function mbqmSingle(x, mult, shift) {
    const total = BigInt(31 - shift);
    return Number((BigInt(x) * BigInt(mult) + (1n << (total - 1n))) >> total);
  }
  const clamp8 = (v) => (v < -128 ? -128 : v > 127 ? 127 : v);

  function conv3x3(inp, H, W, C, L) {
    const [O] = L.wshape, out = new Int8Array(H * W * O), zp = L.in_zp, w = L.w;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let o = 0; o < O; o++) {
      let acc = L.b[o];
      for (let ky = 0; ky < 3; ky++) {
        const iy = y + ky - 1; if (iy < 0 || iy >= H) continue;          // SAME-доповнення нулями (zero point)
        for (let kx = 0; kx < 3; kx++) {
          const ix = x + kx - 1; if (ix < 0 || ix >= W) continue;
          const ib = (iy * W + ix) * C, wb = ((o * 3 + ky) * 3 + kx) * C;
          for (let c = 0; c < C; c++) acc += (inp[ib + c] - zp) * w[wb + c];
        }
      }
      out[(y * W + x) * O + o] = clamp8(mbqmDouble(acc, L.mult[o], L.shift[o]) + L.out_zp);   // ReLU через нижню межу -128
    }
    return out;
  }
  function maxpool2(inp, H, W, C) {
    const h = H >> 1, w = W >> 1, out = new Int8Array(h * w * C);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < C; c++) {
      let m = -128;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const v = inp[((2 * y + dy) * W + 2 * x + dx) * C + c]; if (v > m) m = v;
      }
      out[(y * w + x) * C + c] = m;
    }
    return out;
  }
  function dense(inp, L) {
    const [O, N] = L.wshape, out = new Int8Array(O);
    for (let o = 0; o < O; o++) {
      let acc = L.b[o]; const wb = o * N;
      for (let i = 0; i < N; i++) acc += (inp[i] - L.in_zp) * L.w[wb + i];
      out[o] = clamp8(mbqmSingle(acc, L.mult[0], L.shift[0]) + L.out_zp);
    }
    return out;
  }

  class Engine {
    constructor(model) { this.m = model; this.L = model.layers; this.meta = model.meta; }
    /** gray: Uint8Array(784), білі цифри на чорному тлі (як MNIST) */
    infer(gray) {
      const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
      const x = new Int8Array(784);
      for (let i = 0; i < 784; i++) x[i] = gray[i] - 128;             // pixel/255 → int8 (scale 1/255, zp −128)
      let a = conv3x3(x, 28, 28, 1, this.L.conv1); a = maxpool2(a, 28, 28, 8);
      a = conv3x3(a, 14, 14, 8, this.L.conv2); a = maxpool2(a, 14, 14, 16);
      const logits = dense(a, this.L.fc);
      const s = this.meta.logit_scale, z = this.meta.logit_zp;
      const f = Array.from(logits, (q) => (q - z) * s), mx = Math.max(...f);
      const e = f.map((v) => Math.exp(v - mx)), sum = e.reduce((p, c) => p + c, 0);
      const probs = e.map((v) => v / sum);
      let best = 0; for (let i = 1; i < 10; i++) if (probs[i] > probs[best]) best = i;
      const ms = (typeof performance !== 'undefined' ? performance : Date).now() - t0;
      return { label: best, confidence: probs[best], probs, logits: Array.from(logits), ms };
    }
  }

  /* ---------- попередня обробка зображень ---------- */
  // Перетворення RGBA (ImageData) у відтінки сірого за коефіцієнтами блоку Image Edge Impulse
  function toGray(rgba, n) {
    const g = new Uint8ClampedArray(n);
    for (let i = 0; i < n; i++) g[i] = Math.round(0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]);
    return g;
  }
  // Поріг Оцу для бінаризації
  function otsu(g) {
    const hist = new Array(256).fill(0); for (const v of g) hist[v]++;
    const total = g.length; let sum = 0; for (let i = 0; i < 256; i++) sum += i * hist[i];
    let sumB = 0, wB = 0, best = 0, th = 128;
    for (let t = 0; t < 256; t++) {
      wB += hist[t]; if (!wB) continue; const wF = total - wB; if (!wF) break;
      sumB += t * hist[t]; const mB = sumB / wB, mF = (sum - sumB) / wF, v = wB * wF * (mB - mF) * (mB - mF);
      if (v > best) { best = v; th = t; }
    }
    return th;
  }
  /** Вирізає цифру з довільного зображення й формує вхід 28×28 у стилі MNIST:
   *  цифра – білим на чорному, вписана в 20×20 і зміщена центром мас у центр 28×28. */
  function toMnist(gray, W, H, opts = {}) {
    const th = otsu(gray);
    let fg = 0; for (const v of gray) if (v > th) fg++;
    const invert = opts.invert ?? (fg > gray.length / 2);            // темні цифри на світлому тлі → інвертувати
    const ink = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) { const v = invert ? 255 - gray[i] : gray[i]; const t = invert ? 255 - th : th; ink[i] = v > t ? v : 0; }
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (ink[y * W + x] > 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const out = new Uint8Array(784);
    if (x1 < 0) return { img: out, empty: true };
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, sc = 20 / Math.max(bw, bh);
    const nw = Math.max(1, Math.round(bw * sc)), nh = Math.max(1, Math.round(bh * sc));
    const small = new Float32Array(nw * nh);                          // усереднення по області (area resize)
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      const sx0 = x0 + x / sc, sx1 = x0 + (x + 1) / sc, sy0 = y0 + y / sc, sy1 = y0 + (y + 1) / sc;
      let acc = 0, wsum = 0;
      for (let yy = Math.floor(sy0); yy < Math.ceil(sy1); yy++) for (let xx = Math.floor(sx0); xx < Math.ceil(sx1); xx++) {
        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
        const wx = Math.min(xx + 1, sx1) - Math.max(xx, sx0), wy = Math.min(yy + 1, sy1) - Math.max(yy, sy0);
        const wgt = Math.max(0, wx) * Math.max(0, wy); acc += ink[yy * W + xx] * wgt; wsum += wgt;
      }
      small[y * nw + x] = wsum ? acc / wsum : 0;
    }
    let mx = 0; for (const v of small) if (v > mx) mx = v;
    let cx = 0, cy = 0, m = 0;
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) { const v = small[y * nw + x]; cx += x * v; cy += y * v; m += v; }
    const ox = Math.round(14 - cx / m - 0.5), oy = Math.round(14 - cy / m - 0.5);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      const X = x + ox, Y = y + oy; if (X < 0 || Y < 0 || X >= 28 || Y >= 28) continue;
      out[Y * 28 + X] = Math.min(255, Math.round(small[y * nw + x] * 255 / (mx || 1)));
    }
    return { img: out, empty: false, invert, threshold: th };
  }
  /** Розбиває рядок показу лічильника на окремі цифри:
   *  бінаризація Оцу → видалення компонент, що торкаються краю кадру (рамка табло, корпус) →
   *  проєкція стовпців → вирізання кожної цифри */
  function segmentDigits(gray, W, H) {
    const th = otsu(gray); let fg = 0; for (const v of gray) if (v > th) fg++;
    const invert = fg > gray.length / 2;
    const ink = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) ink[i] = (invert ? gray[i] < th : gray[i] > th) ? 1 : 0;
    const clean = Uint8ClampedArray.from(gray), bg = invert ? 255 : 0, stack = [];
    for (let x = 0; x < W; x++) { stack.push(x, (H - 1) * W + x); }
    for (let y = 0; y < H; y++) { stack.push(y * W, y * W + W - 1); }
    while (stack.length) {                                            // заливка від країв кадру
      const p = stack.pop(); if (!ink[p]) continue; ink[p] = 0; clean[p] = bg;
      const x = p % W, y = (p / W) | 0;
      if (x > 0) stack.push(p - 1); if (x < W - 1) stack.push(p + 1); if (y > 0) stack.push(p - W); if (y < H - 1) stack.push(p + W);
    }
    const col = new Array(W).fill(0);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) col[x] += ink[y * W + x];
    const minCol = Math.max(1, Math.round(H * 0.02)), spans = []; let s = -1;
    for (let x = 0; x <= W; x++) {
      const on = x < W && col[x] >= minCol;
      if (on && s < 0) s = x; if (!on && s >= 0) { if (x - s >= Math.max(2, W * 0.01)) spans.push([s, x - 1]); s = -1; }
    }
    return spans.map(([a, b]) => {
      const pad = 2, xa = Math.max(0, a - pad), xb = Math.min(W - 1, b + pad), w = xb - xa + 1, crop = new Uint8ClampedArray(w * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < w; x++) crop[y * w + x] = clean[y * W + xa + x];
      return { x0: xa, x1: xb, w, h: H, gray: crop, invert };
    });
  }
  return { Engine, toGray, toMnist, segmentDigits, otsu };
});
