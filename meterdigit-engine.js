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
      const c1 = this.L.conv1.wshape[0], c2 = this.L.conv2.wshape[0];           // кількість фільтрів береться з моделі
      let a = conv3x3(x, 28, 28, 1, this.L.conv1); a = maxpool2(a, 28, 28, c1);
      a = conv3x3(a, 14, 14, c1, this.L.conv2); a = maxpool2(a, 14, 14, c2);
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
  // Для фото лічильників: максимум каналів R, G, B. Червоні цифри дробової частини барабанного лічильника
  // у звичайному перетворенні (0,299 R + …) стають тьмяно-сірими й зливаються з корпусом, а тут – яскраві, як білі
  function toGrayMax(rgba, n) {
    const g = new Uint8ClampedArray(n);
    for (let i = 0; i < n; i++) g[i] = Math.max(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]);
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
    return { ...inkToMnist(ink, W, H), invert, threshold: th };
  }
  /** Цифра з карти «чорнила» (0 – тло) → вхід 28×28 у стилі MNIST. */
  function inkToMnist(ink, W, H) {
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
    return { img: out, empty: false };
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

  /* ---------- зчитування табло (v2): адаптивний поріг + компоненти зв'язності ---------- */
  /** Карта «чорнила»: різниця з локальним середнім (вікно ≈ ¼ меншої сторони), стійка до нерівномірного
   *  освітлення, відблисків і рамок. Повертає ink 0..1, маску та полярність (invert – темні цифри на світлому тлі). */
  function inkMap(gray, W, H, opts = {}) {
    let invert = opts.invert;
    if (invert === undefined) { const th = otsu(gray); let fg = 0; for (const v of gray) if (v > th) fg++; invert = fg > gray.length / 2; }
    // 1) згладжування 3×3 (придушення шуму матриці камери); 2) локальні середнє m і СКВ σ у вікні ≈ ¼ меншої сторони;
    // 3) піксель – «чорнило», якщо d = v − m > max(12, 0,5σ) (адаптивний поріг типу Sauvola): працює і для тьмяних
    //    червоних цифр барабана, і для контрастних РКІ, не залежить від яскравого корпусу поруч
    const v = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let acc = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= W || Y >= H) continue; acc += gray[Y * W + X]; n++; }
      v[y * W + x] = invert ? 255 - acc / n : acc / n;
    }
    const r = Math.min(75, Math.max(7, Math.round(Math.min(W, H) * 0.25))), W1 = W + 1;
    const ii = new Float64Array(W1 * (H + 1)), i2 = new Float64Array(W1 * (H + 1));
    for (let y = 0; y < H; y++) { let s1 = 0, s2 = 0; for (let x = 0; x < W; x++) { const q = v[y * W + x]; s1 += q; s2 += q * q; ii[(y + 1) * W1 + x + 1] = ii[y * W1 + x + 1] + s1; i2[(y + 1) * W1 + x + 1] = i2[y * W1 + x + 1] + s2; } }
    const ink = new Float32Array(W * H), mask = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const ya = Math.max(0, y - r), yb = Math.min(H, y + r + 1);
      for (let x = 0; x < W; x++) {
        const xa = Math.max(0, x - r), xb = Math.min(W, x + r + 1), n = (yb - ya) * (xb - xa);
        const m = (ii[yb * W1 + xb] - ii[ya * W1 + xb] - ii[yb * W1 + xa] + ii[ya * W1 + xa]) / n;
        const m2 = (i2[yb * W1 + xb] - i2[ya * W1 + xb] - i2[yb * W1 + xa] + i2[ya * W1 + xa]) / n;
        const sd = Math.sqrt(Math.max(0, m2 - m * m)), d = v[y * W + x] - m, T = Math.max(12, 0.5 * sd);
        if (d > T) { mask[y * W + x] = 1; ink[y * W + x] = Math.min(1, d / (T + sd)); }
        else if (d > 0.6 * T) { mask[y * W + x] = 2; ink[y * W + x] = d / (T + sd); }   // слабкий піксель
      }
    }
    // сильні пікселі (1) – для пошуку цифр; слабкі (2) додаються до цифри під час вирізання (гістерезис),
    // якщо з'єднані з її сильними пікселями: тонкі штрихи не розриваються, а цифри не зливаються з рамкою
    const strong = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) strong[p] = mask[p] === 1 ? 1 : 0;
    return { ink, mask: strong, lvl: mask, invert, v };
  }
  // Компоненти зв'язності (8-сусідство): мітки та габарити
  function components(mask, W, H, ink, val) {
    const lab = new Int32Array(W * H), comps = [], st = [];
    for (let p0 = 0; p0 < W * H; p0++) {
      if (!mask[p0] || lab[p0]) continue;
      const id = comps.length + 1, c = { ids: [id], x0: W, y0: H, x1: -1, y1: -1, area: 0, ink: 0, val: 0 };
      lab[p0] = id; st.push(p0);
      while (st.length) {
        const p = st.pop(), x = p % W, y = (p / W) | 0; c.area++; if (ink) c.ink += ink[p]; if (val) c.val += val[p];
        if (x < c.x0) c.x0 = x; if (x > c.x1) c.x1 = x; if (y < c.y0) c.y0 = y; if (y > c.y1) c.y1 = y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
          const q = Y * W + X; if (mask[q] && !lab[q]) { lab[q] = id; st.push(q); }
        }
      }
      comps.push(c);
    }
    return { lab, comps };
  }
  /** Пошук і нормалізація цифр показу в області рамки.
   *  1) карта чорнила; 2) компоненти без тих, що торкаються краю, і без рамок (габарит містить ≥ 2 інших компонент);
   *  3) об'єднання сегментів однієї цифри (перекриття по x ≥ 50 %, малий проміжок по y) – так збираються
   *     семисегментні цифри; 4) рядок найвищих груп = цифри; малі групи біля базової лінії між цифрами – десяткова крапка.
   *  Повертає [{ point: true } | { x0, x1, y0, y1, img, empty }] зліва направо. */
  function segmentMeter(gray, W, H, opts = {}) {
    if (opts.invert !== undefined) return segmentPolarity(gray, W, H, opts.invert).digits;
    // полярність невідома: темні цифри на світлому РКІ чи світлі на темному LED – обирається варіант
    // з кращим рядком цифр (оцінка кількість × висота²)
    const a = segmentPolarity(gray, W, H, true), b = segmentPolarity(gray, W, H, false);
    return (a.score >= b.score ? a : b).digits;
  }
  /** Повне зчитування показу: сегментація для обох полярностей, класифікація кожної цифри моделлю,
   *  вибір варіанта з більшою сумою «упевненість × висота²». Повертає { text, digits: [{label, confidence, probs, img}|{point}], ms }. */
  function readMeter(engine, gray, W, H) {
    const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
    const cands = [];
    for (const inv of [true, false]) {
      const { digits, mask } = segmentPolarity(gray, W, H, inv);
      let score = 0;
      const res = digits.filter((d) => d.point || !d.empty).map((d) => {
        if (d.point) return { point: true, x0: d.x0 };
        // суцільні групи (вікна барабанів, світлі клітинки при хибній полярності) мають велике заповнення – внесок зменшується
        const r = engine.infer(d.img); score += r.confidence * (d.y1 - d.y0 + 1) ** 2 * ((d.fill > 0.62 && (d.x1 - d.x0) > 0.4 * (d.y1 - d.y0)) || d.fill > 0.8 ? 0.2 : 1);
        return { ...r, img: d.img, x0: d.x0, x1: d.x1, y0: d.y0, y1: d.y1 };
      });
      while (res.length && res[0].point) res.shift();
      while (res.length && res[res.length - 1].point) res.pop();
      if (res.filter((d) => d.point).length > 1) score *= 0.25;          // більше однієї крапки – ознака хибної полярності
      // частка «чорнила» в смузі рядка: штрихи цифр займають меншість площі; при хибній полярності
      // чорнилом стають вікна барабанів, клітинки чи тло РКІ
      let frac = 1; const dg = res.filter((d) => !d.point);
      if (dg.length) {
        const x0 = Math.min(...dg.map((d) => d.x0)), x1 = Math.max(...dg.map((d) => d.x1)), y0 = Math.min(...dg.map((d) => d.y0)), y1 = Math.max(...dg.map((d) => d.y1));
        let inkN = 0; for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) inkN += mask[y * W + x];
        frac = inkN / ((x1 - x0 + 1) * (y1 - y0 + 1)); if (frac > 0.5) score *= 0.2;
      }
      cands.push({ score, frac, digits: res, invert: inv, hd: dg.length ? dg.reduce((a, d) => a + d.y1 - d.y0 + 1, 0) / dg.length : 0,
                   conf: dg.length ? dg.reduce((a, d) => a + d.confidence, 0) / dg.length : 0 });
    }
    const [A, B] = cands;
    // порівняння полярностей за часткою чорнила – лише для рядків співмірної висоти (той самий об'єкт у двох полярностях)
    // і лише якщо варіант з меншою часткою розпізнано не менш упевнено
    if (A.digits.length && B.digits.length && A.hd < 2.2 * B.hd && B.hd < 2.2 * A.hd) {
      if (A.frac < 0.7 * B.frac && A.conf >= B.conf - 0.1) B.score *= 0.3; else if (B.frac < 0.7 * A.frac && B.conf >= A.conf - 0.1) A.score *= 0.3;
    }
    const best = A.score >= B.score ? A : B;
    const text = best.digits.map((d) => (d.point ? '.' : d.label)).join('');
    return { text, digits: best.digits, invert: best.invert, score: best.score, ms: (typeof performance !== 'undefined' ? performance : Date).now() - t0 };
  }
  /** Зчитування з кольорового зображення (RGBA): два варіанти відтінків сірого – яскравість (0,299 R + 0,587 G + 0,114 B)
   *  і максимум каналів (червоні цифри барабана), обирається результат з більшою оцінкою. */
  function readMeterRGBA(engine, rgba, W, H) {
    const t0 = (typeof performance !== 'undefined' ? performance : Date).now(), n = W * H;
    const a = readMeter(engine, toGray(rgba, n), W, H), b = readMeter(engine, toGrayMax(rgba, n), W, H);
    const r = a.score >= b.score ? a : b;
    return { ...r, gray: a.score >= b.score ? 'luminance' : 'max', ms: (typeof performance !== 'undefined' ? performance : Date).now() - t0 };
  }
  function segmentPolarity(gray, W, H, inv) {
    const { ink, mask, lvl, invert, v } = inkMap(gray, W, H, { invert: inv });
    const { lab, comps: all } = components(mask, W, H, ink, v);
    let comps = all.filter((c) => c.area >= 4 && c.x0 > 0 && c.y0 > 0 && c.x1 < W - 1 && c.y1 < H - 1 && (c.x1 - c.x0 + 1) <= 0.6 * W);
    const inside = (a, b) => a.x0 >= b.x0 && a.x1 <= b.x1 && a.y0 >= b.y0 && a.y1 <= b.y1;
    comps = comps.filter((b) => comps.filter((a) => a !== b && inside(a, b) && (a.y1 - a.y0) >= 0.2 * (b.y1 - b.y0)).length < 2);
    comps = comps.filter((c) => { const cw = c.x1 - c.x0 + 1, ch = c.y1 - c.y0 + 1; return !((cw < 0.06 * ch && ch > 20) || (ch < 0.06 * cw && cw > 20)); });  // тонкі лінії рамки
    const small = (C, D) => Math.max(C.x1 - C.x0, C.y1 - C.y0) + 1 < 0.35 * (D.y1 - D.y0 + 1);
    for (let merged = true; merged;) {
      merged = false;
      outer: for (let a = 0; a < comps.length; a++) for (let b = a + 1; b < comps.length; b++) {
        const A = comps[a], B = comps[b];
        if (small(A, B) || small(B, A)) continue;
        const ov = Math.min(A.x1, B.x1) - Math.max(A.x0, B.x0) + 1, narrow = Math.min(A.x1 - A.x0, B.x1 - B.x0) + 1;
        const hmin = Math.min(A.y1 - A.y0, B.y1 - B.y0) + 1, gap = Math.max(A.y0, B.y0) - Math.min(A.y1, B.y1);
        // сегменти однієї цифри: перекриття по x ≥ 50 % або (для похилих цифр) ≥ 20 % при розташуванні одна над одною
        if ((ov >= 0.5 * narrow || (ov >= 0.2 * narrow && gap >= -0.2 * hmin)) && gap <= Math.max(2, 0.3 * hmin)) {
          Object.assign(A, { ids: A.ids.concat(B.ids), x0: Math.min(A.x0, B.x0), x1: Math.max(A.x1, B.x1), y0: Math.min(A.y0, B.y0), y1: Math.max(A.y1, B.y1), area: A.area + B.area, ink: A.ink + B.ink, val: A.val + B.val });
          comps.splice(b, 1); merged = true; break outer;
        }
      }
    }
    if (!comps.length) return { digits: [], score: 0, mask };
    const h = (c) => c.y1 - c.y0 + 1, w = (c) => c.x1 - c.x0 + 1, med = (a) => { const s = [...a].sort((p, q) => p - q); return s.length % 2 ? s[s.length >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
    // рядок цифр: група компонент однакової висоти на одній лінії з найбільшою оцінкою кількість × висота²
    const yc = (c) => (c.y0 + c.y1) / 2;
    let best = null, bestScore = -1;
    for (const c of comps) {
      if (h(c) < 8) continue;
      // суцільні смуги (проміжки між вікнами барабанів, відблиски) мають заповнення > 0,8 і майже не враховуються
      const wt = (o) => (o.area > 0.8 * w(o) * h(o) ? 0.15 : 1);
      const row = comps.filter((o) => Math.abs(h(o) - h(c)) < 0.2 * h(c) && Math.abs(yc(o) - yc(c)) < 0.3 * h(c));
      // показ лічильника – це рядок щонайменше з 3 цифр; поодинокі великі об'єкти (корпус, рука) майже не враховуються
      const score = row.reduce((a, o) => a + wt(o), 0) * h(c) * h(c) * (row.length >= 3 ? 1 : 0.05);
      if (score > bestScore) { bestScore = score; best = c; }
    }
    if (!best) return { digits: [], score: 0, mask };
    const hmax = h(best), cy = med(comps.filter((o) => Math.abs(h(o) - hmax) < 0.2 * hmax && Math.abs(yc(o) - yc(best)) < 0.3 * hmax).map(yc));
    let digits = comps.filter((c) => Math.abs(yc(c) - cy) < 0.3 * hmax && h(c) >= 0.6 * hmax && h(c) <= 1.35 * hmax && w(c) < 1.2 * hmax).sort((p, q) => p.x0 - q.x0);
    // слабкі за контрастом суцільні смуги (проміжки між вікнами барабанів) відкидаються: середня інтенсивність
    // «чорнила» значно нижча, ніж у цифр рядка
    if (digits.length >= 3) {
      const mi = (c) => c.ink / c.area, mm = med(digits.map(mi)), mv = (c) => c.val / c.area, mmv = med(digits.map(mv));
      // також за яскравістю: смуги корпусу між вікнами тьмяніші за цифри барабана
      digits = digits.filter((c) => !(mi(c) < 0.85 * mm && mv(c) < 0.85 * mmv && c.area > 0.7 * w(c) * h(c)));
    }
    if (!digits.length) return { digits: [], score: 0, mask };
    const hd = med(digits.map(h)), base = med(digits.map((c) => c.y1));
    for (const c of comps) if (!digits.includes(c) && h(c) < 0.3 * hd && w(c) < 0.3 * hd && Math.abs(c.y1 - base) < 0.15 * hd && c.x0 > digits[0].x1 && c.x0 < digits[digits.length - 1].x0) { c.point = true; digits.push(c); }
    digits.sort((p, q) => p.x0 - q.x0);
    const score = digits.filter((c) => !c.point).reduce((acc, c) => acc + h(c) * h(c), 0);
    return { score, mask, digits: digits.map((c) => {
      if (c.point) return { point: true, x0: c.x0, x1: c.x1 };
      // вирізання з гістерезисом: від сильних пікселів цифри до з'єднаних слабких у межах габариту з полем
      const mg = Math.max(1, Math.round(0.08 * h(c))), bx0 = Math.max(0, c.x0 - mg), by0 = Math.max(0, c.y0 - mg);
      const bx1 = Math.min(W - 1, c.x1 + mg), by1 = Math.min(H - 1, c.y1 + mg), cw = bx1 - bx0 + 1, ch = by1 - by0 + 1;
      const sub = new Float32Array(cw * ch), ids = new Set(c.ids), seen = new Uint8Array(cw * ch), st = [];
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { const p = (by0 + y) * W + bx0 + x; if (ids.has(lab[p])) { sub[y * cw + x] = ink[p]; seen[y * cw + x] = 1; st.push(y * cw + x); } }
      while (st.length) {
        const q = st.pop(), x = q % cw, y = (q / cw) | 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= cw || Y >= ch) continue;
          const r = Y * cw + X, p = (by0 + Y) * W + bx0 + X; if (!seen[r] && lvl[p] === 2) { seen[r] = 1; sub[r] = ink[p]; st.push(r); }
        }
      }
      return { x0: c.x0, x1: c.x1, y0: c.y0, y1: c.y1, invert, fill: c.area / (w(c) * h(c)), ...inkToMnist(sub, cw, ch) };
    }) };
  }
  return { Engine, toGray, toGrayMax, toMnist, inkToMnist, inkMap, components, segmentMeter, readMeter, readMeterRGBA, segmentDigits, otsu };
});
