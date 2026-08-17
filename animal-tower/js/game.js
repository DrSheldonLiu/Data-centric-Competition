/*
 * Animal Tower — physics stacking game.
 *
 * Tetris-like: animals drop one at a time and you steer/rotate them, but the
 * stack is a real rigid-body simulation (Matter.js). Gravity, friction and
 * the contact forces between every animal decide whether the tower stands.
 * Score is the highest settled height reached. If anything topples off and
 * falls, the run ends.
 */

(function () {
  'use strict';

  const { Engine, Bodies, Body, Composite, Events } = Matter;
  const { ANIMALS, drawAnimal, animalBounds } = window.AnimalTower;

  /* ------------------------------------------------------------------ */
  /* constants                                                            */
  /* ------------------------------------------------------------------ */

  const W = 520;                    // internal canvas resolution
  const H = 760;
  const PLATFORM_W = 270;
  const PLATFORM_H = 30;
  const PLATFORM_TOP = 640;         // world y of the platform surface
  const KILL_Y = PLATFORM_TOP + 70; // below this = fallen off = game over
  const PPM = 45;                   // pixels per "meter" for the score
  const SLOW_FALL = 1.5;            // guided descent speed (px / step)
  const FAST_FALL = 7;
  const DROP_SPEED = 10;
  const MOVE_SPEED = 4.2;
  const FINE_SPIN = 0.05;           // rad per frame while holding Q/E
  const CALM_SPEED = 0.45;          // below this a body counts as settled

  /* ------------------------------------------------------------------ */
  /* DOM                                                                  */
  /* ------------------------------------------------------------------ */

  const canvas = document.getElementById('game');
  const ctx = canvas.getContext('2d');
  const previewCanvas = document.getElementById('preview');
  const pctx = previewCanvas.getContext('2d');
  const el = id => document.getElementById(id);
  const heightEl = el('stat-height');
  const scoreEl = el('stat-score');
  const bestEl = el('stat-best');
  const countEl = el('stat-count');
  const nextNameEl = el('next-name');
  const overlayEl = el('overlay');
  const overlayTitleEl = el('overlay-title');
  const overlayBodyEl = el('overlay-body');
  const overlayBtnEl = el('overlay-btn');
  const muteBtnEl = el('btn-mute');

  /* ------------------------------------------------------------------ */
  /* audio (tiny synth, no assets)                                        */
  /* ------------------------------------------------------------------ */

  let audioCtx = null;
  let muted = false;

  function ensureAudio() {
    if (!audioCtx) {
      try { audioCtx = new (window.AudioContext || window.webkitAudioContext)(); }
      catch (e) { audioCtx = null; }
    }
    if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
  }

  function tone(freq, dur, type, vol, slide) {
    if (muted || !audioCtx) return;
    const t = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type || 'sine';
    osc.frequency.setValueAtTime(freq, t);
    if (slide) osc.frequency.exponentialRampToValueAtTime(Math.max(30, freq + slide), t + dur);
    gain.gain.setValueAtTime(vol || 0.12, t);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(t);
    osc.stop(t + dur + 0.02);
  }

  const sfx = {
    rotate: () => tone(520, 0.06, 'triangle', 0.06),
    land: () => tone(180, 0.12, 'sine', 0.14, -80),
    drop: () => tone(320, 0.1, 'sawtooth', 0.05, -120),
    record: () => { tone(660, 0.1, 'triangle', 0.08); setTimeout(() => tone(880, 0.16, 'triangle', 0.08), 90); },
    over: () => { tone(300, 0.4, 'sawtooth', 0.09, -220); setTimeout(() => tone(150, 0.6, 'sine', 0.1, -90), 180); },
  };

  /* ------------------------------------------------------------------ */
  /* physics world                                                        */
  /* ------------------------------------------------------------------ */

  const engine = Engine.create({ enableSleeping: true });
  engine.positionIterations = 8;
  engine.velocityIterations = 6;

  const platform = Bodies.rectangle(W / 2, PLATFORM_TOP + PLATFORM_H / 2, PLATFORM_W, PLATFORM_H, {
    isStatic: true,
    friction: 1,
    label: 'platform',
  });
  Composite.add(engine.world, platform);

  /* Convex polygon area centroid (so physics polys line up with the art). */
  function polyCentroid(verts) {
    let a = 0, cx = 0, cy = 0;
    for (let i = 0; i < verts.length; i++) {
      const [x0, y0] = verts[i];
      const [x1, y1] = verts[(i + 1) % verts.length];
      const cross = x0 * y1 - x1 * y0;
      a += cross;
      cx += (x0 + x1) * cross;
      cy += (y0 + y1) * cross;
    }
    a *= 0.5;
    return { x: cx / (6 * a), y: cy / (6 * a) };
  }

  function buildAnimalBody(def, x, y) {
    const opts = () => ({
      density: def.density,
      friction: 0.95,
      frictionStatic: 1.4,
      restitution: 0,
      frictionAir: 0.015,   // a bit of damping so towers wobble less
    });
    const parts = def.fixtures.map(f => {
      if (f.type === 'rect') {
        const o = opts();
        if (f.r) o.chamfer = { radius: Math.min(f.r, f.w / 2 - 1, f.h / 2 - 1) };
        return Bodies.rectangle(x + f.x, y + f.y, f.w, f.h, o);
      }
      if (f.type === 'circle') {
        return Bodies.circle(x + f.x, y + f.y, f.r, opts());
      }
      // convex poly: Matter recenters vertices on their centroid, so place
      // the fixture at the centroid to keep physics aligned with the art
      const c = polyCentroid(f.verts);
      return Bodies.fromVertices(
        x + f.x + c.x, y + f.y + c.y,
        [f.verts.map(v => ({ x: v[0], y: v[1] }))],
        opts()
      );
    });
    const body = Body.create({ parts, label: 'animal:' + def.id });
    // where the animal's local origin sits relative to the center of mass
    body.plugin.renderOffset = { x: x - body.position.x, y: y - body.position.y };
    body.plugin.def = def;
    return body;
  }

  /* ------------------------------------------------------------------ */
  /* game state                                                           */
  /* ------------------------------------------------------------------ */

  let state = 'menu';           // menu | playing | over
  let piece = null;             // currently guided body
  let pieceReleased = false;
  let releaseTime = 0;
  let towerBodies = [];         // released animals
  let nextDef = null;
  let lastDefId = null;
  let score = 0;                // best settled height (m) this run
  let best = parseFloat(localStorage.getItem('animalTowerBest') || '0');
  let placedCount = 0;
  let cameraY = 0;              // world y at the top edge of the canvas
  let gameOverAt = 0;
  let recordCelebrated = false;
  let time = 0;

  const keys = {};

  function pickAnimal() {
    let def;
    do { def = ANIMALS[(Math.random() * ANIMALS.length) | 0]; }
    while (ANIMALS.length > 1 && def.id === lastDefId);
    lastDefId = def.id;
    return def;
  }

  function towerTopY() {
    let minY = PLATFORM_TOP;
    for (const b of towerBodies) minY = Math.min(minY, b.bounds.min.y);
    if (piece && pieceReleased) minY = Math.min(minY, piece.bounds.min.y);
    return minY;
  }

  function spawnPiece() {
    const def = nextDef || pickAnimal();
    nextDef = pickAnimal();
    const b = animalBounds(def);
    const spawnY = Math.min(cameraY + 60 - b.minY, towerTopY() - (b.maxY - b.minY) - 60);
    piece = buildAnimalBody(def, W / 2, spawnY);
    pieceReleased = false;
    Body.setVelocity(piece, { x: 0, y: 0 });
    Composite.add(engine.world, piece);
    drawPreview();
  }

  function releasePiece(extraVy) {
    if (!piece || pieceReleased) return;
    pieceReleased = true;
    releaseTime = time;
    if (extraVy) Body.setVelocity(piece, { x: piece.velocity.x, y: extraVy });
  }

  Events.on(engine, 'collisionStart', ev => {
    if (!piece || pieceReleased) return;
    for (const pair of ev.pairs) {
      const a = pair.bodyA.parent, b = pair.bodyB.parent;
      if (a === piece || b === piece) {
        releasePiece(0);
        sfx.land();
        return;
      }
    }
  });

  function resetGame() {
    for (const b of towerBodies) Composite.remove(engine.world, b);
    if (piece) Composite.remove(engine.world, piece);
    towerBodies = [];
    piece = null;
    pieceReleased = false;
    nextDef = null;
    lastDefId = null;
    score = 0;
    placedCount = 0;
    cameraY = 0;
    recordCelebrated = false;
    state = 'playing';
    overlayEl.classList.add('hidden');
    spawnPiece();
  }

  function gameOver() {
    if (state !== 'playing') return;
    state = 'over';
    gameOverAt = time;
    sfx.over();
    const isRecord = score > best;
    if (isRecord) {
      best = score;
      localStorage.setItem('animalTowerBest', String(best));
    }
    setTimeout(() => {
      overlayTitleEl.textContent = 'The tower fell!';
      overlayBodyEl.innerHTML =
        `<p class="big">${score.toFixed(2)} m</p>` +
        `<p>${placedCount} animal${placedCount === 1 ? '' : 's'} stacked` +
        (isRecord ? ' &mdash; <span class="record">new record!</span>' : `<br>best: ${best.toFixed(2)} m`) +
        '</p>';
      overlayBtnEl.textContent = 'Play again';
      overlayEl.classList.remove('hidden');
    }, 1100);
  }

  /* ------------------------------------------------------------------ */
  /* update                                                               */
  /* ------------------------------------------------------------------ */

  function controlPiece() {
    if (!piece || pieceReleased) return;

    let vx = 0;
    if (keys.left) vx -= MOVE_SPEED;
    if (keys.right) vx += MOVE_SPEED;
    const vy = keys.down ? FAST_FALL : Math.min(piece.velocity.y, SLOW_FALL);
    Body.setVelocity(piece, { x: vx, y: vy });
    Body.setAngularVelocity(piece, 0);

    if (keys.spinL) Body.rotate(piece, -FINE_SPIN);
    if (keys.spinR) Body.rotate(piece, FINE_SPIN);

    // keep the guided piece on screen
    const px = piece.position.x;
    if (px < 45) Body.setPosition(piece, { x: 45, y: piece.position.y });
    if (px > W - 45) Body.setPosition(piece, { x: W - 45, y: piece.position.y });
  }

  function update() {
    time += 16.666;

    if (state === 'playing') controlPiece();
    Engine.update(engine, 16.666);

    if (state !== 'playing') return;

    // hand the released piece over to the tower & spawn the next one
    if (piece && pieceReleased) {
      const elapsed = time - releaseTime;
      if ((elapsed > 550 && piece.speed < 2.2) || elapsed > 1800) {
        towerBodies.push(piece);
        placedCount++;
        piece = null;
        spawnPiece();
      }
    }

    // fail check: anything below the kill line has fallen off
    const bodies = piece ? towerBodies.concat([piece]) : towerBodies;
    for (const b of bodies) {
      if (b.position.y > KILL_Y || Math.abs(b.position.x - W / 2) > W) {
        gameOver();
        return;
      }
    }

    // score: highest settled height
    if (towerBodies.length) {
      let minY = Infinity;
      let calm = true;
      for (const b of towerBodies) {
        minY = Math.min(minY, b.bounds.min.y);
        if (!b.isSleeping && b.speed > CALM_SPEED) calm = false;
      }
      const h = Math.max(0, (PLATFORM_TOP - minY) / PPM);
      if (calm && h > score) {
        score = h;
        if (!recordCelebrated && best > 0 && score > best) {
          recordCelebrated = true;
          sfx.record();
        }
      }
    }

    // camera follows the top of the tower
    const target = Math.min(0, towerTopY() - 300);
    cameraY += (target - cameraY) * 0.06;
  }

  /* ------------------------------------------------------------------ */
  /* rendering                                                            */
  /* ------------------------------------------------------------------ */

  function lerpColor(c1, c2, t) {
    return [
      Math.round(c1[0] + (c2[0] - c1[0]) * t),
      Math.round(c1[1] + (c2[1] - c1[1]) * t),
      Math.round(c1[2] + (c2[2] - c1[2]) * t),
    ];
  }
  const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;

  const SKY_LOW = [141, 205, 244];
  const SKY_MID = [66, 122, 199];
  const SKY_HIGH = [21, 26, 68];

  function skyColorAt(worldY) {
    // altitude above platform, in screens
    const alt = Math.max(0, (PLATFORM_TOP - worldY) / 1400);
    if (alt < 1) return lerpColor(SKY_LOW, SKY_MID, alt);
    return lerpColor(SKY_MID, SKY_HIGH, Math.min(1, alt - 1));
  }

  function drawBackground() {
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, rgb(skyColorAt(cameraY)));
    g.addColorStop(1, rgb(skyColorAt(cameraY + H)));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);

    // stars fade in at high altitude
    const alt = Math.max(0, (PLATFORM_TOP - cameraY) / 1400);
    if (alt > 1.15) {
      const a = Math.min(0.9, (alt - 1.15) * 0.8);
      ctx.fillStyle = `rgba(255,255,255,${a})`;
      for (let i = 0; i < 70; i++) {
        const sy = ((i * 293.7) % 2400) - 2400 + (cameraY % 2400) * 0.3;
        const wy = (((sy % H) + H) % H);
        const wx = (i * 137.51) % W;
        const r = 0.6 + (i % 3) * 0.5;
        ctx.fillRect(wx, wy, r, r);
      }
    }

    // drifting clouds, fixed in world space
    for (let i = 0; i < 60; i++) {
      const wy = PLATFORM_TOP - 150 - i * 260;
      const sy = wy - cameraY;
      if (sy < -80 || sy > H + 80) continue;
      const wx = ((i * 197.3 + 60) % (W + 240)) - 120 + Math.sin(time / 9000 + i) * 18;
      const s = 0.7 + ((i * 7) % 5) * 0.16;
      ctx.fillStyle = 'rgba(255,255,255,0.5)';
      ctx.beginPath();
      ctx.ellipse(wx, sy, 44 * s, 15 * s, 0, 0, Math.PI * 2);
      ctx.ellipse(wx - 26 * s, sy + 5 * s, 26 * s, 11 * s, 0, 0, Math.PI * 2);
      ctx.ellipse(wx + 28 * s, sy + 4 * s, 30 * s, 12 * s, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawPlatform() {
    const topY = PLATFORM_TOP - cameraY;
    if (topY > H + 40) return;
    // pedestal column
    const colW = 170;
    ctx.fillStyle = '#7d6a58';
    ctx.fillRect(W / 2 - colW / 2, topY + PLATFORM_H, colW, Math.max(0, H - (topY + PLATFORM_H)));
    ctx.fillStyle = 'rgba(0,0,0,0.12)';
    ctx.fillRect(W / 2 + colW / 2 - 22, topY + PLATFORM_H, 22, Math.max(0, H - (topY + PLATFORM_H)));
    // brick lines
    ctx.strokeStyle = 'rgba(0,0,0,0.15)';
    ctx.lineWidth = 1.5;
    for (let y = topY + PLATFORM_H + 24; y < H; y += 26) {
      ctx.beginPath(); ctx.moveTo(W / 2 - colW / 2, y); ctx.lineTo(W / 2 + colW / 2, y); ctx.stroke();
    }
    // platform slab
    ctx.fillStyle = '#9b8672';
    ctx.strokeStyle = '#5f5040';
    ctx.lineWidth = 2.5;
    const px = W / 2 - PLATFORM_W / 2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(px, topY, PLATFORM_W, PLATFORM_H, 8);
    else ctx.rect(px, topY, PLATFORM_W, PLATFORM_H);
    ctx.fill(); ctx.stroke();
    // grass on top
    ctx.fillStyle = '#6fbf5e';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(px, topY, PLATFORM_W, 9, [8, 8, 0, 0]);
    else ctx.rect(px, topY, PLATFORM_W, 9);
    ctx.fill();
  }

  function drawRuler() {
    ctx.save();
    ctx.font = '11px "Nunito", sans-serif';
    ctx.textAlign = 'left';
    const firstM = Math.max(0, Math.floor((PLATFORM_TOP - (cameraY + H)) / PPM));
    const lastM = Math.ceil((PLATFORM_TOP - cameraY) / PPM);
    for (let m = firstM; m <= lastM; m++) {
      const sy = PLATFORM_TOP - m * PPM - cameraY;
      if (sy < -10 || sy > H + 10) continue;
      const major = m % 5 === 0;
      ctx.strokeStyle = major ? 'rgba(255,255,255,0.7)' : 'rgba(255,255,255,0.3)';
      ctx.lineWidth = major ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(major ? 18 : 10, sy);
      ctx.stroke();
      if (major && m > 0) {
        ctx.fillStyle = 'rgba(255,255,255,0.8)';
        ctx.fillText(m + ' m', 22, sy + 4);
      }
    }
    // session best line
    if (score > 0.2) {
      const sy = PLATFORM_TOP - score * PPM - cameraY;
      if (sy > -10 && sy < H + 10) {
        ctx.strokeStyle = 'rgba(255,230,120,0.75)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([7, 7]);
        ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(W, sy); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(255,230,120,0.95)';
        ctx.textAlign = 'right';
        ctx.fillText(score.toFixed(2) + ' m', W - 8, sy - 5);
      }
    }
    ctx.restore();
  }

  function drawBody(b) {
    const def = b.plugin.def;
    const off = b.plugin.renderOffset;
    ctx.save();
    ctx.translate(b.position.x, b.position.y - cameraY);
    ctx.rotate(b.angle);
    ctx.translate(off.x, off.y);
    drawAnimal(ctx, def);
    ctx.restore();
  }

  function drawDropGuide() {
    if (!piece || pieceReleased || state !== 'playing') return;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 9]);
    const x = piece.position.x;
    ctx.beginPath();
    ctx.moveTo(x, piece.bounds.max.y - cameraY + 6);
    ctx.lineTo(x, H);
    ctx.stroke();
    ctx.restore();
  }

  function render() {
    drawBackground();
    drawRuler();
    drawPlatform();
    drawDropGuide();
    for (const b of towerBodies) drawBody(b);
    if (piece) drawBody(piece);

    // "falling" tint when the game just ended
    if (state === 'over' && time - gameOverAt < 1100) {
      ctx.fillStyle = `rgba(180,30,30,${0.25 * (1 - (time - gameOverAt) / 1100)})`;
      ctx.fillRect(0, 0, W, H);
    }
  }

  function drawPreview() {
    pctx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
    if (!nextDef) return;
    const b = animalBounds(nextDef);
    const w = b.maxX - b.minX, h = b.maxY - b.minY;
    const scale = Math.min(1, (previewCanvas.width - 24) / w, (previewCanvas.height - 24) / h);
    pctx.save();
    pctx.translate(previewCanvas.width / 2, previewCanvas.height / 2);
    pctx.scale(scale, scale);
    pctx.translate(-(b.minX + b.maxX) / 2, -(b.minY + b.maxY) / 2);
    drawAnimal(pctx, nextDef);
    pctx.restore();
    nextNameEl.textContent = `${nextDef.emoji} ${nextDef.name}`;
  }

  function updateHud() {
    let liveH = 0;
    if (towerBodies.length) {
      let minY = Infinity;
      for (const b of towerBodies) minY = Math.min(minY, b.bounds.min.y);
      liveH = Math.max(0, (PLATFORM_TOP - minY) / PPM);
    }
    heightEl.textContent = liveH.toFixed(2) + ' m';
    scoreEl.textContent = score.toFixed(2) + ' m';
    bestEl.textContent = Math.max(best, score).toFixed(2) + ' m';
    countEl.textContent = String(placedCount);
  }

  /* ------------------------------------------------------------------ */
  /* input                                                                */
  /* ------------------------------------------------------------------ */

  const KEYMAP = {
    ArrowLeft: 'left', KeyA: 'left',
    ArrowRight: 'right', KeyD: 'right',
    ArrowDown: 'down', KeyS: 'down',
    KeyQ: 'spinL', KeyE: 'spinR',
  };

  function rotate45() {
    if (piece && !pieceReleased && state === 'playing') {
      Body.rotate(piece, Math.PI / 4);
      sfx.rotate();
    }
  }

  function hardDrop() {
    if (piece && !pieceReleased && state === 'playing') {
      releasePiece(DROP_SPEED);
      sfx.drop();
    }
  }

  window.addEventListener('keydown', e => {
    if (e.code === 'Space') { e.preventDefault(); hardDrop(); return; }
    if (e.code === 'ArrowUp' || e.code === 'KeyW') { e.preventDefault(); if (!e.repeat) rotate45(); return; }
    if (e.code === 'KeyR') { if (state !== 'menu') resetGame(); return; }
    if (e.code === 'KeyM') { toggleMute(); return; }
    const k = KEYMAP[e.code];
    if (k) { e.preventDefault(); keys[k] = true; }
  });
  window.addEventListener('keyup', e => {
    const k = KEYMAP[e.code];
    if (k) keys[k] = false;
  });

  // touch buttons
  function bindHold(id, key) {
    const btn = el(id);
    if (!btn) return;
    btn.addEventListener('pointerdown', e => { e.preventDefault(); ensureAudio(); keys[key] = true; });
    for (const evt of ['pointerup', 'pointerleave', 'pointercancel']) {
      btn.addEventListener(evt, () => { keys[key] = false; });
    }
  }
  bindHold('btn-left', 'left');
  bindHold('btn-right', 'right');
  bindHold('btn-down', 'down');
  el('btn-rotate').addEventListener('pointerdown', e => { e.preventDefault(); ensureAudio(); rotate45(); });
  el('btn-drop').addEventListener('pointerdown', e => { e.preventDefault(); ensureAudio(); hardDrop(); });

  function toggleMute() {
    muted = !muted;
    muteBtnEl.textContent = muted ? '\u{1F507} Sound off' : '\u{1F50A} Sound on';
  }
  muteBtnEl.addEventListener('click', () => { ensureAudio(); toggleMute(); });
  el('btn-restart').addEventListener('click', () => { ensureAudio(); if (state !== 'menu') resetGame(); });

  overlayBtnEl.addEventListener('click', () => {
    ensureAudio();
    resetGame();
  });

  /* ------------------------------------------------------------------ */
  /* main loop                                                            */
  /* ------------------------------------------------------------------ */

  function frame() {
    update();
    render();
    updateHud();
    requestAnimationFrame(frame);
  }

  // menu overlay
  overlayTitleEl.textContent = '\u{1F418} Animal Tower \u{1F992}';
  overlayBodyEl.innerHTML =
    '<p>Stack falling animals as high as you can.<br>' +
    'Real gravity applies &mdash; balance matters!<br>' +
    'If any animal tumbles off, the run is over.</p>' +
    '<p class="hint">\u2190 \u2192 move &nbsp;\u00B7&nbsp; \u2191 rotate &nbsp;\u00B7&nbsp; Q / E tilt ' +
    '&nbsp;\u00B7&nbsp; \u2193 fast &nbsp;\u00B7&nbsp; Space drop</p>';
  overlayBtnEl.textContent = 'Start stacking';
  overlayEl.classList.remove('hidden');
  bestEl.textContent = best.toFixed(2) + ' m';

  frame();
})();
