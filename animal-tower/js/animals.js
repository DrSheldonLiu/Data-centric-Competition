/*
 * Animal definitions for Animal Tower.
 *
 * Each animal is described by a list of physics "fixtures" (convex primitives
 * combined into one Matter.js compound body) plus drawing routines. The same
 * fixture data drives both the physics body and the base silhouette rendering,
 * so what you see is (almost exactly) what collides. A per-animal `decorate`
 * function then paints faces, patterns and other thin details on top.
 *
 * Fixture types:
 *   { type:'rect',   x, y, w, h, r? }        r = corner radius (physics chamfer)
 *   { type:'circle', x, y, r }
 *   { type:'poly',   x, y, verts:[[x,y]..] } convex, roughly centered on (0,0)
 * All coordinates are relative to the animal's local origin.
 */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* small canvas helpers                                                 */
  /* ------------------------------------------------------------------ */

  function rr(ctx, x, y, w, h, r) {
    const rad = Math.min(r || 0, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x - w / 2 + rad, y - h / 2);
    ctx.arcTo(x + w / 2, y - h / 2, x + w / 2, y + h / 2, rad);
    ctx.arcTo(x + w / 2, y + h / 2, x - w / 2, y + h / 2, rad);
    ctx.arcTo(x - w / 2, y + h / 2, x - w / 2, y - h / 2, rad);
    ctx.arcTo(x - w / 2, y - h / 2, x + w / 2, y - h / 2, rad);
    ctx.closePath();
  }

  function circle(ctx, x, y, r) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.closePath();
  }

  function eye(ctx, x, y, r, look) {
    look = look || 0;
    circle(ctx, x, y, r);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    circle(ctx, x + look * r * 0.3, y + r * 0.12, r * 0.52);
    ctx.fillStyle = '#26221f';
    ctx.fill();
    circle(ctx, x + look * r * 0.3 - r * 0.18, y - r * 0.12, r * 0.16);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
  }

  function dotEye(ctx, x, y, r) {
    circle(ctx, x, y, r);
    ctx.fillStyle = '#26221f';
    ctx.fill();
    circle(ctx, x - r * 0.3, y - r * 0.3, r * 0.3);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
  }

  function blush(ctx, x, y, r) {
    circle(ctx, x, y, r);
    ctx.fillStyle = 'rgba(255,120,120,0.35)';
    ctx.fill();
  }

  function smile(ctx, x, y, r, flip) {
    ctx.beginPath();
    ctx.arc(x, y, r, flip ? Math.PI : 0.15 * Math.PI, flip ? Math.PI * 2 : 0.85 * Math.PI);
    ctx.strokeStyle = '#26221f';
    ctx.lineWidth = 1.6;
    ctx.lineCap = 'round';
    ctx.stroke();
  }

  function poly(ctx, pts) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
  }

  /* Draws the base silhouette from the fixture list. */
  function drawFixtures(ctx, def) {
    for (const f of def.fixtures) {
      ctx.fillStyle = f.color || def.color;
      if (f.type === 'rect') rr(ctx, f.x, f.y, f.w, f.h, f.r || 0);
      else if (f.type === 'circle') circle(ctx, f.x, f.y, f.r);
      else if (f.type === 'poly') poly(ctx, f.verts.map(v => [v[0] + f.x, v[1] + f.y]));
      ctx.fill();
      ctx.strokeStyle = def.outline;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.stroke();
    }
  }

  /* ------------------------------------------------------------------ */
  /* the animals                                                          */
  /* ------------------------------------------------------------------ */

  const ANIMALS = [

    /* ---------------- Elephant: big heavy flat block ---------------- */
    {
      id: 'elephant', name: 'Elephant', emoji: '\u{1F418}',
      color: '#9fb3c8', outline: '#5e7183', density: 0.0028,
      fixtures: [
        { type: 'rect', x: 4, y: 0, w: 112, h: 68, r: 20 },
        { type: 'rect', x: -60, y: 18, w: 20, h: 40, r: 8 },   // trunk
      ],
      decorate(ctx) {
        // ear
        circle(ctx, -14, -8, 20);
        ctx.fillStyle = '#8299ae';
        ctx.fill();
        circle(ctx, -12, -6, 13);
        ctx.fillStyle = '#b9c9d9';
        ctx.fill();
        // legs shading
        ctx.strokeStyle = '#8299ae';
        ctx.lineWidth = 3;
        for (const lx of [-24, 8, 40]) {
          ctx.beginPath(); ctx.moveTo(lx, 14); ctx.lineTo(lx, 32); ctx.stroke();
        }
        // trunk crease
        ctx.strokeStyle = '#8299ae';
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(-66, 22); ctx.lineTo(-54, 22); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(-66, 30); ctx.lineTo(-54, 30); ctx.stroke();
        // tusk
        ctx.beginPath();
        ctx.moveTo(-48, 16); ctx.quadraticCurveTo(-44, 26, -36, 24);
        ctx.strokeStyle = '#f4efe6'; ctx.lineWidth = 4; ctx.lineCap = 'round'; ctx.stroke();
        // tail
        ctx.beginPath();
        ctx.moveTo(60, -6); ctx.quadraticCurveTo(70, 2, 66, 14);
        ctx.strokeStyle = '#8299ae'; ctx.lineWidth = 3; ctx.stroke();
        eye(ctx, -42, -12, 6, -0.5);
        blush(ctx, -34, 2, 5);
      },
    },

    /* ---------------- Giraffe: tall L-shape hook --------------------- */
    {
      id: 'giraffe', name: 'Giraffe', emoji: '\u{1F992}',
      color: '#f2b134', outline: '#a9741a', density: 0.0018,
      fixtures: [
        { type: 'rect', x: 8, y: 36, w: 92, h: 44, r: 14 },    // body
        { type: 'rect', x: -32, y: -24, w: 24, h: 84, r: 8 },  // neck
        { type: 'rect', x: -32, y: -74, w: 38, h: 24, r: 9 },  // head
      ],
      decorate(ctx) {
        // patches
        ctx.fillStyle = '#d98e2b';
        for (const [px, py, pr] of [[36, 30, 7], [10, 44, 6], [-14, 36, 5], [-32, 4, 5], [-32, -34, 4.5], [48, 46, 5]]) {
          circle(ctx, px, py, pr); ctx.fill();
        }
        // ossicones
        ctx.strokeStyle = '#a9741a'; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(-38, -86); ctx.lineTo(-40, -93); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(-28, -86); ctx.lineTo(-26, -93); ctx.stroke();
        circle(ctx, -40, -94, 3); ctx.fillStyle = '#d98e2b'; ctx.fill();
        circle(ctx, -25, -94, 3); ctx.fillStyle = '#d98e2b'; ctx.fill();
        // muzzle
        rr(ctx, -45, -70, 12, 12, 5); ctx.fillStyle = '#f8d38b'; ctx.fill();
        // legs
        ctx.strokeStyle = '#d98e2b'; ctx.lineWidth = 3;
        for (const lx of [-24, 0, 24, 44]) {
          ctx.beginPath(); ctx.moveTo(lx, 44); ctx.lineTo(lx, 56); ctx.stroke();
        }
        // tail
        ctx.beginPath(); ctx.moveTo(52, 26); ctx.quadraticCurveTo(64, 34, 58, 46);
        ctx.strokeStyle = '#a9741a'; ctx.lineWidth = 2.5; ctx.stroke();
        eye(ctx, -30, -76, 5, -0.4);
        blush(ctx, -24, -66, 4);
      },
    },

    /* ---------------- Turtle: stable dome ---------------------------- */
    {
      id: 'turtle', name: 'Turtle', emoji: '\u{1F422}',
      color: '#4caf7d', outline: '#2c7a52', density: 0.0022,
      fixtures: [
        {
          type: 'poly', x: 0, y: 0,
          verts: [[-52, 20], [-42, -8], [-22, -24], [0, -29], [22, -24], [42, -8], [52, 20]],
        },
        { type: 'circle', x: -58, y: 12, r: 13, color: '#7ccb98' },
        { type: 'rect', x: -28, y: 24, w: 18, h: 10, r: 4, color: '#7ccb98' },
        { type: 'rect', x: 30, y: 24, w: 18, h: 10, r: 4, color: '#7ccb98' },
      ],
      decorate(ctx) {
        // shell pattern
        ctx.strokeStyle = '#2c7a52';
        ctx.lineWidth = 2;
        poly(ctx, [[-14, -8], [0, -16], [14, -8], [14, 8], [0, 14], [-14, 8]]);
        ctx.stroke();
        for (const [ax, ay, bx, by] of [[-14, -8, -30, -12], [14, -8, 30, -12], [-14, 8, -32, 14], [14, 8, 32, 14], [0, -16, 0, -26]]) {
          ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        }
        // shell rim
        ctx.beginPath(); ctx.moveTo(-50, 14); ctx.lineTo(50, 14);
        ctx.strokeStyle = '#3c9767'; ctx.lineWidth = 4; ctx.stroke();
        eye(ctx, -60, 8, 4.5, -0.4);
        smile(ctx, -62, 14, 4);
        blush(ctx, -54, 16, 3);
      },
    },

    /* ---------------- Snake: the long flat one ----------------------- */
    {
      id: 'snake', name: 'Snake', emoji: '\u{1F40D}',
      color: '#66bb6a', outline: '#39793d', density: 0.0016,
      fixtures: [
        { type: 'rect', x: 8, y: 0, w: 140, h: 24, r: 12 },
        { type: 'circle', x: -70, y: -2, r: 16 },
      ],
      decorate(ctx) {
        // stripes
        ctx.fillStyle = '#3f9944';
        for (const sx of [-40, -10, 20, 50]) {
          ctx.beginPath();
          ctx.moveTo(sx, -11); ctx.lineTo(sx + 12, -11); ctx.lineTo(sx + 4, 11); ctx.lineTo(sx - 8, 11);
          ctx.closePath(); ctx.fill();
        }
        // tail tip
        ctx.fillStyle = '#f6d55c';
        circle(ctx, 74, 0, 5); ctx.fill();
        // tongue
        ctx.strokeStyle = '#e05656'; ctx.lineWidth = 2; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(-85, 0); ctx.lineTo(-94, 0); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(-94, 0); ctx.lineTo(-98, -3); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(-94, 0); ctx.lineTo(-98, 3); ctx.stroke();
        eye(ctx, -72, -7, 4.5, -0.3);
        blush(ctx, -66, 4, 3.5);
      },
    },

    /* ---------------- Penguin: tippy egg ----------------------------- */
    {
      id: 'penguin', name: 'Penguin', emoji: '\u{1F427}',
      color: '#37474f', outline: '#1c262b', density: 0.0018,
      fixtures: [
        { type: 'circle', x: 0, y: 8, r: 31 },
        { type: 'circle', x: 0, y: -20, r: 21 },
        { type: 'rect', x: 0, y: 40, w: 42, h: 10, r: 4, color: '#f6a623' },
      ],
      decorate(ctx) {
        // belly
        ctx.beginPath();
        ctx.ellipse(0, 12, 20, 24, 0, 0, Math.PI * 2);
        ctx.fillStyle = '#eceff1'; ctx.fill();
        // face patch
        ctx.beginPath();
        ctx.ellipse(0, -20, 14, 12, 0, 0, Math.PI * 2);
        ctx.fillStyle = '#eceff1'; ctx.fill();
        // flippers
        ctx.strokeStyle = '#1c262b'; ctx.lineWidth = 7; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(-27, -2); ctx.quadraticCurveTo(-34, 10, -28, 20); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(27, -2); ctx.quadraticCurveTo(34, 10, 28, 20); ctx.stroke();
        // beak
        poly(ctx, [[-4, -18], [4, -18], [0, -11]]);
        ctx.fillStyle = '#f6a623'; ctx.fill();
        dotEye(ctx, -7, -23, 3);
        dotEye(ctx, 7, -23, 3);
        blush(ctx, -12, -14, 3.5);
        blush(ctx, 12, -14, 3.5);
      },
    },

    /* ---------------- Crab: wide with claw cradle -------------------- */
    {
      id: 'crab', name: 'Crab', emoji: '\u{1F980}',
      color: '#e8554d', outline: '#9e2f29', density: 0.002,
      fixtures: [
        { type: 'rect', x: 0, y: 8, w: 110, h: 36, r: 16 },
        { type: 'circle', x: -60, y: -14, r: 15 },
        { type: 'circle', x: 60, y: -14, r: 15 },
      ],
      decorate(ctx) {
        // claw notches
        ctx.strokeStyle = '#9e2f29'; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(-66, -24); ctx.lineTo(-58, -14); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(66, -24); ctx.lineTo(58, -14); ctx.stroke();
        // legs
        ctx.lineWidth = 3;
        for (const s of [-1, 1]) {
          for (const [dx, dy] of [[40, 22], [48, 16], [52, 8]]) {
            ctx.beginPath();
            ctx.moveTo(s * dx, dy);
            ctx.lineTo(s * (dx + 10), dy + 8);
            ctx.stroke();
          }
        }
        // eye stalks
        ctx.beginPath(); ctx.moveTo(-12, -8); ctx.lineTo(-12, -16); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(12, -8); ctx.lineTo(12, -16); ctx.stroke();
        eye(ctx, -12, -18, 5, 0);
        eye(ctx, 12, -18, 5, 0);
        smile(ctx, 0, 4, 6);
        blush(ctx, -22, 6, 4);
        blush(ctx, 22, 6, 4);
      },
    },

    /* ---------------- Rabbit: slot between the ears ------------------ */
    {
      id: 'rabbit', name: 'Rabbit', emoji: '\u{1F430}',
      color: '#f5f0e8', outline: '#b3a893', density: 0.0016,
      fixtures: [
        { type: 'rect', x: 0, y: 18, w: 58, h: 48, r: 16 },
        { type: 'rect', x: -16, y: -30, w: 15, h: 54, r: 7 },
        { type: 'rect', x: 16, y: -30, w: 15, h: 54, r: 7 },
      ],
      decorate(ctx) {
        // inner ears
        rr(ctx, -16, -32, 7, 38, 3.5); ctx.fillStyle = '#f8c8cf'; ctx.fill();
        rr(ctx, 16, -32, 7, 38, 3.5); ctx.fillStyle = '#f8c8cf'; ctx.fill();
        // feet
        rr(ctx, -14, 40, 18, 8, 4); ctx.fillStyle = '#e7dfd1'; ctx.fill();
        rr(ctx, 14, 40, 18, 8, 4); ctx.fillStyle = '#e7dfd1'; ctx.fill();
        // face
        eye(ctx, -10, 10, 4.5, 0);
        eye(ctx, 10, 10, 4.5, 0);
        circle(ctx, 0, 18, 3); ctx.fillStyle = '#f08a98'; ctx.fill();
        ctx.strokeStyle = '#b3a893'; ctx.lineWidth = 1.6; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(0, 21); ctx.lineTo(0, 25); ctx.stroke();
        smile(ctx, -3, 25, 3);
        smile(ctx, 3, 25, 3);
        blush(ctx, -18, 18, 4);
        blush(ctx, 18, 18, 4);
      },
    },

    /* ---------------- Flamingo: top-heavy wobbler --------------------- */
    {
      id: 'flamingo', name: 'Flamingo', emoji: '\u{1F9A9}',
      color: '#f48fb1', outline: '#ad4d72', density: 0.0013,
      fixtures: [
        { type: 'circle', x: 4, y: -32, r: 26 },
        { type: 'circle', x: -20, y: -62, r: 10 },
        { type: 'rect', x: 0, y: 16, w: 9, h: 66, r: 4, color: '#f06292' },
        { type: 'rect', x: 0, y: 52, w: 34, h: 9, r: 4, color: '#f06292' },
      ],
      decorate(ctx) {
        // neck
        ctx.strokeStyle = '#f48fb1'; ctx.lineWidth = 9; ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(-6, -44);
        ctx.quadraticCurveTo(-26, -50, -21, -60);
        ctx.stroke();
        // wing
        ctx.beginPath();
        ctx.arc(8, -32, 14, -0.4, Math.PI * 0.9);
        ctx.strokeStyle = '#ec6f9c'; ctx.lineWidth = 6; ctx.stroke();
        // beak
        poly(ctx, [[-28, -64], [-40, -58], [-28, -55]]);
        ctx.fillStyle = '#3b3b3b'; ctx.fill();
        eye(ctx, -18, -64, 3.5, -0.3);
        blush(ctx, -13, -57, 3);
      },
    },

    /* ---------------- Fox: pointy triangle --------------------------- */
    {
      id: 'fox', name: 'Fox', emoji: '\u{1F98A}',
      color: '#ef8a3c', outline: '#a4551a', density: 0.0018,
      fixtures: [
        { type: 'poly', x: 0, y: 0, verts: [[-40, 27], [40, 27], [0, -35]] },
        { type: 'circle', x: 38, y: 12, r: 14 },
      ],
      decorate(ctx) {
        // belly
        poly(ctx, [[-20, 27], [20, 27], [0, -4]]);
        ctx.fillStyle = '#fbe0c3'; ctx.fill();
        // ears
        poly(ctx, [[-9, -24], [-3, -34], [-13, -32]]);
        ctx.fillStyle = '#a4551a'; ctx.fill();
        poly(ctx, [[9, -24], [3, -34], [13, -32]]);
        ctx.fill();
        // tail tip
        ctx.beginPath();
        ctx.arc(38, 12, 14, Math.PI * 0.2, Math.PI * 0.85);
        ctx.lineTo(38, 12);
        ctx.closePath();
        ctx.fillStyle = '#fbe0c3'; ctx.fill();
        eye(ctx, -8, -10, 4, 0);
        eye(ctx, 8, -10, 4, 0);
        circle(ctx, 0, -1, 2.6); ctx.fillStyle = '#3b2412'; ctx.fill();
        smile(ctx, 0, 3, 4);
        blush(ctx, -15, 2, 3.5);
        blush(ctx, 15, 2, 3.5);
      },
    },

    /* ---------------- Owl: friendly round block ---------------------- */
    {
      id: 'owl', name: 'Owl', emoji: '\u{1F989}',
      color: '#8d6e63', outline: '#54382e', density: 0.0019,
      fixtures: [
        { type: 'rect', x: 0, y: 2, w: 62, h: 64, r: 22 },
      ],
      decorate(ctx) {
        // ear tufts
        poly(ctx, [[-22, -26], [-14, -36], [-10, -26]]);
        ctx.fillStyle = '#8d6e63'; ctx.fill();
        ctx.strokeStyle = '#54382e'; ctx.lineWidth = 2; ctx.stroke();
        poly(ctx, [[22, -26], [14, -36], [10, -26]]);
        ctx.fill(); ctx.stroke();
        // belly feathers
        ctx.beginPath();
        ctx.ellipse(0, 16, 18, 15, 0, 0, Math.PI * 2);
        ctx.fillStyle = '#bfa094'; ctx.fill();
        ctx.strokeStyle = '#54382e'; ctx.lineWidth = 1.4;
        for (const [fx, fy] of [[-8, 10], [0, 14], [8, 10], [-4, 20], [4, 20]]) {
          ctx.beginPath(); ctx.arc(fx, fy, 4, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke();
        }
        // big eyes
        circle(ctx, -12, -10, 11); ctx.fillStyle = '#f4efe6'; ctx.fill();
        circle(ctx, 12, -10, 11); ctx.fillStyle = '#f4efe6'; ctx.fill();
        dotEye(ctx, -12, -10, 5);
        dotEye(ctx, 12, -10, 5);
        // beak
        poly(ctx, [[-4, -4], [4, -4], [0, 4]]);
        ctx.fillStyle = '#f6a623'; ctx.fill();
        // wings
        ctx.strokeStyle = '#54382e'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(-28, -4); ctx.quadraticCurveTo(-34, 12, -24, 24); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(28, -4); ctx.quadraticCurveTo(34, 12, 24, 24); ctx.stroke();
      },
    },

    /* ---------------- Cat: asymmetric head bump ---------------------- */
    {
      id: 'cat', name: 'Cat', emoji: '\u{1F431}',
      color: '#90a4ae', outline: '#546e7a', density: 0.0017,
      fixtures: [
        { type: 'rect', x: 6, y: 14, w: 62, h: 44, r: 14 },
        { type: 'circle', x: -28, y: -14, r: 22 },
      ],
      decorate(ctx) {
        // ears
        poly(ctx, [[-44, -26], [-40, -40], [-30, -30]]);
        ctx.fillStyle = '#90a4ae'; ctx.fill();
        ctx.strokeStyle = '#546e7a'; ctx.lineWidth = 2; ctx.stroke();
        poly(ctx, [[-12, -30], [-16, -40], [-26, -32]]);
        ctx.fill(); ctx.stroke();
        // stripes
        ctx.strokeStyle = '#6d838f'; ctx.lineWidth = 3.5; ctx.lineCap = 'round';
        for (const sx of [8, 20, 32]) {
          ctx.beginPath(); ctx.moveTo(sx, -4); ctx.lineTo(sx - 4, 8); ctx.stroke();
        }
        // tail
        ctx.strokeStyle = '#90a4ae'; ctx.lineWidth = 7;
        ctx.beginPath(); ctx.moveTo(36, 24); ctx.quadraticCurveTo(52, 18, 48, 2); ctx.stroke();
        ctx.strokeStyle = '#6d838f'; ctx.lineWidth = 2;
        // face
        eye(ctx, -35, -18, 4, 0.2);
        eye(ctx, -19, -18, 4, 0.2);
        circle(ctx, -27, -10, 2.4); ctx.fillStyle = '#e08a9b'; ctx.fill();
        smile(ctx, -30, -7, 3);
        smile(ctx, -24, -7, 3);
        // whiskers
        ctx.strokeStyle = '#546e7a'; ctx.lineWidth = 1.2;
        for (const [ax, ay, bx, by] of [[-44, -10, -54, -12], [-44, -6, -54, -6], [-10, -10, 0, -12], [-10, -6, 0, -6]]) {
          ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        }
        blush(ctx, -40, -8, 3);
      },
    },

    /* ---------------- Hippo: chunky heavyweight ----------------------- */
    {
      id: 'hippo', name: 'Hippo', emoji: '\u{1F99B}',
      color: '#b39ddb', outline: '#71589e', density: 0.0027,
      fixtures: [
        { type: 'rect', x: 8, y: -2, w: 98, h: 60, r: 24 },
        { type: 'rect', x: -56, y: 12, w: 36, h: 32, r: 11 },
      ],
      decorate(ctx) {
        // ears
        circle(ctx, -32, -30, 7); ctx.fillStyle = '#b39ddb'; ctx.fill();
        ctx.strokeStyle = '#71589e'; ctx.lineWidth = 2; ctx.stroke();
        circle(ctx, -12, -32, 7); ctx.fill(); ctx.stroke();
        circle(ctx, -32, -30, 3.5); ctx.fillStyle = '#d5c8ec'; ctx.fill();
        circle(ctx, -12, -32, 3.5); ctx.fill();
        // nostrils
        ctx.fillStyle = '#71589e';
        ctx.beginPath(); ctx.ellipse(-64, 6, 3.4, 4.6, 0.5, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.ellipse(-52, 4, 3.4, 4.6, 0.5, 0, Math.PI * 2); ctx.fill();
        // teeth
        rr(ctx, -64, 25, 6, 9, 2); ctx.fillStyle = '#f4efe6'; ctx.fill();
        rr(ctx, -50, 26, 6, 9, 2); ctx.fill();
        // legs shading
        ctx.strokeStyle = '#9a82c6'; ctx.lineWidth = 3;
        for (const lx of [-14, 12, 38]) {
          ctx.beginPath(); ctx.moveTo(lx, 14); ctx.lineTo(lx, 27); ctx.stroke();
        }
        eye(ctx, -32, -16, 5, -0.4);
        eye(ctx, -14, -17, 5, -0.4);
        blush(ctx, -4, -6, 4.5);
      },
    },

    /* ---------------- Duck: light little floater ---------------------- */
    {
      id: 'duck', name: 'Duck', emoji: '\u{1F986}',
      color: '#f6d55c', outline: '#b08f1e', density: 0.0013,
      fixtures: [
        { type: 'circle', x: 6, y: 8, r: 26 },
        { type: 'circle', x: -20, y: -20, r: 15 },
        { type: 'rect', x: 6, y: 32, w: 30, h: 8, r: 4, color: '#f6a623' },
      ],
      decorate(ctx) {
        // wing
        ctx.beginPath();
        ctx.ellipse(14, 10, 13, 9, -0.4, 0, Math.PI * 2);
        ctx.fillStyle = '#eec43e'; ctx.fill();
        ctx.strokeStyle = '#b08f1e'; ctx.lineWidth = 1.6; ctx.stroke();
        // tail flick
        ctx.strokeStyle = '#b08f1e'; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(30, 0); ctx.quadraticCurveTo(38, -6, 36, -12); ctx.stroke();
        // beak
        ctx.beginPath();
        ctx.ellipse(-36, -16, 8, 5, 0.15, 0, Math.PI * 2);
        ctx.fillStyle = '#f6a623'; ctx.fill();
        ctx.strokeStyle = '#c77f14'; ctx.lineWidth = 1.4; ctx.stroke();
        eye(ctx, -22, -25, 4, -0.4);
        blush(ctx, -14, -14, 3.5);
      },
    },
  ];

  /* ------------------------------------------------------------------ */
  /* geometry helpers used by the game                                    */
  /* ------------------------------------------------------------------ */

  /* Local-space bounding box of an animal's fixtures. */
  function animalBounds(def) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const f of def.fixtures) {
      let fMinX, fMinY, fMaxX, fMaxY;
      if (f.type === 'rect') {
        fMinX = f.x - f.w / 2; fMaxX = f.x + f.w / 2;
        fMinY = f.y - f.h / 2; fMaxY = f.y + f.h / 2;
      } else if (f.type === 'circle') {
        fMinX = f.x - f.r; fMaxX = f.x + f.r;
        fMinY = f.y - f.r; fMaxY = f.y + f.r;
      } else {
        fMinX = Math.min(...f.verts.map(v => v[0])) + f.x;
        fMaxX = Math.max(...f.verts.map(v => v[0])) + f.x;
        fMinY = Math.min(...f.verts.map(v => v[1])) + f.y;
        fMaxY = Math.max(...f.verts.map(v => v[1])) + f.y;
      }
      minX = Math.min(minX, fMinX); maxX = Math.max(maxX, fMaxX);
      minY = Math.min(minY, fMinY); maxY = Math.max(maxY, fMaxY);
    }
    return { minX, minY, maxX, maxY };
  }

  /* Draw an animal at the current canvas origin (local coordinates). */
  function drawAnimal(ctx, def) {
    drawFixtures(ctx, def);
    def.decorate(ctx);
  }

  window.AnimalTower = window.AnimalTower || {};
  window.AnimalTower.ANIMALS = ANIMALS;
  window.AnimalTower.drawAnimal = drawAnimal;
  window.AnimalTower.animalBounds = animalBounds;
})();
