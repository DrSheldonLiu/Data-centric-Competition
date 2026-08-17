# 🐘 Animal Tower 🦒

A physics-based stacking game in the spirit of Tetris — except every piece is an
animal, and instead of clearing lines you build the tallest tower you can. The
whole stack is a live rigid-body simulation: gravity, friction and the contact
forces between every animal decide whether your tower stands or topples.

## How to play

- Animals fall one at a time. Steer and rotate them while they descend, then
  let them land on the platform (or on each other).
- **Score = the highest settled height of the tower**, measured in meters.
- **If any animal tumbles off the platform and falls, the run is over.**

### Controls

| Key         | Action              |
|-------------|---------------------|
| ← / → (A/D) | move                |
| ↑ (W)       | rotate 45°          |
| Q / E       | fine tilt           |
| ↓ (S)       | fall faster         |
| Space       | hard drop           |
| R           | restart             |
| M           | mute                |

Touch controls appear automatically on mobile devices.

## The animals

Twelve animals with deliberately diverse silhouettes, so every landing creates
different contact points and force distributions:

| Animal | Stacking personality |
|--------|----------------------|
| 🐘 Elephant | big, heavy, flat block — great foundation |
| 🦛 Hippo | chunky heavyweight with a snout ledge |
| 🦒 Giraffe | tall L-shape that can hook over edges |
| 🐢 Turtle | stable flat base, but a dome top that's hard to build on |
| 🐍 Snake | long and flat, bridges gaps like an I-piece |
| 🦀 Crab | wide, with raised claws that form a cradle slot |
| 🐰 Rabbit | two tall ears with a slot between them |
| 🐧 Penguin | round and tippy |
| 🦩 Flamingo | top-heavy on one thin leg — very risky |
| 🦊 Fox | triangle with a single point on top |
| 🦉 Owl | friendly, reliable round block |
| 🦆 Duck | small and light — gets squished around by heavy animals |

Heavier animals (elephant, hippo) have higher physical density than light ones
(duck, flamingo), so dropping an elephant on a duck ends about how you'd expect.

## Running it

It's a fully static site with no build step. Either open `index.html` directly
in a browser, or serve the folder:

```bash
cd animal-tower
python3 -m http.server 8000
# then visit http://localhost:8000
```

## Tech

- [Matter.js](https://brm.io/matter-js/) (vendored in `lib/`) for 2D rigid-body
  physics: compound bodies, friction, sleeping, collision events.
- Plain HTML5 canvas for rendering — every animal is drawn as vector art from
  the same primitives that make up its physics body, so what you see is what
  collides.
- No build tools, no framework, no other dependencies.
