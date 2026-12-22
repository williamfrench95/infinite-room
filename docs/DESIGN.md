# Infinite Room design brief · "The room is the instrument"

Infinite Room is not a dashboard about a reverb, but **a room you can see breathing with
the sound**.

Three words that must survive every screen: **quiet, alive, truthful.**

## 1. The idea

A reverb is a room. Every other reverb plugin shows knobs and a picture; this one shows
the room itself, in three dimensions, lit by one warm light, and the room reacts to what
you play exactly the way the model does: a transient leaves the source as a wavefront,
reaches the walls, comes back as reflections, and dissolves into a slowly fading haze
whose brightness is the actual wet signal. Dragging the source or the listener on the
floor moves the sound; dragging the morph pad melts one room into another and the walls
move with it.

Nothing is decorative. Every animated thing on screen is a quantity from the audio path:
the dry input's transients, the wet level in four bands, the IR's decay curve, the room's
geometry, the mixing time where the model hands over to the diffuse tail.

## 2. Material and colour

Night, glass, one light, amber. Tokens (mirrored in `Source/ui/Theme.h`):

| Token | Value | Role |
|---|---|---|
| `night0` | `#090B0F` | window ground behind the glass |
| `night1` | `#0C0E13` | app ground |
| `night2` | `#12151B` | recessed wells (pad well, decay well, meter tracks) |
| `bone` | `#ECE9E2` | primary text, listener marker |
| `fog` | `#A2A6AE` | secondary text, labels, axis text |
| `ash` | `#5F636C` | tertiary text, placeholders, grid |
| `amber` | `#E0A33E` | the one hue: source, active arcs, the dot, the light |
| `amberGlow` | `#F0BC63` | highlights, meter tips, focus core |
| `amberDeep` | `#B9842F` | pressed amber, amber on lit glass |
| `ok` | `#54C98A` | engine live dot only |
| `error` | `#E05C4E` | fallback state only |

Glass is a recipe: warm off-white fill at 5 % (card) / 8 % (raised) / recessed wells at
night0 55 %; a rim that runs from `rgba(255,250,240,0.14)` at the top-left to `0.05` at
the bottom-right; embossed edges (lit top/left, shadow bottom/right, a fainter inner pair
one pixel inside) instead of any flat 1 px line; a 2 % monochrome grain on the ground so
gradients never band. One light, upper left, 24°: every rim, every glow, every highlight
on a knob or a marker follows it. Amber budget: one amber-filled element per surface (the
pad's dot is it); everything else that is "on" gets an amber rim or glow.

## 3. Type

Bundled, OFL, loaded from binary data so the plugin looks the same in every host:

| Role | Face | Use |
|---|---|---|
| Display | Archivo (variable), light weight, +0.02 em | the wordmark "Infinite Room", panel titles ≥ 18 px |
| Text | Familjen Grotesk (variable) 400/500/600 | labels, values, buttons, preset names, status |
| Data | Familjen Grotesk (JetBrains Mono is bundled but its variable face rasterises roughly below 14 px in JUCE, so values use the text face until a static instance is bundled) | live readouts: T60, metres, ms, %, CPU |

Sentence case everywhere except tracked micro-labels (Familjen 600, 11 px, +0.08 em, fog).
No uppercase headlines. Numbers never jitter: tabular numerals and fixed decimals.

## 4. The stage (RoomStage, OpenGL)

The room panel becomes a live 3D scene, rendered on the GPU at the display's refresh rate:

- **Camera.** Three-quarter view from the listener's side, elevation ~28°, gentle
  perspective. The camera drifts very slowly (a 40 s ellipse of ±2°) so the scene never
  looks like a static picture, and freezes while the user drags.
- **Room.** A glass shoebox: walls as translucent bone at 4 %, edges as thin lit lines
  (the 24° light decides which edges are bright), the floor a fine grid in ash fading
  with distance. Dimensions come from `getCurrentRoom()`; when a morph changes them the
  walls glide (100 ms critically damped ease), never snap.
- **Source and listener.** The source is an amber point light with a soft radial glow and
  a thin stem to the floor; the listener a bone ring with the same stem. Both cast a
  faint amber/bone pool on the floor. Dragging is floor-plane picking: the mouse ray is
  intersected with the floor, so the height never interferes; the marker's stem and floor
  pool make the position unambiguous.
- **Wavefronts.** Each transient on the dry input (detected on the audio thread, passed as
  a timestamp + level in a lock-free ring) spawns a thin amber sphere expanding from the
  source at 343 m/s in room units, fading over ~120 ms; when it meets a wall, a
  first-order image-source reflection spawns a bone wavefront from the mirrored source.
  Level sets opacity; the model's own onset time (`getIROnsetSamples`) matches the
  arrival at the listener, so the ring reaching the L marker coincides with what you hear.
- **Haze.** The diffuse tail is a field of ~4 000 GPU point sprites inside the room. Their
  brightness follows the wet envelope (4-band meters: low bands make the haze denser near
  the floor, high bands sparkle near the ceiling), their drift slows as the level falls,
  and their colour sits between amber and bone by the room's damping. With no input the
  haze rests at a faint 2 %, so the room is never black.
- **Mixing time.** Marked by the "tail" line in the decay view, not on the stage.
  Wavefronts are clipped to the room's interior.
- **Performance.** All per-particle motion in the vertex shader from a time uniform; the
  CPU uploads a handful of uniforms per frame. Repaint is driven by a 60 Hz timer (JUCE's
  continuous repainting ran at the display rate with a busy-waiting driver and cost a
  whole core). Measured: the standalone with audio, stage and UI at about 28 % of one core. If the OpenGL context cannot be created (remote desktop,
  broken driver), the same scene draws as a software 2.5D wireframe at 30 fps with the
  wavefronts as circles on the floor; no feature is lost, only the haze.

## 5. Motion principles

- Everything eases; nothing snaps. Parameter-driven geometry uses critically damped
  springs (ω ≈ 30 s⁻¹). UI state changes use 120–180 ms ease-out.
- The pad's dot leaves a fading trail while dragging (400 ms) and the heat field breathes
  with the wet level (±3 % alpha).
- The decay view carries a live energy cursor: a small bone marker on the curve at the
  level the wet tail currently has, so the curve is a meter, not a diagram.
- Knobs glow on hover (amber rim), show their value in the data face while dragging,
  and reset on double-click with a short blink.
- The engine pill's dot breathes when live; while a room is being generated a thin amber
  arc sweeps around the pad's dot.
- Reduced motion: if the host reports it (or the user turns it off in the footer), the
  camera drift, haze drift and breathing stop; wavefronts stay (they are information).

## 6. Sound: buttery smooth

The audio path must never click, zipper or dip, whatever the user does:

- Mix, wet level, width, low/high cut, ducking amount are smoothed per sample (20 ms).
- Pre-delay changes crossfade between two read heads over 30 ms instead of jumping.
- Room changes crossfade the old and the new impulse response equal-power over 150 ms on
  one shared input history, so the tail never restarts; a new room is only started when
  the previous fade has finished, so a fast pad drag becomes a chain of smooth fades.
- The convolver's audio-thread work is small and uniform (a 64-sample block costs about
  0.1 ms); the long tail is computed a chunk ahead on a worker thread. Measured at
  64 samples / 44.1 kHz with the pad moving every 100 ms: no block over budget.
- Movement (Rate / Depth) is a pair of opposed moving taps with no dry copy: lush, a few
  cents of wander, never a chorus comb or a vibrato. Shimmer is a real feedback loop
  through the room.
- The synthesised tail uses the same noise every time, so successive rooms are coherent
  and fades between them do not flutter.
- Start-up: silence, then the fallback reverb, then a 100 ms fade into the first neural
  room; never dry passthrough, never a jump.
