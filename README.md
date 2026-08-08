# Popout

### ▶︎ [srkrz23.github.io/popout](https://srkrz23.github.io/popout/)

Drop in any flat image. It becomes a cloud of 3D gaussians and moves against your head,
tracked by the webcam. Runs entirely in the browser — no server, no upload, no API key.
Your image and your camera feed never leave the tab.

No webcam? The mouse drives the eye instead, which is the fastest way to see the effect.

Or run it locally:

```bash
git clone https://github.com/SRKRZ23/popout && cd popout
python3 -m http.server 8791
# open http://localhost:8791
```

`localhost` counts as a secure context, so `getUserMedia` works without HTTPS.

## How it works

```
image ──► Depth Anything V2 small (24.8M, ONNX, WebGPU → wasm fallback)
      ──► per-pixel 3D gaussians: xy from the grid, z from depth, colour from the pixel
      ──► off-axis projection, eye position driven by MediaPipe FaceLandmarker
```

The illusion is in the **projection**, not in rotating a camera. The image plane stays
fixed in world space at z = 0 and the *eye* moves, which makes the view frustum asymmetric
— the Kooima generalized perspective construction, the same thing that makes "fish-tank VR"
read as a window rather than a tilting photo.

Head position comes from the outer eye corners (landmarks 33 / 263). Interocular distance
gives Z, so leaning in genuinely widens the view. A 1€ filter (Casiez et al.) removes jitter
without adding lag.

Splats are sorted back-to-front **once**, at build time. The eye only travels ~0.6 world
units, so a static ordering stays correct — no per-frame re-sort, which is what keeps
~180k splats at 55+ fps.

## Measured

| | |
|---|---|
| Splats (4:3 image) | 183,600 |
| Render | 55 fps, WebGL2 SwiftShader, 1440×900 headless |
| Depth model | 24.8M params, wasm q8 fallback path verified |
| Parallax | verified by pixel diff between two eye positions |

Verified with Playwright + headless Chromium (`--use-angle=swiftshader`). On a real GPU with
WebGPU the depth pass is considerably faster than the numbers above.

## The honest limitation

**A single photo contains no data about what is behind an object.** Nothing recovers that.
At depth discontinuities the geometry either stretches (rubber-sheet) or opens a hole.

Two mitigations are in, neither is a fix:
- **Edge cleanup** fades splats sitting on a steep depth gradient, so they stop smearing.
- **Backfill layer** puts a coarse, dimmed copy of the image behind everything, so the gaps
  reveal plausible background instead of black. It reads as shadow. It is not inpainting.

Move the *Edge cleanup* slider to trade one artifact for the other. A real fix needs a
generative inpainting pass on the occluded regions.

## Controls

| | |
|---|---|
| **Depth** | z range of the splat cloud. Rebuilds geometry, does not re-run the model |
| **Splat size** | below ~1.6 the grid becomes visible (screen-door); above ~2.5 it softens |
| **Edge cleanup** | 0 = stretch across depth cliffs, 1 = cut them away |
| **Motion** | eye travel per unit of head travel. 1.0 ≈ 13°, which is realistic |
| **Smoothing** | 1€ filter cutoff. High = calm but laggy |
| **Invert left/right** | flip if the parallax feels backwards for your camera |

Drag-and-drop, ⌘V paste, and ⌘O all load an image. Without a webcam the mouse drives the
eye instead, which is also the fastest way to check the effect is working.

## Notes

- Grid is capped at 480 splats on the long edge (~180k total). Raising `GRID_MAX` in
  `app.js` costs memory and sort time, not much frame time.
- `webgpuUsable()` requests a real adapter rather than checking `'gpu' in navigator` —
  the API object exists in environments that then fail at `requestAdapter()`, and a failed
  WebGPU session poisons onnxruntime's backend registration so the wasm retry fails too.
- The test scene is generated on a canvas, so it works with no network once the depth
  model is cached.

## Verifying it

```bash
npm i -D playwright && npx playwright install chromium
python3 -m http.server 8791 &
node test/verify.mjs                                      # local
node test/verify.mjs https://srkrz23.github.io/popout/    # deployed
```

The load-bearing assertion is that two different eye positions produce different pixels —
everything else can pass while the projection is silently dead. It writes `left.png` and
`right.png`; look at them rather than trusting the diff.

This harness caught both real bugs in the build: the WebGPU adapter check above, and a
visible splat grid caused by too tight a gaussian falloff.
