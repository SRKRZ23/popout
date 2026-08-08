// Headless verification for Popout.
//
//   npm i -D playwright && npx playwright install chromium
//   python3 -m http.server 8791 &
//   node test/verify.mjs                            # local
//   node test/verify.mjs https://srkrz23.github.io/popout/   # deployed
//
// Checks, in order of how easy each is to fake:
//   1. WebGL2 exists at all
//   2. the depth model loads and splats actually get built
//   3. moving the eye changes the rendered pixels   <- the one that matters
//   4. no uncaught errors, no failed requests
//
// Note: reading the framebuffer back with readPixels() from outside the rAF callback
// returns black, because the drawing buffer is cleared after compositing unless the
// context was created with preserveDrawingBuffer. Screenshots are the honest evidence.

import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

const URL = process.argv[2] || 'http://localhost:8791/index.html';
const OUT = process.env.OUT_DIR || './test/out';
mkdirSync(OUT, { recursive: true });

const errors = [];
const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('pageerror', e => errors.push('PAGEERROR: ' + e.message));
page.on('requestfailed', r => {
  if (!r.url().includes('favicon')) errors.push(`REQFAIL ${r.failure()?.errorText} ${r.url().slice(0, 100)}`);
});

console.log('→', URL);
await page.goto(URL, { waitUntil: 'load' });

const glOK = await page.evaluate(() => !!document.createElement('canvas').getContext('webgl2'));
console.log('webgl2      :', glOK ? 'ok' : 'MISSING');

await page.click('#bSample');
console.log('building     : depth model + splats (first run downloads the model)…');

let built = true;
try {
  await page.waitForFunction(() => /pts/.test(document.getElementById('tSplat')?.textContent || ''),
    null, { timeout: 300000, polling: 1000 });
} catch { built = false; }

const s = await page.evaluate(() => ({
  depth: document.getElementById('tDepth').textContent,
  splat: document.getElementById('tSplat').textContent,
  fps:   document.getElementById('tFps').textContent,
}));
console.log('depth model :', s.depth);
console.log('splats      :', s.splat);
console.log('render      :', s.fps);

if (!built) {
  console.log('\nFAIL — splats never built');
  console.log(errors.join('\n') || '(no page errors; check the console output above)');
  await page.screenshot({ path: `${OUT}/fail.png` });
  await browser.close();
  process.exit(1);
}

// The load-bearing check: two different eye positions must produce different pixels.
const box = await page.locator('#gl').boundingBox();
const shot = async (fx, name) => {
  await page.mouse.move(box.x + box.width * fx, box.y + box.height * 0.5);
  await page.waitForTimeout(1400);                       // let the 1€ filter settle
  return page.locator('#gl').screenshot({ path: `${OUT}/${name}.png` });
};
const differs = Buffer.compare(await shot(0.06, 'left'), await shot(0.94, 'right')) !== 0;
console.log('parallax    :', differs ? 'eye moves → image changes' : 'NO CHANGE — projection is not wired up');

console.log('errors      :', errors.length ? '\n  ' + errors.join('\n  ') : 'none');
console.log(`frames      : ${OUT}/left.png ${OUT}/right.png  ← look at these, do not just trust the diff`);

await browser.close();
process.exit(differs && !errors.length ? 0 : 1);
