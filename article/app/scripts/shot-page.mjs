// Serve dist/ under /loop-lens/ and take full-page screenshots (light/dark, desktop/mobile).
// usage: node scripts/shot-page.mjs <dist> <outdir>
import { createServer } from 'http';
import { readFile, mkdir } from 'fs/promises';
import { join, extname } from 'path';
import { chromium } from 'playwright';

const DIST = process.argv[2], OUT = process.argv[3];
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (!p.startsWith('/loop-lens')) { res.writeHead(404); return res.end(); }
  p = p.slice('/loop-lens'.length) || '/'; if (p.endsWith('/')) p += 'index.html';
  try { const b = await readFile(join(DIST, p)); res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' }); res.end(b); }
  catch { res.writeHead(404); res.end(); }
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const port = server.address().port;
const BASE = DIST.startsWith('http') ? DIST : `http://127.0.0.1:${port}/loop-lens/`;
await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
const errors = [];
for (const [name, w, theme] of [['desktop-light', 1280, 'light'], ['desktop-dark', 1280, 'dark'], ['tablet-light', 768, 'light'], ['mobile-light', 390, 'light']]) {
  const page = await browser.newPage({ viewport: { width: w, height: 900 }, deviceScaleFactor: 1 });
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`${name}: ${m.text()}`); });
  page.on('pageerror', (e) => errors.push(`${name}: ${e.message}`));
  page.on('requestfailed', (r) => { if (!/jsdelivr|fonts/.test(r.url())) errors.push(`${name}: failed ${r.url()}`); });
  await page.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  await page.goto(BASE, { waitUntil: 'networkidle' });
  const H = await page.evaluate(() => document.body.scrollHeight);
  for (let y = 0; y < H; y += 700) { await page.evaluate((yy) => window.scrollTo(0, yy), y); await page.waitForTimeout(150); }
  await page.evaluate(() => window.scrollTo(0, 0)); await page.waitForTimeout(800);
  const st = await page.evaluate(() => Array.from(document.querySelectorAll('[data-embed-status]')).map((e) => `${e.className.split(' ')[0]}:${e.dataset.embedStatus}`));
  console.log(name, 'embeds', st.join(' '));
  const ovf = await page.evaluate(() => { const out = [], de = document.documentElement;
    if (de.scrollWidth > window.innerWidth + 1) { out.push(`PAGE ${de.scrollWidth}>${window.innerWidth}`);
      // deepest elements that stick out past the viewport
      const bad = Array.from(document.querySelectorAll('body *')).filter((el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.right > window.innerWidth + 0.5; });
      bad.filter((el) => !bad.some((o) => o !== el && el.contains(o))).slice(0, 8).forEach((el) => { const r = el.getBoundingClientRect();
        out.push(`  >${el.tagName.toLowerCase()}.${String(el.className.baseVal ?? el.className).split(' ')[0]} right=${r.right.toFixed(1)} w=${r.width.toFixed(0)} in ${el.parentElement && el.parentElement.className}`); }); }
    document.querySelectorAll('body *').forEach((el) => { const cs = getComputedStyle(el); if (!/(auto|scroll)/.test(cs.overflowX)) return;
      if (el.scrollWidth > el.clientWidth + 1 && el.clientWidth > 0) out.push(`${el.tagName.toLowerCase()}.${String(el.className).split(' ')[0]} ${el.scrollWidth}>${el.clientWidth}`); });
    return out; });
  console.log(name, 'HSCROLL', ovf.length ? ovf.slice(0, 12).join(' | ') : 'none');
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: true });
  if (name === 'desktop-light') {
    await page.screenshot({ path: `${OUT}/hero.png` });
    const figs = await page.$$('figure.html-embed');
    for (let i = 0; i < figs.length; i++) { await figs[i].scrollIntoViewIfNeeded(); await page.waitForTimeout(250); await figs[i].screenshot({ path: `${OUT}/fig-${String(i).padStart(2, '0')}.png` }); }
  }
  const tabs = await page.$$('main table');
  if (name !== 'desktop-dark') for (let i = 0; i < Math.min(tabs.length, 4); i++) { await tabs[i].scrollIntoViewIfNeeded(); await tabs[i].screenshot({ path: `${OUT}/${name}-table-${i}.png` }).catch(() => {}); }
  if (name === 'mobile-light') { const figs = await page.$$('figure.html-embed'); for (const i of [0, 1, 13]) if (figs[i]) { await figs[i].scrollIntoViewIfNeeded(); await page.waitForTimeout(250); await figs[i].screenshot({ path: `${OUT}/mobile-fig-${String(i).padStart(2, '0')}.png` }); } }
  await page.close();
}
console.log('ERRORS', errors.length); errors.slice(0, 30).forEach((e) => console.log(' ', e));
await browser.close(); server.close();
