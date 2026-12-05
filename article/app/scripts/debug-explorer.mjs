import { createServer } from 'http';
import { readFile } from 'fs/promises';
import { join, extname } from 'path';
import { chromium } from 'playwright';
const DIST = process.argv[2];
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml' };
const server = createServer(async (req, res) => { let p = decodeURIComponent(req.url.split('?')[0]).slice('/loop-lens'.length) || '/'; if (p.endsWith('/')) p += 'index.html';
  try { const b = await readFile(join(DIST, p)); res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' }); res.end(b); } catch { res.writeHead(404); res.end(); } });
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const browser = await chromium.launch(); const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
await page.goto(`http://127.0.0.1:${server.address().port}/loop-lens/`, { waitUntil: 'networkidle' });
await page.locator('.d3-explorer').scrollIntoViewIfNeeded(); await page.waitForTimeout(1500);
console.log(JSON.stringify(await page.evaluate(() => {
  const st = document.querySelector('.d3-explorer .stage');
  return Array.from(st.children).map((c) => { const cs = getComputedStyle(c); const r = c.getBoundingClientRect();
    return { tag: c.tagName, cls: c.className && c.className.baseVal !== undefined ? c.className.baseVal : c.className, pos: cs.position, disp: cs.display, w: r.width, h: r.height, op: cs.opacity, vis: cs.visibility, blend: cs.mixBlendMode, z: cs.zIndex, cw: c.width, ch: c.height, kids: c.childElementCount }; });
}), null, 1));
await browser.close(); server.close();
