// Screenshot a page and dump computed colors/fonts of key elements (light + dark). usage: node inspect-home.mjs <url> <outdir>
import { mkdir } from 'fs/promises';
import { chromium } from 'playwright';
const URL = process.argv[2], OUT = process.argv[3];
await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
for (const theme of ['light', 'dark']) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  await page.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  await page.goto(URL, { waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${OUT}/home-${theme}.png` });
  await page.screenshot({ path: `${OUT}/home-${theme}-full.png`, fullPage: true });
  const info = await page.evaluate(() => {
    const pick = (sel) => { const el = document.querySelector(sel); if (!el) return null; const cs = getComputedStyle(el);
      return { sel, bg: cs.backgroundColor, bgImage: cs.backgroundImage.slice(0, 200), color: cs.color, font: cs.fontFamily, size: cs.fontSize, weight: cs.fontWeight }; };
    const root = getComputedStyle(document.documentElement);
    const vars = {}; for (const v of ['--global-bg-color', '--global-text-color', '--global-text-color-light', '--global-theme-color', '--global-hover-color', '--global-divider-color', '--global-card-bg-color', '--global-code-bg-color', '--global-footer-bg-color', '--global-highlight-color']) vars[v] = root.getPropertyValue(v).trim();
    return { theme: document.documentElement.getAttribute('data-theme'), vars,
      els: ['html', 'body', 'nav', '.navbar', 'header', 'main', '.post-title', 'h1', 'h2', 'p', 'a', '.navbar-brand', 'footer', '.card', 'article'].map(pick).filter(Boolean),
      fontsLoaded: Array.from(document.fonts).map((f) => `${f.family} ${f.weight} ${f.status}`).slice(0, 20),
      stylesheets: Array.from(document.styleSheets).map((s) => s.href).filter(Boolean) };
  });
  console.log(JSON.stringify(info, null, 1));
  await page.close();
}
await browser.close();
