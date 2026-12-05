#!/bin/bash
# Build the Astro article in node-local /tmp. usage: bsub ... ./jobs_site.sh [build|check <embed.html>|checkall]
set -uo pipefail
S=/tmp/llsite-$USER; mkdir -p $S; export PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 UV_CACHE_DIR=/tmp/uvcache-$(id -u) npm_config_cache=$S/npmcache PLAYWRIGHT_BROWSERS_PATH=$S/pw
[ -x $S/nodeenv/bin/node ] || { ~/.local/bin/uv venv -q --python 3.12 $S/nodeenv && VIRTUAL_ENV=$S/nodeenv ~/.local/bin/uv pip install -q "nodejs-wheel==22.*"; }
export PATH=$S/nodeenv/bin:$PATH; node --version; npm --version
rsync -a --delete --exclude node_modules --exclude dist $HOME/loop-lens/article/app/ $S/app/
cd $S/app; [ -d node_modules/astro ] && cmp -s package-lock.json .lock.installed || { npm ci --no-audit --no-fund --loglevel=error && cp package-lock.json .lock.installed; }
case "${1:-build}" in
  build) npm run build 2>&1 | tail -40; rm -rf $HOME/loop-lens/article/dist && cp -r dist $HOME/loop-lens/article/dist && echo BUILD_COPIED ;;
  check) ls $S/pw/chromium* >/dev/null 2>&1 || npx playwright install chromium 2>&1 | tail -5; shift; npm run check:embed -- "$@" 2>&1 | tail -40; rm -rf $HOME/loop-lens/article/embed-check; cp -r .embed-check $HOME/loop-lens/article/embed-check 2>/dev/null ;;
  shot) ls $S/pw/chromium* >/dev/null 2>&1 || npx playwright install chromium 2>&1 | tail -2
        npm run build 2>&1 | grep -E "rror|Complete" | head
        node scripts/shot-page.mjs $S/app/dist $S/shots 2>&1 | tail -40
        rm -rf /u/samarth0710/loop-lens/article/dist /u/samarth0710/loop-lens/article/shots
        cp -r dist /u/samarth0710/loop-lens/article/dist; cp -r $S/shots /u/samarth0710/loop-lens/article/shots; echo SHOT_DONE ;;
  dbg) npm run build >/dev/null 2>&1; node scripts/debug-explorer.mjs $S/app/dist 2>&1 | tail -60 ;;
  live) ls $S/pw/chromium* >/dev/null 2>&1 || npx playwright install chromium 2>&1 | tail -1; node scripts/shot-page.mjs https://samarth777.github.io/loop-lens/ /tmp/llsite-samarth0710/liveshots 2>&1 | tail -20; mkdir -p /u/samarth0710/loop-lens/article/liveshots; cp /tmp/llsite-samarth0710/liveshots/fig-04.png /tmp/llsite-samarth0710/liveshots/hero.png /u/samarth0710/loop-lens/article/liveshots/ ;;
  home) ls $S/pw/chromium* >/dev/null 2>&1 || npx playwright install chromium 2>&1 | tail -1
        node scripts/inspect-home.mjs "${2:-https://samarth777.github.io/}" $S/home 2>&1 | tail -150
        mkdir -p /u/samarth0710/loop-lens/article/home; cp $S/home/*.png /u/samarth0710/loop-lens/article/home/ ;;
esac
