#!/bin/bash
# One-off: install ffmpeg + hyperframes on a compute node's /tmp, scaffold a demo project, copy it home for reading.
set -uo pipefail
S=/tmp/llsite-$USER
export PATH=$S/nodeenv/bin:$PATH npm_config_cache=$S/npmcache PUPPETEER_CACHE_DIR=$S/puppeteer XDG_CACHE_HOME=$S/xdgcache HOME_CACHE_NOTE=1
mkdir -p $S/ff $S/hf
cd $S/ff
if [ ! -x $S/ff/bin/ffmpeg ]; then
  curl -sSL -o ff.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz && tar xf ff.tar.xz && mkdir -p bin && cp ffmpeg-*-static/ffmpeg ffmpeg-*-static/ffprobe bin/
fi
export PATH=$S/ff/bin:$PATH
node --version; ffmpeg -version | head -1; ffprobe -version | head -1
cd $S/hf
npx -y hyperframes@latest --version 2>&1 | tail -3
npx -y hyperframes@latest --help 2>&1 | head -60
[ -d demo ] || npx -y hyperframes@latest init demo --skip-skills --skill=hyperframes 2>&1 | tail -30
echo "--- tree"; find demo -path demo/node_modules -prune -o -type f -print | head -80
mkdir -p /u/samarth0710/loop-lens/video/_init_demo
rsync -a --exclude node_modules --exclude '*.mp4' --exclude '*.wav' --exclude '*.mp3' demo/ /u/samarth0710/loop-lens/video/_init_demo/
du -sh /u/samarth0710/loop-lens/video/_init_demo
echo SETUP_DONE
