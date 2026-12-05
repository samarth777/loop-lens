#!/bin/bash
# Run HyperFrames on a compute node against a node-local copy of video/project.
# usage: hf_run.sh check | snap "<t1,t2,...>" | render
set -uo pipefail
MODE=${1:-check}; AT=${2:-}
S=/tmp/llsite-$USER; mkdir -p $S
[ -x $S/nodeenv/bin/node ] || { ~/.local/bin/uv venv -q --python 3.12 $S/nodeenv && VIRTUAL_ENV=$S/nodeenv ~/.local/bin/uv pip install -q "nodejs-wheel==22.*"; }
if [ ! -x $S/ff/bin/ffmpeg ]; then
  mkdir -p $S/ff && cd $S/ff && curl -sSL -o ff.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
    && tar xf ff.tar.xz && mkdir -p bin && cp ffmpeg-*-static/ffmpeg ffmpeg-*-static/ffprobe bin/
fi
export PATH=$S/ff/bin:$S/nodeenv/bin:$PATH npm_config_cache=$S/npmcache PUPPETEER_CACHE_DIR=$S/puppeteer XDG_CACHE_HOME=$S/xdgcache
HF="npx --yes hyperframes@0.10.15"
SRC=/u/samarth0710/loop-lens/video/project; W=$S/hf/loop-video; OUT=/u/samarth0710/loop-lens/video
mkdir -p $W && rsync -a --delete --exclude renders --exclude .hyperframes $SRC/ $W/
cd $W
echo "host $(hostname) node $(node --version)"
case $MODE in
  check)
    $HF lint 2>&1 | tail -40
    $HF check --samples 18 --no-cache 2>&1 | tail -80 ;;
  snap)
    rm -rf $W/snaps; $HF snapshot --at "$AT" --no-end -o $W/snaps 2>&1 | tail -15
    mkdir -p $OUT/snaps && rm -f $OUT/snaps/*.png $OUT/snaps/*.jpg; cp $W/snaps/* $OUT/snaps/ 2>/dev/null; ls $OUT/snaps ;;
  og)
    # social card: 1200x630 single frame from video/og -> article/app/public/og-card.jpg
    O=$S/hf/og; mkdir -p $O && rsync -a --delete --exclude .hyperframes --exclude snaps /u/samarth0710/loop-lens/video/og/ $O/ && cd $O
    $HF lint 2>&1 | grep -E "error|✗" | head -10
    rm -rf snaps; $HF snapshot --at 0.5 --no-end -o snaps 2>&1 | tail -4
    P=$(ls snaps/*.png | head -1); ffprobe -v error -show_entries stream=width,height -of compact "$P"
    ffmpeg -v error -y -i "$P" -q:v 2 -pix_fmt yuvj444p og-card.jpg
    cp og-card.jpg /u/samarth0710/loop-lens/article/app/public/og-card.jpg; cp "$P" /u/samarth0710/loop-lens/video/og-preview.png
    ls -la og-card.jpg ;;
  render)
    $HF render -o $W/loop-lens-explainer.mp4 -q delivery -f 30 -w 2 2>&1 | tail -25
    cp $W/loop-lens-explainer.mp4 $OUT/ && ffprobe -v error -show_entries format=duration,size:stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames -of compact $OUT/loop-lens-explainer.mp4 ;;
esac
echo HF_DONE
