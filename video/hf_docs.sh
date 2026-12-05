#!/bin/bash
# Dump HyperFrames offline docs + command help to ~/loop-lens/video/_docs for reading.
set -uo pipefail
S=/tmp/llsite-$USER
export PATH=$S/ff/bin:$S/nodeenv/bin:$PATH npm_config_cache=$S/npmcache PUPPETEER_CACHE_DIR=$S/puppeteer XDG_CACHE_HOME=$S/xdgcache
D=/u/samarth0710/loop-lens/video/_docs; mkdir -p $D
cd $S/hf/demo
for t in data-attributes gsap compositions rendering examples troubleshooting; do npx --yes hyperframes@0.10.15 docs $t > $D/docs-$t.txt 2>&1; done
for c in render snapshot check lint; do npx --yes hyperframes@0.10.15 $c --help > $D/help-$c.txt 2>&1; done
wc -l $D/*.txt
echo DOCS_DONE
