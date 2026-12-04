#!/bin/sh
# Build the viewer, serve it and open it in the browser.
#   ./run.sh              build, serve on :8173, open the page
#   ./run.sh --no-build   serve what is already in web/pkg
#   PORT=9000 ./run.sh    another port
set -e
cd "$(dirname "$0")"
[ "$1" = "--no-build" ] || ./build.sh
exec python3 tools/dev_server.py --port "${PORT:-8173}" --open
