#!/bin/sh
# Run a command inside the shlaq image, with ~/shlaq-data as the working directory. Works from any shell.
#   ./run.sh <command>                       CPU only
#   GPU=2 ./run.sh <command>                 on card 2
#   GPU=2 DETACH=shlaq-run-a ./run.sh <command>  detached, as container "shlaq-run-a"
set -eu
mode=--rm
[ -n "${DETACH:-}" ] && mode="-d --name $DETACH"
# $mode is two words on purpose
exec docker run $mode ${GPU:+--gpus "device=$GPU"} --user "$(id -u):$(id -g)" --cpus 16 --memory 64g \
    -v "$HOME/shlaq-data:/work" -w /work shlaq "$@"
