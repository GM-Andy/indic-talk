#!/bin/bash
# Read-only: print lines FROM..TO of one text file under /scratch, or grep it. Usage: show.sh FILE FROM TO | show.sh FILE grep PATTERN
f=$1
case $f in /scratch/*) ;; *) echo "not under /scratch"; exit 1 ;; esac
case $f in *..*) echo "no .."; exit 1 ;; esac
if [ "${2:-}" = grep ]; then grep -n -- "$3" "$f" | head -40 | cut -c1-300; else sed -n "${2:-1},${3:-60}p" "$f" | cut -c1-300; fi
