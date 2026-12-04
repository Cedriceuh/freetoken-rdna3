#!/usr/bin/env bash
# What a running server holds in RAM, counted on the server alone: its container's memory group, not the machine's
# totals, so a browser or another program open beside it changes nothing. Changes nothing itself.
#
#   rdna3/tools/ram-locked.sh [CONTAINER] [--samples N] [--every SECONDS]
#
# CONTAINER defaults to freetoken-rdna3 (serve.sh's --name). One line a sample:
#   locked   the container's pages that cannot be swapped (memory.stat: unevictable); the figure the docs give as
#            "RAM locked", in GiB with one decimal
#   anon+shm its anonymous and shared memory, locked or not
#   cache    its page cache (file pages that are not shared memory): the kernel takes it back when RAM is short
#   system   the kernel's Mlocked count for the whole machine, for comparison
# The docs quote "locked" taken once /health answers ok and before the first request, rounded to a whole GiB, and a
# figure is replaced only when a new one differs from it by more than 1 GiB (docs/rdna3/testing.md).
set -euo pipefail
name=freetoken-rdna3 samples=1 every=5
while [ $# -gt 0 ]; do
  case "$1" in
    --samples) samples="$2"; shift 2 ;;
    --every) every="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    *) name="$1"; shift ;;
  esac
done
pid="$(docker inspect -f '{{.State.Pid}}' "$name" 2>/dev/null || true)"
[ -n "$pid" ] && [ "$pid" != 0 ] || { echo "no running container named $name (docker ps)" >&2; exit 1; }
cg="/sys/fs/cgroup$(awk -F: '$1 == 0 { print $3 }' "/proc/$pid/cgroup")"
[ -r "$cg/memory.stat" ] || { echo "cannot read $cg/memory.stat (cgroup v2 expected)" >&2; exit 1; }
printf '%-8s %10s %10s %10s %10s\n' time locked anon+shm cache system
for ((i = 0; i < samples; i++)); do
  [ "$i" = 0 ] || sleep "$every"
  LC_ALL=C awk -v t="$(date +%H:%M:%S)" -v sys="$(awk '/^Mlocked/ { print $2 }' /proc/meminfo)" '
    { v[$1] = $2 }
    END { g = 1073741824
          printf "%-8s %8.1f G %8.1f G %8.1f G %8.1f G\n", t, v["unevictable"] / g, (v["anon"] + v["shmem"]) / g,
                 (v["file"] - v["shmem"]) / g, sys / 1048576 }' "$cg/memory.stat"
done
