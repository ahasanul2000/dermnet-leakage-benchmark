#!/bin/bash
# usage: tools/watch.sh <kernel-name>... [--then-push <folder>]
# waits for each kernel to finish, downloads its output to results/<name>; after the first one
# finishes, pushes the optional follow-up kernel folder and then waits for it too.
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle; export PYTHONWARNINGS=ignore
names=(); then=""
while [ $# -gt 0 ]; do case "$1" in --then-push) then="$2"; shift 2;; *) names+=("$1"); shift;; esac; done
status() { $K kernels status ahasanulhaquedidar/dermhiera-$1 2>/dev/null | grep -o 'COMPLETE\|ERROR\|CANCEL\|RUNNING\|QUEUED'; }
fetch() { for i in 1 2 3 4; do $K kernels output ahasanulhaquedidar/dermhiera-$1 -p results/$1 >/dev/null 2>&1; ls results/$1/*.log >/dev/null 2>&1 && break; sleep 60; done
          echo "$(date +%H:%M) $1 downloaded: $(ls results/$1 | grep -c '^result_') results"; }
pending=("${names[@]}")
while [ ${#pending[@]} -gt 0 ]; do
  sleep 180; left=()
  for n in "${pending[@]}"; do
    s=$(status $n)
    case "$s" in COMPLETE|ERROR|CANCEL) echo "$(date +%H:%M) $n $s"; fetch $n
        if [ -n "$then" ]; then $K kernels push -p kaggle/$then 2>&1 | grep -i success; left+=("$then"); then=""; fi;;
      *) left+=("$n");; esac
  done
  pending=("${left[@]}")
done
