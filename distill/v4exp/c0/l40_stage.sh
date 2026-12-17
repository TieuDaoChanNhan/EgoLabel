#!/usr/bin/env bash
# L40 downloads the models; a _ready_<name> file tells the 5090 that one can be copied
M=$HOME/v3/models; L=$HOME/c0/dl_others.log
( $HOME/bench2/.venv-vllm/bin/hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir $M/Qwen3.5-9B > $HOME/c0/dl_9b.log 2>&1 && touch $M/_ready_9b || echo "FAILED 9b" >> $L ) &
for t in gemma4-31b minicpm47-35b; do
  until grep -qE "(done|FAILED) $t" $L 2>/dev/null; do sleep 60; done
  grep -q "done $t" $L && touch $M/_ready_$t
done
wait
