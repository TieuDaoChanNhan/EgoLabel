#!/usr/bin/env bash
# fetch the two remaining zero-shot candidates here, to be moved to the 5090 later
L=$HOME/c0/dl_others.log
for spec in "gemma4-31b cyankiwi/gemma-4-31B-it-AWQ-4bit" "minicpm47-35b cyankiwi/MiniCPM-V-4.7-35B-A3B-AWQ-INT4"; do
  set -- $spec
  $HOME/bench2/.venv-vllm/bin/hf download $2 --local-dir $HOME/v3/models/$1 > $HOME/c0/dl_$1.log 2>&1 && echo "done $1" >> $L || echo "FAILED $1" >> $L
done
