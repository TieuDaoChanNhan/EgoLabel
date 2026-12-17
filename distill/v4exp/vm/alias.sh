#!/usr/bin/env bash
# the SFT runs on 8k rows end at <500 steps after dropping rows without frames: expose the final adapter as adapter_step500
while true; do
  for d in ~/v4/runs/b-rw-sft ~/v4/runs/b-ctrl-sft ~/v4/runs/b2-sft ~/v4/runs/a2b-sft; do
    [ -e $d/adapter_step500 ] && continue
    f=$(ls -d $d/adapter_step4[89]? 2>/dev/null | sed 's/.*_step//' | sort -n | tail -1)
    [ -n "$f" ] && [ -f $d/adapter_step$f/adapter_config.json ] && ln -s $d/adapter_step$f $d/adapter_step500
  done
  sleep 30
done
