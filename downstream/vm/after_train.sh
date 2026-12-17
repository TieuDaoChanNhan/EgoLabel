#!/usr/bin/env bash
# Run on a machine that can reach both VMs: when a VM-1 run has finished, copy its final checkpoint VM-1 -> L40 and start the L40 eval.
#   TRAIN_HOST=user@train-vm EVAL_HOST=user@test-vm KEY=~/.ssh/key [PORT=22] bash after_train.sh <run_name> <step>
RUN=$1; STEP=$2
K="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -p ${PORT:-22} -i ${KEY:?set KEY}"
V1=${TRAIN_HOST:?set TRAIN_HOST (user@host of the training VM)}; L4=${EVAL_HOST:?set EVAL_HOST (user@host of the test VM)}
until $K $V1 "test -e ~/downstream/runs/$RUN/train.done"; do sleep 120; done
echo "AFTER|$RUN train.done $(date)"
DIR=$($K $V1 "ls -d ~/downstream/runs/$RUN/outputs/*--${STEP}_chkpt" | xargs -n1 basename)
[ -n "$DIR" ] || { echo "AFTER|no ${STEP} checkpoint"; exit 1; }
eval $(ssh-agent -s) >/dev/null; ssh-add -q "$KEY"
ssh -A -n -o BatchMode=yes -p ${PORT:-22} $V1 "tar -C ~/downstream/runs/$RUN/outputs -cf - '$DIR' | ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p ${PORT:-22} $L4 'mkdir -p ~/downstream/ckpts/$RUN && tar -C ~/downstream/ckpts/$RUN -xf -'"
ssh-agent -k >/dev/null
A=$($K $V1 "cd ~/downstream/runs/$RUN/outputs/'$DIR' && find . -type f -printf '%s %p\n' | sort -k2 | md5sum")
B=$($K $L4 "cd ~/downstream/ckpts/$RUN/'$DIR' && find . -type f -printf '%s %p\n' | sort -k2 | md5sum")
[ "$A" = "$B" ] || { echo "AFTER|copy check failed"; exit 1; }
echo "AFTER|copied $DIR"
$K $L4 "(setsid nohup bash ~/downstream/repo/downstream/vm/eval_policy.sh $RUN ~/downstream/ckpts/$RUN/'$DIR' > ~/downstream/runs/eval_$RUN.log 2>&1 < /dev/null &)"
echo "AFTER|eval started on L40"
