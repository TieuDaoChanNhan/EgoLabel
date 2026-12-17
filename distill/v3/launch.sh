#!/usr/bin/env bash
# distill-v3: start one job VM on GCP (run from the laptop, in the repo). The VM runs distill/v3/vm_job.sh
# at boot and shuts itself down when the job ends.
#   bash distill/v3/launch.sh <vm-name> <cpu|a100> <spot|ondemand> JOB=sft RUN=pilot-p1-s0 ARM=cleaned ...
#   bash distill/v3/launch.sh --status            # job VMs and their state
#   bash distill/v3/launch.sh --log <vm-name>     # last lines of the job log (from the VM)
# The committed HEAD is what runs: it is packed and put in the bucket as code/<sha>.tar.gz.
set -euo pipefail
PROJECT=YOUR_GCP_PROJECT
B=gs://YOUR_BUCKET/v3
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-central1-f"}
cd "$(git rev-parse --show-toplevel)"

if [ "${1:-}" = --status ]; then
    gcloud compute instances list --project $PROJECT --filter="labels.exp=distill-v3" \
        --format="table(name,zone.basename(),status,machineType.basename(),scheduling.provisioningModel,metadata.items.JOB)"
    exit 0
fi
if [ "${1:-}" = --log ]; then
    Z=$(gcloud compute instances list --project $PROJECT --filter="name=$2" --format="value(zone.basename())")
    gcloud compute ssh "$2" --project $PROJECT --zone "$Z" --command "sudo tail -n ${N:-30} /opt/v3/logs/job.log"
    exit 0
fi

NAME=$1; KIND=$2; MODEL=$3; shift 3
[ -z "$(git status --porcelain -- distill benchmark)" ] || { echo "commit distill/ and benchmark/ first"; exit 1; }
SHA=$(git rev-parse --short=12 HEAD)
if ! gcloud storage ls "$B/code/$SHA.tar.gz" >/dev/null 2>&1; then
    git archive --format=tar.gz -o "/tmp/$SHA.tar.gz" HEAD benchmark distill
    gcloud storage cp "/tmp/$SHA.tar.gz" "$B/code/$SHA.tar.gz" >/dev/null && rm "/tmp/$SHA.tar.gz"
fi
META="BUCKET=$B,CODE=$SHA.tar.gz"
for kv in "$@"; do META="$META,$kv"; done

case $KIND in
    a100) ARGS=(--machine-type a2-highgpu-1g --maintenance-policy TERMINATE --boot-disk-size 200GB
                --image-family "${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}" --image-project "${IMAGE_PROJECT:-deeplearning-platform-release}") ;;
    a100x4) ARGS=(--machine-type a2-highgpu-4g --maintenance-policy TERMINATE --boot-disk-size 200GB
                --image-family "${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}" --image-project "${IMAGE_PROJECT:-deeplearning-platform-release}") ;;
    a100x8) ARGS=(--machine-type a2-highgpu-8g --maintenance-policy TERMINATE --boot-disk-size 300GB
                --image-family "${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}" --image-project "${IMAGE_PROJECT:-deeplearning-platform-release}") ;;
    a100x2) ARGS=(--machine-type a2-highgpu-2g --maintenance-policy TERMINATE --boot-disk-size 200GB
                --image-family "${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}" --image-project "${IMAGE_PROJECT:-deeplearning-platform-release}") ;;
    cpu)  ARGS=(--machine-type e2-standard-8 --boot-disk-size 100GB --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud) ;;
    *) echo "kind: cpu, a100, a100x2, a100x4 or a100x8"; exit 1 ;;
esac
[ "$MODEL" = spot ] && ARGS+=(--provisioning-model SPOT --instance-termination-action STOP)

for Z in $ZONES; do
    if gcloud compute instances create "$NAME" --project $PROJECT --zone "$Z" "${ARGS[@]}" \
        --boot-disk-type pd-balanced --scopes cloud-platform --labels exp=distill-v3 \
        --metadata "$META" --metadata-from-file startup-script=distill/v3/vm_job.sh; then
        echo "LAUNCH|$NAME in $Z ($KIND, $MODEL): $*"; exit 0
    fi
    echo "LAUNCH|no capacity in $Z, trying the next zone"
done
echo "LAUNCH|failed in every zone"; exit 1
