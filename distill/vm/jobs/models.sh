#!/usr/bin/env bash
# Download model weights at their pinned revisions into $HF_HOME. Usage:
#   bash distill/vm/jobs/models.sh students judge teachers
source "$(dirname "$0")/common.sh"
for group in "$@"; do
    case $group in
        students) pairs="$STUDENT_4B@$STUDENT_4B_REV $STUDENT_8B@$STUDENT_8B_REV" ;;
        judge)    pairs="$JUDGE@$JUDGE_REV" ;;
        teachers) pairs="$TEACHER_QWEN36@$TEACHER_QWEN36_REV" ;;
        *) echo "unknown group $group"; exit 1 ;;
    esac
    for p in $pairs; do
        repo=${p%@*}; rev=${p#*@}
        echo "MODELS|$repo@$rev"
        $HF download "$repo" --revision "$rev" >/dev/null
    done
done
echo "MODELS|done"
