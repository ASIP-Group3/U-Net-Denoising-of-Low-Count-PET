#!/bin/bash

if [[ $# -ne 1 || -z "$1" ]]; then
	echo "Usage: $0 <run-name>" >&2
	exit 1
fi

# =========
# SETTINGS
# =========

# options
JOB_NAME="ASIP3 - Training"
LOGS_DIR="out/hpc"
NOTIFY=true

export RUN_NAME="$1"

# resources
CLUSTER="joltik"
WALLTIME="01:00:00"
RESOURCES="nodes=1:ppn=8:gpus=1"
MEMORY="32G"

# =================
# PROCESS SETTINGS
# =================

QSUB_FLAGS=()

if [[ "$NOTIFY" == true ]]; then
	QSUB_FLAGS+=(-m ea)
fi

# ===========
# LAUNCH JOB
# ===========

module swap cluster/$CLUSTER
mkdir -p "$LOGS_DIR"

qsub \
	"${QSUB_FLAGS[@]}" \
	-N "$JOB_NAME" \
	-o "$LOGS_DIR/\$PBS_JOBID.log" -j oe \
	-l walltime="$WALLTIME" \
	-l "$RESOURCES" \
	-l mem="$MEMORY" \
	hpc/train.pbs
