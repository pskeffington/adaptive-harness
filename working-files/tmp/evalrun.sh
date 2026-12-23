#!/bin/bash
cd /home/claude/frozen/adaptive-harness/bench
LOG=../evidence/frozen/evaluation-run.log
COMMAND="python3 qualification.py --phase evaluation --seeds 100 101 102 103 104 105 106 107 108 109 --out results/evaluation --time-limit ${1:-280}"
echo "## $(date -u +%FT%TZ) start: $COMMAND" >> $LOG
timeout 297 $COMMAND >> $LOG 2>&1
CODE=$?
echo "## $(date -u +%FT%TZ) exit code $CODE" >> $LOG
echo "exit $CODE; results $(ls results/evaluation | wc -l)/100"
