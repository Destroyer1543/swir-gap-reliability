#!/bin/bash
# (Re)start the gpuq runner if it is not running (e.g. after the daily container restart).
# Interrupted jobs are requeued automatically and resume from runs/<name>/resume.pt.
cd /root/sate
if ! tmux has-session -t evq 2>/dev/null; then
  tmux new-session -d -s evq "cd /root/sate && python3 tools/gpuq.py runner 2>&1 | tee -a queue/runner.log"
  echo "gpuq runner started"
else
  echo "gpuq runner already running"
fi
