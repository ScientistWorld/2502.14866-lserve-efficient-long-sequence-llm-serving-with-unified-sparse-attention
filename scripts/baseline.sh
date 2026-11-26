#!/bin/bash
# Register the baselines as policies the evaluator scores:
#   streaming_only  static sink + local window on every head (StreamingLLM-style)
#   quest_page64    Quest-style query-aware page selection at the 64-token page
#                   size, no streaming heads, selector every step
# The dense (full-attention) reference row is computed by the evaluator itself.

set -e

cd /home/user

mkdir -p checkpoints
cat > checkpoints/streaming_only.policy.json <<'JSON'
{
 "module": "baseline.streaming_policy",
 "class": "StreamingOnlyPolicy",
 "kwargs": {}
}
JSON
cat > checkpoints/quest_page64.policy.json <<'JSON'
{
 "module": "baseline.quest_policy",
 "class": "QuestPolicy",
 "kwargs": {}
}
JSON
echo "registered baselines"
