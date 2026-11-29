#!/usr/bin/env python3
# Stand-in for ExecuTorch llama_main: same flags, echoes prompt, then a tool call (round 1) or JSON answer.
import json
import re
import sys

p = [a for a in sys.argv if a.startswith("--prompt=")][0][9:]
if "ipython<|end_header_id|>" not in p and '"label":"blob"' in p:
    gen = '[lookup_sop(query="escalation"), get_similar_events(label="blob")]'
else:
    stop = '"stop_condition_met":true' in p
    sev = re.search(r'"severity":"(\w+)"', p).group(1)
    act = "STOP_LINE" if stop else {"critical": "SCRAP", "major": "REWORK", "minor": "CONTINUE"}[sev]
    gen = json.dumps({"action": act, "root_cause": "over-etching likely", "operator_check": "check etch line", "urgency": "high"})
print(p + gen + "<|eot_id|>")
print("PyTorchObserver " + json.dumps({"prompt_tokens": len(p)//4, "generated_tokens": 40, "model_load_start_ms": 0,
      "model_load_end_ms": 800, "inference_start_ms": 1000, "prompt_eval_end_ms": 1900, "first_token_ms": 1950, "inference_end_ms": 5000}))
