#!/usr/bin/env python3
# Stand-in for native/llm_server.cpp: same protocol. The behaviour is chosen by words in the prompt.
import json
import sys
import time

i, o = sys.stdin.buffer, sys.stdout.buffer
o.write(b"READY\n")
o.flush()
cached, calls = None, 0
while line := i.readline():
    _, max_new, np, ns = line.split()
    prefix, suffix = i.read(int(np)), i.read(int(ns)).decode()
    calls += 1
    if "CRASH" in suffix:
        sys.exit(3)
    if "HANG" in suffix:
        time.sleep(30)
    if "scrap this part" in suffix:
        text = "This part is scrapped because a critical defect was found and cannot be repaired. Check the etching line first."
    elif "stop the line" in suffix:
        text = "We must stop the line because the same defect keeps coming back 97 times. Check the etch line."  # invented number
    else:
        text = f"call {calls} é"
    if "scrapped" in text:
        text = text.replace(" and cannot be repaired", "")
    body = (text + "<|eot_id|>").encode()
    st = {"prompt_tokens": len(suffix) // 4, "generated_tokens": 20, "model_load_start_ms": 0, "model_load_end_ms": 0,
          "inference_start_ms": 100, "prompt_eval_end_ms": 1100, "first_token_ms": 1100, "inference_end_ms": 3000,
          "prefix_cached": prefix == cached, "prefix_tokens": len(prefix) // 4}
    cached = prefix
    o.write(b"OK %d %s\n" % (len(body), json.dumps(st).encode()) + body)
    o.flush()
