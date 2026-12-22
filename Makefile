.PHONY: install test lint demo bench-deeppcb validate eval-advisor tune-mock
PCB ?= data/DeepPCB/PCBData

install:      ; pip install -e .[dev]
test:         ; pytest -q
lint:         ; ruff check .
demo:         ; nirikshak demo --n 150 --serve 8000
bench-deeppcb:
	nirikshak bench deeppcb --root $(PCB) --train --report docs/bench_deeppcb.json
validate:     ; nirikshak validate --root $(PCB) --report docs/validation.json --markdown docs/VALIDATION.md
eval-advisor: ; nirikshak --config configs/default.toml eval-advisor --report docs/advisor_eval.json
tune-mock:    ; nirikshak tune-llm --mock
