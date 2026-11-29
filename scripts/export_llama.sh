#!/usr/bin/env bash
# Export Llama 3.2 1B Instruct to an ExecuTorch .pte (XNNPACK, 8-bit dynamic act / 4-bit weights).
# usage: scripts/export_llama.sh GROUP_SIZE EMBED_QUANT(none|8,0|4,32) MAX_SEQ OUT.pte
# env:   ET_ROOT=path to an executorch checkout at the SAME tag as the runner (see ET_TAG in .github/workflows/android-runner.yml)
#        LLAMA_DIR=dir with consolidated.00.pth, params.json (Meta "original" checkpoint, licence required)
# Run on Linux/WSL/Colab (ExecuTorch export is not supported natively on Windows).
set -euo pipefail
GS=${1:-128}; EMB=${2:-4,32}; SEQ=${3:-1024}; OUT=$(realpath -m "${4:-llama3_2_1b.pte}")
: "${ET_ROOT:?set ET_ROOT}"; : "${LLAMA_DIR:?set LLAMA_DIR}"
[[ "$EMB" == "none" ]] && EMB_ARG=() || EMB_ARG=("quantization.embedding_quantize='$EMB'")   # Hydra needs the literal single quotes
mkdir -p "$(dirname "$OUT")"
cd "$ET_ROOT"
python -m extension.llm.export.export_llm \
  --config examples/models/llama/config/llama_xnnpack.yaml \
  +base.model_class=llama3_2 \
  +base.checkpoint="$LLAMA_DIR/consolidated.00.pth" \
  +base.params="$LLAMA_DIR/params.json" \
  quantization.group_size="$GS" "${EMB_ARG[@]}" \
  +export.max_seq_length="$SEQ" +export.max_context_length="$SEQ" \
  +export.output_dir="$(dirname "$OUT")" +export.output_name="$(basename "$OUT")"
# ExecuTorch writes to its own working dir regardless of output_dir in some versions: find it and move it.
if [[ ! -s "$OUT" ]]; then
  for c in "$ET_ROOT/$(basename "$OUT")" "$PWD/$(basename "$OUT")"; do
    [[ -s "$c" ]] && mv "$c" "$OUT" && break
  done
fi
[[ -s "$OUT" ]] || { echo "export produced no .pte"; exit 1; }
echo "exported $OUT ($(du -h "$OUT" | cut -f1))"
