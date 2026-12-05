#!/bin/bash
# Arranca el banco de pruebas en la Mac, en el puerto 8509.
# No forma parte de prototipos.sh: es un servicio de diagnóstico que se levanta
# a mano, cuando se quiere medir, y se baja al terminar.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUERTO="${BENCHMARK_PORT:-8509}"
LOGDIR="$HOME/Library/Logs/Prototipos"
LOG="$LOGDIR/Benchmark.log"

mkdir -p "$LOGDIR"

if lsof -nP -iTCP:"$PUERTO" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "El puerto $PUERTO ya está ocupado:"
  lsof -nP -iTCP:"$PUERTO" -sTCP:LISTEN
  exit 1
fi

cd "$DIR"
nohup venv/bin/python -m streamlit run Benchmark.py \
  --server.port "$PUERTO" --server.address 0.0.0.0 \
  >> "$LOG" 2>&1 &

echo "Banco de pruebas arrancando (pid $!) · log: $LOG"

for _ in $(seq 1 45); do
  if curl -s -o /dev/null "http://127.0.0.1:$PUERTO/_stcore/health"; then
    echo "Listo: http://llm.tecsinfo.com:$PUERTO  ·  http://192.168.10.7:$PUERTO"
    exit 0
  fi
  sleep 1
done

echo "No respondió en 45 s. Revisa $LOG"
exit 1
