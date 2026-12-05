#!/bin/bash
# Detiene el banco de pruebas. Solo toca el proceso que escucha en su puerto:
# nunca mata procesos de otros prototipos.
set -uo pipefail

PUERTO="${BENCHMARK_PORT:-8509}"
PIDS="$(lsof -nP -iTCP:"$PUERTO" -sTCP:LISTEN -t 2>/dev/null || true)"

if [ -z "$PIDS" ]; then
  echo "No hay nada escuchando en el puerto $PUERTO."
  exit 0
fi

echo "Deteniendo pid(s): $PIDS"
kill $PIDS 2>/dev/null || true
sleep 2
RESTO="$(lsof -nP -iTCP:"$PUERTO" -sTCP:LISTEN -t 2>/dev/null || true)"
if [ -n "$RESTO" ]; then
  kill -9 $RESTO 2>/dev/null || true
fi
echo "Detenido."
