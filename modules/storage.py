"""Histórico de pruebas en SQLite (requisito 6).

Cuatro tablas, de lo general a lo particular:

    runs        una fila por prueba, con los agregados de portada
    run_models  una fila por modelo dentro de la prueba
    requests    una fila por petición individual
    samples     serie temporal de RAM/CPU y tokens/s

La base vive en `data/benchmark.db` y se crea sola. No usa dependencias fuera
de la biblioteca estándar.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ensure_data_dir

_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid             TEXT UNIQUE,
    label               TEXT,
    notes               TEXT DEFAULT '',
    started_at          TEXT,
    finished_at         TEXT,
    status              TEXT,
    base_url            TEXT,
    monitor_mode        TEXT,
    n_models            INTEGER,
    concurrency         INTEGER,
    total_requests      INTEGER,
    ok_requests         INTEGER,
    failed_requests     INTEGER,
    max_tokens          INTEGER,
    temperature         REAL,
    prompt_name         TEXT,
    prompt_chars        INTEGER,
    models_json         TEXT,
    wall_seconds        REAL,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    agg_tps             REAL,
    sum_session_tps     REAL,
    mean_gen_tps        REAL,
    mean_ttft           REAL,
    p95_ttft            REAL,
    mean_prompt_tps     REAL,
    ram_total_gb        REAL,
    ram_peak_gb         REAL,
    ram_baseline_gb     REAL,
    cpu_peak            REAL,
    -- Añadidos en la v2: usuarios simultáneos, variación de prompts y la
    -- fase de relectura que aísla el prompt processing.
    users               INTEGER,
    tps_per_user        REAL,
    prompt_variation    TEXT,
    reread_enabled      INTEGER,
    reread_wall_seconds REAL,
    reread_requests     INTEGER,
    reread_ok           INTEGER,
    reread_prompt_tokens      INTEGER,
    reread_completion_tokens  INTEGER,
    prefill_tps         REAL,
    mean_prefill_tps    REAL,
    reread_mean_ttft    REAL,
    -- Añadidos en la v3: desglose de tokens de razonamiento. Informativo:
    -- `reasoning_tokens` ya está incluido dentro de `completion_tokens`.
    reasoning_tokens          INTEGER,
    answer_tokens             INTEGER,
    reasoning_share           REAL,
    reasoning_tps             REAL,
    reasoning_estimated       INTEGER,
    reread_reasoning_tokens   INTEGER,
    -- Añadidos en la v4: consumo eléctrico y temperatura (macmon).
    power_source        TEXT,
    power_avg_w         REAL,
    power_peak_w        REAL,
    power_gpu_avg_w     REAL,
    energy_j            REAL,
    mj_per_token        REAL,
    cpu_temp_avg_c      REAL,
    cpu_temp_peak_c     REAL,
    gpu_temp_avg_c      REAL,
    gpu_temp_peak_c     REAL,
    fan_peak_rpm        REAL,
    -- Añadidos en la v5: en qué máquina se midió. Sin esto, comparar en el
    -- histórico una corrida de la Mac con una de Windows no significa nada.
    objetivo            TEXT,
    maquina             TEXT,
    -- Añadidos en la v6: GPU dedicada. En la Mac se quedan en NULL, porque la
    -- memoria es unificada y no hay VRAM separada que medir.
    vram_total_gb       REAL,
    vram_peak_gb        REAL,
    gpu_usage_avg_pct   REAL,
    gpu_usage_peak_pct  REAL,
    -- Añadidos en la v7: prueba escalonada. Cada nivel es una corrida y todas
    -- las de una misma serie comparten `serie_uid`; el nivel es `concurrency`.
    serie_uid           TEXT,
    escalon_s           REAL,
    pico_activas        INTEGER
);

CREATE TABLE IF NOT EXISTS run_models (
    run_id              INTEGER,
    model               TEXT,
    requests            INTEGER,
    ok                  INTEGER,
    errores             INTEGER,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    agg_tps             REAL,
    sum_session_tps     REAL,
    mean_gen_tps        REAL,
    mean_ttft           REAL,
    mean_prompt_tps     REAL,
    warmup_seconds      REAL,
    tps_per_user        REAL,
    reread_ok           INTEGER,
    reread_prompt_tokens INTEGER,
    prefill_tps         REAL,
    mean_prefill_tps    REAL,
    reasoning_tokens        INTEGER,
    answer_tokens           INTEGER,
    reasoning_share         REAL,
    reasoning_tps           REAL,
    mean_reasoning_tokens   REAL,
    reread_reasoning_tokens INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS requests (
    run_id              INTEGER,
    model               TEXT,
    idx                 INTEGER,
    phase               TEXT,
    ok                  INTEGER,
    error               TEXT,
    ttft                REAL,
    gen_seconds         REAL,
    total_seconds       REAL,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    reasoning_tokens    INTEGER,
    answer_tokens       INTEGER,
    reasoning_share     REAL,
    gen_tps             REAL,
    prompt_tps          REAL,
    finish_reason       TEXT,
    tokens_estimated    INTEGER,
    reasoning_estimated INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS samples (
    run_id              INTEGER,
    t                   REAL,
    ram_used_gb         REAL,
    ram_percent         REAL,
    swap_used_gb        REAL,
    cpu_percent         REAL,
    load1               REAL,
    engine_rss_gb       REAL,
    tps_total           REAL,
    tps_json            TEXT,
    active              INTEGER,
    phase               TEXT,
    power_cpu_w         REAL,
    power_gpu_w         REAL,
    power_ane_w         REAL,
    power_total_w       REAL,
    cpu_temp_c          REAL,
    gpu_temp_c          REAL,
    fan_rpm             REAL,
    input_tps_total     REAL,
    input_tps_json      TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_requests_run ON requests(run_id);
CREATE INDEX IF NOT EXISTS idx_samples_run  ON samples(run_id);
CREATE INDEX IF NOT EXISTS idx_models_run   ON run_models(run_id);
"""


def db_path() -> Path:
    return ensure_data_dir() / "benchmark.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path(), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# Columnas añadidas después de la primera versión. SQLite no tiene
# `ADD COLUMN IF NOT EXISTS`, así que se comprueba contra `PRAGMA table_info`
# para que una base antigua siga abriéndose tras una actualización.
MIGRACIONES: list[tuple[str, str, str]] = [
    ("samples", "load1", "REAL"),
    # --- v2 ---
    ("runs", "users", "INTEGER"),
    ("runs", "tps_per_user", "REAL"),
    ("runs", "prompt_variation", "TEXT"),
    ("runs", "reread_enabled", "INTEGER"),
    ("runs", "reread_wall_seconds", "REAL"),
    ("runs", "reread_requests", "INTEGER"),
    ("runs", "reread_ok", "INTEGER"),
    ("runs", "reread_prompt_tokens", "INTEGER"),
    ("runs", "reread_completion_tokens", "INTEGER"),
    ("runs", "prefill_tps", "REAL"),
    ("runs", "mean_prefill_tps", "REAL"),
    ("runs", "reread_mean_ttft", "REAL"),
    ("run_models", "tps_per_user", "REAL"),
    ("run_models", "reread_ok", "INTEGER"),
    ("run_models", "reread_prompt_tokens", "INTEGER"),
    ("run_models", "prefill_tps", "REAL"),
    ("run_models", "mean_prefill_tps", "REAL"),
    ("requests", "phase", "TEXT"),
    ("samples", "phase", "TEXT"),
    # --- v3 · desglose de razonamiento ---
    ("runs", "reasoning_tokens", "INTEGER"),
    ("runs", "answer_tokens", "INTEGER"),
    ("runs", "reasoning_share", "REAL"),
    ("runs", "reasoning_tps", "REAL"),
    ("runs", "reasoning_estimated", "INTEGER"),
    ("runs", "reread_reasoning_tokens", "INTEGER"),
    ("run_models", "reasoning_tokens", "INTEGER"),
    ("run_models", "answer_tokens", "INTEGER"),
    ("run_models", "reasoning_share", "REAL"),
    ("run_models", "reasoning_tps", "REAL"),
    ("run_models", "mean_reasoning_tokens", "REAL"),
    ("run_models", "reread_reasoning_tokens", "INTEGER"),
    ("requests", "reasoning_tokens", "INTEGER"),
    ("requests", "answer_tokens", "INTEGER"),
    ("requests", "reasoning_share", "REAL"),
    ("requests", "reasoning_estimated", "INTEGER"),
    # --- v4 · consumo eléctrico y temperatura ---
    ("runs", "power_source", "TEXT"),
    ("runs", "power_avg_w", "REAL"),
    ("runs", "power_peak_w", "REAL"),
    ("runs", "power_gpu_avg_w", "REAL"),
    ("runs", "energy_j", "REAL"),
    ("runs", "mj_per_token", "REAL"),
    ("runs", "cpu_temp_avg_c", "REAL"),
    ("runs", "cpu_temp_peak_c", "REAL"),
    ("runs", "gpu_temp_avg_c", "REAL"),
    ("runs", "gpu_temp_peak_c", "REAL"),
    ("runs", "fan_peak_rpm", "REAL"),
    ("samples", "power_cpu_w", "REAL"),
    ("samples", "power_gpu_w", "REAL"),
    ("samples", "power_ane_w", "REAL"),
    ("samples", "power_total_w", "REAL"),
    ("samples", "cpu_temp_c", "REAL"),
    ("samples", "gpu_temp_c", "REAL"),
    ("samples", "fan_rpm", "REAL"),
    ("samples", "input_tps_total", "REAL"),
    ("samples", "input_tps_json", "TEXT"),
    # --- v5 · máquina medida ---
    # Las corridas anteriores se quedan en NULL: se hicieron todas contra la
    # Mac, pero eso lo dice el `base_url` guardado, no una suposición nuestra.
    ("runs", "objetivo", "TEXT"),
    ("runs", "maquina", "TEXT"),
    # --- v6 · GPU dedicada (Windows con tarjeta AMD) ---
    ("runs", "vram_total_gb", "REAL"),
    ("runs", "vram_peak_gb", "REAL"),
    ("runs", "gpu_usage_avg_pct", "REAL"),
    ("runs", "gpu_usage_peak_pct", "REAL"),
    ("samples", "gpu_usage_pct", "REAL"),
    ("samples", "vram_used_gb", "REAL"),
    ("samples", "vram_total_gb", "REAL"),
    # --- v7 · prueba escalonada ---
    ("runs", "serie_uid", "TEXT"),
    ("runs", "escalon_s", "REAL"),
    ("runs", "pico_activas", "INTEGER"),
]


def init_db() -> None:
    with _LOCK, _connect() as conn:
        conn.executescript(SCHEMA)
        for tabla, columna, tipo in MIGRACIONES:
            existentes = {
                row["name"] for row in conn.execute(f"PRAGMA table_info({tabla})")
            }
            if columna not in existentes:
                conn.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} {tipo}")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds") if ts else ""


def save_run(
    snapshot: dict[str, Any],
    resumen: dict[str, Any],
    monitor: Any,
    cfg: dict[str, Any],
) -> int:
    """Persiste una corrida completa y devuelve su `id`."""
    init_db()
    params = snapshot["params"]
    muestras = monitor.snapshot() if monitor is not None else []
    baseline = muestras[0].ram_used_gb if muestras else 0.0

    # Energía consumida durante la prueba y su coste por token generado. Es la
    # métrica de eficiencia: dos modelos a la misma velocidad pueden gastar muy
    # distinta energía por token.
    from . import config as config_mod
    from . import power as power_mod

    fuente_potencia, _nota = power_mod.LIVE.estado()
    energia = monitor.energia_julios() if monitor is not None else 0.0
    generados = resumen.get("total_completion_tokens") or 0
    mj_token = (energia * 1000.0 / generados) if (energia and generados) else None

    with _LOCK, _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (
                run_uid, label, started_at, finished_at, status, base_url,
                monitor_mode, n_models, concurrency, total_requests,
                ok_requests, failed_requests, max_tokens, temperature,
                prompt_name, prompt_chars, models_json, wall_seconds,
                prompt_tokens, completion_tokens, agg_tps, sum_session_tps,
                mean_gen_tps, mean_ttft, p95_ttft, mean_prompt_tps,
                ram_total_gb, ram_peak_gb, ram_baseline_gb, cpu_peak,
                users, tps_per_user, prompt_variation, reread_enabled,
                reread_wall_seconds, reread_requests, reread_ok,
                reread_prompt_tokens, reread_completion_tokens,
                prefill_tps, mean_prefill_tps, reread_mean_ttft,
                reasoning_tokens, answer_tokens, reasoning_share, reasoning_tps,
                reasoning_estimated, reread_reasoning_tokens,
                power_source, power_avg_w, power_peak_w, power_gpu_avg_w,
                energy_j, mj_per_token, cpu_temp_avg_c, cpu_temp_peak_c,
                gpu_temp_avg_c, gpu_temp_peak_c, fan_peak_rpm,
                objetivo, maquina,
                vram_total_gb, vram_peak_gb, gpu_usage_avg_pct, gpu_usage_peak_pct,
                notes, serie_uid, escalon_s, pico_activas
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                      ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                      ?,?,?,?,?,?,?,?,?,?,?,
                      ?,?,
                      ?,?,?,?,
                      ?,?,?,?)
            """,
            (
                snapshot["run_uid"],
                snapshot["label"],
                _iso(snapshot["measure_t0"] or snapshot["started_at"]),
                _iso(snapshot["finished_at"]),
                snapshot["status"],
                cfg.get("base_url", ""),
                getattr(monitor, "mode", "no_disponible"),
                len(snapshot["models"]),
                int(params.get("concurrency", 0)),
                resumen["requests"],
                resumen["ok"],
                resumen["errores"],
                int(params.get("max_tokens", 0)),
                float(params.get("temperature", 0.0)),
                params.get("prompt_name", ""),
                len(params.get("prompt", "")),
                json.dumps(snapshot["models"], ensure_ascii=False),
                resumen["wall_seconds"],
                resumen["total_prompt_tokens"],
                resumen["total_completion_tokens"],
                resumen["agg_tps"],
                resumen["sum_session_tps"],
                resumen["mean_gen_tps"],
                resumen["mean_ttft"],
                resumen["p95_ttft"],
                resumen["mean_prompt_tps"],
                monitor.total_ram_gb() if monitor is not None else 0.0,
                monitor.peak_ram_gb() if monitor is not None else 0.0,
                baseline,
                (monitor.peak_cpu() if monitor is not None else None),
                resumen["users"],
                resumen["tps_per_user"],
                params.get("prompt_variation", "identico"),
                int(bool(resumen["reread_enabled"])),
                resumen["reread_wall_seconds"],
                resumen["reread_requests"],
                resumen["reread_ok"],
                resumen["reread_prompt_tokens"],
                resumen["reread_completion_tokens"],
                resumen["prefill_tps"],
                resumen["mean_prefill_tps"],
                resumen["reread_mean_ttft"],
                resumen["reasoning_tokens"],
                resumen["answer_tokens"],
                resumen["reasoning_share"],
                resumen["reasoning_tps"],
                int(bool(resumen["reasoning_estimated"])),
                resumen["reread_reasoning_tokens"],
                fuente_potencia,
                monitor.potencia_media_w() if monitor is not None else None,
                monitor.potencia_pico_w() if monitor is not None else None,
                monitor.gpu_media_w() if monitor is not None else None,
                energia,
                mj_token,
                monitor.temp_media("cpu_temp_c") if monitor is not None else None,
                monitor.temp_pico("cpu_temp_c") if monitor is not None else None,
                monitor.temp_media("gpu_temp_c") if monitor is not None else None,
                monitor.temp_pico("gpu_temp_c") if monitor is not None else None,
                monitor.fan_pico() if monitor is not None else None,
                cfg.get("objetivo", "mac"),
                config_mod.descripcion_maquina(cfg),
                monitor.total_vram_gb() if monitor is not None else None,
                monitor.peak_vram_gb() if monitor is not None else None,
                monitor.gpu_uso_medio() if monitor is not None else None,
                monitor.gpu_uso_pico() if monitor is not None else None,
                # Nota automática: condiciones que cambian cómo leer la corrida
                # (fase 2 escalonada, motor colgado). El usuario puede editarla.
                snapshot.get("notes", ""),
                snapshot.get("serie_uid"),
                snapshot.get("escalon_s"),
                snapshot.get("pico_activas"),
            ),
        )
        run_id = int(cur.lastrowid)

        conn.executemany(
            """
            INSERT INTO run_models (
                run_id, model, requests, ok, errores, prompt_tokens,
                completion_tokens, agg_tps, sum_session_tps, mean_gen_tps,
                mean_ttft, mean_prompt_tps, warmup_seconds,
                tps_per_user, reread_ok, reread_prompt_tokens,
                prefill_tps, mean_prefill_tps,
                reasoning_tokens, answer_tokens, reasoning_share, reasoning_tps,
                mean_reasoning_tokens, reread_reasoning_tokens
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    run_id, m["model"], m["requests"], m["ok"], m["errores"],
                    m["prompt_tokens"], m["completion_tokens"], m["agg_tps"],
                    m["sum_session_tps"], m["mean_gen_tps"], m["mean_ttft"],
                    m["mean_prompt_tps"], m["warmup_seconds"],
                    m["tps_per_user"], m["reread_ok"], m["reread_prompt_tokens"],
                    m["prefill_tps"], m["mean_prefill_tps"],
                    m["reasoning_tokens"], m["answer_tokens"],
                    m["reasoning_share"], m["reasoning_tps"],
                    m["mean_reasoning_tokens"], m["reread_reasoning_tokens"],
                )
                for m in resumen["por_modelo"].values()
            ],
        )

        conn.executemany(
            """
            INSERT INTO requests (
                run_id, model, idx, phase, ok, error, ttft, gen_seconds,
                total_seconds, prompt_tokens, completion_tokens, gen_tps,
                prompt_tps, finish_reason, tokens_estimated,
                reasoning_tokens, answer_tokens, reasoning_share,
                reasoning_estimated
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    run_id, r.model, r.index, r.phase, int(r.ok), r.error, r.ttft,
                    r.gen_seconds, r.total_seconds, r.prompt_tokens,
                    r.completion_tokens, r.gen_tps, r.prompt_tps,
                    r.finish_reason, int(r.tokens_estimated),
                    r.reasoning_tokens, r.answer_tokens, r.reasoning_share,
                    int(r.reasoning_estimated),
                )
                for r in snapshot["results"]
            ],
        )

        # Une la serie de RAM con la de tokens/s por proximidad temporal:
        # ambas se muestrean al mismo intervalo, así que el emparejamiento por
        # índice es suficiente y evita interpolar.
        puntos = snapshot["tps_series"]
        # La curva de entrada se calcula una sola vez, al guardar, sobre la
        # misma rejilla temporal que la de salida: así el dashboard la
        # reconstruye leyendo, sin repetir el reparto.
        from .bench_state import serie_entrada

        entrada_modelo, entrada_total = serie_entrada(
            snapshot.get("input_events", []),
            [p.t for p in puntos],
            snapshot["models"],
        )
        filas = []
        for i, s in enumerate(muestras):
            p = puntos[i] if i < len(puntos) else None
            filas.append((
                run_id, s.t, s.ram_used_gb, s.ram_percent, s.swap_used_gb,
                s.cpu_percent, s.load1, s.engine_rss_gb,
                p.total if p else None,
                json.dumps(p.per_model, ensure_ascii=False) if p else "{}",
                p.active if p else None,
                p.phase if p else None,
                s.power_cpu_w, s.power_gpu_w, s.power_ane_w, s.power_total_w,
                s.cpu_temp_c, s.gpu_temp_c, s.fan_rpm,
                entrada_total[i] if i < len(entrada_total) else None,
                json.dumps(
                    {m: entrada_modelo[m][i] for m in entrada_modelo
                     if i < len(entrada_modelo[m])},
                    ensure_ascii=False,
                ) if i < len(entrada_total) else "{}",
                s.gpu_usage_pct, s.vram_used_gb, s.vram_total_gb,
            ))
        # Si no hubo monitor de RAM, se guarda igual la curva de tokens/s.
        if not muestras:
            filas = [
                (run_id, p.t, None, None, None, None, None, None, p.total,
                 json.dumps(p.per_model, ensure_ascii=False), p.active, p.phase,
                 None, None, None, None, None, None, None,
                 entrada_total[i] if i < len(entrada_total) else None,
                 json.dumps(
                     {m: entrada_modelo[m][i] for m in entrada_modelo
                      if i < len(entrada_modelo[m])},
                     ensure_ascii=False,
                 ), None, None, None)
                for i, p in enumerate(puntos)
            ]
        conn.executemany(
            """
            INSERT INTO samples (
                run_id, t, ram_used_gb, ram_percent, swap_used_gb, cpu_percent,
                load1, engine_rss_gb, tps_total, tps_json, active, phase,
                power_cpu_w, power_gpu_w, power_ane_w, power_total_w,
                cpu_temp_c, gpu_temp_c, fan_rpm, input_tps_total, input_tps_json,
                gpu_usage_pct, vram_used_gb, vram_total_gb
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            filas,
        )

    return run_id


# --------------------------------------------------------------------------
# Consultas
# --------------------------------------------------------------------------

def list_runs(limit: int = 200) -> list[dict[str, Any]]:
    init_db()
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_run(run_id: int) -> dict[str, Any] | None:
    init_db()
    with _LOCK, _connect() as conn:
        run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            return None
        models = conn.execute(
            "SELECT * FROM run_models WHERE run_id = ?", (run_id,)
        ).fetchall()
        reqs = conn.execute(
            "SELECT * FROM requests WHERE run_id = ? ORDER BY model, idx", (run_id,)
        ).fetchall()
        samples = conn.execute(
            "SELECT * FROM samples WHERE run_id = ? ORDER BY t", (run_id,)
        ).fetchall()
    return {
        "run": dict(run),
        "models": [dict(r) for r in models],
        "requests": [dict(r) for r in reqs],
        "samples": [dict(r) for r in samples],
    }


def update_notes(run_id: int, notes: str) -> None:
    init_db()
    with _LOCK, _connect() as conn:
        conn.execute("UPDATE runs SET notes = ? WHERE id = ?", (notes, run_id))


def delete_run(run_id: int) -> None:
    init_db()
    with _LOCK, _connect() as conn:
        for table in ("samples", "requests", "run_models"):
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))


def export_run_csv(run_id: int) -> bytes:
    """Vuelca las peticiones de una corrida a CSV, para Excel."""
    data = get_run(run_id)
    if not data or not data["requests"]:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(data["requests"][0].keys()))
    writer.writeheader()
    writer.writerows(data["requests"])
    return buf.getvalue().encode("utf-8-sig")


def export_runs_csv() -> bytes:
    """Vuelca la tabla de corridas completa."""
    runs = list_runs(limit=10000)
    if not runs:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(runs[0].keys()))
    writer.writeheader()
    writer.writerows(runs)
    return buf.getvalue().encode("utf-8-sig")
