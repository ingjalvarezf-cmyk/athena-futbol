"""Comandos de línea:
  python manage.py init                       crea la base de datos
  python manage.py bootstrap                  descarga ~14 meses de las 7 ligas (reanudable)
  python manage.py cycle                      recolecta + momios + predice (una vez)
  python manage.py backtest                   valida y recalibra los modelos
  python manage.py predict [YYYY-MM-DD]       solo predice
  python manage.py ladder [YYYY-MM-DD]        sugerencia de escalera en consola
  python manage.py progol                     calcula la quiniela y las estrategias (progol.json)
  python manage.py importar                   descarga la guía oficial de la Lotería Nacional (Progol y Media Semana)
  python manage.py export carpeta             genera el sitio estático (para GitHub Pages)
"""
import datetime as dt
import json
import logging
import sys

from app import backtest, db, features, ladder, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    db.init()
    if cmd == "init":
        print("Base de datos lista (ATHENA FÚTBOL)")
    elif cmd == "backfill":
        from app.collectors import espn
        with db.session() as con:
            espn.backfill(con, dt.date.fromisoformat(argv[2]), dt.date.fromisoformat(argv[3]))
    elif cmd == "cycle":
        # --auto: respeta ODDS_REFRESH_HOURS (para ejecuciones programadas frecuentes)
        print(pipeline.run_cycle(force_odds="--auto" not in argv))
    elif cmd == "backtest":
        with db.session() as con:
            if "--diario" in argv and db.get_meta(con, "backtest_dia") == features.today_str():
                print("backtest de hoy ya hecho")
                return
            out = backtest.run(con)
            db.set_meta(con, "backtest_dia", features.today_str())
            print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    elif cmd == "predict":
        with db.session() as con:
            print(pipeline.predict_date(con, argv[2] if len(argv) > 2 else features.today_str()))
    elif cmd == "ladder":
        with db.session() as con:
            s = ladder.suggest(con, argv[2] if len(argv) > 2 else features.today_str())
            print(json.dumps(s["best"] or s["skip_reason"], indent=1, ensure_ascii=False))
    elif cmd == "bootstrap":
        import time
        from app import config
        from app.collectors import espn
        with db.session() as con:
            y = dt.date.today() - dt.timedelta(days=1)
            first = db.get_meta(con, "hist_start")
            if not first:
                first = (y - dt.timedelta(days=430)).isoformat()
                db.set_meta(con, "hist_start", first)
            first = dt.date.fromisoformat(first)
            deadline = time.time() + config.BOOTSTRAP_MAX_MIN * 60
            done = espn.backfill(con, first, y, deadline=deadline)
            if done and not db.get_meta(con, "bootstrap_backtest_v2"):
                print(json.dumps(backtest.run(con).get("consensus"), ensure_ascii=False))
                db.set_meta(con, "bootstrap_backtest_v2", dt.datetime.utcnow().isoformat())
            if done and config.HISTORY_START:
                # temporadas anteriores (opcional), poco a poco en cada ejecución
                old_done = espn.backfill_older(con, dt.date.fromisoformat(config.HISTORY_START), first,
                                               deadline=time.time() + config.OLDER_MAX_MIN * 60)
                if old_done and not db.get_meta(con, "full_history_backtest"):
                    print("histórico completo desde", config.HISTORY_START, "- recalibrando con todo")
                    print(json.dumps(backtest.run(con).get("consensus"), ensure_ascii=False))
                    db.set_meta(con, "full_history_backtest", dt.datetime.utcnow().isoformat())
                print("histórico antiguo:", "completo" if old_done else "continúa en la siguiente ejecución")
            print("estadísticas descargadas:", espn.fill_summaries(con))
            n = con.execute("SELECT COUNT(*) FROM games WHERE status='post'").fetchone()[0]
            print(f"partidos terminados en la base: {n}", "" if done else "(histórico reciente parcial: continúa en la siguiente ejecución)")
    elif cmd == "progol":
        from app import progol
        with db.session() as con:
            pg = progol.build(con)
            if pg:
                db.set_meta(con, "progol", pg)
            ms = progol.build_media(con)
            if ms:
                db.set_meta(con, "media_semana", ms)
            for x in (pg, (pg or {}).get("revancha"), ms):
                if x:
                    print(x["tipo"], json.dumps([{k: e[k] for k in ("k", "probs", "costo")} for e in x["estrategias"]], ensure_ascii=False))
    elif cmd == "importar":
        from app import importar
        for kind in ("progol", "media_semana"):
            print(importar.update(kind))
    elif cmd == "export":
        export(argv[2] if len(argv) > 2 else "site")
    else:
        print(__doc__)


def export(folder):
    """Sitio estático: el tablero con las instantáneas de hoy y del próximo día con partidos."""
    from pathlib import Path
    from app.api import STATIC, snapshot
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    today = features.today_str()
    snaps = {}
    with db.session() as con:
        from app.api import results_map
        snaps[today] = snapshot(con, today, False)
        nxt = snaps[today].get("next_date")
        if nxt:
            snaps[nxt] = snapshot(con, nxt, False)
        prev = con.execute("SELECT MAX(date) d FROM games WHERE date<? AND status='post'", (today,)).fetchone()["d"]
        if prev:
            snaps[prev] = snapshot(con, prev, False)
        results = results_map(con)
    data = json.dumps(snaps, default=str, ensure_ascii=False).replace("<", "\\u003c")
    stamp = dt.datetime.utcnow().isoformat()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    res_json = json.dumps(results, ensure_ascii=False).replace("<", "\\u003c")
    inject = (f"<script>window.SNAPSHOTS={data};window.RESULTS={res_json};window.PUBLIC_MODE=true;"
              f"window.GENERATED_AT='{stamp}';window.TODAY='{today}';</script>\n<script>\n{{")
    html = html.replace("<script>\n{", inject, 1)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "data.json").write_text(data, encoding="utf-8")
    print(f"sitio generado en {out} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main(sys.argv)
