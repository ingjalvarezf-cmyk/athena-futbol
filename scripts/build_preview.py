"""Demo completa (BD simulada + backtest + predicciones) y preview.html con instantánea incrustada."""
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DB_PATH", os.path.join(ROOT, "data", "demo.db"))

from scripts.demo_seed import main as seed  # noqa: E402
from app import backtest, db, ladder, pipeline  # noqa: E402
from app.api import snapshot  # noqa: E402

seed(os.environ["DB_PATH"])
with db.session() as con:
    backtest.run(con)
    d = con.execute("SELECT MIN(date) d FROM games WHERE status='pre'").fetchone()["d"]
    pipeline.predict_date(con, d)
    ladder.start(con, 100, 10)
    # noticias simuladas que mencionan a equipos del día (para ver el listado de relevantes)
    gs = db.rows(con, "SELECT home, away FROM games WHERE date=? LIMIT 2", (d,))
    import datetime as _dt
    now = _dt.datetime.utcnow().isoformat()
    if gs:
        db.upsert(con, "news", {"id": "sim1", "published": now, "headline": f"{gs[0]['home']}: delantero titular ruled out por lesión (simulado)",
                                "description": "Nota de ejemplo para la vista previa.", "link": "https://www.espn.com/futbol/", "teams": gs[0]["home"]})
        db.upsert(con, "news", {"id": "sim2", "published": now, "headline": f"{gs[-1]['away']} returns: su capitán vuelve a entrenar (simulado)",
                                "description": "Nota de ejemplo para la vista previa.", "link": "https://www.espn.com/futbol/", "teams": gs[-1]["away"]})
    from app import progol
    games = db.rows(con, "SELECT home, away, date FROM games WHERE status='pre' ORDER BY date LIMIT 11")
    coupon = {"concurso": 2363, "cierre": games[-1]["date"],
              "partidos": [{"local": g["home"], "visita": g["away"]} for g in games]
              + [{"local": "Flamengo", "visita": "Palmeiras", "momios": [2.10, 3.30, 3.60]},
                 {"local": "Boca Juniors", "visita": "River Plate", "momios": [2.60, 3.00, 2.90]},
                 {"local": "LA Galaxy", "visita": "Seattle Sounders"}],
              "revancha": [{"local": g["home"], "visita": g["away"]} for g in games[:7]]}
    db.set_meta(con, "progol", progol.build(con, coupon))
    later = db.rows(con, "SELECT home, away, date FROM games WHERE status='pre' ORDER BY date DESC LIMIT 9")
    media = {"concurso": 830, "cierre": later[0]["date"], "partidos": [{"local": g["home"], "visita": g["away"]} for g in later]}
    db.set_meta(con, "media_semana", progol.build_media(con, media))
    snap = snapshot(con, d)
html = open(os.path.join(ROOT, "app", "static", "index.html"), encoding="utf-8").read()
data = json.dumps(snap, default=str, ensure_ascii=False).replace("<", "\\u003c")
html = html.replace("<script>\n{", f"<script>window.SNAPSHOT={data};</script>\n<script>\n{{", 1)
open(os.path.join(ROOT, "preview.html"), "w", encoding="utf-8").write(html)
print("preview listo")
