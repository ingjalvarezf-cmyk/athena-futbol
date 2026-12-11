"""Configuración central de ATHENA FÚTBOL. Todo se puede sobreescribir con variables de entorno o .env."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv():
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _f(name, default):
    return float(os.getenv(name, default))


def _i(name, default):
    return int(os.getenv(name, default))


DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "data" / "futbol.db"))
TIMEZONE = os.getenv("TIMEZONE", "America/Mexico_City")

# Competencias: clave interna -> (nombre, slug ESPN, clave The Odds API)
LEAGUES = {
    "ligamx": ("Liga MX", "mex.1", "soccer_mexico_ligamx"),
    "epl": ("Premier League", "eng.1", "soccer_epl"),
    "laliga": ("LaLiga", "esp.1", "soccer_spain_la_liga"),
    "seriea": ("Serie A", "ita.1", "soccer_italy_serie_a"),
    "bundesliga": ("Bundesliga", "ger.1", "soccer_germany_bundesliga"),
    "ucl": ("Champions League", "uefa.champions", "soccer_uefa_champs_league"),
    "uel": ("Europa League", "uefa.europa", "soccer_uefa_europa_league"),
}
ACTIVE = [x.strip() for x in os.getenv("LEAGUES", ",".join(LEAGUES)).split(",") if x.strip() in LEAGUES]

# --- The Odds API (clave propia para fútbol; plan gratis = 500 créditos/mes) ---
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
ODDS_REGIONS = os.getenv("ODDS_REGIONS", "eu")
ODDS_BOOKMAKERS = os.getenv("ODDS_BOOKMAKERS", "")
ODDS_MARKETS = os.getenv("ODDS_MARKETS", "h2h,totals")          # 2 créditos por liga y consulta
ODDS_REFRESH_HOURS = _f("ODDS_REFRESH_HOURS", 20)                # ~1 vez al día por liga
ODDS_LOOKAHEAD_HOURS = _f("ODDS_LOOKAHEAD_HOURS", 40)           # solo ligas con partidos próximos
EXTRA_MARKETS = os.getenv("EXTRA_MARKETS", "double_chance,alternate_totals")  # por partido (1 crédito c/u); ambos anotan se deriva del mercado
EXTRA_MAX_GAMES = _i("EXTRA_MAX_GAMES", 4)                        # por día
ODDS_MIN_REMAINING = _i("ODDS_MIN_REMAINING", 40)

# --- Recolección ---
COLLECT_EVERY_MIN = _i("COLLECT_EVERY_MIN", 60)
HTTP_DELAY_SEC = _f("HTTP_DELAY_SEC", 0.35)
SUMMARIES_PER_RUN = _i("SUMMARIES_PER_RUN", 350)     # estadísticas de tiros por ejecución
BOOTSTRAP_MAX_MIN = _f("BOOTSTRAP_MAX_MIN", 150)     # el histórico se reanuda si no termina
HISTORY_START = os.getenv("HISTORY_START", "")   # vacío = sin temporadas antiguas (p. ej. "2022-07-01" para activarlas)
OLDER_MAX_MIN = _f("OLDER_MAX_MIN", 30)              # minutos por ejecución para el histórico antiguo
BACKTEST_EVAL_DAYS = _i("BACKTEST_EVAL_DAYS", 730)   # el backtest evalúa ~2 temporadas (entrena con todo)

# --- Modelo ---
DECAY_HALF_LIFE_DAYS = _f("DECAY_HALF_LIFE_DAYS", 150)   # valor inicial; el backtest lo ajusta (120/200/365)
TOTAL_LINES = [float(x) for x in os.getenv("TOTAL_LINES", "1.5,2.5,3.5").split(",")]
RIDGE_LAMBDA = _f("RIDGE_LAMBDA", 4.0)
MAX_GOALS = 10

# --- Escalera ---
LADDER_TARGET = _f("LADDER_TARGET", 1.30)
LADDER_MIN_PRICE = _f("LADDER_MIN_PRICE", 1.24)
LADDER_MAX_PRICE = _f("LADDER_MAX_PRICE", 1.40)
LADDER_MIN_PROB = _f("LADDER_MIN_PROB", 0.80)
LADDER_MIN_EDGE = _f("LADDER_MIN_EDGE", 0.0)
LADDER_MAX_LEGS = _i("LADDER_MAX_LEGS", 3)
LADDER_COMBO_MIN_PRICE = _f("LADDER_COMBO_MIN_PRICE", 1.20)   # combinadas de 2: momio total 1.20-1.30
LADDER_COMBO_MAX_PRICE = _f("LADDER_COMBO_MAX_PRICE", 1.30)
LADDER_COMBO_LEG_MIN_PROB = _f("LADDER_COMBO_LEG_MIN_PROB", 0.72)   # filtro previo por selección
LADDER_MIN_CONFIDENCE = _f("LADDER_MIN_CONFIDENCE", 50)
LADDER_LEG_MIN_CONF = _f("LADDER_LEG_MIN_CONF", 40)
LADDER_LEG_MIN_PROB = _f("LADDER_LEG_MIN_PROB", 0.82)
AUTO_LADDER = os.getenv("AUTO_LADDER", "false").lower() == "true"
AUTO_LADDER_STAKE = _f("AUTO_LADDER_STAKE", 100)
AUTO_LADDER_GOAL = _i("AUTO_LADDER_GOAL", 10)
