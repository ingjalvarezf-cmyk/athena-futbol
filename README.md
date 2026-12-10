# ATHENA FÚTBOL: modelos de goles + lógica difusa + consenso + reto escalera

Pronósticos diarios para Liga MX, Premier League, LaLiga, Serie A, Bundesliga, Champions League
y Europa League. Se publica gratis con GitHub Actions + GitHub Pages y se actualiza cada 2 horas.

## Cómo funciona

```
ESPN (calendario, resultados, tiros, tiros a puerta, alineaciones, noticias) ─┐
The Odds API (1X2, goles; doble oportunidad y ambos anotan por partido)       ─┤→ SQLite (rama 'datos')
                                                                               ↓
Modelos ─ Dixon-Coles (Poisson con ataque/defensa, ventaja local, nivel por liga, rho)
        · Elo-goles · Tiros a puerta (xG aproximado) · Difuso (Mamdani) · Mercado sin margen
        → matriz de marcadores → 1X2, doble oportunidad, más/menos, ambos anotan
                                                                               ↓
Consenso ─ log-odds ponderado por Brier → calibración de Platt → acuerdo, prob. conservadora,
           valor → confianza difusa (0-100) → notas A+…D
                                                                               ↓
Escalera ─ el sistema propone simples o combinadas de 2-3 partidos distintos (momio 1.24-1.40, prob.
           conservadora ≥ 80 %, valor ≥ 0). Tú inicias el reto, aceptas cada paso y decides cuándo
           terminar; el reto se guarda en tu navegador y se liquida solo con los resultados publicados.
```

## Publicarlo (GitHub)

1. Repositorio **público** nuevo (p. ej. `athena-futbol`) con todo el contenido de esta carpeta.
2. Settings → Secrets and variables → Actions → secreto `ODDS_API_KEY` (clave propia para fútbol).
3. Settings → Pages → Source: **GitHub Actions**.
4. Actions → "Actualizar ATHENA FUTBOL" → **Run workflow**.

La primera ejecución descarga ~14 meses de las 7 ligas (hasta 2.5 h). Si no termina, la siguiente
ejecución continúa donde se quedó. Las estadísticas de tiros se completan poco a poco (350 partidos
por ejecución). La calibración completa corre al terminar el histórico y cada madrugada.

## Módulo Progol

1. Cada semana edita `progol.json` en GitHub (clic en el archivo → lápiz): número de concurso, fecha del
   último partido y los 14 partidos (local y visita, como vienen en el boleto).
2. Partidos de ligas que ATHENA no cubre: el sistema busca el evento en The Odds API (buscar no gasta
   créditos) y descarga solo su 1X2 (1 crédito por partido, una vez por concurso). También puedes
   escribir `"momios": [L, E, V]` a mano.
3. La pestaña **Progol** muestra la probabilidad L/E/V de cada partido y los boletos sugeridos con estilo
   de boleto físico (casillas a rellenar) para 3 o 4 quinielas, cada una con dobles/triples hasta
   `presupuesto_por_quiniela` (por defecto $120 = 8 combinaciones).
4. La optimización es exacta: enumera los 4.8 millones de resultados posibles de la jornada y elige las
   quinielas una a una (probando formas como 3 dobles o 1 triple + 1 doble) para maximizar la
   probabilidad, ponderada por premio, de que la mejor combinación jugada llegue a 14…10 aciertos.
   El resultado se guarda en caché y solo se recalcula si cambian las probabilidades.

### Validación de resultados y premios

Cuando empieza un concurso, los boletos sugeridos se congelan. Conforme terminan los partidos, cada
boleto muestra sus aciertos (por combinación) y, al completarse los resultados, el premio alcanzado
(Progol: 1er a 5º premio; Revancha y Media Semana: categoría única para el mayor número de aciertos).
Los resultados salen de ESPN (ligas cubiertas), de los marcadores de The Odds API (otras ligas,
2 créditos por liga y consulta) o del campo `"resultado"` en el JSON. Los concursos validados quedan
en el historial de cada pestaña.

### Revancha y Media Semana

- **Revancha** (7 partidos, $5 por combinación): agrega los partidos en `"revancha"` dentro de
  `progol.json`. Se sugieren 3 o 4 quinielas con dobles/triples hasta `presupuesto_revancha` (por
  defecto $40 = 8 combinaciones). Como su premio es para quien logra más aciertos, la estrategia
  busca sobre todo los 7.
- **Media Semana** (9 partidos, $15 por combinación): edita `media_semana.json` cada semana (martes a
  jueves). Pestaña **Media semana** con los mismos boletos estilo físico, 3 o 4 quinielas de hasta $120.

## Créditos de momios (plan gratis: 500/mes)

- 1X2 + goles: 2 créditos por liga, máximo 1 vez cada 20 h y solo si la liga juega en las próximas 40 h.
- Doble oportunidad + ambos anotan: 2 créditos por partido, solo los 4 más prometedores del día.
- Se detiene si quedan menos de 40 créditos. Todo se ajusta en `.env` / variables del workflow.
- Si la API no ofrece un mercado (p. ej. doble oportunidad en tu región), se desactiva solo y la
  probabilidad de mercado se deriva del 1X2.

## Uso local (opcional)

```bash
pip install -r requirements.txt
python manage.py bootstrap      # histórico (reanudable)
python manage.py backtest       # pesos y calibración
uvicorn app.api:app --port 8000
```
Demo sin conexión: `python scripts/build_preview.py`.

> Las predicciones son estimaciones, no garantías. Apuesta con responsabilidad y solo donde sea legal.
