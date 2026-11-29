# deskfund

**A research desk on your laptop: four cooperating agents and 64 tested finance skills manage a paper portfolio and log every decision.**

> **For research and education. Not investment advice.** deskfund only ever trades a simulated paper portfolio stored in a local SQLite file. It has no broker integration, never asks for broker credentials and cannot place real orders.

![deskfund dashboard](docs/dashboard.png)

*The local dashboard after a real run on 27 Nov 2026 closes (yfinance data, Ollama `llama3.2:3b` narration) with the saved 10-year backtests.*

## Features

- **64-skill library.** Small, typed, documented Python functions with one interface: `fn(MarketData, **params) -> SkillResult(value, score, explanation, detail)`. Each one has its own unit test, and a test enforces both.
- **Four agents.** Research gathers data, the Analyst calls skills as tools and writes a thesis, the Portfolio manager proposes target weights, and Risk vets them (caps, volatility target, drawdown guard, macro regime, distress vetoes).
- **Paper book.** $100,000 of simulated cash, fills at the last close plus a cost in basis points.
- **Full audit trail.** Every skill output, thesis, decision and paper trade goes to SQLite, and each run writes a Markdown daily report ([sample](docs/sample-report.md)).
- **Runs without an LLM.** The analyst is rule based. Optional narration through Ollama (local), Anthropic or OpenAI rewrites the thesis as prose; it never changes a number, and a checker flags any figure in the narration that is missing from the source notes.
- **Honest walk-forward backtest** of the same agent pipeline against buy-and-hold SPY and an equal-weight baseline, with next-day fills, costs, T-bill cash yield and no look-ahead (tested).
- **Local dashboard** (FastAPI + Chart.js) for the paper book, journal, skill outputs and backtests.
- **Offline mode** with deterministic synthetic data; the test suite never touches the network.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> deskfund && cd deskfund
uv sync

uv run deskfund skills                                   # list the 64 skills
uv run deskfund skills piotroski_f_score                 # full docs for one skill
uv run deskfund run --tickers AAPL,MSFT,NVDA,JPM,XOM     # research -> analyse -> rebalance the paper book
uv run deskfund backtest --preset sectors                # 10-year walk-forward backtest (about 30 s)
uv run deskfund serve                                    # dashboard on http://127.0.0.1:8765
```

Everything is written under `./data` (cache, `journal.sqlite`, `reports/`, `backtests/`), which is gitignored.

No network? Add `--offline` to any command to use synthetic data, for example `uv run deskfund --offline run --tickers AAA,BBB,CCC`.

Optional LLM narration:

```bash
ollama pull llama3.2:3b                                  # if you do not have it yet
uv run deskfund run --tickers AAPL,MSFT --llm ollama
# or copy .env.example to .env and set DESKFUND_LLM=auto plus an API key
```

## How it works

```mermaid
flowchart LR
    subgraph Data["Free data, cached on disk"]
        YF[yfinance prices,<br/>statements, headlines]
        FRED[FRED macro series]
    end
    YF --> R[Research agent]
    FRED --> R
    R -- MarketData per ticker --> A[Analyst agent]
    A -- calls --> S[(Skill library<br/>64 skills)]
    A -- theses + scores --> PM[Portfolio manager]
    PM -- calls portfolio skills --> S
    PM -- proposed weights --> RK[Risk agent]
    RK -- calls risk and macro skills --> S
    RK -- approved weights --> BOOK[Paper portfolio]
    A -. optional .-> LLM[LLM narrator<br/>Ollama / Anthropic / OpenAI]
    A & PM & RK & BOOK --> J[(SQLite journal)]
    J --> REP[Markdown daily report]
    J --> UI[Dashboard]
```

1. **Research** downloads about 3.5 years of daily prices, the last four annual statements, recent headlines and five FRED series (`DGS10`, `T10Y2Y`, `BAA10Y`, `VIXCLS`, `DTB3`).
2. **Analyst** runs every single-asset skill (valuation, quality, growth, momentum, risk, sentiment), averages scores inside each group and blends groups with fixed weights (momentum 30%, valuation 20%, quality 20%, risk 15%, growth 10%, sentiment 5%). The thesis cites the three strongest and three weakest pieces of evidence.
3. **Portfolio manager** keeps the top `--max-names` names with a score above `--min-score`, sizes them with `inverse_volatility` or `risk_parity`, then tilts toward higher conviction.
4. **Risk** vetoes Altman-Z distress and extreme CVaR, caps each name at 25%, scales exposure to an 18% volatility target, halves exposure when the paper book is more than 15% below its peak, and trims 25% in a hostile macro regime. Whatever is not invested stays in cash.
5. The paper book rebalances, and everything is journaled.

### The skill library

| Group | Count | Skills |
|---|---:|---|
| valuation | 11 | `dcf_lite`, `dividend_yield`, `earnings_yield`, `ev_ebitda`, `ev_sales`, `fcf_yield`, `graham_number`, `pe_ratio`, `peg_ratio`, `price_to_book`, `price_to_sales` |
| quality | 12 | `accruals_ratio`, `altman_z`, `current_ratio`, `debt_to_equity`, `gross_margin`, `interest_coverage`, `net_margin`, `operating_margin`, `piotroski_f_score`, `roa`, `roe`, `roic` |
| growth | 6 | `eps_growth`, `fcf_growth`, `margin_trend`, `revenue_cagr`, `revenue_growth`, `sustainable_growth` |
| momentum | 13 | `bollinger_position`, `breakout_52w`, `distance_from_high`, `ema_cross`, `macd`, `momentum_12_1`, `obv_trend`, `price_vs_200dma`, `rate_of_change`, `relative_strength`, `rsi`, `sma_cross`, `stochastic` |
| risk | 10 | `beta`, `calmar`, `cvar_historical`, `downside_deviation`, `max_drawdown`, `sharpe`, `sortino`, `ulcer_index`, `var_historical`, `volatility` |
| portfolio | 7 | `correlation_clustering`, `diversification_ratio`, `equal_weight`, `inverse_volatility`, `kelly_capped`, `min_variance`, `risk_parity` |
| macro | 4 | `credit_spread`, `rate_trend`, `volatility_regime`, `yield_curve_slope` |
| sentiment | 1 | `headline_sentiment` |

Using a skill directly:

```python
from deskfund.data import YahooProvider
from deskfund.skills import MarketData, run_skill

p = YahooProvider()
md = MarketData("MSFT", prices=p.prices(["MSFT"], "2023-01-01")["MSFT"],
                fundamentals=p.fundamentals("MSFT"), meta=p.meta("MSFT"))
print(run_skill("altman_z", md).explanation)        # e.g. "Altman Z 8.79 (safe zone)"
```

`deskfund skills --json` prints every skill as a JSON tool schema, ready for LLM tool use.

## Results

Walk-forward backtest run on 29 Nov 2026 with `uv run deskfund backtest --preset sectors` and `--preset megacaps`.
Window **1 Nov 2016 to 30 Oct 2026** (10 years, out of sample). Data: yfinance adjusted daily closes, FRED macro series. Monthly decisions at the close, filled at the next day's close, 10 bps cost on traded value, idle cash earns the 3-month T-bill rate. Walk-forward tuning picks `max_names`, `min_score` and the sizing skill from an 18-point grid on the trailing 36 months, re-chosen every 12 months. Raw output: [`docs/results/`](docs/results).

**Nine original sector SPDR ETFs** (XLB XLE XLF XLI XLK XLP XLU XLV XLY; low survivorship bias):

| Strategy | Total | CAGR | Vol | Sharpe | Max DD | Beta | Avg exposure | Turnover/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agents, walk-forward tuned | 107% | 7.6% | 13.2% | 0.43 | -30.2% | 0.61 | 81% | 4.8x |
| Agents, default settings | 110% | 7.7% | 14.2% | 0.42 | -30.0% | 0.67 | 90% | 5.5x |
| Equal-weight sectors, monthly | 264% | 13.9% | 16.9% | 0.71 | -36.7% | 0.89 | 100% | 0.4x |
| **Buy-and-hold SPY** | **322%** | **15.5%** | 18.0% | **0.76** | -33.7% | 1.00 | 100% | 0.1x |

**Ten large US stocks chosen today** (AAPL MSFT AMZN GOOGL JPM JNJ XOM PG NVDA UNH; strong survivorship bias, shown for contrast):

| Strategy | Total | CAGR | Vol | Sharpe | Max DD | Beta | Avg exposure | Turnover/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agents, walk-forward tuned | 270% | 14.0% | 15.7% | 0.76 | -26.1% | 0.68 | 88% | 5.0x |
| Agents, default settings | 326% | 15.7% | 16.6% | 0.81 | -27.5% | 0.72 | 90% | 5.9x |
| Equal-weight basket, monthly | 849% | 25.3% | 19.1% | 1.15 | -30.9% | 1.00 | 100% | 0.7x |
| Buy-and-hold SPY | 322% | 15.5% | 18.0% | 0.76 | -33.7% | 1.00 | 100% | 0.1x |

**What this says:**

- **The agent pipeline did not beat buy-and-hold SPY** on the sector universe: it trailed by about 8 points of CAGR a year and also lost to simply holding all nine sectors equally. Turnover costs explain only a small part of the gap (the default setting earns 8.4% CAGR with zero costs).
- On the stock basket it roughly matched SPY with lower volatility, beta and drawdown, but trailed the equal-weight basket by about 10 points a year. That basket is inflated by hindsight (it contains NVDA because NVDA is large today), so neither number is evidence of skill.
- The risk layer does what it is built for: lower beta, volatility and max drawdown than the benchmark. In a decade where US large caps rose almost without pause, that defensiveness cost return.
- Walk-forward tuning did not help: the tuned version was slightly worse than the untuned default on both universes, a typical sign that the grid fits noise in the trailing window.

## Limitations

- **Fundamentals and news are excluded from the backtest.** Free sources only expose the latest statements and headlines, so using them historically would leak the future. The backtest therefore tests the price, risk, portfolio and macro skills plus the agent logic; the live desk additionally uses fundamentals and news, and that part is untested historically.
- Survivorship bias in any hand-picked stock list, as shown above.
- yfinance is an unofficial API; data can be missing, revised or rate limited. Banks and insurers lack several statement lines, so some quality skills return no value for them.
- Score thresholds inside skills are hand-set conventions from the finance literature, not fitted. The group weights are fixed.
- The headline sentiment skill is a small word list and only a weak signal.
- Small local models misstate numbers in narration now and then; the checker flags those, and the rule-based thesis is always the authoritative text.
- Fills at the close with a flat cost ignore slippage, market impact, taxes and borrow.

## Roadmap

- Point-in-time fundamentals from SEC EDGAR company facts, so the backtest can include the valuation, quality and growth skills.
- Per-group ablations in the backtest (momentum only, risk only, and so on).
- LLM tool-use mode where the model chooses which skills to call, with the rule-based analyst as a guardrail.
- Sector and factor exposure limits in the Risk agent.

## Project layout

```
src/deskfund/
  skills/        64 skills in eight modules + registry (base.py)
  agents/        research, analyst, manager (PM), risk
  desk.py        orchestrates one paper run
  backtest.py    walk-forward engine and metrics
  data.py        yfinance + FRED with on-disk cache
  synthetic.py   deterministic offline data
  journal.py     SQLite journal
  paper.py       paper portfolio
  llm.py         optional narration (Ollama / Anthropic / OpenAI)
  web/           FastAPI dashboard
tests/           offline tests, including one unit test per skill
```

Development: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`

## Credits

Built on [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [yfinance](https://github.com/ranaroussi/yfinance), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/) and [Chart.js](https://www.chartjs.org/). Macro data from [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis. Formulas follow their original authors: Piotroski (2000), Altman (1968), Graham, Kelly (1956), Wilder (RSI), Appel (MACD), Bollinger, Lane (stochastic), Granville (OBV), Martin (ulcer index).

## License

MIT, see [LICENSE](LICENSE).
