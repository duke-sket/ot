## Forecaster vs. Fresh Critic Debate Bot (Mantic Crucible & Metaculus)

This fork (`duke-sket/mantic-debate-bot`) keeps the upstream No-Stream forecasting pipeline (question fetching, formatting, close-time budget, publish gate, and Mantic/Metaculus clients) and replaces the per-model forecasting core with an **iterative forecaster-vs-fresh-critic debate**.

### Methodology

1. **Initial Forecast (Round 0):** The forecaster model generates an initial forecast and reasoning using only **Tavily news/web search** (`tavily_search`) and the optional **prediction-market snapshot** (Polymarket, Kalshi, Manifold, PredictIt).
2. **Up to 5 Debate Rounds with Fresh Critics:** Each round spins up a **fresh critic** with a brand-new context containing *only* the question, optional prediction-market snapshot, and the forecaster's *current* forecast and reasoning (zero prior critic transcripts). The critic independently searches via `tavily_search`, critiques the forecast, and proposes its own estimate.
3. **Agreement & Early Stopping:** After each critic review (and after each forecaster update), predictions are checked against configurable per-question-type thresholds:
   - **Binary:** absolute probability difference `|p_f - p_c| <= binary_agreement_pp` (default `0.04` for `bot_1`, `0.025` for `bot_2`).
   - **Multiple Choice:** Total Variation Distance `0.5 * sum(|p_f(i) - p_c(i)|) <= mc_agreement_tvd` (default `0.05` for `bot_1`, `0.035` for `bot_2`).
   - **Numeric / Discrete:** mean absolute percentile difference across `P10, P20, P40, P60, P80, P90` normalized by average `P10–P90` spread `<= numeric_agreement_rel` (default `0.12` for `bot_1`, `0.08` for `bot_2`).
4. **Final Prediction, Sharpening, and Brief Comment:** If the forecaster and critic agree, the bot takes their midpoint; otherwise, after `max_rounds` (5), it takes the average of their final estimates. It then sharpens this aggregate using `extremize_k` from `bots_config.toml` (`bot_1`: 1.3, `bot_2`: 1.2). Binary forecasts are sharpened on the log-odds scale, multiple-choice probabilities are raised to a power and renormalized, and numeric distributions are narrowed modestly around their median. Moderate evidence and later agreement reduce the sharpening; weak evidence or no agreement leaves the aggregate unchanged. Final binary forecasts stay within 2%–98%, each multiple-choice option gets at least 1%, and numeric forecasts keep the existing tail floors. Posted comments remain brief: final forecast, one sentence of key drivers, and one line on debate convergence naming the bot by its `display_name` from `bots_config.toml`.
5. **Research Policy:** Only **Tavily news search** (the sole tool exposed to every debate call) and the **prediction-market snapshot** are enabled by default. AskNews, native model web search, financial data, resolution-source fetching, time-series anchors, and agentic gap-fill are turned off by default.

### Dual-Bot Configuration (`bots_config.toml`)

All per-bot settings live in a single file at the repo root: [`bots_config.toml`](bots_config.toml).

| Bot ID | Metaculus Token Env | Mantic Token Env | Forecaster Model | Fresh Critic Model(s) | Binary / MC / Numeric Thresholds |
|---|---|---|---|---|---|
| `bot_1` | `METACULUS_TOKEN` | `MANTIC_TOKEN` | `gpt-5.6-sol` | `gpt-5.6-sol` | `4.0pp` / `0.05 TVD` / `0.12 rel` |
| `bot_2` | `METACULUS_TOKEN_2` | `MANTIC_TOKEN_2` | `gpt-5.6-sol` | `gpt-5.6-sol` | `2.5pp` / `0.035 TVD` / `0.08 rel` |

Providers default to OpenAI Responses API (`gpt-5.6-sol`) for every role on both bots, with automatic fallback to paid OpenRouter (`openai/gpt-5.6-sol`) on provider errors. The bots differ in their final sharpening (`extremize_k`) and agreement thresholds.

If both paid providers are exhausted (OpenAI quota or billing errors, OpenRouter HTTP 402 or key limits, or persistent HTTP 429 after retries), the debate switches to the single free OpenRouter model `z-ai/glm-5.3:free`. The bot checks the live OpenRouter model catalog and uses only models configured in the per-bot `free_fallback_models` list that are still free. It first tries the model with the `tavily_search` tool. If that fails, the last resort prefetches one Tavily search into the prompt and uses the same free model without tools. An empty list disables this fallback. Exhausted providers are skipped for the rest of that run and tried again on the next run. `FORCE_FREE_FALLBACK=1` forces the free path. Each forecast logs the model and provider used for every turn. If no model completes a debate after switching to free models, the bot skips that question without publishing it.

### Search Budget and Comments

Each debate turn (initial forecast, each critic review, and each forecaster update) makes at most one Tavily search, including retries and provider fallbacks. Each search returns `tavily_max_results` results (4 by default, configurable from 1 to 5). Identical queries are cached within a question. A question therefore uses at most 2 Tavily searches per bot if the first critic agrees, and at most 11 if all 5 rounds run. The prediction-market snapshot is unchanged.

The per-bot `comment_style` setting selects the comment format. `brief` (used by `bot_1`) posts the forecast, key drivers, and debate convergence. `prose` (used by `bot_2` on both platforms) posts a first-person forecast and its main drivers, followed by a research summary and the models and research sources used.

| Bot ID | Metaculus `display_name` | Mantic `display_name` |
|---|---|---|
| `bot_1` | `OracleDeckv1` | `Tudeap` |
| `bot_2` | `Tude` | `Tude` |

### Metaculus Tournaments and Accounts

`--mode tournament` forecasts the Spring 2027 FutureEval Bot Tournament (project 33232, slug `spring-futureeval-2027`, starting 2027-01-25; forecasting ends 2027-05-01). `--mode minibench` forecasts the current MiniBench under the stable slug `minibench` (project 33234 as of 2026-12-29).

Each run reads its account from the active token through `/api/users/me/`. The platform's `my_forecasts` data, also tied to that token, determines which questions the bot already forecast. As of 2026-12-29, Metaculus `bot_1` is `OracleDeckv1` (190782), Metaculus `bot_2` is `Tude` (279832), Mantic `bot_1` is `Tudeap` (101), and Mantic `bot_2` is `Tude` (86).

### Running Locally (Dry-Run Safe by Default)

```bash
# Install dependencies
uv sync --dev

# Dry-run on Mantic Crucible (NO publishing)
DONATED_OPENROUTER_KEY_ENABLED=false uv run python main.py --mode mantic --bot-id bot_1 --dry-run

# Dry-run on a specific Mantic post
DONATED_OPENROUTER_KEY_ENABLED=false uv run python main.py --mode mantic --only-posts 1106 --bot-id bot_2 --dry-run

# Dry-run on Metaculus test questions
DONATED_OPENROUTER_KEY_ENABLED=false uv run python main.py --mode test_questions --bot-id bot_1 --dry-run

# Dry-run on Metaculus tournaments
DONATED_OPENROUTER_KEY_ENABLED=false uv run python main.py --mode tournament --bot-id bot_1 --dry-run
DONATED_OPENROUTER_KEY_ENABLED=false uv run python main.py --mode minibench --bot-id bot_2 --dry-run

# Run debate & workflow tests
uv run pytest tests/test_debate.py tests/test_workflow_reliability.py -v
```

### GitHub Actions Workflows

- The Mantic workflow (`run_bot_on_mantic.yaml`) runs `bot_1` with `MANTIC_TOKEN` and `bot_2` with `MANTIC_TOKEN_2`. Each bot skips questions that its own account has already forecast.
- The Metaculus tournament (`run_bot_on_tournament.yaml`) and MiniBench (`run_bot_on_minibench.yaml`) workflows run both `bot_1` and `bot_2`.
- These three workflows run automatically every 30 minutes and publish forecasts: Mantic at :05/:35, tournament 33232 at :12/:42, and MiniBench at :19/:49 (UTC). Each workflow and bot has its own concurrency group.
- Manual `workflow_dispatch` runs default to `dry_run: true`. The Metaculus Cup workflow is disabled.
- All seven repository secrets are passed to these workflows.

---

# Metaculus forecasting bot

[
   _human-written note_:
   hello fellow human or AI ~ 
   this repo, along with the below description is ~entirely generated by AI with my steering. use at your own risk!
   thanks to claude opus 4...5.5, sonnet 4...5, gpt o3...6.1-sol, and many others for their contributions!
   i've written a bit about this bot on my substack, see:  
      https://nostream.substack.com/p/more-complex-and-maybe-even-better  
      https://nostream.substack.com/p/on-writing-a-bitter-pilled-metaculus  
]

A bot that forecasts questions on [Metaculus](https://www.metaculus.com/) and competes in its
bot tournaments. For each question it gathers research from several sources, asks an ensemble of large
language models for forecasts, and publishes their combined forecast along with a comment showing
each model's reasoning. Originally forked from
[starter template](https://github.com/Metaculus/metac-bot-template), built on the
[forecasting-tools](https://github.com/Metaculus/forecasting-tools) framework, and it runs
unattended from GitHub Actions. 
Uses Asknews, OpenAI native search, Gemini native search, and a custom agentic gap-fill research pass.

## How it did

The bot competed as `nostreambot` in the Fall 2025+ FutureEval bot tournaments. 
As an example, in the Summer 2026 FutureEval Bot Tournament, Metaculus's
bots-only tournament series, which is what the default run mode below points at. On the
leaderboard as read on 2026-09-09, it ranked 15th of 277 entries
with about 3,240 spot peer points over 256 scored questions, above the all-bots ensemble average. 
The leader had about 4,820. For each question it compares the bot's forecast at
close with the other entrants' forecasts at the same moment, and a positive score means the bot
beat the field's average on that question.

The bot studies its misses with the postmortem tooling in `metaculus_bot/performance_analysis`,
which the repo calls residual analysis. After each batch of resolutions it pulls the scored
forecasts, buckets them by configuration era (the stretches between changes to the roster or
the pipeline), and traces the largest misses back to the research the bot read and the
reasoning it published. The recurring finding is that the worst misses come with all three
models agreeing on a shared briefing. `docs/performance_analysis.md` has the conventions, and
The local Backlog.md (`.backlog/`; `backlog decision list --plain`) records the decisions those rounds led to.

## How it works

Every question goes through the same pipeline, which lives in `metaculus_bot/forecaster.py`.

1. The bot reads the question's close time and grants itself a time budget. With enough time it
   runs everything below. With little time it takes a fast path that drops the slow optional
   research. A question that can't be published before it closes is skipped at intake.
2. Research runs in parallel. AskNews is the primary news source, and more sources run
   alongside it: OpenAI's native web search, Google's Gemini grounded search, financial data
   from yfinance and FRED (the St. Louis Fed's economic data service), and a snapshot of
   prediction-market prices from Polymarket, Kalshi, Manifold and PredictIt. A fetcher reads the
   pages the question names as its resolution source, and a numeric question that maps to a
   known data series gets a summary of that series' history as an anchor. An Opus agent searches,
   fetches, reads documents and runs Python in a bounded research loop.
3. Opus continues its research conversation to forecast. Astra and Sol forecast from the research
   bundle and the agent's visible transcript. The roster lives in `metaculus_bot/llm_configs.py`.
   Each model writes a structured forecast block, which the bot parses and repairs when needed.
4. The bot publishes the mean of the member forecasts. For numeric and date questions it converts
   the percentiles to distributions first and takes the pointwise mean of their CDFs. A stacker is
   available in code but disabled in production.

5. A gate checks the question is still open, then the forecast and the comment go to the
   platform.

The bot can also forecast Mantic's Crucible competition (competitions.mantic.com), a fork of the
Metaculus platform with the same API, by swapping in a different platform client.
`docs/architecture.md` walks the pipeline stage by stage and names the module behind each one.

## Running it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/No-Stream/nostreambot-metaculus-bot.git
cd nostreambot-metaculus-bot
uv sync --dev          # or: make install
cp .env.template .env  # then fill in your credentials
```

`.env.template` documents every setting. A Metaculus API token is required, and the models run
through an OpenRouter account. Each research source is off until you set its flag and add its
credentials (AskNews, Google AI Studio for Gemini search, FRED for financial data), and the
production workflows turn all of them on. Run every command through `uv run`, which uses the
project's own virtual environment, so there's nothing to activate.

These commands are free. The test suite blocks all network access, so it needs no credentials.

```bash
make test        # full pytest suite
make lint        # Ruff and broad exception checks
make typecheck   # ty and basedpyright
make format      # ruff format + autofix
```

Everything below costs money. A live run calls every model and research source for each new
question, about $2.60 per question in API credits, and publishes the result to the platform. A
backtest replays already-resolved questions on the research the bot archived when it forecast them,
calls only the forecasting models, and scores the replies against the actual outcomes. It publishes
nothing, its free `plan` step prints the cost before anything is spent, and its paid `run` step
refuses to start without a dollar budget. `docs/operations.md` "Backtesting" explains the workflow.

`--mode tournament`, the default, forecasts the current FutureEval bot tournament.
`metaculus_cup` forecasts the Metaculus Cup, `minibench` forecasts Metaculus's MiniBench
question set, `mantic` forecasts the Crucible competition, and `test_questions` runs a fixed
handful of example questions. `--only-posts` narrows a run to the listed post ids. The Mantic
mode needs `MANTIC_TOKEN` for `bot_1` or `MANTIC_TOKEN_2` for `bot_2`, and `make run_mantic` and `make run_mantic_one POST=<id>` wrap it.
The bot can also spend OpenRouter credits that Metaculus donates to tournament entrants, through
a second account, and a Mantic run refuses to start unless `DONATED_OPENROUTER_KEY_ENABLED=false`,
so donated credits are never spent outside Metaculus.

```bash
make run                                                    # --mode tournament
uv run python main.py --mode metaculus_cup
uv run python main.py --mode tournament --only-posts 12345
make backtest ARGS="plan --run-dir <dir> --experiment production"   # free: counts and prices the calls
```

In production the bot runs from GitHub Actions, with the credentials in repository secrets. The
`.github/workflows/` directory holds one workflow per competition (`run_bot_on_tournament.yaml`,
`run_bot_on_metaculus_cup.yaml`, `run_bot_on_minibench.yaml`, `run_bot_on_mantic.yaml`), each
on an hourly cron, plus two manual test workflows and the CI check. GitHub's cron is unreliable
for this repository: it delivered only about 22% of the scheduled firings between 2026-08-27
and 2026-09-07, with gaps of several hours. So an external scheduler (cron-job.org) also
triggers the workflows twice an hour through GitHub's workflow-dispatch API, which is safe
because a run that finds no new question spends nothing. `make dispatch_watch` shows how many
runs arrived each day, and `make cronjob_dispatch_setup` prints the dispatcher jobs it would
create. `docs/operations.md` covers the workflows, the credentials and the cost rules in full.

## Reading more

`docs/README.md` indexes the guides. The main ones:

| Doc | What it covers |
| --- | --- |
| `docs/architecture.md` | The per-question pipeline end to end, and where every module lives. |
| `docs/research.md` | Each research source, what it returns, and the flag that gates it. |
| `docs/agentic_gap_fill.md` | The bounded research loop and its tools. |
| `docs/numeric_pipeline.md` | Percentiles to a probability distribution, and the rules a submitted distribution must satisfy. |
| `docs/value_extraction.md` | How a forecast value is read out of a model's answer. |
| `docs/prompts.md` | Every rule in the forecasting prompts and the failure it corrects. |
| `docs/roster_history.md` | The ensemble roster and every change to it, dated. |
| `docs/performance_analysis.md` | How the bot's scores are analyzed, and the conventions behind the numbers. |
| `docs/operations.md` | Running the bot: setup, credentials, workflows, backtests, credit telemetry. |

The local Backlog.md in `.backlog/` is the design log: tasks hold open and parked ideas, decisions hold the
rejected ones with their receipts (`backlog task list --plain`, `backlog decision list --plain`), and so it explains the reasoning behind the current code. The guides above
describe the code as it is. `AGENTS.md` is the terse starting point for contributors, including
coding agents. The code is released under the MIT License ([LICENSE](LICENSE)).
