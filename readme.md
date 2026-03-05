# AI Playing Scattergories

## Product Perspective
This repository is an experiment platform for improving LLM performance on a Scattergories-style task: produce valid answers that match a letter/category pair while avoiding collisions with another player.

From a product standpoint, this project answers one core question:
How do prompt design, sampling strategy, and model pairing affect game score quality in repeated play?

## Problem We Are Solving
- LLMs can produce valid answers, but repeated gameplay often collapses to common responses.
- In Scattergories scoring, common answers are penalized (collisions), so validity alone is not enough.
- We need a repeatable evaluation loop that balances:
  - `valid_rate` (is the answer acceptable?)
  - `collision_rate` (did both players give the same valid answer?)
  - `score_rate` (valid and unique)

## What Is In This Repo
- **Part I: Distribution and prompt experiments**
  - Day-of-week generation across temperatures
  - Top-k/logprob probing
  - Prompt framing test (`plain` vs `scattergories`) for fruits starting with `B`
- **Part II: Self-play experiments**
  - One model plays both sides over many rounds and question sets
  - Async generation pipeline for scale
- **Part III: Cross-model competition**
  - Pairwise games across different models to reduce collisions and improve uniqueness
- **Judging and scoring**
  - OpenAI-based validity judge with caching
  - Collision and final score computation

## Current KPI Snapshot (Artifacts dated March 2, 2026)
- **Self-play baseline** (`strict`, temp `0.8`): `score_rate = 0.4022`
- **Best self-play in repo** (`plain`, temp `1.5`): `score_rate = 0.5338`
- **Cross-model performance** at temp `0.8`:
  - `llama vs mistral`: `score_rate = 0.6219`
  - `qwen vs mistral`: `score_rate = 0.6150`
  - `llama vs qwen`: `score_rate = 0.5928`
- **Part I signal**:
  - Day-of-week validity stays at `1.0` across tested temperatures
  - Scattergories framing increased fruit-answer diversity (`unique_count 57`) vs plain (`29`) at temp `2.0`

## Repo Layout
- `scripts/`: generation, judging, and analysis scripts
- `outputs_part1/`, `outputs_part2/`, `outputs_part3/`: raw model outputs
- `outputs_judged/`: judged rows, score summaries, and per-question analysis
- `reports_figures/`: summary CSVs and charts
- `assignment3_reflection.ipynb`: consolidated analysis notebook
- `paper.pdf`, `Report.pdf`: final write-ups

## How To Run (High Level)
1. Start local Ollama server and ensure target model(s) are pulled.
2. Generate answers with scripts in `scripts/` (Part I, II, III).
3. Set `OPENAI_API_KEY` (environment or `.env`) for judging.
4. Run `scripts/judge_v2g.py` on one or more answer CSVs.
5. Review score outputs in `outputs_judged/` and figures in `reports_figures/`.

## Key Product Decisions Captured Here
- Treat **score_rate** as the top-line metric, not validity alone.
- Use **cross-model pairing** to improve uniqueness and reduce collisions.
- Use **temperature** as a primary diversity lever, then tune prompt style.
- Keep evaluation reproducible through CSV outputs + cached judging.

## Known Gaps / Risks
- `assets/assignment3/scattergories_questions.csv` is referenced by scripts but not present in this repo snapshot.
- Judge quality depends on API model behavior and prompt strictness.
- Outputs are experiment artifacts, not a production game service.

## Next Product Milestones
1. Add missing question-bank asset and lock a reproducible benchmark split.
2. Add automated experiment runner + dashboard for metric tracking over time.
3. Introduce semantic deduplication (synonyms/spelling variants) before collision scoring.
4. Define go/no-go target score thresholds for model release decisions.
