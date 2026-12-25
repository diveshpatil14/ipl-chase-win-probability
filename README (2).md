# IPL Chase Win Probability and Tactical Turning-Point Analysis

An interpretable, calibration-assessed machine learning model that estimates live win probability during the second innings (the run chase) of IPL T20 matches, and quantifies the tactical turning points that move it.

Developed for the *Domain Applications* module, M.Sc. Data Analytics, National College of Ireland.

## Research Question

> How effectively can an interpretable and calibration-assessed machine learning model use IPL second-innings ball-by-ball match states to estimate chase win probability and identify tactical momentum shifts for decision support?

## Overview

- **Domain:** Sports analytics (cricket, IPL T20)
- **Task:** Ball-by-ball win-probability estimation for the chasing team
- **Model:** Logistic Regression (chosen for interpretability and inherently probabilistic output)
- **Calibration:** Post-hoc Platt scaling (sigmoid), fitted on a held-out season and evaluated honestly against the raw model
- **Application:** Turning-point detection (wickets vs. boundaries) by innings phase, plus a match win-probability trajectory demo

## Data

- Ball-by-ball IPL deliveries, 2008–2023 (Cricsheet-derived; Kaggle: `jamiewelsh2/ball-by-ball-ipl`)
- Scope: second innings only, 2016–2023 seasons
- Cleaning funnel: 239,693 raw deliveries → **55,009** legal deliveries across **497** matches

The dataset is not redistributed in this repository. Download it from the source above and place `ball_by_ball_ipl.csv` in the project root.

## Method

| Step | Detail |
|---|---|
| Features (8) | Runs to Get, Balls Remaining, wickets_left, current_run_rate, required_run_rate, run_rate_pressure, recent_runs_12, recent_wickets_12 |
| Split (chronological) | Train: 2016–2021 · Calibrate: 2022 · Test: 2023 |
| Calibration | Sigmoid (Platt scaling), method fixed in advance, never selected on the test set |
| Evaluation | Accuracy, ROC-AUC, Brier score, log loss, precision, recall, F1 |
| Turning points | Ball-to-ball change in win probability, tagged by event (wicket / boundary / other) and phase (powerplay / middle / death) |

## Key Results (2023 test season)

| Metric | Raw LR | Calibrated |
|---|---|---|
| Accuracy | 0.7427 | 0.7421 |
| ROC-AUC | 0.8279 | 0.8279 |
| Brier score | 0.1702 | 0.1796 |
| Log loss | 0.5066 | 0.5526 |

- The raw model outperformed the calibrated model on most probability-quality metrics. Calibration was performed correctly and reported as measured; the likely cause is distribution shift between the 2022 calibration season and the 2023 test season.
- Wickets produce the largest average win-probability swing in every innings phase, while the impact of boundaries is greatest in the death overs.

## Repository Structure

```
.
├── ipl_win_probability_model.py   # Full pipeline: cleaning, features, training, calibration, analysis
├── outputs/
│   ├── calibration_curve.png      # Raw vs calibrated calibration curve
│   ├── match_trajectory.png       # Win-probability trajectory demo (single match)
│   ├── metrics_summary.json       # Saved metrics
│   └── results_summary.txt        # Full run log
└── README.md
```

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn joblib
python ipl_win_probability_model.py
```

Requires **scikit-learn 1.6 or later** (uses `FrozenEstimator`). Outputs are written to the `outputs/` folder.

## Ethical Note

This project is a coaching and broadcast decision-support tool. It is not designed for, and should not be used for, wagering. Probability outputs express uncertainty, not certainty, and calibration should be re-validated before applying the model to any new season.

## Limitations

- Match-state features cannot capture individual brilliance, injuries, pitch, or weather
- Calibration fitted on a single season did not transfer perfectly to the next
- Scope is limited to IPL second innings (2016–2023)

## License

For academic use. Dataset licensing follows the original source.
