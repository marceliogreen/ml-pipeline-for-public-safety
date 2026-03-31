# ML Pipeline for Public Safety Analytics

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A modular machine learning pipeline for analyzing public safety outcomes. Demonstrates causal inference methods, time-series cross-validation, SHAP interpretability, and Bass diffusion modeling.

## Overview

This pipeline provides a reproducible framework for evaluating technology interventions in public safety. It integrates multiple federal data APIs and implements state-of-the-art causal inference techniques.

## Features

- **Multi-Source API Integration** — Unified client for FBI CDE, BJS NIBRS, ICPSR, LEMAS
- **Causal Inference** — EconML CausalForestDML with double machine learning
- **Model Interpretability** — SHAP waterfall and beeswarm plots
- **Temporal Validation** — TimeSeriesSplit CV prevents data leakage
- **Adoption Forecasting** — Bass diffusion model for technology spread
- **Web Scraping** — Extract intervention launch dates and vendor information

## Architecture

```
├── pipeline/
│   ├── data/           # API clients and data processing
│   ├── scrapers/       # Web scraping for intervention dates
│   └── models/         # ML and causal inference models
├── tests/              # Integration tests
└── examples/           # Synthetic data examples
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run example with synthetic data
python examples/run_example.py

# Generate example plots
python examples/generate_plots.py
```

## Example Output

### CATE Distribution
![CATE Distribution](examples/figures/cate_distribution.png)

### SHAP Beeswarm Plot
![SHAP Beeswarm](examples/figures/shap_beeswarm.png)

### Bass Diffusion Forecast
![Bass Diffusion](examples/figures/bass_diffusion.png)

## Model Components

### 1. Unified Data Client

Integrates 4 federal crime data APIs:

```python
from pipeline.data.fbi_api_client import UnifiedCrimeDataClient

client = UnifiedCrimeDataClient()
df = client.fetch_all_rtcc_cities(start_year=2010, end_year=2023)
```

### 2. Causal Forest

Estimates heterogeneous treatment effects:

```python
from pipeline.models.causal_forest import RTCCCausalForest

forest = RTCCCausalForest()
forest.fit(Y=clearance_rate, T=post_rtcc, X=covariates)
ate, (ci_lower, ci_upper), p = forest.estimate_ate()
```

### 3. Bass Diffusion

Models technology adoption:

```python
from pipeline.models.bass_diffusion import RTCCBassDiffusion

bass = RTCCBassDiffusion(M=500)
results = bass.run_full_analysis(horizon=2030)
```

## Data Schema

| Column | Type | Description |
|--------|------|-------------|
| city | str | City identifier (anonymized) |
| year | int | Year |
| homicide_count | int | Homicide incidents |
| clearance_count | int | Cleared homicides |
| clearance_rate | float | clearance_count / homicide_count |
| post_intervention | bool | Year >= intervention year |
| population | int | City population |
| region | str | Census region |

## Models

| Model | Purpose | Library |
|-------|---------|---------|
| XGBoost | Classification | xgboost |
| RandomForest | Classification | scikit-learn |
| Logistic Regression | Classification | scikit-learn |
| Causal Forest | Treatment effects | econml |
| Bass Diffusion | Adoption forecasting | scipy |

## Cross-Validation

Uses `TimeSeriesSplit(n_splits=5)` to preserve temporal ordering:

```
Split 1: Train [2010-2015], Test [2016-2017]
Split 2: Train [2010-2017], Test [2018-2019]
...
```

## Interpretability

SHAP (SHapley Additive exPlanations) for model transparency:

- **Waterfall plots** — Single prediction explanations
- **Beeswarm plots** — Global feature importance
- **CATE by feature** — Heterogeneous effects

## Requirements

- Python 3.10+
- See `requirements.txt` for full dependencies

## License

MIT License — see LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{rtcc_pipeline,
  title={ML Pipeline for Public Safety Analytics},
  author={Green, Marcelo},
  year={2025},
  url={https://github.com/marcelinho/ml-pipeline-for-public-safety}
}
```

## Acknowledgments

Built for research at Yale University. Uses data from FBI, BJS, and ICPSR.
