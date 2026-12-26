# Adaptive Experimentation & Revenue Optimization 📊

**Adaptive Experimentation & Revenue Optimization** investigates how adaptive marketing allocation strategies can improve revenue while maintaining statistical reliability. The project combines randomized experimentation, Bayesian inference, multi-armed bandits, and Monte Carlo simulation using a dataset of 64,000 retail customers.

## Project Goals

### 1. Statistical Analysis of Marketing Experiments

- Evaluate the effects of three randomized email marketing conditions on customer visits, conversions, and spending.
- Apply hypothesis testing, bootstrap confidence intervals, and covariate-adjusted regression to estimate treatment effects.
- Use Bayesian inference to estimate expected revenue and the probability of one marketing campaign outperforming another.

### 2. Adaptive Allocation and Revenue Optimization

- Implement five allocation strategies: uniform A/B/n testing, Bayesian explore-then-commit, epsilon-greedy, upper confidence bound (UCB), and Thompson sampling.
- Evaluate 125 million simulated allocation decisions across stationary, near-tie, and shifting reward environments.
- Compare cumulative revenue, expected regret, downside risk, and treatment allocation.

### 3. Sequential Testing and Statistical Reliability

- Investigate how repeatedly monitoring experimental results affects Type I error and statistical power.
- Evaluate Bonferroni group sequential correction and multiple hypothesis testing procedures, including Holm and Benjamini–Hochberg corrections.

## Results

- **Revenue Optimization:** Thompson sampling increased mean simulated revenue by 19.0% and reduced expected regret by 60.2% relative to uniform allocation under stationary conditions.
- **Statistical Reliability:** Bonferroni group sequential correction reduced the simulated false positive rate from 19.14% to 2.34%.
- **Sensitivity Analysis:** Near-tie and regime-shift experiments demonstrated how allocation performance depends on treatment-effect differences and changing reward distributions.

## Project Structure

- `data/` — dataset sources and documentation.
- `notebooks/` — statistical analysis, Bayesian modeling, and simulation experiments.
- `src/` — reusable statistical methods and adaptive allocation algorithms.
- `scripts/` — data acquisition, analysis, and report generation.
- `results/` — statistical summaries and simulation outputs.
- `report/` — Quarto research report, rendered HTML, and supporting files.
- `tests/` — numerical validation and reproducibility checks.
- `requirements.txt` — Python dependencies.
- `requirements-lock.txt` — recorded package versions.
- `Makefile` — commands for automating the analysis pipeline.

## Project Analysis

1. [Experiment Data and Exploratory Analysis](notebooks/01_experiment_data.ipynb)
2. [Frequentist Experimentation](notebooks/02_frequentist_experimentation.ipynb)
3. [Bayesian Inference and Predictive Modeling](notebooks/03_bayesian_and_predictive_model.ipynb)
4. [Adaptive Policy Simulation](notebooks/04_policy_simulation.ipynb)
5. [Monte Carlo Evaluation](notebooks/05_monte_carlo_evaluation.ipynb)
6. [Sequential Hypothesis Testing](notebooks/06_sequential_testing.ipynb)

The notebooks can be viewed directly on GitHub or run locally in Jupyter in the order listed above.

## Data Availability

The project uses Kevin Hillstrom's 2008 [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), which records the outcomes of a randomized email marketing experiment involving 64,000 customers.

The original customer-level dataset is not included in this repository to avoid redistributing third-party data. Dataset sources, variable definitions, and verification details are documented in [data/README.md](data/README.md).

The supplied download script obtains and verifies the dataset for local reproduction.

## Quarto Research Report

The research report, *Beyond A/B Testing*, documents the experimental design, statistical methodology, mathematical foundations, simulation results, and limitations through tables and interactive Plotly visualizations.

### View the Report

1. Open [report.html](report/report.html).
2. Click the download icon in the upper-right corner.
3. Open the downloaded HTML file in a web browser.

No Python installation, Quarto installation, or original dataset is required to view the rendered report.

## Run Locally

From the project root, install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

### Data Acquisition

Download and verify the original dataset:

```bash
python scripts/download_data.py
```

The dataset is saved locally as `data/hillstrom.csv` and is required to execute the analysis notebooks and reproduce the experimental results.

### Reproduce Analysis

```bash
python scripts/run_analysis.py
```

This regenerates the statistical summaries and simulation outputs in the `results/` directory.

### Jupyter Notebooks

```bash
python -m notebook
```

Run the notebooks in the order listed under Project Analysis.

### Render the Quarto Report

Install [Quarto](https://quarto.org/docs/get-started/) and run:

```bash
python scripts/build_report.py
quarto render report/report.qmd
```

The rendered report will be available at `report/report.html`. Report generation uses the stored analysis results in the `results/` directory.

### Run Tests

```bash
python -m pytest -q
```

## Technologies

Python, NumPy, pandas, SciPy, scikit-learn, statsmodels, Matplotlib, Plotly, Jupyter Notebook, Quarto, pytest

---

This project distinguishes observed randomized experimental outcomes from simulated adaptive allocation performance. Results are conditional on the experimental data and modeling assumptions.


