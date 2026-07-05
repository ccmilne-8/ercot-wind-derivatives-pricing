# ERCOT Wind Derivatives Pricing

A research project that builds a weather-derived ERCOT wind index, tests daily versus
monthly settlement, simulates an index swap, and values a one-sided wind floor. The main
focus is not a single model output; it is the trading workflow from exposure definition and
settlement design through validation, uncertainty analysis, pricing interpretation, and
asset-level hedge evaluation.

## What this project demonstrates

- Translating a physical exposure into a financial settlement index
- Identifying basis risk created by metered generation and potential curtailment
- Selecting settlement frequency with leave-one-year-out validation
- Building seasonal, residual, and Monte Carlo models
- Separating a historical expected-payout benchmark from an executable dealer quote
- Evaluating a hedge using lower-tail revenue metrics rather than premium alone
- Writing reusable model functions and automated tests

## Key findings

1. **The weather-derived index tracks realized ERCOT wind generation reasonably well, but
   the reported correlation is descriptive rather than fully out of sample.** Corridor
   weights and power-curve parameters were selected using the overlapping period, so the
   notebook reports year-by-year diagnostics and states this limitation explicitly.
2. **The synthetic-minus-realized generation gap is materially larger on days containing
   a negative DAM price hour.** This is evidence consistent with curtailment, though it is
   not presented as a causal estimate.
3. **Monthly settlement is more defensible than daily settlement for this sample.** The
   monthly seasonal reference level has materially stronger leave-one-year-out performance
   than the daily alternatives.
4. **The wind floor premium in Notebook 05 is an actuarial benchmark under the modeled
   physical distribution.** Illustrative risk loadings are shown separately rather than
   being mislabeled as a unique risk-neutral fair value.

## Repository structure

```text
├── notebooks/
│   ├── 01a_ercot_wind_ingestion.ipynb
│   ├── 01b_ercot_price_ingestion.ipynb
│   ├── 02_era5_wind_pull.ipynb
│   ├── 03_daily_swap_pricing.ipynb
│   ├── 04_synthetic_index_monthly_pricing.ipynb   # primary index/swap model
│   └── 05_monthly_option_pricing.ipynb             # floor option + hedge analysis
├── src/
│   └── seasonal_models.py
├── tests/
│   └── test_seasonal_models.py
├── data/
│   ├── ercot_data.csv
│   ├── synthetic_daily_cf.csv
│   ├── monthly_synthetic_cf.csv
│   └── README.md
├── requirements.txt
├── requirements-dev.txt
├── .github/workflows/quality-checks.yml
├── pyproject.toml
└── README.md
```

## Quick start

Python 3.11–3.13 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
jupyter lab
```

Open the notebooks from the repository root. Notebooks `03`, `04`, and `05` run from the
included compact CSV files. Notebooks `01a`, `01b`, and `02` regenerate the raw-data path
and require external ERCOT workbooks or Copernicus credentials.

## Reproducibility tiers

### Included-data path

The repository includes `ercot_data.csv`, `synthetic_daily_cf.csv`, and
`monthly_synthetic_cf.csv`. This is sufficient to reproduce the analysis and outputs in
Notebooks `03`–`05` without downloading the large ERA5 files.

### Full raw-data path

1. Place the ERCOT wind and DAM workbooks named in `data/README.md` in `data/`.
2. Run `01a_ercot_wind_ingestion.ipynb` and `01b_ercot_price_ingestion.ipynb`.
3. Configure the Copernicus CDS API and run `02_era5_wind_pull.ipynb`.
4. In Notebook `04`, set `REBUILD_INDEX_FROM_RAW_ERA5 = True`.

The ERA5 files and source workbooks are excluded from Git because they are large and can be
regenerated. The compact derived artifacts are intentionally committed.

## Notebook progression

1. **ERCOT wind ingestion** — cleans generation, capacity, and load data.
2. **ERCOT price ingestion** — cleans day-ahead hub prices.
3. **ERA5 pull** — downloads hourly 100 m wind components for 2021–2025.
4. **Daily swap prototype** — demonstrates the initial realized-generation approach and
   why it was superseded.
5. **Synthetic index and monthly swap** — validates the proxy, compares settlement
   frequencies, shrinks monthly volatility estimates, and simulates swap risk.
6. **Monthly floor option** — calculates expected-payout benchmarks, quote loadings,
   strike and volatility sensitivities, and an asset-level downside hedge.

## Pricing interpretation

The project models the historical/physical distribution of the index. Discounted expected
payoff is therefore labeled an **expected-payout benchmark**, not an executable market
price. A commercial quote would require an explicit treatment of risk premium, model risk,
liquidity, capital, transaction costs, and counterparty credit.

## Limitations

- The proxy-index calibration is not fully out of sample.
- Five years of ERA5 data provide only five observations for each calendar month.
- The curtailment diagnostic is associative rather than causal.
- Gaussian residual simulation may miss skewness and tail dependence.
- The asset example isolates volumetric wind risk and does not model power-price risk.
- The research index is not a licensed or audited commercial settlement index.

## Next extensions

The most natural next step is a proxy revenue hedge that jointly models wind and power
prices, measures index-to-asset basis risk, and compares floors, swaps, collars, and put
spreads on premium, expected shortfall, and hedge effectiveness.
