# Data directory

The repository includes three compact derived files so the pricing notebooks run without
large external downloads:

- `ercot_data.csv` — joined hourly ERCOT wind, load, and DAM hub-price history.
- `synthetic_daily_cf.csv` — daily weather-derived capacity-factor index.
- `monthly_synthetic_cf.csv` — monthly index, seasonal reference level, and residuals.

The following raw inputs are intentionally excluded from Git because they are large or
regeneratable:

- `ERCOT_wind_2023.xlsx` through `ERCOT_wind_2025.xlsx`
- `ERCOT_prices_2023.xlsx` through `ERCOT_prices_2025.xlsx`
- `era5_texas_2021.nc` through `era5_texas_2025.nc`

Place the ERCOT workbooks here before running notebooks `01a` and `01b`. Notebook `02`
downloads the ERA5 files into this directory after the Copernicus CDS API is configured.
