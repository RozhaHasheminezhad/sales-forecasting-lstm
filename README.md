# Forecasting monthly sales with an LSTM

[Open the PyTorch notebook](sales-forecasting-lstm.ipynb) · [Model weights](AlcoholSales_LSTM_best.pth) · [Setup](#run)

Can a recurrent model beat a simple seasonal forecast? I used the previous 12 months of wholesale sales to predict the next month, then fed each prediction back into the window until I had a full year of estimates. The baseline uses the observed sales from the same month one year earlier.

![The LSTM and seasonal forecast both track the sharp January drop and overestimate the rebound in February.](forecast.png)

## March 2024 to February 2025

| Forecast | Mean absolute error | Root mean square error |
| --- | ---: | ---: |
| Two-layer LSTM | 899.6 | 1,078.7 |
| Same month last year | 805.2 | 968.9 |

The seasonal baseline had lower error on both measures. Errors are in millions of US dollars. The table uses the saved model and revised [FRED observations](https://fred.stlouisfed.org/series/S4248SM144NCEN). The original scaler used the full series, including the forecast period, so these results illustrate the checkpoint’s behavior under revised data.

## Run

With Python 3.12 in a virtual environment, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Keep the weights beside the notebook. The default run loads the two-layer LSTM with 128 hidden units per layer, retrieves the sales series from FRED and generates the comparison above. Later revisions to the data can change the results.

- **Local data** — Place `Alcohol sales.csv` in this folder with the columns `observation_date` and `S4248SM144NCEN`. Include all months from January 1992 through February 2025.
- **Fresh training** — Set `retrain = True` and run all cells to fit the scaler only on the training period. Adam minimizes mean squared error for 100 epochs. The notebook saves the weights with the lowest average training loss to `retrained.pth`, preserving the original checkpoint.
