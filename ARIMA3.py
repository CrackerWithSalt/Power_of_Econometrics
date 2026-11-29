import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

#import warnings
#warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# STEP 1: Load the data
# ============================================================
file_name = "FE_GP_Raw_Data.xlsx"

banks = pd.read_excel(file_name, sheet_name="EURO STOXX Banks", index_col="Date")
italy = pd.read_excel(file_name, sheet_name="GBTPGR10 Index", index_col="Date")
germany = pd.read_excel(file_name, sheet_name="GDBR10 Index", index_col="Date")
vstoxx = pd.read_excel(file_name, sheet_name="VSTOXX", index_col="Date")
stoxx50 = pd.read_excel(file_name, sheet_name="EURO STOXX 50", index_col="Date")

# Put everything into one table, keeping only dates found in ALL sheets
data = pd.concat(
    [banks["Value"], italy["Value"], germany["Value"], vstoxx["Value"], stoxx50["Value"]],
    axis=1,
    join="inner",
)
data.columns = ["banks", "italy", "germany", "vstoxx", "stoxx50"]
data = data.sort_index()

# ============================================================
# STEP 2: Stationarity test (ADF) for variables
# ============================================================
# p-value BELOW 0.05: the variable looks stationary (suitable)
# p-value ABOVE 0.05: we cannot say it is stationary

print("ADF p-values: ORIGINAL data")
print("Bank index:          ", round(adfuller(data["banks"])[1], 4))
print("Italian yield:       ", round(adfuller(data["italy"])[1], 4))
print("German yield:        ", round(adfuller(data["germany"])[1], 4))
print("VSTOXX:              ", round(adfuller(data["vstoxx"])[1], 4))
print("EURO STOXX 50:       ", round(adfuller(data["stoxx50"])[1], 4))

# ============================================================
# STEP 3: Prepare the variables (daily changes where needed)
# ============================================================
changes = pd.DataFrame()

# The variable we want to forecast: bank index daily return (%)
changes["bank_return"] = 100 * np.log(data["banks"]).diff()

# The independent variables
changes["market_return"] = 100 * np.log(data["stoxx50"]).diff()             # %
changes["spread_change"] = 100 * (data["italy"] - data["germany"]).diff()   # basis points
changes["bund_change"] = 100 * data["germany"].diff()                       # basis points
changes["vstoxx_level"] = data["vstoxx"]    # already stationary, so no .diff()

# The first day has no previous day, so remove that empty row
changes = changes.dropna()


# ============================================================
# STEP 4: Stationarity test (ADF) for differenced variables
# ============================================================
# p-value BELOW 0.05: the variable looks stationary (suitable)
# p-value ABOVE 0.05: we cannot say it is stationary

print("\nADF p-values: VARIABLES USED IN THE MODELS")
print("Bank return:         ", round(adfuller(changes["bank_return"])[1], 4))
print("Market return:       ", round(adfuller(changes["market_return"])[1], 4))
print("Spread change:       ", round(adfuller(changes["spread_change"])[1], 4))
print("German yield change: ", round(adfuller(changes["bund_change"])[1], 4))
print("VSTOXX level:        ", round(adfuller(changes["vstoxx_level"])[1], 4))


# ============================================================
# STEP 5: Prepare the data for the models
# ============================================================
driver_names = ["market_return", "spread_change", "bund_change", "vstoxx_level"]

model_data = changes.copy()

# Use YESTERDAY's independent variables to forecast TODAY's bank return
model_data[driver_names] = model_data[driver_names].shift(1)
model_data = model_data.dropna()

# Keep the dates for printing, then number the rows 0, 1, 2, ...
dates = model_data.index
model_data = model_data.reset_index(drop=True)

returns = model_data["bank_return"]
drivers = model_data[driver_names]


# ============================================================
# STEP 5: Split into 80% training and 20% testing
# ============================================================
split = int(len(model_data) * 0.8)
last = len(model_data) - 1          # number of the last row

train_returns = returns[:split]
test_returns = returns[split:]

train_drivers = drivers[:split]

print("\nTraining days:", len(train_returns),
      "from", dates[0].date(), "to", dates[split - 1].date())
print("Testing days: ", len(test_returns),
      "from", dates[split].date(), "to", dates[last].date())

# ============================================================
# MODEL 1: ARIMA(0,1,0) - written as (0,0,0) on returns since variables are already differenced
# ============================================================
print("\n\n########## MODEL 1: ARIMA(0,1,0) ##########")

# Train the model on the training data
model1 = ARIMA(train_returns, order=(0, 0, 0), trend="c")
result1 = model1.fit(cov_type="robust")
print(result1.summary())

# Use the same coefficients to forecast each test day
applied1 = result1.apply(returns)
forecast1 = applied1.predict(start=split, end=last)

# Test results
rmse1 = np.sqrt(np.mean((test_returns - forecast1) ** 2))
direction1 = 100 * np.mean(np.sign(forecast1) == np.sign(test_returns))

print("\nTest results: ARIMA(0,1,0)")
print("RMSE:", round(rmse1, 4))
print("Correct direction:", round(direction1, 1), "%")

# ============================================================
# MODEL 2: ARIMA(2,1,2) - written as (2,0,2) on returns
# ============================================================
print("\n\n########## MODEL 2: ARIMA(2,1,2) ##########")

# Train the model on the training data
model2 = ARIMA(train_returns, order=(2, 0, 2), trend="c")
result2 = model2.fit(cov_type="robust")
print(result2.summary())

# Use the same coefficients to forecast each test day
applied2 = result2.apply(returns)
forecast2 = applied2.predict(start=split, end=last)

# Test results
rmse2 = np.sqrt(np.mean((test_returns - forecast2) ** 2))
direction2 = 100 * np.mean(np.sign(forecast2) == np.sign(test_returns))

print("\nTest results: ARIMA(2,1,2)")
print("RMSE:", round(rmse2, 4))
print("Correct direction:", round(direction2, 1), "%")


# ============================================================
# MODEL 3: ARIMAX(1,0,1) - ARIMA plus independent variables
# ============================================================
print("\n\n########## MODEL 3: ARIMAX(1,0,1) ##########")

# Train the model on the training data
# exog = the independent variables
model3 = ARIMA(train_returns, exog=train_drivers, order=(1, 0, 1), trend="c")
# maxiter gives the estimation more steps to finish properly
result3 = model3.fit(cov_type="robust", method_kwargs={"maxiter": 1000})
print("Estimation finished properly:", result3.mle_retvals["converged"])
print(result3.summary())

# Use the same coefficients to forecast each test day
applied3 = result3.apply(returns, exog=drivers)
forecast3 = applied3.predict(start=split, end=last)

# Test results
rmse3 = np.sqrt(np.mean((test_returns - forecast3) ** 2))
direction3 = 100 * np.mean(np.sign(forecast3) == np.sign(test_returns))

print("\nTest results: ARIMAX(1,0,1)")
print("RMSE:", round(rmse3, 4))
print("Correct direction:", round(direction3, 1), "%")