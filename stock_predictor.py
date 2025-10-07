import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import datetime

print("="*60)
print("STOCK PRICE PREDICTOR - MACHINE LEARNING MODEL")
print("="*60)

# Get user input
ticker = input("\nEnter stock ticker (e.g., AAPL): ").upper().strip()
print(f"\nAnalyzing {ticker}...")

# Download 5 years of data
end_date = datetime.datetime.now()
start_date = end_date - datetime.timedelta(days=5*365)

print("Downloading historical data...")
data = yf.download(ticker, start=start_date, end=end_date)

if data.empty:
    print(f"Error: Could not find data for {ticker}")
    exit()

# Handle multi-index columns
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# Create features
print("Creating features for machine learning...")
data['Day'] = range(len(data))
data['MA_5'] = data['Close'].rolling(window=5).mean()
data['MA_20'] = data['Close'].rolling(window=20).mean()
data['MA_50'] = data['Close'].rolling(window=50).mean()
data['Volatility'] = data['Close'].rolling(window=20).std()
data['Price_Change'] = data['Close'].pct_change()
data['Volume_Change'] = data['Volume'].pct_change()

# Drop NaN values
data = data.dropna()

# Prepare features (X) and target (y)
feature_columns = ['Day', 'Open', 'High', 'Low', 'Volume', 
                   'MA_5', 'MA_20', 'MA_50', 'Volatility', 
                   'Price_Change', 'Volume_Change']

X = data[feature_columns]
y = data['Close']

print(f"\nTraining data: {len(data)} days")
print(f"Features used: {len(feature_columns)}")

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

print(f"Training set: {len(X_train)} days")
print(f"Test set: {len(X_test)} days")

# Train the model
print("\nTraining machine learning model...")
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Calculate metrics
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)

# Display results
print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print(f"Training R² Score:   {train_r2:.4f}")
print(f"Testing R² Score:    {test_r2:.4f}")
print(f"Root Mean Squared Error (RMSE): ${test_rmse:.2f}")
print(f"Mean Absolute Error (MAE):      ${test_mae:.2f}")
print("="*60)

print("\nModel Interpretation:")
print(f"- R² Score of {test_r2:.2%} means the model explains {test_r2:.2%} of price variance")
print(f"- Average prediction error: ${test_mae:.2f}")

# Visualize predictions
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Full timeline
ax1.plot(data.index[:len(y_train)], y_train, label='Training Data', color='blue', alpha=0.6)
ax1.plot(data.index[len(y_train):], y_test, label='Actual Prices', color='green', linewidth=2)
ax1.plot(data.index[len(y_train):], y_pred_test, label='Predicted Prices', color='red', linestyle='--', linewidth=2)
ax1.set_title(f'{ticker} Stock Price Prediction - Full Timeline', fontsize=14, fontweight='bold')
ax1.set_ylabel('Price ($)', fontsize=12)
ax1.legend()
ax1.grid(alpha=0.3)

# Zoomed in on test period
ax2.plot(data.index[len(y_train):], y_test, label='Actual Prices', color='green', linewidth=2, marker='o', markersize=3)
ax2.plot(data.index[len(y_train):], y_pred_test, label='Predicted Prices', color='red', linestyle='--', linewidth=2, marker='x', markersize=3)
ax2.set_title('Prediction vs Reality (Test Period - Zoomed)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Price ($)', fontsize=12)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('stock_prediction.png', dpi=300)
print("\n✅ Prediction chart saved as 'stock_prediction.png'!")
plt.show()

# Feature importance
print("\nTop 5 Most Important Features:")
coefficients = model.coef_
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Coefficient': coefficients
})
feature_importance['Abs_Coefficient'] = abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)

for idx, row in feature_importance.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Coefficient']:.6f}")

print("\n" + "="*60)
print("MODEL COMPLETE!")
print("="*60)