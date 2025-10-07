# Stock Price Predictor - Machine Learning Model

A machine learning application that predicts stock closing prices using historical data and technical indicators. Built with Linear Regression and feature engineering techniques.

## Features
- **Interactive Stock Selection**: Choose any stock ticker for analysis
- **Machine Learning Prediction**: Uses Linear Regression to predict future prices
- **Technical Indicators**: Incorporates moving averages (5-day, 20-day, 50-day), volatility, and price changes
- **Performance Metrics**: Displays R² score, RMSE, and MAE for model accuracy
- **Visual Predictions**: Generates comparison charts of actual vs predicted prices
- **Feature Importance Analysis**: Shows which factors most influence price predictions

## Technologies Used
- **Python 3.13**
- **scikit-learn**: Machine learning algorithms
- **yfinance**: Historical stock data API
- **pandas**: Data manipulation and feature engineering
- **NumPy**: Mathematical operations
- **matplotlib**: Data visualization

## Installation

1. Clone this repository
2. Install required packages:
"```bash"
pip3 install yfinance pandas numpy scikit-learn matplotlib

## Usage
- bashpython3 stock_predictor.py
- Enter a stock ticker when prompted (e.g., AAPL, TSLA, MSFT) and the model will:

    - Download 5 years of historical data
    - Engineer features from the data
    - Train a machine learning model
    - Predict prices and show accuracy metrics
    - Generate visualization charts

## How It Works

1. **Data Collection:** Downloads 5 years of historical stock data
2. **Feature Engineering:** Creates technical indicators including:

    - Moving averages (5, 20, 50 day)
    - Volatility measures
    - Price change percentages
    - Volume changes

3. **Model Training:** Uses 80% of data for training, 20% for testing
4. **Prediction:** Linear Regression model predicts closing prices
5. **Evaluation:** Calculates R² score, RMSE, and MAE

## Model Performance
Typical results show:

- R² Score: 95-99% (explains most price variance)
- Average prediction error: $0.50-$2.00 depending on stock volatility
- Feature importance analysis reveals key price drivers

## Skills Demonstrated

1. Machine learning model development
2. Time series analysis
3. Feature engineering
4. Model evaluation and metrics
5. Data preprocessing and cleaning
6. API integration
7. Predictive analytics