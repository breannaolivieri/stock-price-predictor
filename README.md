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
```bash
pip3 install yfinance pandas numpy scikit-learn matplotlib
