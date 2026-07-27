# 📊 AI Quant Market Simulator

A real-time AI-powered quantitative finance platform that combines **Machine Learning**, **Natural Language Processing**, and a **high-performance C++ Monte Carlo simulation engine** to analyze stock market data and generate probabilistic price forecasts through an interactive web dashboard.

![Dashboard Demo](demo.png)

---

## 🚀 Features

- 📈 **Random Forest Classifier:** Predicts short-term BUY/SELL signals using engineered financial features. Displays confidence scores and feature importance.
- 📰 **FinBERT Sentiment Analysis:** Analyzes real-time financial news headlines using the FinBERT transformer model. Incorporates market sentiment into expected return estimation.
- 📊 **Market Regime Detection:** Uses K-Means clustering to classify current market volatility into High and Low volatility regimes.
- ⚡ **High-Performance Monte Carlo Simulation:** Native C++ implementation for fast Geometric Brownian Motion (GBM) simulations. Streams simulation results to the frontend through WebSockets.
- 📉 **Historical Backtesting:** Performs baseline forecasting using Linear Regression. Computes MAPE and trend validation metrics.
- 💾 **Prediction History:** Stores every prediction in SQLite for auditing and future analysis.
- 🌐 **Interactive Dashboard:** Real-time visualization using Chart.js. Live updates powered by FastAPI WebSockets.

---

## 🏗 System Architecture

```text
                 Yahoo Finance
                       │
                       ▼
             Historical Market Data
                       │
      ┌────────────────┼────────────────┐
      ▼                ▼                ▼
Random Forest      FinBERT NLP      K-Means
Classifier        Sentiment Model   Clustering
      │                │                │
      └────────────┬───┴────────────────┘
                   ▼
        Market Forecast Generation
                   │
                   ▼
      C++ Monte Carlo Simulation
                   │
                   ▼
      FastAPI + WebSocket Streaming
                   │
                   ▼
      Interactive Chart.js Dashboard
```

---

## 🤖 AI / Machine Learning Models

| Model | Purpose |
|--------|---------|
| **Random Forest** | Predict stock movement direction (BUY / SELL) |
| **FinBERT** | Financial news sentiment analysis |
| **K-Means** | Market volatility regime detection |
| **Linear Regression** | Baseline forecasting & backtesting |
| **Monte Carlo (GBM)** | Probabilistic stock price simulation |

---

## 🛠 Tech Stack

| Category | Technologies |
|---|---|
| **Backend** | Python, FastAPI, WebSockets, Uvicorn |
| **AI / ML** | Scikit-learn, Hugging Face Transformers (FinBERT) |
| **Quantitative Math** | C++ (Native Monte Carlo Engine), Geometric Brownian Motion |
| **Data & Storage** | yfinance, pandas, NumPy, SQLite |
| **Frontend** | HTML5, CSS3, JavaScript, Chart.js |

---

## 📂 Project Structure

```text
.
├── main.py                  # FastAPI backend & AI pipeline
├── index.html               # Interactive dashboard
├── requirements.txt         # Python dependencies
├── quant_history.db         # SQLite prediction history
├── plot_simulations.m       # MATLAB visualization script
└── cpp_engine/
    ├── simulator.cpp        # Monte Carlo simulation engine
    └── simulator.exe        # Compiled executable
```

---

## ⚙️ How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/ai-quant-market-simulator.git
cd ai-quant-market-simulator
```
*(Note: Replace `<your-username>` with your actual GitHub username)*

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Compile the Monte Carlo Engine
```bash
g++ -O2 -o cpp_engine/simulator.exe cpp_engine/simulator.cpp
```

### 4. Start the FastAPI Server
```bash
uvicorn main:app --reload
```

### 5. Open the Dashboard
Visit `http://localhost:8000` in your browser. Enter any supported ticker (e.g., `AAPL`, `MSFT`, `RELIANCE.NS`, `TCS.NS`, `BAJAJ-AUTO.NS`) and click **Analyze & Simulate**.