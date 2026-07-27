import os
import json
import subprocess
import sqlite3
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import TimeSeriesSplit
from transformers import pipeline

app = FastAPI(title="Quant Dashboard")
sentiment_analyzer = pipeline("text-classification", model="ProsusAI/finbert")

def init_db():
    with sqlite3.connect("quant_history.db") as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS ai_model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                ticker TEXT,
                current_price REAL,
                ai_signal TEXT,
                confidence_pct REAL,
                backtest_mape REAL,
                volatility_regime TEXT
            )
        ''')

init_db()

def resolve_ticker(user_input: str) -> str:
    if len(user_input) <= 5 or ".NS" in user_input.upper() or ".BO" in user_input.upper():
        return user_input.upper()
    
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={user_input}"
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers)
        data = response.json()
        if data.get('quotes') and len(data['quotes']) > 0:
            return data['quotes'][0]['symbol']
    except Exception:
        pass
    return user_input.upper()

@app.get("/")
async def get_dashboard():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))

@app.get("/history")
async def get_history():
    try:
        with sqlite3.connect("quant_history.db") as conn:
            df = pd.read_sql_query("SELECT ticker, ai_signal, confidence_pct, timestamp FROM ai_model_runs ORDER BY id DESC LIMIT 5", conn)
        return JSONResponse(content=df.to_dict(orient="records"))
    except Exception:
        return JSONResponse(content=[])

@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    raw_input = await websocket.receive_text()
    ticker_symbol = resolve_ticker(raw_input)
    
    try:
        stock = yf.Ticker(ticker_symbol)
        hist = stock.history(period="1y")
        
        if hist.empty or len(hist) < 65:
            await websocket.send_text("REGIME: Error")
            await websocket.send_text("NLP: Ticker not found")
            await websocket.close()
            return

        current_price = hist['Close'].iloc[-1]
        train_data = hist['Close'].iloc[-60:-30].values
        test_data = hist['Close'].iloc[-30:].values
        
        X_train = np.arange(len(train_data)).reshape(-1, 1)
        backtest_model = LinearRegression().fit(X_train, train_data)
        
        X_test = np.arange(len(train_data), len(train_data) + len(test_data)).reshape(-1, 1)
        predictions = backtest_model.predict(X_test)
        
        mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100
        actual_trend = np.sign(test_data[-1] - test_data[0])
        pred_trend = np.sign(predictions[-1] - predictions[0])
        acc_label = "100%" if actual_trend == pred_trend else "0% (Miss)"
        
        await websocket.send_text(f"BACKTEST: Error: {mape:.2f}% | Trend Acc: {acc_label}")

        daily_returns = hist['Close'].pct_change().dropna()
        rolling_vol = daily_returns.rolling(window=10).std().dropna() * np.sqrt(252)
        
        sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        cum_ret = (1 + daily_returns).cumprod()
        max_dd = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min() * 100
        await websocket.send_text(f"METRICS: Sharpe: {sharpe_ratio:.2f} | Max DD: {max_dd:.1f}%")

        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(rolling_vol.values.reshape(-1, 1))
        current_vol = rolling_vol.values[-1]
        current_cluster = kmeans.predict([[current_vol]])[0]
        cluster_centers = kmeans.cluster_centers_.flatten()
        
        regime_label = "HIGH Volatility" if cluster_centers[current_cluster] == max(cluster_centers) else "LOW Volatility"
        await websocket.send_text(f"REGIME: {regime_label} ({current_vol*100:.1f}%)")

        news = stock.news
        sentiment_shift = 0.0
        nlp_label = "Neutral (No News)"

        if news:
            headlines = [article.get('title') for article in news[:5] if isinstance(article, dict) and article.get('title')]
            if headlines:
                nlp_results = sentiment_analyzer(headlines)
                score_sum = sum(res['score'] if res['label'] == 'positive' else -res['score'] for res in nlp_results)
                avg_sentiment = score_sum / len(nlp_results)
                
                sentiment_shift = avg_sentiment * 0.10  
                if avg_sentiment > 0.1: nlp_label = f"Bullish (+{avg_sentiment:.2f})"
                elif avg_sentiment < -0.1: nlp_label = f"Bearish ({avg_sentiment:.2f})"
                else: nlp_label = f"Neutral ({avg_sentiment:.2f})"
            
        await websocket.send_text(f"NLP: {nlp_label}")

        last_30_days = hist['Close'].tail(30).values
        model = LinearRegression().fit(np.arange(len(last_30_days)).reshape(-1, 1), last_30_days)
        baseline_return = (model.coef_[0] / current_price) * 252
        
        final_expected_return = baseline_return + sentiment_shift
        final_volatility = current_vol

        historical_list = last_30_days.flatten().tolist()
        await websocket.send_text(f"HIST:{json.dumps(historical_list)}")
        
        df = hist[['Close']].copy()
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['Daily_Return'] = df['Close'].pct_change()
        df['Volatility_10'] = df['Daily_Return'].rolling(window=10).std()
        df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
        df = df.dropna()
        
        features = ['SMA_10', 'Daily_Return', 'Volatility_10']
        X = df[features].iloc[:-1] 
        y = df['Target'].iloc[:-1] 
        
        tscv = TimeSeriesSplit(n_splits=3)
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X, y)
        
        importances = rf_model.feature_importances_
        imp_text = f"SMA: {importances[0]*100:.0f}% | Ret: {importances[1]*100:.0f}% | Vol: {importances[2]*100:.0f}%"
        
        today_features = df[features].iloc[-1:] 
        prediction = rf_model.predict(today_features)[0]
        probability = rf_model.predict_proba(today_features)[0]
        
        if prediction == 1:
            signal_text = f"BUY Signal ({probability[1]*100:.1f}%) | Drivers: {imp_text}"
        else:
            signal_text = f"SELL Signal ({probability[0]*100:.1f}%) | Drivers: {imp_text}"
            
        await websocket.send_text(f"ML SIGNAL: {signal_text}")
        
        executable_path = os.path.join(os.path.dirname(__file__), "..", "cpp_engine", "simulator.exe") 
        time_fraction = 100 / 252.0  
        input_data = f"{current_price} {final_expected_return} {final_volatility} {time_fraction} 10000\n"

        process = subprocess.Popen([executable_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        process.stdin.write(input_data)
        process.stdin.flush()

        for line in process.stdout:
            await websocket.send_text(line.strip())
            
        try:
            with sqlite3.connect("quant_history.db") as conn:
                db_signal = "BUY" if prediction == 1 else "SELL"
                db_conf = probability[1] * 100 if prediction == 1 else probability[0] * 100
                conn.execute('''
                    INSERT INTO ai_model_runs (ticker, current_price, ai_signal, confidence_pct, backtest_mape, volatility_regime)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (ticker_symbol, current_price, db_signal, db_conf, mape, regime_label))
        except Exception:
            pass
            
        process.wait()
        
    except Exception as e:
        pass
        
    await websocket.close()