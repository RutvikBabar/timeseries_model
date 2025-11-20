import sys
import time
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("talk")

c = {
    'price': '#E5E5E5', 
    'bull': '#00E676', 
    'bear': '#FF1744',
    'vol_garch': '#FF9100', 
    'vol_ewma': '#2979FF',
    'bg': '#121212', 
    'grid': '#333333'
}

class VolatilityModel:
    def __init__(self, ticker="^GSPC", years=4):
        self.ticker = ticker
        self.start = (datetime.now() - timedelta(days=years*365)).strftime('%Y-%m-%d')
        self.df = None

    def get_data(self):
        for _ in range(3):
            try:
                t = yf.Ticker(self.ticker)
                self.df = t.history(start=self.start, interval="1d", auto_adjust=True)
                if not self.df.empty: break
            except:
                time.sleep(2)
        
        if self.df is None or self.df.empty:
            sys.exit(1)

        self.df['ret'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        self.df.dropna(inplace=True)

    def run_stats(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(self.df['ret'], order=(1, 0, 1)).fit()
            
        self.df['mean_signal'] = model.fittedvalues
        self.df['resid'] = model.resid

        am = arch_model(self.df['resid'] * 100, vol='Garch', p=1, q=1, dist='Normal')
        res = am.fit(disp='off')
        
        self.df['garch_vol'] = res.conditional_volatility / 100
        self.df['ewma_vol'] = self.df['ret'].ewm(span=32).std()

    def plot(self):
        fig = plt.figure(figsize=(16, 10), facecolor=c['bg'])
        gs = gridspec.GridSpec(3, 1, height_ratios=[2, 1, 1.5], hspace=0.3)

        ax1 = plt.subplot(gs[0])
        ax1.set_facecolor(c['bg'])
        ax1.plot(self.df.index, self.df['Close'], color=c['price'], lw=1.5, label='Price')
        
        threshold = self.df['garch_vol'].quantile(0.85)
        mask = self.df['garch_vol'] > threshold
        ax1.fill_between(self.df.index, self.df['Close'].min(), self.df['Close'].max(), 
                        where=mask, color=c['bear'], alpha=0.15, label='High Vol Regime')
        
        ax1.set_title(f"{self.ticker} Market Regime", color='white', fontsize=16, fontweight='bold')
        ax1.tick_params(colors='white')
        ax1.legend(facecolor=c['bg'], labelcolor='white', loc='upper left')
        ax1.grid(color=c['grid'])

        ax2 = plt.subplot(gs[1])
        ax2.set_facecolor(c['bg'])
        ax2.axhline(0, color='white', lw=0.5, alpha=0.3)
        ax2.fill_between(self.df.index, self.df['ret'], 0, color='#424242', alpha=0.5, label='Noise (Returns)')
        ax2.plot(self.df.index, self.df['mean_signal'], color='#00E5FF', lw=1.2, label='Signal (ARIMA)')
        
        ax2.set_title("Signal Extraction", color='white', fontsize=14)
        ax2.tick_params(colors='white')
        ax2.legend(facecolor=c['bg'], labelcolor='white')
        ax2.grid(color=c['grid'])

        ax3 = plt.subplot(gs[2])
        ax3.set_facecolor(c['bg'])
        ax3.plot(self.df.index, self.df['garch_vol']*100, color=c['vol_garch'], lw=1.5, label='GARCH')
        ax3.plot(self.df.index, self.df['ewma_vol']*100, color=c['vol_ewma'], lw=1.5, ls='--', alpha=0.8, label='EWMA')
        
        ax3.set_title("Volatility", color='white', fontsize=14)
        ax3.tick_params(colors='white')
        ax3.legend(facecolor=c['bg'], labelcolor='white')
        ax3.grid(color=c['grid'])

        plt.show()

if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "^GSPC"
    m = VolatilityModel(sym)
    m.get_data()
    m.run_stats()
    m.plot()
