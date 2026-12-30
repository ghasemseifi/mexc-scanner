# config.py
import os
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("MEXC_API_KEY")
API_SECRET = os.getenv("MEXC_API_SECRET")
SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"  # یا "30m" طبق نیازت
