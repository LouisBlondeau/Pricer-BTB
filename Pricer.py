# IMPORT LIBRARIES

import yfinance as yf
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import time


#----------------------- USER PLUGS ITS PARAMETERS IN (SO THAT HE HAS NOTHING TO CODE) ----------------------------------

user_option = input("Plug your desired option (put or call) : ")

user_type = input("Plug you desired option type in (American or European) : ")

user_ticker = input("Plug your desired underlying TICKER in : ")

user_expiry = input("Plug your desired EXPIRY in (date format: yyyy-mm-dd) : ")
expiry_date = datetime.datetime.strptime(user_expiry, "%Y-%m-%d")
t = (expiry_date - datetime.datetime.now()).days / 365

user_vol = input("Plug your desired underlying VOLATILITY in (not in %) : ")
vol = float(user_vol)

user_strike = input("Plug your desired STRIKE in : ")
strike = float(user_strike)

start_time = time.time()

# --------------------------------------------------------------------------------------------
# Download historical stock prices
# --------------------------------------------------------------------------------------------

df = yf.download(user_ticker, period='5y', interval='1d', auto_adjust=False)["Close"]
df = df.dropna() #spot prices are NA on holidays (since no trading)
spot = df.iloc[-1].iloc[0]

# ------------------------------------------- DRIFT (HISTORICAL) --------------------------------------------------

log_returns = np.log(df/df.shift(1))
drift_daily = log_returns.mean()
drift = drift_daily.iloc[0]*252


# ------------------------------------------ RISK FREE RATE --------------------------------------------------

data_rf_rate = yf.download("^IRX", period="5d", interval="1d", auto_adjust=False)["Close"] #annual yield of 3-month U.S. Treasury bill.
rf_rate = data_rf_rate.iloc[-1].iloc[0] / 100


# ------------------------------------------- DIVIDEND YIELD --------------------------------------------------

ticker_obj = yf.Ticker(user_ticker)

raw_q = ticker_obj.info.get('dividendYield', 0)

if raw_q is not None:
    div_yield = raw_q / 100
else:
    div_yield = 0

print("Checking yfinance is working: ")
print("spot:", spot, "| t:", t, "| rf_rate:", rf_rate, "| div_yield:", div_yield)


# -------------------- FUNCTIONS FOR PRICING ------------------------------------

# ANALYTICAL BSM PRICE FUNCTION FOR EU OPTIONS

def black_scholes_price(option_type="call", S0=100, K=100, T=1, r=0.035, sigma=0.2, q=0):

    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)
    else:
        price = S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    return price


# COX-ROSS RUBINSTEIN FOR AMERICAN OPTIONS (CAN ALSO BE USED FOR EU OPTIONS)

def CRR_price(style="am", option_type="call", S0=100, K=100, T=1, r=0.035, sigma=0.2, q=0, n=252):

    dt = T / n

    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u

    p = (np.exp((r - q) * dt) - d) / (u - d)
    p_inv = 1 - p
    discount_factor = np.exp(-r * dt)

    j = np.arange(n + 1)
    S_T = S0 * (u ** (n - j)) * (d ** j)

    if option_type == "call":
        v = np.maximum(S_T - K, 0.0)
    else:
        v = np.maximum(K - S_T, 0.0)

    for i in range(n - 1, -1, -1):
        v = discount_factor * (p * v[:i + 1] + p_inv * v[1:i + 2])

        if style == "am":
            jj = np.arange(i + 1)
            s_i = S0 * (u ** (i - jj)) * (d ** jj)
            exercise = np.maximum(s_i - K, 0.0) if option_type == 'call' else np.maximum(K - s_i, 0.0)
            v = np.maximum(v, exercise)

    return v[0]


# -------------------- GREEKS FUNCTIONS ------------------------------------

# Closed-form BSM Greeks -> used directly for European options.
# Theta is returned PER YEAR (divide by 365 to get per-day decay)


def bsm_greeks(option_type="call", S=100, K=100, T=1, r=0.035, sigma=0.2, q=0):

    if T <= 1e-6:
        if option_type == "call": #just before maturity, delta = 0 (OTM) or 1 (ITM) if call and -1 (ITM) or 0 (OTM) if put
            price = max(S - K, 0.0)
            delta = 1.0 if S > K else 0.0
        else:
            price = max(K - S, 0.0)
            delta = -1.0 if S < K else 0.0
        return price, delta, 0.0, 0.0

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)

    gamma = np.exp(-q * T) * pdf_d1 / (S * sigma * np.sqrt(T))

    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = np.exp(-q * T) * norm.cdf(d1)
        theta = (-S * np.exp(-q * T) * pdf_d1 * sigma / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)
                 + q * S * np.exp(-q * T) * norm.cdf(d1))
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
        theta = (-S * np.exp(-q * T) * pdf_d1 * sigma / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)
                 - q * S * np.exp(-q * T) * norm.cdf(-d1))

    return price, delta, gamma, theta


# Finite-difference Greeks -> used for American options.
# n is smaller here purely for speed, since this gets called 4x per point on the path (mid, S+h, S-h, T-dt).

def crr_greeks(option_type="call", S=100, K=100, T=1, r=0.035, sigma=0.2, q=0, n=252):

    if T <= 1 / 252: #just before maturity, delta = 0 (OTM) or 1 (ITM) if call and -1 (ITM) or 0 (OTM) if put
        price = CRR_price("am", option_type, S, K, max(T, 1e-6), r, sigma, q, n)
        if option_type == "call":
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if S < K else 0.0
        return price, delta, 0.0, 0.0

    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    p_inv = 1 - p
    disc = np.exp(-r * dt)

    j = np.arange(n + 1)
    S_T = S * (u ** (n - j)) * (d ** j)
    v = np.maximum(S_T - K, 0.0) if option_type == "call" else np.maximum(K - S_T, 0.0)

    V1 = V2 = None
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:i + 1] + p_inv * v[1:i + 2])
        jj = np.arange(i + 1)
        s_i = S * (u ** (i - jj)) * (d ** jj)
        exercise = np.maximum(s_i - K, 0.0) if option_type == "call" else np.maximum(K - s_i, 0.0)
        v = np.maximum(v, exercise)
        if i == 2:
            V2, S2 = v.copy(), s_i.copy()   # nodes: uu, ud, dd
        if i == 1:
            V1, S1 = v.copy(), s_i.copy()   # nodes: u, d

    price = v[0]

    delta = (V1[0] - V1[1]) / (S1[0] - S1[1]) #v(u)-v(d)/S(u)-S(d)

    gamma = ((V2[0] - V2[1]) / (S2[0] - S2[1]) - (V2[1] - V2[2]) / (S2[1] - S2[2])) / (0.5 * (S2[0] - S2[2])) #formula: gamma with finite difference in CRR

    theta = (V2[1] - price) / (2 * dt) #v(ud) = v0 (same spot, 2 steps later in time), we isolate time's effect on option's value

    return price, delta, gamma, theta


# -------------------- PATH SIMULATION + PLOTTING ------------------------------------

def simulate_and_plot(option_type, style, S0, K, T, r, sigma, q, n_steps=252, seed=None):
    """
    style: "American" or "European"
    Simulates ONE GBM path for the underlying from now to expiry, then re-prices the option and its Greeks at every point along that path.

    Figure 1: the simulated stock path (with strike as reference line)
    Figure 2: option value / delta / gamma / theta along that same path
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    times = np.linspace(0, T, n_steps + 1)          # elapsed time, in years
    tau = np.maximum(T - times, 1 / 252)            # remaining time to maturity, floored at 1 day


    # simulate the path
    Z = rng.standard_normal(n_steps)
    S_path = np.empty(n_steps + 1)
    S_path[0] = S0
    for i in range(n_steps):
        S_path[i + 1] = S_path[i] * np.exp((drift - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[i])

    # --- re-price + Greeks at each point along the path ---
    values = np.empty(n_steps + 1)
    deltas = np.empty(n_steps + 1)
    gammas = np.empty(n_steps + 1)
    thetas = np.empty(n_steps + 1)



    for i in range(n_steps + 1):
        if style == "American":
            v, d, g, th = crr_greeks(option_type, S_path[i], K, tau[i], r, sigma, q)
        else:
            v, d, g, th = bsm_greeks(option_type, S_path[i], K, tau[i], r, sigma, q)
        values[i], deltas[i], gammas[i], thetas[i] = v, d, g, th/365

    # --- Figure 1: stock path ---
    plt.plot(times,S_path,label='Spot price')
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.axhline(y=strike,color="red",label="Strike price",linestyle="--")
    plt.legend()
    plt.title("Random GBM Path for stock's value")



    # --- Figure 2: Option's value and Greeks over time
    plt.figure(figsize=(8, 8))

    plt.subplot(2, 2, 1)
    plt.plot(times, values, label='Option Value',color="green")
    plt.xlabel("Time")
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(times, deltas, label='Delta',color="blue")
    plt.xlabel("Time")
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(times, gammas, label='Gamma',color="red")
    plt.xlabel("Time")
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(times, thetas, label='Theta',color="orange")
    plt.xlabel("Time")
    plt.legend()

    plt.show()

    end_time = time.time()

    return f"Code fully ran in {end_time - start_time} seconds"


# -------------------------------------- COMPUTATION -------------------------------------------

if user_type == "American":

    if user_option == "put":
        American_put = CRR_price(style="am", option_type="put", S0=spot, K=strike, r=rf_rate, sigma=vol, q=div_yield, T=t)
        Delta_put_AM = crr_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[1]
        Gamma_put_AM = crr_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[2]
        Theta_put_AM = crr_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[3]/365
        print("----------------------------------------------------------")
        print(f"The American put price is: {American_put}")
        print(f"Delta : {Delta_put_AM} | Gamma : {Gamma_put_AM} | Theta : {Theta_put_AM}")


    else:
        American_call = CRR_price(style="am", option_type="call", S0=spot, K=strike, r=rf_rate, sigma=vol, q=div_yield, T=t)
        Delta_call_AM = crr_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[1]
        Gamma_call_AM = crr_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[2]
        Theta_call_AM = crr_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield, n=252)[3]/252
        print("----------------------------------------------------------")
        print(f"The American call price is: {American_call}")
        print(f"Delta : {Delta_call_AM} | Gamma : {Gamma_call_AM} | Theta : {Theta_call_AM}")

else:

    if user_option == "put":
        EU_put = black_scholes_price(option_type="put", S0=spot, K=strike, r=rf_rate, sigma=vol, q=div_yield, T=t)
        Delta_put_EU = bsm_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[1]
        Gamma_put_EU = bsm_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[2]
        Theta_put_EU = bsm_greeks(option_type="put", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[3]/252
        print("----------------------------------------------------------")
        print(f"The EU put Black Scholes price is: {EU_put}")
        print(f"Delta : {Delta_put_EU} | Gamma : {Gamma_put_EU} | Theta : {Theta_put_EU}")

    else:
        EU_call = black_scholes_price(S0=spot, K=strike, r=rf_rate, sigma=vol, q=div_yield, T=t)
        Delta_call_EU = bsm_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[1]
        Gamma_call_EU = bsm_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[2]
        Theta_call_EU = bsm_greeks(option_type="call", S=spot, K=strike, T=t, r=rf_rate, sigma=vol, q=div_yield)[3]/252
        print("----------------------------------------------------------")
        print(f"The EU call Black Scholes price is: {EU_call}")
        print(f"Delta : {Delta_call_EU} | Gamma : {Gamma_call_EU} | Theta : {Theta_call_EU}")


# -------------------------------------- PLOTS -------------------------------------------

simulate_and_plot(user_option, user_type, spot, strike, t, rf_rate, vol, div_yield, n_steps=252, seed=None)
