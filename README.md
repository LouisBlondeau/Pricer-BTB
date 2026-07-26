# Option Pricer

An American & European vanilla options pricer in Python, built during my Portfolio Management internship at Banque Transatlantique as a personal point of comparison against Bloomberg's pricer.

The tool combines live market data, two pricing engines, closed-form and finite-difference Greeks, and a path simulation to visualise value and risk decay through time.

## Overview

The script prices vanilla equity options (European and American, calls and puts) using live data pulled from Yahoo Finance, and reports the option's key sensitivities alongside its value.

It includes:

- Black–Scholes–Merton closed-form pricing for European options
- Cox–Ross–Rubinstein binomial tree for American options, with early-exercise premium computed at every node
- Live spot price, risk-free rate (3-month T-Bill), and dividend yield fetched automatically — no stale or hand-typed inputs
- Closed-form Delta, Gamma, Theta for European options
- Finite-difference Delta, Gamma, Theta for American options, extracted directly from the CRR tree's geometry
- Risk-neutral GBM path simulation, with option value and Greeks recomputed at every point along the path
- Matplotlib plots of the simulated stock path and the corresponding Greeks evolution

The focus wasn't just on getting the right price — Bloomberg already does that — but on understanding the mechanics behind it: why European Greeks have closed forms and American ones don't, why the early-exercise boundary can't be differentiated analytically, and where the early-exercise premium actually comes from.

## Example of Use

American put, 1Y maturity, on Microsoft, strike $381:
Plug your desired option (put or call) : put
Plug you desired option type in (American or European) : American
Plug your desired underlying TICKER in : MSFT
Plug your desired EXPIRY in (date format: yyyy-mm-dd) : 2027-07-26
Plug your desired underlying VOLATILITY in (not in %) : 0.4
Plug your desired STRIKE in : 381
spot: 381.579 | t: 0.9973 | rf_rate: 0.03799 | div_yield: 0.0095
The American put price is: 54.66
Delta : -0.401 | Gamma : 0.00265 | Theta : -0.067

## Project Structure
option-pricer/
│
├── Pricer.py # Main script: input, pricing engines, Greeks, simulation, plotting
└── Option_Pricer.pdf # Full write-up: math derivations, code walkthrough, examples, limitations

## Installation

Clone the repository and install the dependencies:
git clone https://github.com/YOUR-USERNAME/option-pricer.git
cd option-pricer
pip install yfinance numpy pandas matplotlib scipy

## Running the Project
python Pricer.py

You'll be prompted for the option type, exercise style, ticker, expiry, volatility, and strike. Spot, risk-free rate, and dividend yield are fetched automatically.

## Limitations

- Volatility is a single user-supplied number — no implied-volatility surface, so skew and smile effects are ignored
- Dividend yield is modelled as flat and continuous, not as a schedule of discrete payments
- The 3-month T-Bill yield is used as the risk-free rate for every maturity, ignoring the term structure of interest rates
- No jumps or stochastic volatility — both engines inherit GBM's core assumptions
- Finite-difference Greeks for American options carry a small, unquantified discretisation bias at n=200 tree steps
- The path simulation draws exactly one GBM path — illustrative, not a Monte Carlo pricing estimator

## Technologies

Python · NumPy · Pandas · SciPy · Matplotlib · yfinance
