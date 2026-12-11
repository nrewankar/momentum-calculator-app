# Momentum scan - SP1500 - as of 2026-12-10

1471 tickers ranked from a 1490-name universe (252d lookback, 21d skip, 126d vol).

| # | Ticker | Score | P(t-252) | P(t-21) | 12-1 Ret | Daily s | Ann Vol | Max day | Jump share | FIP ID |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | CON | 3.84 | $19.23 | $42.61 | +121.5% | 1.99% | 31.6% | +11.5% | 0.14 | -0.121 |
| 2 | APLE | 3.83 | $10.88 | $20.08 | +84.6% | 1.39% | 22.1% | +4.2% | 0.07 | -0.113 |
| 3 | PEB | 3.40 | $11.16 | $22.22 | +99.1% | 1.84% | 29.2% | +7.7% | 0.11 | -0.212 |
| 4 | PAYO | 3.23 | $5.75 | $7.16 | +24.5% | 0.48% | 7.6% | +24.3% | 0.99 | -0.035 |
| 5 | MSGK | 3.20 | $170.11 | $316.48 | +86.0% | 1.70% | 26.9% | +16.3% | 0.24 | -0.048 |
| 6 | ACHC | 3.18 | $14.01 | $38.64 | +175.8% | 3.48% | 55.3% | +21.9% | 0.20 | -0.104 |
| 7 | DRH | 3.17 | $8.44 | $14.70 | +74.1% | 1.47% | 23.4% | +5.0% | 0.09 | -0.203 |
| 8 | VTRS | 3.15 | $10.87 | $20.72 | +90.7% | 1.82% | 28.8% | +9.0% | 0.13 | -0.082 |
| 9 | CAKE | 3.02 | $46.76 | $108.80 | +132.7% | 2.77% | 44.0% | +13.6% | 0.15 | -0.160 |
| 10 | INSW | 3.01 | $41.21 | $93.74 | +127.5% | 2.67% | 42.3% | +11.7% | 0.13 | -0.108 |
| 11 | MRNA | 2.97 | $28.24 | $250.83 | +788.2% | 16.73% | 265.6% | +177.0% | 0.47 | -0.056 |
| 12 | AAMI | 2.93 | $46.23 | $97.57 | +111.1% | 2.39% | 37.9% | +8.3% | 0.11 | -0.121 |
| 13 | LFST | 2.93 | $6.48 | $14.56 | +124.7% | 2.68% | 42.6% | +20.2% | 0.23 | -0.121 |
| 14 | VCTR | 2.86 | $61.28 | $125.88 | +105.4% | 2.32% | 36.8% | +6.8% | 0.09 | -0.121 |
| 15 | CBRL | 2.81 | $26.36 | $65.11 | +147.0% | 3.29% | 52.3% | +22.6% | 0.23 | -0.052 |
| 16 | VSTS | 2.79 | $7.13 | $14.37 | +101.5% | 2.29% | 36.4% | +29.0% | 0.36 | -0.100 |
| 17 | XHR | 2.75 | $13.33 | $22.22 | +66.7% | 1.53% | 24.2% | +4.9% | 0.09 | -0.147 |
| 18 | MPC | 2.68 | $188.02 | $388.47 | +106.6% | 2.50% | 39.7% | +7.4% | 0.10 | -0.130 |
| 19 | RHP | 2.63 | $87.76 | $138.53 | +57.9% | 1.39% | 22.0% | +4.5% | 0.10 | -0.121 |
| 20 | SN | 2.62 | $110.14 | $226.50 | +105.7% | 2.54% | 40.3% | +8.6% | 0.11 | -0.039 |

Full results: /home/runner/work/momentum-calculator-app/momentum-calculator-app/results/momentum_sp1500_2026-12-10.csv

CHECK FOR PENDING ACQUISITIONS - 2 of the top 20 have unusually low or collapsing volatility, which is what a stock pinned to a cash takeout price looks like:
  PAYO   rank   4 | ann vol   7.6% | last-21d vol   4.7% | ratio 0.62
  MRNA   rank  11 | ann vol 265.6% | last-21d vol  71.1% | ratio 0.27
  These are candidates to verify, not confirmed deals.

CHECK FOR EVENT SPIKES - 3 of the top 20 made much of their 12-1 move in one day or in lumps, which momentum research says tends not to continue:
  PAYO   rank   4 | biggest day  +24.3% | share of move 0.99 | FIP ID -0.035
  MRNA   rank  11 | biggest day +177.0% | share of move 0.47 | FIP ID -0.056
  VSTS   rank  16 | biggest day  +29.0% | share of move 0.36 | FIP ID -0.100
  Research the cause. Exclude only if the move was a one-off event.

## Hold the top 10 (weights proportional to score)

| # | Ticker | Weight | Last price |
|--:|:--|--:|--:|
| 1 | CON | 11.6% | $43.89 |
| 2 | APLE | 11.6% | $19.81 |
| 3 | PEB | 10.3% | $21.70 |
| 4 | PAYO | 9.8% | $7.20 |
| 5 | MSGK | 9.7% | $333.57 |
| 6 | ACHC | 9.6% | $34.67 |
| 7 | DRH | 9.6% | $14.78 |
| 8 | VTRS | 9.5% | $19.31 |
| 9 | CAKE | 9.1% | $101.25 |
| 10 | INSW | 9.1% | $104.74 |

Universe: 1471 scored, 0 screened out by the volatility filter, 19 without usable price history.
No usable price history: ACA, ADIG, CHEF, DV, FDXF, HLX, HONA, HZO, INDV, LXP, MBGL, MFP...
