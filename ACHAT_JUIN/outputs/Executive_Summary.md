# Executive Procurement Summary
## Objective
Evaluate the optimal purchasing structure (FLAT vs PRIME) and hedging overlays for 18,000 MT of Soybean Oil.

## Final Recommendations based on Risk Appetite
- **Conservative** (Minimizes Worst-Case Scenario): `FLAT_Now`
- **Balanced** (Tradeoff Expected metrics vs Risk): `FLAT_Now`
- **Aggressive** (Minimizes Expected Average Cost): `FLAT_Now`

## Strategy Quantitative Rankings
```text
                       Expected_Cost  Median_Cost     Std_Dev       VaR_95      CVaR_95  Best_Case_5pct
Strategy                                                                                               
PRIME_Wait               1247.884069  1231.279141  256.774599  1698.295126  1844.756508      861.900570
PRIME_Full_Basis_Now     1164.876267  1142.203884  257.662841  1625.004146  1774.943259      781.711393
FLAT_Now                 1098.000000  1098.000000    0.000000  1098.000000  1098.000000     1098.000000
PRIME_Basis_25pct_Now    1227.132118  1207.612355  252.038950  1673.311773  1819.851814      847.836432
PRIME_Basis_50pct_Now    1206.380168  1184.053914  250.592502  1651.588037  1799.803339      831.609297
PRIME_Basis_75pct_Now    1185.628217  1163.076167  252.491791  1634.320350  1784.801037      810.083246
PRIME_Long_Call          1535.284184  1612.890681  135.638878  1639.136457  1639.136457     1252.398190
PRIME_Call_Spread        1391.326668  1416.679323  209.980318  1767.202265  1917.141378     1056.186832
PRIME_Collar             1170.156254  1201.728678   60.842126  1227.974454  1227.974454     1095.697134
```

## Methodology Used
1. Analyzed historical FLAT and PRIME components.
2. Filtered available option chain strikes and modeled specific structural hedges (Long Call, Call Spread, Collar).
3. Simulated 10,000 futures and basis paths utilizing a Geometric Brownian Motion model for CBOT coupled with a shock-correlated stochastic drift.
4. Stress-tested the system logically by manually injecting macro dislocations ('Combined_Bad_Stress', 'Basis_Widening').
5. Unified risk logic across distributions outputting to normalized expected costs and VaR tails.
