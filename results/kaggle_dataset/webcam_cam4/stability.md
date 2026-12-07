# Stability check

20 calibrations on random 60-photo subsets of 121 photos; image coverage 41% (10x10 grid); 4 run(s) diverged (fx off by >25%).

Spread = 1.4826 x median absolute deviation (robust standard deviation).

| parameter | median | spread | relative spread |
|---|---|---|---|
| fx | 1103.17 | 23.36 | 2.12% of fx - UNSTABLE |
| fy | 1111.44 | 23.54 | 2.13% of fx - UNSTABLE |
| cx | 324.63 | 17.95 | 1.63% of fx - UNSTABLE |
| cy | 210.18 | 11.17 | 1.01% of fx - UNSTABLE |
| k1 | +0.0465 | +0.0312 | 67% - UNSTABLE |
| k2 | -0.1854 | +0.5655 | 305% - UNSTABLE |
| p1 | -0.0135 | +0.0041 | 30% - stable |
| p2 | +0.0174 | +0.0035 | 20% - stable |
| k3 | +0.0000 | +0.0000 | - - fixed at 0 |
