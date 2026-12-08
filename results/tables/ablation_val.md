| Factor        | Setting                          | Outage   | Selection   | QoS Outage (%)   |   Mean SINR (dB) |   P5 SINR (dB) |   TP (Mbps) |
|:--------------|:---------------------------------|:---------|:------------|:-----------------|-----------------:|---------------:|------------:|
| reference     | discrete / rich / b / 21 layouts | cell     | best5       | 18.48 ± 0.31     |            11.85 |           0.56 |       312.5 |
| reference     | discrete / rich / b / 21 layouts | site     | best5       | 20.95 ± 0.44     |             7.89 |         -38.48 |       249.6 |
| reference     | discrete / rich / b / 21 layouts | cell     | last        | 19.48 ± 0.14     |            11.88 |           0.58 |       317.4 |
| reference     | discrete / rich / b / 21 layouts | site     | last        | 22.31 ± 0.41     |             7.84 |         -38.47 |       252.4 |
| actions       | continuous (18-dim Box)          | cell     | best5       | 18.57 ± 0.30     |            11.63 |           0.53 |       310.5 |
| actions       | continuous (18-dim Box)          | site     | best5       | 20.99 ± 0.37     |             8.12 |         -38.41 |       254.8 |
| actions       | continuous (18-dim Box)          | cell     | last        | 18.97 ± 0.18     |            11.74 |           0.54 |       311.1 |
| actions       | continuous (18-dim Box)          | site     | last        | 21.58 ± 0.46     |             8.17 |         -38.43 |       250.7 |
| observation   | old v2 (36-dim)                  | cell     | best5       | 19.11 ± 0.52     |            11.59 |           0.48 |       304.6 |
| observation   | old v2 (36-dim)                  | site     | best5       | 21.03 ± 0.41     |             7.7  |         -38.43 |       248.3 |
| observation   | old v2 (36-dim)                  | cell     | last        | 21.46 ± 0.31     |            11.41 |           0.3  |       299.6 |
| observation   | old v2 (36-dim)                  | site     | last        | 22.52 ± 0.94     |             7.52 |         -38.46 |       245   |
| reward        | a (absolute QoS + SINR + TP)     | cell     | best5       | 18.77 ± 0.73     |            12.11 |           0.78 |       319   |
| reward        | a (absolute QoS + SINR + TP)     | site     | best5       | 20.90 ± 0.29     |             8.17 |         -38.35 |       251.6 |
| reward        | a (absolute QoS + SINR + TP)     | cell     | last        | 19.94 ± 0.81     |            11.97 |           0.73 |       321.2 |
| reward        | a (absolute QoS + SINR + TP)     | site     | last        | 21.71 ± 0.26     |             8.06 |         -38.4  |       251.2 |
| reward        | c (a + P5 SINR)                  | cell     | best5       | 18.76 ± 0.57     |            12.08 |           0.74 |       319.1 |
| reward        | c (a + P5 SINR)                  | site     | best5       | 21.07 ± 0.38     |             8.16 |         -38.39 |       250.9 |
| reward        | c (a + P5 SINR)                  | cell     | last        | 20.12 ± 0.68     |            11.93 |           0.7  |       317.4 |
| reward        | c (a + P5 SINR)                  | site     | last        | 21.41 ± 0.58     |             8.21 |         -38.42 |       250.3 |
| train_layouts | 1 layout (seed 42)               | cell     | best5       | 19.40 ± 0.60     |            11.68 |           0.4  |       317.6 |
| train_layouts | 1 layout (seed 42)               | site     | best5       | 21.07 ± 0.34     |             8.06 |         -38.59 |       251.7 |
| train_layouts | 1 layout (seed 42)               | cell     | last        | 20.41 ± 0.35     |            11.57 |           0.28 |       318.7 |
| train_layouts | 1 layout (seed 42)               | site     | last        | 22.27 ± 0.66     |             8.18 |         -38.61 |       252.2 |
| train_layouts | 5 layouts (42, 101-104)          | cell     | best5       | 19.26 ± 0.34     |            11.45 |           0.41 |       312.1 |
| train_layouts | 5 layouts (42, 101-104)          | site     | best5       | 22.01 ± 1.09     |             7.05 |         -38.46 |       245.9 |
| train_layouts | 5 layouts (42, 101-104)          | cell     | last        | 20.90 ± 0.66     |            11.31 |           0.32 |       311.7 |
| train_layouts | 5 layouts (42, 101-104)          | site     | last        | 23.88 ± 1.26     |             6.86 |         -38.61 |       243.6 |
