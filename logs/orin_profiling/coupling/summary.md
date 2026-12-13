# Motion-computing coupling of APP-OP (Orin NX, auto-generated)

## CPU mapping

points (complexity x seed x speed x frequency): 432; recordings: ['high_s7', 'high_s8', 'high_s9', 'low_s7', 'low_s8', 'low_s9', 'medium_s7', 'medium_s8', 'medium_s9']

### Capacity throughput (median over repeats), by frequency

| kHz | q min over points | q max over points | spread (max-min)/median | corr(q, N) | P_in paced range W |
|---|---|---|---|---|---|
| 499200 | 13.0 | 13.4 | 2.5 % | +0.42 | 5.99-6.05 |
| 652800 | 16.9 | 17.4 | 2.7 % | +0.17 | 6.09-6.12 |
| 806400 | 20.9 | 21.5 | 2.9 % | +0.49 | 6.15-6.20 |
| 960000 | 25.0 | 25.5 | 1.8 % | +0.26 | 6.24-6.31 |
| 1036800 | 27.2 | 27.4 | 0.7 % | +0.39 | 6.24-6.32 |
| 1113600 | 28.9 | 29.5 | 2.1 % | +0.28 | 6.25-6.33 |
| 1267200 | 32.6 | 33.3 | 2.2 % | -0.15 | 6.26-6.36 |
| 1420800 | 36.2 | 37.3 | 2.9 % | +0.03 | 6.25-6.32 |
| 1574400 | 40.7 | 41.1 | 0.9 % | +0.22 | 6.26-6.34 |
| 1728000 | 44.4 | 44.8 | 1.0 % | +0.10 | 6.40-6.46 |
| 1881600 | 48.2 | 48.6 | 0.8 % | +0.15 | 6.67-6.72 |
| 1984000 | 49.8 | 51.2 | 2.6 % | +0.21 | 6.88-6.99 |

### Near the QoS boundary (all points at the frequency)

| kHz | points | median >= 25 | every repeat >= 25 | no queue growth (paced) | reliable | margin (per-repeat min) range |
|---|---|---|---|---|---|---|
| 806400 | 54 | 0 | 0 | 0 | 0 | -16.7% .. -14.2% |
| 960000 | 36 | 36 | 21 | 36 | 21 | -0.8% .. +1.7% |
| 1036800 | 18 | 18 | 18 | 18 | 18 | +7.1% .. +9.7% |
| 1113600 | 54 | 54 | 54 | 54 | 54 | +14.5% .. +17.7% |
| 1267200 | 18 | 18 | 18 | 18 | 18 | +29.6% .. +33.2% |

### Minimum QoS-feasible frequency per scene and speed (seed 7, full frequency grid)

| scene | speed m/s | N (median) | f_min median-criterion kHz | f_min reliable kHz | P_compute at reliable f W | energy per metre J/m | margin at reliable f |
|---|---|---|---|---|---|---|---|
| high | 0 | 781 | 960000 | 960000 | 6.31 | none | +0.01 |
| high | 1 | 20650 | 960000 | 960000 | 6.28 | 8.7 | +0.01 |
| high | 2 | 33726 | 960000 | 960000 | 6.28 | 5.3 | +0.01 |
| high | 3 | 50539 | 960000 | 960000 | 6.28 | 4.6 | +0.02 |
| high | 4 | 60390 | 960000 | 960000 | 6.28 | 4.7 | +0.02 |
| high | 5 | 69610 | 960000 | 1036800 | 6.29 | 5.4 | +0.07 |
| low | 0 | 349 | 960000 | 960000 | 6.24 | none | +0.01 |
| low | 1 | 18759 | 960000 | 1036800 | 6.28 | 8.7 | +0.09 |
| low | 2 | 29833 | 960000 | 1036800 | 6.26 | 5.3 | +0.10 |
| low | 3 | 38283 | 960000 | 1036800 | 6.27 | 4.6 | +0.08 |
| low | 4 | 52267 | 960000 | 960000 | 6.27 | 4.7 | +0.00 |
| low | 5 | 55520 | 960000 | 1036800 | 6.28 | 5.4 | +0.09 |
| medium | 0 | 530 | 960000 | 960000 | 6.26 | none | +0.01 |
| medium | 1 | 19819 | 960000 | 1036800 | 6.28 | 8.7 | +0.09 |
| medium | 2 | 34792 | 960000 | 960000 | 6.27 | 5.3 | +0.01 |
| medium | 3 | 46281 | 960000 | 1036800 | 6.28 | 4.6 | +0.10 |
| medium | 4 | 63363 | 960000 | 1036800 | 6.29 | 4.7 | +0.09 |
| medium | 5 | 63948 | 960000 | 960000 | 6.29 | 5.4 | +0.01 |

distinct reliable minimum frequencies: [960000, 1036800]; median-criterion: [960000]

## GPU mapping

points (complexity x seed x speed x frequency): 54; recordings: ['high_s7', 'low_s7', 'medium_s7']

### Capacity throughput (median over repeats), by frequency

| kHz | q min over points | q max over points | spread (max-min)/median | corr(q, N) | P_in paced range W |
|---|---|---|---|---|---|
| 499200 | 120.6 | 124.0 | 2.7 % | -0.76 | 6.81-6.89 |
| 1113600 | 131.6 | 133.4 | 1.4 % | -0.23 | 6.89-6.94 |
| 1984000 | 136.5 | 137.6 | 0.8 % | -0.24 | 7.73-7.93 |

### Near the QoS boundary (all points at the frequency)

| kHz | points | median >= 25 | every repeat >= 25 | no queue growth (paced) | reliable | margin (per-repeat min) range |
|---|---|---|---|---|---|---|
| 499200 | 18 | 18 | 18 | 18 | 18 | +344.3% .. +394.1% |
| 1113600 | 18 | 18 | 18 | 18 | 18 | +378.2% .. +430.8% |
| 1984000 | 18 | 18 | 18 | 18 | 18 | +414.2% .. +449.3% |

### Minimum QoS-feasible frequency per scene and speed (seed 7, full frequency grid)

| scene | speed m/s | N (median) | f_min median-criterion kHz | f_min reliable kHz | P_compute at reliable f W | energy per metre J/m | margin at reliable f |
|---|---|---|---|---|---|---|---|
| high | 0 | 781 | 499200 | 499200 | 6.84 | none | +3.94 |
| high | 1 | 20650 | 499200 | 499200 | 6.84 | 9.3 | +3.86 |
| high | 2 | 33726 | 499200 | 499200 | 6.83 | 5.6 | +3.82 |
| high | 3 | 50539 | 499200 | 499200 | 6.84 | 4.8 | +3.82 |
| high | 4 | 60390 | 499200 | 499200 | 6.84 | 4.9 | +3.77 |
| high | 5 | 69610 | 499200 | 499200 | 6.83 | 5.5 | +3.70 |
| low | 0 | 349 | 499200 | 499200 | 6.89 | none | +3.77 |
| low | 1 | 18759 | 499200 | 499200 | 6.84 | 9.3 | +3.91 |
| low | 2 | 29833 | 499200 | 499200 | 6.82 | 5.6 | +3.90 |
| low | 3 | 38283 | 499200 | 499200 | 6.82 | 4.8 | +3.92 |
| low | 4 | 52267 | 499200 | 499200 | 6.81 | 4.9 | +3.88 |
| low | 5 | 55520 | 499200 | 499200 | 6.82 | 5.5 | +3.88 |
| medium | 0 | 530 | 499200 | 499200 | 6.82 | none | +3.44 |
| medium | 1 | 19819 | 499200 | 499200 | 6.83 | 9.2 | +3.72 |
| medium | 2 | 34792 | 499200 | 499200 | 6.82 | 5.6 | +3.88 |
| medium | 3 | 46281 | 499200 | 499200 | 6.83 | 4.8 | +3.83 |
| medium | 4 | 63363 | 499200 | 499200 | 6.83 | 4.9 | +3.78 |
| medium | 5 | 63948 | 499200 | 499200 | 6.84 | 5.5 | +3.83 |

distinct reliable minimum frequencies: [499200]; median-criterion: [499200]

