# Controller experiment · full

6336 snapshots cover 66 episodes. Mean sampled queues range from 3.84 vehicles (low) to 70.70 (heavy). 1670 approach observations exceed the upper queue IQR fence. The most frequent lowest-cost duration is 10 s across 196 decision states and 1000 candidate evaluations. Ties select the shorter duration.

10 evaluation scenarios × 3 fresh demand seeds × four controllers. Each run lasted 480 s including 120 s of warm-up. The table averages the matched scenario-seed runs with equal weight.

| Controller | Mean wait (s/vehicle) | Queue (vehicles) | Throughput (veh/h) | Mean unfinished |
|---|---:|---:|---:|---:|
| fixed | 57.87 | 40.79 | 1394.7 | 99.7 |
| rf | 46.34 | 33.71 | 1511.0 | 86.3 |
| rule | 55.11 | 39.71 | 1427.0 | 93.6 |
| xgb | 52.86 | 38.39 | 1323.3 | 104.5 |

rf recorded the lowest mean wait. rf had the highest throughput and rf left the fewest trips unfinished.

## Paired results

Against fixed, XGBoost had lower average waiting in 22 of 30 pairs. Mean paired waiting improvement was 10.09%. Its weakest pair was varying, seed 802, with -13.54% waiting improvement.
In that pair, XGBoost averaged 10.0 s per green versus 30.0 s for fixed, completed 109 versus 131 trips in the window, and left 79 versus 61 vehicles unfinished.

Against rule, XGBoost had lower average waiting in 19 of 30 pairs. Mean paired waiting improvement was 4.70%. Its weakest pair was varying, seed 802, with -23.59% waiting improvement.
In that pair, XGBoost averaged 10.0 s per green versus 33.1 s for rule, completed 109 versus 124 trips in the window, and left 79 versus 62 vehicles unfinished.

## Decision diagnostics

The duration model used 196 labeled states across all partitions. The cost table had 1000 candidate outcomes. Mean held-out test regret was 0.0807 normalized cost units. The deployed cost model chose the following green durations (seconds × decisions): 10 × 692, 20 × 149, 30 × 13, 40 × 1.

The cost model used 4 distinct durations under the common safety constraints.

Labels minimize a 120-second weighted objective by default. Evaluation measures individual traffic outcomes across an episode. A model can rank a candidate well and still increase mean waiting in closed loop. Each state uses one realized demand continuation. Decision regret measures ranking quality on those continuations. Inspect the held-out scenario panel and paired run variability before drawing general conclusions.

The scenario summary provides sample standard deviations across seeds. Per-seed improvements are paired. Blank percentages indicate a zero or unavailable baseline.
