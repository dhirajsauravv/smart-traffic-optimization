# Controller experiment · smoke

396 snapshots cover 11 episodes. Mean sampled queues range from 11.66 vehicles (moderate) to 15.50 (surge). 95 approach observations exceed the upper queue IQR fence. The most frequent lowest-cost duration is 10 s across 44 decision states and 132 candidate evaluations. Ties select the shorter duration.

10 evaluation scenarios × 2 fresh demand seeds × four controllers. Each run lasted 180 s including 20 s of warm-up. The table averages the matched scenario-seed runs with equal weight.

| Controller | Mean wait (s/vehicle) | Queue (vehicles) | Throughput (veh/h) | Mean unfinished |
|---|---:|---:|---:|---:|
| fixed | 29.91 | 16.53 | 711.0 | 55.7 |
| rf | 23.05 | 13.32 | 770.6 | 53.0 |
| rule | 27.22 | 15.86 | 741.4 | 54.4 |
| xgb | 23.67 | 13.66 | 763.9 | 53.4 |

rf recorded the lowest mean wait. rf had the highest throughput and rf left the fewest trips unfinished.

## Paired results

Against fixed, XGBoost had lower average waiting in 20 of 20 pairs. Mean paired waiting improvement was 19.80%. Its weakest pair was ns, seed 701, with 4.33% waiting improvement.
In that pair, XGBoost averaged 11.8 s per green versus 30.0 s for fixed, completed 32 versus 28 trips in the window, and left 43 versus 47 vehicles unfinished.

Against rule, XGBoost had lower average waiting in 16 of 20 pairs. Mean paired waiting improvement was 9.32%. Its weakest pair was low, seed 702, with -78.02% waiting improvement.
In that pair, XGBoost averaged 11.8 s per green versus 10.0 s for rule, completed 7 versus 10 trips in the window, and left 14 versus 11 vehicles unfinished.

## Decision diagnostics

The duration model used 44 labeled states across all partitions. The cost table had 132 candidate outcomes. Mean held-out test regret was 0.0702 normalized cost units. The deployed cost model chose the following green durations (seconds × decisions): 10 × 206, 30 × 17.

The cost model used 2 distinct durations under the common safety constraints.

Labels minimize a 120-second weighted objective by default. Evaluation measures individual traffic outcomes across an episode. A model can rank a candidate well and still increase mean waiting in closed loop. Each state uses one realized demand continuation. Decision regret measures ranking quality on those continuations. Inspect the held-out scenario panel and paired run variability before drawing general conclusions.

The scenario summary provides sample standard deviations across seeds. Per-seed improvements are paired. Blank percentages indicate a zero or unavailable baseline.
