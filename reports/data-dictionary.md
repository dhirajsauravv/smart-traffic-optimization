# Data dictionary

All times are simulation seconds at the end of a one-second SUMO step unless identified as a decision boundary. Each observation and decision has scenario, seed, episode and time. Profile directories keep experiments separate. CSV uses a header row and blank numeric cells for undefined quantities.

## Incoming approach observations

Prefixes N, E, S and W denote the origin of the incoming road. Each approach has two lanes. Road length for density and occupancy is the compiled lane length, which excludes the interior of the junction.

| Suffix | Unit | Measurement |
|---|---|---|
| count | vehicles | Vehicles currently on the incoming edge |
| queue | vehicles | Halting count, speed below 0.1 m/s |
| queue_m | m, summed across lanes | For each occupied queue, stop-line distance to the back bumper of the farthest halted vehicle. Includes gaps and moving vehicles within that span. Empty lanes contribute zero |
| density | vehicles/lane-km | Count divided by total incoming lane-kilometres |
| occupancy | percent | Sum of vehicle lengths divided by total incoming lane length, multiplied by 100. Spatial estimate |
| speed | m/s | Arithmetic mean over vehicles on the approach. Empty edge records zero and count identifies emptiness |
| wait | vehicle-seconds | Sum of current uninterrupted waiting durations over present vehicles |
| max_wait | s | Longest current uninterrupted wait on that approach |
| accumulated | vehicle-seconds | Sum of SUMO accumulated waiting for present vehicles. Memory exceeds the episode and branch horizon |
| arrivals, departures | vehicles/s | Changes in incoming edge vehicle ID sets over the most recent sampling interval. Exiting the incoming edge counts as a departure |
| red_age | s | Time since last green service. Starts at zero at episode initialization |
| car, motorcycle, bus, truck, auto | vehicles | Counts on this approach at the observation instant |

## Intersection observations

| Field | Meaning |
|---|---|
| phase, elapsed | Program index 0–11 and seconds elapsed. Each NESW approach has green, yellow, all-red in order |
| total_count, total_queue | Active vehicles in the network, and halted vehicles on incoming lanes respectively |
| current_wait | Sum of current vehicle waits across the network, in seconds |
| total_wait | Episode integral of on-network halted vehicle count at 1 Hz in vehicle-seconds. Read the final value or subtract window endpoints |
| departed, arrived | Cumulative vehicles inserted and trips completed, using SUMO terminology |
| throughput | Cumulative completions divided by elapsed time, scaled to vehicles/hour |
| time_loss | Sum of latest sampled cumulative SUMO time loss per vehicle, including the last observed value for completed trips, in seconds |
| travel_s | Mean insertion-to-completion time in seconds for completed trips |
| co2_mg_s | Sum of reported instantaneous vehicle CO₂ rates in mg/s. SUMO emission classes are generic |
| pending | Vehicles scheduled before the timestamp that have not entered |

## Supervised datasets

states.csv has one row per sampled decision. actions.csv repeats that state for every evaluated duration. Join on episode and time. Only the state-table feature columns enter the duration model. The cost model adds candidate (s). ID, time, scenario, seed, labels and outcome columns are excluded from the feature list.

| Field | Meaning |
|---|---|
| upcoming | NESW index of the green about to start |
| density, ns_ew_ratio, imbalance | Mean approach density, smoothed axis count ratio and absolute axis difference divided by total count plus one |
| *_rolling | Mean of the latest four available periodic observations including the current observation if on a sampling tick |
| *_growth | Queue change since the oldest buffered observation per elapsed second |
| *_share | Proportion of each class on the approach, zero when empty |
| best_green | Lowest-cost evaluated feasible duration in seconds, shortest wins ties |
| candidate, cost | Evaluated green duration and dimensionless normalized objective |
| wait_vehicle_s, queue_vehicle_s | One-second integrated halted plus pending count, and integrated incoming halting count |
| completed, deficit | Horizon completions, and fraction of available trips unfinished at horizon end |
| max_wait_s, terminal | Maximum observed current approach wait in seconds, and terminal on-network plus pending vehicles |

## Closed-loop evaluation

The window is (warmup, seconds]. The denominator for avg_wait, avg_time_loss and p95_wait is the set of vehicles present or completing during the window plus vehicles still pending at cutoff. Pending vehicles accumulate zero on-road waiting until insertion. Their direct insertion delay and unfinished backlog are reported separately.

| Field | Population and unit |
|---|---|
| total_wait, avg_wait, p95_wait | Integrated on-network halted vehicle-seconds and per-window-vehicle mean and 95th percentile in seconds |
| avg_queue, max_queue | Window mean and maximum incoming halted vehicles |
| avg_travel | Full insertion-to-completion seconds among trips completing within the window. These trips can start before warm-up |
| avg_time_loss, total_time_loss | One-second differences of observed per-vehicle cumulative SUMO time loss in the window, averaged over window vehicles or summed. Final substep at removal can be unavailable |
| throughput, completed | Completed trips during the window per hour and absolute count |
| unfinished, pending | All vehicles due before cutoff minus all completions since episode start, and due-but-uninserted subset |
| avg_insertion_delay | Actual minus scheduled departure in seconds, among vehicles inserted within window |
| pending_delay_s | Sum of elapsed delay for vehicles still waiting to enter at cutoff |
| max_wait | Largest current uninterrupted wait on any approach during window, seconds |
| co2_g | Integrated network CO₂ over window, grams |

The mean/std table aggregates seeds within each scenario. Positive paired improvement means lower cost or higher throughput/completions. Percentages with zero baselines are undefined. Model regression errors have units of seconds for RF and normalized objective units for XGBoost. Regret uses observed costs from the same state.


## Pipeline-derived service features

The preprocessing pipeline indexes the NESW measurements by upcoming to produce served_* and next_* counts, queues, densities, waits, current flow rates and red ages. other_queue is total_queue minus the served queue. The cost model also computes queue_per_green_second, other_queue_times_green and served_arrivals_times_green from the proposed action. These fields are computed identically at fit and predict time. They contain no measured future outcomes.
