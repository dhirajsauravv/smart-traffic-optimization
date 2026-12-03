# Smart Traffic Signal Optimization Using Machine Learning and SUMO

A CDAC Data Science and Artificial Intelligence project. Learn a signal-duration policy from controlled counterfactual SUMO experiments and evaluate it inside the same microscopic traffic simulator. The two supervised tasks predict the best evaluated duration with Random Forest and predict candidate traffic costs with XGBoost. **XGBoost is the proposed controller.** Fixed-time and demand-responsive rule-based controllers provide operational baselines.

## Start here

Open this repository in VS Code. Read the [full experiment results](reports/full-results.md), open the [EDA notebook](notebooks/01_eda.ipynb), then launch the dashboard. The repository ships measured smoke and full-profile observations, labels, fitted pipelines and an executable network. Use `python main.py dashboard --profile full` to explore the larger experiment. The [validation ledger](TASKS.md) records implementation checks and the [data dictionary](reports/data-dictionary.md) defines populations and units.

**Measured full-profile result.** Random Forest recorded the lowest mean waiting time (46.34 s/vehicle) and highest throughput (1,511 vehicles/hour) across 120 closed-loop runs. XGBoost averaged 52.86 s/vehicle, compared with 57.87 for fixed-time and 55.11 for the rule-based controller. Its throughput was lower than both baselines and it left more vehicles unfinished. The [scenario-level report](reports/full-results.md) examines this trade-off.

### Windows and Conda

1. Install the Windows SUMO binaries, including netconvert, SUMO-GUI and the Python tools. The tested version is 1.28.0. [Official SUMO downloads](https://sumo.dlr.de/docs/Downloads.php)
2. In a Miniconda Prompt or PowerShell with Conda initialized, create the environment from the project root.
3. In VS Code, choose **Python: Select Interpreter** and select `smart-traffic`. Choose the same kernel for the notebooks. The Python TraCI library is loaded from the matching SUMO installation.

```powershell
conda env create -f environment.yml
conda activate smart-traffic
# Set this for the current shell if the SUMO installer did not configure it.
$env:SUMO_HOME = "C:\Program Files (x86)\SUMO"
$env:Path = "$env:SUMO_HOME\bin;$env:Path"
python main.py setup
python main.py dashboard
```

For an existing activated environment, `python -m pip install -r requirements.txt` installs the Python dependencies. The actual experiment versions and hashes are recorded in the [full manifest](data/results/full/manifest.json) and [smoke manifest](data/results/smoke/manifest.json). Use the matching Python and Scikit-learn versions for serialized models, or rerun training with your environment. Project-local packages under .deps are supported as a fallback after the active environment's packages. Nothing needs to be installed into global Python.

### Commands

Run commands from this directory. All output paths are resolved from the repository root. Generated outputs of the same profile are replaced on a rerun. Copy a profile's outputs before experimenting if you want to retain an earlier run.

```powershell
python main.py generate-network
python main.py generate-traffic --scenario moderate --seed 11
sumo-gui -c simulation/routes/traffic.sumocfg
python main.py collect-data
python main.py generate-labels
python main.py eda
python main.py train
python main.py evaluate
python main.py simulate --scenario heavy --seed 701 --controller xgb --gui
python main.py dashboard
python -m unittest discover -s tests -v
```

```powershell
# Rebuild network, demand, observations, both label tables, EDA, models and closed-loop results.
python main.py smoke

# Larger CPU experiment. Allow substantially longer for replay.
python main.py full

# Inspect full results in the dashboard.
python main.py dashboard --profile full

# Execute the four notebooks and save actual outputs.
python scripts/run_notebooks.py
```

Individual commands accept `--profile smoke|full` and `--config path/to/experiment.json`. Use the supplied JSON as a template. Profile entries override top-level settings. The dashboard's configuration export is also accepted. The notebooks open on the full profile. Set `$env:TRAFFIC_PROFILE = "smoke"` to analyze the smaller dataset.

## Architecture

| Module | Responsibility |
|---|---|
| configs/default.json | Network, ten demand scenarios, green limits, objective, seeds and budgets |
| src/simulation | Compile and check the junction, write routes, own TraCI, aggregate subscribed vehicle data |
| src/controllers | Common duration request interface, feasibility, fallback and timed phase transitions |
| src/data_collection | Episode sampling, deterministic replay, paired rollouts, raw CSV and labels |
| src/features and src/preprocessing | Shared decision-time feature encoder and seed partitions |
| src/models | Grouped model selection, pipeline serialization and held-out prediction diagnostics |
| src/evaluation | Closed-loop metrics, paired comparisons, figures and measured results report |
| dashboard | Six Streamlit pages, per-session live worker, playback and configuration |
| simulation/routes | Ready-to-open default GUI configuration and route file |
| simulation/scenarios | Per-scenario and seed-specific immutable demand during a comparison |
| data, models, reports | Experiments separated by profile, fitted artifacts and plots |
| notebooks | EDA, leakage checks, supervised duration learning and predicted cost optimization |

### 1. Build and verify the intersection

Four 300 m roads feed a signal-controlled junction at 12.5 m/s (45 km/h). Each origin has two incoming lanes and two outgoing lanes. Lane width defaults to 3.2 m. Generate nodes, edges and twelve explicit connections and invoke netconvert with left-hand traffic. One lane serves left/straight and the other serves protected right turns. Parse the compiled link indices and final internal lanes, then check every simultaneous green movement against SUMO's junction request matrix. A missing movement or conflict aborts generation. This conservative single-approach sequence is straightforward to audit and can sacrifice capacity compared with verified simultaneous opposing phases. [SUMO network format](https://sumo.dlr.de/docs/Networks/SUMO_Road_Networks.html)

The green order is north, east, south, west. Each green is followed by 3 s yellow and 2 s all red. Green defaults are 10–60 s. Every approach gets a turn, including an empty approach. The safety scheduler reserves clearance and minimum service time for the remaining approaches before each red deadline. All policies share this constraint. Models return durations or costs. The scheduler alone selects the verified program phase. The logs include requested and applied times, candidate costs and overrides.

### 2. Generate and measure traffic

Hourly rates are in NESW order. Scenario IDs are low, moderate, heavy, morning, evening, ns, ew, surge, asymmetric and varying. Morning and evening have directional peaks. Surge changes intensity over a subwindow. Varying applies a directional sinusoidal multiplier. Generate a seeded Poisson proposal process and thin it to the desired intensity, or use regularly spaced proposals. A local random generator selects a vehicle class and left/straight/right movement from the origin's weights. Write all routes in departure order, including a horizon of additional demand for late decision rollouts. Main episodes still stop at their configured cutoff.

Car, motorcycle, bus, truck and auto-rickshaw parameters are synthetic. The optional vehicle_parameters JSON object accepts six positive numbers per class in the same order as the defaults. Inspect the per-class length, speed, acceleration, deceleration, gap and following time in src/simulation/demand.py. Motorcycles retain lane-based following. Auto-rickshaws use passenger-vehicle dynamics with custom dimensions. Calibration would require local traffic counts, turning counts, trajectories and saturation-flow observations.

TraCI runs at 1 Hz. A junction context subscription retrieves vehicles throughout the intersection network. Each five-second snapshot carries episode identity. On-road waiting is integrated once per second. Current and accumulated vehicle waits remain separate snapshot fields. Disabling teleportation keeps severe queues visible. All controllers compare against identical route files. Scheduled insertion times and vehicles missing at the cutoff reveal admission delays.

### 3. Construct supervised targets

At a green decision, record the state and previous applied actions. For each feasible candidate, simulate the same 120 s horizon, apply the candidate first and use the same rule-based continuation. Reload the original SUMO configuration and seed and replay the exact action history to restore the decision. A fingerprint checks vehicle positions, speeds, waits, time loss, snapshots, history and service ages. Repeating one candidate at the first labeled decision in every episode checks the resulting outcome as well. Replay trades CPU time for auditable restoration of hidden simulator state.

Let H be horizon seconds, W the integral of halted **plus pending** vehicles, Q the integral of incoming halted vehicles, F the longest observed approach wait, C the number of horizon completions and U the unfinished and pending vehicles at horizon end. The default normalized objective is

```text
0.40 * W / (H * 30) + 0.30 * Q / (H * 20)
+ 0.20 * U / max(1, C + U) + 0.10 * F / 120 + 0.10 * U / 20
```

The configurable terminal_weight defaults to 0.10. The final backlog surcharge discourages deferring congestion beyond the horizon. Weights and reference scales are engineering design choices. Waiting includes pending and outgoing traffic while queue length is incoming only. The terms can be correlated. Test alternative weights and saturation levels in sensitivity studies.

Dataset A (states.csv) stores one best evaluated duration per state. Dataset B (actions.csv) stores the same state with each candidate and measured component outcomes. The winner is the minimum-cost evaluated feasible action, with shorter duration breaking ties. It is conditional on the sampled future and continuation rule.

### 4. Train and deploy

At decision time the shared encoder uses current conditions and up to four earlier periodic samples. It computes queue growth, rolling volumes, waits, speeds and entry rates, vehicle mix, directional imbalance and an axis demand ratio. A pipeline transform aligns the upcoming approach and its successor across compass directions. For cost prediction it adds queued vehicles per proposed green second and interactions of duration with opposing queue and recent arrivals. Encoders and median imputers fit inside the training folds. Training uses an explicit feature list derived from the state table. All candidate outcomes, labels, metadata and IDs are excluded.

Known-scenario episodes split by seed. The penultimate seed is validation and the final seed is test. Reserved scenarios use only the final held-out seed and are reported as a separate generalization panel. Hyperparameter selection uses GroupKFold over training seeds and MAE. A mean-duration regressor benchmarks RF. RF predicts seconds and the scheduler rounds to a feasible action. XGBoost predicts normalized cost for each candidate. Low regression error, good action ranking and low closed-loop delay answer different questions. Inspect all three.

**Smoke profile:** two known scenarios, one reserved scenario, five label seeds, up to four decisions per episode and candidates 10, 30 and 60 s. **Full profile:** ten scenarios, eight label seeds, six candidate durations and 480 s episodes. Asymmetric and varying are held out. Both profiles compare four controllers on ten scenarios. Smoke uses evaluation seeds 701 and 702. The final full comparison uses three independent evaluation seeds (801–803) reserved after the pilot. Change evaluation_seeds for more replications. A single CPU thread is used per model search. The full profile uses bounded sampling and sequential counterfactual runs.

### 5. Interpret the outputs

- [Full experiment report](reports/full-results.md), [full run-level results](data/results/full/evaluation.csv), [full scenario means and variability](data/results/full/summary.csv) and [full regression metrics](data/results/full/metrics.csv).
- [Smoke experiment report](reports/smoke-results.md) and [EDA interpretation](reports/figures/smoke/observations.txt).
- [Controller runs](data/results/smoke/evaluation.csv), [scenario means and standard deviations](data/results/smoke/summary.csv), [paired improvements](data/results/smoke/improvement.csv) and [signal decisions](data/results/smoke/decisions.csv).
- [Regression and cross-validation metrics](data/results/smoke/metrics.csv), [held-out predictions](data/results/smoke/predictions.csv), [action ranking and regret](data/results/smoke/rankings.csv) and [feature importances](data/results/smoke/importance.csv).
- [Figures](reports/figures/smoke) show distributions, correlations, predicted versus observed, residuals and scenario comparisons.

Mean waiting is computed over vehicles exposed in the evaluation window, including unfinished vehicles. Completed-trip travel time uses only window completions. Pending vehicles have zero on-road waiting until insertion. Read pending counts, insertion delays and terminal backlog alongside the waiting metric. Standard deviations use variation across seeds. Two evaluation seeds characterize this smoke experiment only.

### 6. Operate the dashboard

Overview explains the architecture and displays measured outputs. Live simulation runs one subprocess per session with a unique folder, private TraCI connection and atomic JSON status exchange. Pause/resume/stop commands and a heartbeat keep Streamlit reruns independent of simulation stepping. A worker whose dashboard disappears exits after 45 seconds without a heartbeat. Each worker saves a replay CSV and decision log in its session folder under .runtime. Recorded-observation playback displays real phase and approach measurements from the collection dataset. Live frames also carry vehicle positions. Data analytics filters by scenario. Model analytics explains the selected candidate. Controller comparison downloads per-seed tables. Configuration edits affect the next live run and can be exported for CLI experiments. Missing model files remove the corresponding live choices.

### Troubleshooting and limitations

- If Python launches the Microsoft Store alias, activate Conda and run `where.exe python`. In VS Code select the environment interpreter.
- If netconvert or TraCI is missing, check `$env:SUMO_HOME`, `where.exe netconvert` and `python main.py setup`. Keep the binary and its Python tools from the same SUMO release.
- Generate the network before routes. Use a writable project directory. If a replay fingerprint differs, keep the seed and configuration, check the binary version in the manifest and regenerate the experiment.
- When Windows Application Control blocks compiled libraries in a project-local pip target, use packages already installed in an approved Conda environment. Ask the system administrator to approve missing compiled dependencies if required.
- If a model artifact is incompatible with your package versions, rerun `python main.py train` and `python main.py evaluate`. Load Joblib artifacts only from a trusted experiment.
- Runs model a single junction with perfect simulated detectors, lane-based mixed traffic and generic emissions. Small datasets can overweight rare episodes or favor one duration. Real deployment requires field calibration, detector uncertainty testing, independent safety review and broader trials.
- Useful extensions include validated simultaneous nonconflicting phases, pedestrian service, noisy detector inputs, repeated future-demand rollouts per state and confidence intervals from more independent seeds.

