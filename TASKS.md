# Implementation plan and validation ledger

Build a reproducible vertical slice first. Validate the compiled intersection, observe one seeded episode and branch its decisions before fitting a model. Fit and compare controllers on the smoke budget, then run the larger profile. Run commands below from the repository root using the selected Conda interpreter.

| Phase | Implementation and check | Reproduce |
|---|---|---|
| 1 · Environment | Inspected the existing Git repository and preserved helloworld.py, VS Code settings and the adjacent SUMO examples. Found SUMO/netconvert 1.28.0 and the matching TraCI tools. CDAC Conda supplied NumPy, Pandas and sklearn. Installed missing packages under an ignored project-local directory. Windows blocked a compiled library when that directory took precedence over Conda. Loading the approved environment packages first passed imports. | `python main.py setup` |
| 2 · Intersection | Compiled twelve explicit LHT movements. Initial checks identified split internal lanes on right turns. Resolved those through the junction and verified actual conflict bits before building four protected groups. Confirmed the standalone configuration starts in the protected program. | `python main.py generate-network` |
| 3 · Demand | Seeded heterogeneous arrivals with four independent turn distributions and ten demand patterns. SUMO loaded the generated routes. An initial 180-second moderate standalone check inserted 65 vehicles and completed 35. This was a development run before adding the demand tail used by counterfactual branches. | `python main.py generate-traffic --scenario moderate --seed 11` |
| 4 · TraCI | Subscribed to network-wide vehicle states and insertion/completion events. Checked lifecycle cleanup on a deliberately raised error. Collected true five-second snapshots and cumulative metrics. | `python main.py collect-data` |
| 5 · Baselines | Fixed and rule-based policies use the same feasible action set and clearance scheduler. Verified service deadlines and bounded durations from the recorded decision logs. | `python main.py simulate --controller rule` |
| 6 · Targets | Replayed previous actions from seed and compared state fingerprints for every candidate. Repeated a candidate at each episode's first sampled state. A pilot sampled only two approaches when every other decision was selected. The corrected smoke profile labels four consecutive eligible decisions. | `python main.py generate-labels` |
| 7 · EDA and features | Generated measured plots and interpretations. Checked inputs against the decision-time schema, training/holdout seed separation, action grouping and four-direction coverage. | `python main.py eda` and `notebooks/02_feature_engineering.ipynb` |
| 8 · Duration regression | Compared a mean dummy regressor and RF using seed-grouped folds. Serialized training-only encoding, imputation and the fitted forest. Scored validation, test and unseen scenarios. | `python main.py train` and `notebooks/03_random_forest.ipynb` |
| 9 · Cost regression | Tuned XGBoost with grouped folds and computed action-ranking correlations and measured regret. The initial smoke model always chose 10 s. Added upcoming-approach features and candidate-duration interactions to share evidence across directions. The revised smoke model used 10 and 30 s. | `python main.py train` and `notebooks/04_xgboost.ipynb` |
| 10 · Inference | Both pipelines receive live state only at decision boundaries. Tested feasible rounding, inference failure with rule fallback and a real closed-loop XGBoost run. | `python main.py simulate --controller xgb --scenario heavy --seed 701` |
| 11 · Evaluation | Paired four controllers on the same route file, seed and window. Retained pending delays and unfinished vehicles. Validated conservation of scheduled smoke demand, clearance timing and held-out prediction reproduction. | `python main.py evaluate` |
| 12 · Dashboard | Rendered six pages in Streamlit AppTest. Tested live worker pause/resume/stop in an independent process. Verified the actual launcher via its local health endpoint after explicitly disabling Streamlit development mode for the local package layout. | `python main.py dashboard` |
| 13 · Tests and documentation | Executed the four notebooks with real kernels. SUMO-GUI loaded the generated configuration, started and exited at its cutoff. Recorded measured results, model diagnostics, instructions, units, assumptions and limitations. | `python -m unittest discover -s tests -v` and `python scripts/run_notebooks.py` |

## Experiment profiles

- Smoke is the reproducible end-to-end check. Run `python main.py smoke`. It uses 11 label episodes, 44 decision states and 132 counterfactual actions. Its evaluation covers 80 controller runs.
- Full exercises longer episodes and a wider training distribution. Run `python main.py full`. The final comparison uses independent seeds 801–803 across ten scenarios.
- The generated reports and manifests contain the measured outcomes and exact runtime versions. Initial development checks above are explicitly identified separately from the delivered experiments.


## Final verification

Both profiles completed. Full collection produced 6,336 observations, 196 labeled decisions and 1,000 evaluated actions. The final evaluation completed 120 runs on ten scenarios and three reserved seeds. All 18 tests passed in 87.6 seconds, including the full and smoke artifact checks. All four notebooks executed against the full dataset. All 36 hashes in the full experiment manifest matched the delivered files. See [measured results](reports/full-results.md).
