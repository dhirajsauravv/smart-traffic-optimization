"""Decision-relative features shared by fitted regression pipelines."""
from src.utils.config import DIRECTIONS

def align_to_service(frame):
    """Express direction-specific demand relative to the upcoming green.

    The same fitted sklearn pipeline calls this function on stored and live
    states. Interaction features use only the proposed duration and current
    measurements. They give a small tree an explicit way to share evidence
    between approaches.
    """
    import numpy as np
    import pandas as pd

    row = np.arange(len(frame))
    approach = frame["upcoming"].to_numpy(dtype=int)
    derived = {}
    for field in ("count", "queue", "density", "wait", "max_wait", "arrivals", "departures", "red_age"):
        matrix = frame[[d + "_" + field for d in DIRECTIONS]].to_numpy()
        derived["served_" + field] = matrix[row, approach]
        derived["next_" + field] = matrix[row, (approach + 1) % 4]
    opposing_queue = frame["total_queue"].to_numpy() - derived["served_queue"]
    derived["other_queue"] = opposing_queue
    if "candidate" in frame:
        green = frame["candidate"].to_numpy()
        derived["queue_per_green_second"] = derived["served_queue"] / green
        derived["other_queue_times_green"] = opposing_queue * green
        derived["served_arrivals_times_green"] = derived["served_arrivals"] * green
    return pd.concat([frame, pd.DataFrame(derived, index=frame.index)], axis=1)
