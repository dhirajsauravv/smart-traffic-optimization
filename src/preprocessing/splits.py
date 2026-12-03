"""Assign entire seeds to partitions; generalization uses only the held-out seed."""
import numpy as np
def partition(frame,c):
    seeds = c["seeds"]
    if len(set(seeds)) < 4:
        raise ValueError("Use at least four distinct label seeds")
    return np.select([frame.scenario.isin(c["unseen"]),frame.seed==seeds[-1],frame.seed==seeds[-2]],
                     ["unseen","test","validation"],default="train")

