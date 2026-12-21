"""Example experiment. Replace it with your own: run() gets the job file as a dict and returns numbers to compare."""
import math, random


def run(job, root, out):
    n = job["points"]
    if job["sampling"] == "random":
        rng = random.Random(job["seed"])
        points = [(rng.random(), rng.random()) for _ in range(n)]
    else:
        side = int(n ** 0.5)
        points = [((i + 0.5) / side, (j + 0.5) / side) for i in range(side) for j in range(side)]
    pi = 4 * sum(x * x + y * y <= 1 for x, y in points) / len(points)
    return {"pi": pi, "abs_error": abs(pi - math.pi)}
