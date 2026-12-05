import numpy as np, json

def main(inp):
    rng = np.random.default_rng(seed=42)
    points = rng.random((13, 2))
    pts = [[float(p[0]), float(p[1])] for p in points]
    content = json.dumps({"points": pts})
    return {"facts": {}, "files": {"construction.json": content}}
