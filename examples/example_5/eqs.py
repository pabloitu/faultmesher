"""Convert the SURF input earthquake catalog to a .vtp for ParaView.

Reads ``synthetic_eqs.csv`` (x, y, depth_m) and writes ``earthquakes.vtp``.
"""
import numpy as np
import pandas as pd
import pyvista as pv


df = pd.read_csv("synthetic_eqs.csv")
xyz = df[["x", "y", "depth_m"]].to_numpy()

cloud = pv.PolyData(xyz)
cloud.point_data["depth_m"] = xyz[:, 2]
cloud.save("earthquakes.vtp")

print(f"wrote earthquakes.vtp: {len(xyz)} points")