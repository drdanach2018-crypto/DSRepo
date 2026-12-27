"""Colours shared by the interactive and the static charts.

The categorical order is chosen so that neighbouring colours stay distinguishable
with colour-vision deficiency; keep the order when adding series.
"""

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#a32526", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#257de0", "#0e3d7e"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}

PRIMARY, SECONDARY = CATEGORICAL[0], CATEGORICAL[1]
NEUTRAL = "#c2c2c2"
SURFACE = "#ffffff"
INK, INK_SOFT = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
