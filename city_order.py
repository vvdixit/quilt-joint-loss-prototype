"""City-resolution event set (event_city.py): min-fill width with shocks as listed vs the best chain order found (chain_order.best_order). Run: python3 -I city_order.py data/usgs/usgs_centralasia_M5_1973_2025.csv > city_order.txt"""
import sys, runpy, math; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
g = runpy.run_path(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "event_city.py"), run_name="event_city")
from chain_order import best_order
for name in ("A", "B"):
    sh, w = best_order(g[name], tries=20, random_above=40)
    print(name, {k: round(v, 1) for k, v in w.items() if not k.startswith("random")}, "best", round(min(w.values()), 1), min(w, key=w.get), flush=True)
