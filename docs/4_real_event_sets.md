# Step 4 · Real pools from public hazard data

**Question this step answers:** on pools built from real hazard records (earthquakes, typhoons, hurricanes, floods), is
exact computation practical, or is simulation the right tool?

**In plain words:** each script turns a public hazard catalogue into an *event-loss table*: a list of simulated events,
each with an annual rate and the payout steps it triggers in each pool member (country, state, province or county). The
number of members one event pays is its *footprint*. The exact solver adds up every outcome without sampling error, but
the size of its largest intermediate table grows with how many members events tie together. The outputs report that table
as a *width in bits*: width w means about 2^w entries, so 18.6 bits is about 400,000 entries (seconds on a laptop) and
58 bits is about 3 × 10^17 (out of reach). The finding of this step is simple: **footprint size decides**. Where events pay
one to three neighbouring members, the exact pass takes seconds; at realistic triggers, real sub-national pools have
events that commonly pay six or more members (up to 129 US counties), and simulation is the right method. There the exact solver serves as the
reference on narrower versions of the pool. Terms are defined in [GLOSSARY.md](GLOSSARY.md).

All triggers here are *proxy* triggers built by us from public data (a shaking index, a wind index), not the ADB bond's
parametric index or any programme's actual loss model.

## Data and licences

| Folder / file | Source | Licence | In the package? |
| --- | --- | --- | --- |
| `data/usgs/` | USGS ComCat earthquakes, M ≥ 5, 1973–2025 (Central Asia; India region 6–38°N 68–98°E) | US public domain | yes |
| `data/india/` | geoBoundaries India ADM1 (states), ADM2 (districts) | ADM1 CC BY 2.5 IN; ADM2 ODbL | yes |
| `data/philippines/` | geoBoundaries Philippines ADM2 (provinces) | CC BY 3.0 IGO | yes |
| `data/noaa/` | NOAA HURDAT2 Atlantic best tracks 1851–2025 | US public domain | yes |
| `data/census/` | US Census Bureau 2024 county gazetteer | US public domain | yes |
| `data/ibtracs/ibtracs.WP.list.v04r01.csv` | IBTrACS v04r01 western Pacific (115 MB), from NOAA NCEI | public domain | **no: download** (README gives the URL); `phl_elt.npz` is derived from it and included |
| `data/floods/dfo_india.geojson` | Dartmouth Flood Observatory archive, India records | scholarly research and education | **no: download** (README says how); only `flood_footprints.txt` is included |

The derived event-loss tables `india_elt*.npz`, `phl_elt.npz`, `us_elt.npz` and `us_elt_b3.npz` are included, so every
analysis below runs without rebuilding a catalogue.

## Run it

From inside `quilt_prototype/` with the `.venv` active. Every script prints to the screen; write to a new file name and
compare with the saved output. Scripts that read `data/` directly must be run with `python3 -I` (the downloads are
treated as untrusted). Times are from a check run on the M2 laptop, partly with several jobs at once; idle runs are faster.

**Central Asia, six countries, earthquakes** (Turkmenistan, Afghanistan, Uzbekistan, Tajikistan, Kyrgyzstan, Kazakhstan):

```bash
python3 -I event_set.py data/usgs/usgs_centralasia_M5_1973_2025.csv > my_event_set.txt            # about 1 min
python3 -I event_set_elim.py data/usgs/usgs_centralasia_M5_1973_2025.csv > my_event_set_elim.txt  # about 1-1.5 min
python3 -I dependence_uncertainty.py data/usgs/usgs_centralasia_M5_1973_2025.csv > my_dep.txt     # about 2 min
python3 -I usgs_pool.py data/usgs/usgs_centralasia_M5_1973_2025.csv 4.60 > my_usgs_pool.txt        # several minutes; matches usgs_pool.txt
python3 -I usgs_pool.py data/usgs/usgs_centralasia_M5_1973_2025.csv > my_usgs_pool_t039.txt        # trigger calibrated to 3.9%; matches usgs_pool_t039.txt
```

Both event-set scripts build a 50,000-year stochastic catalogue (about 2 million events) first, then the three pool
models; `event_set_elim.py` repeats model A by exact elimination. `usgs_pool.py` takes the trigger as an optional second argument (see Caveats).

**India, 36 states and union territories, earthquakes.** The included tables are enough for everything except the first line:

```bash
# rebuild the table (about 2.5 min); WRITES india_elt.npz into the package folder, so run it in a copy of the folder
python3 -I india_event_set.py data/india/geoBoundaries-IND-ADM1_simplified.geojson data/usgs/usgs_india_M5_1973_2025.csv
#   a third argument sets the trigger, e.g. 6.25 -> writes india_elt_t6.25.npz
python3 india_trigger_width.py > my_itw.txt                    # widths at triggers 5.25 / 5.75 / 6.25; about 1.5 min
python3 india_full_exact.py india_elt_t6.25.npz > my_ife.txt   # higher trigger: full exact vs simulation; about 1.5 min
python3 india_event_exact.py > my_iee.txt                      # calibrated trigger: width search only; about 2-3 min
python3 india_hybrid.py > my_ih.txt                            # about 13 min; WRITES india_hybrid.npz (read by the next line)
python3 india_condmc_main.py > my_icm.txt                      # conditional MC as the method; a few minutes
python3 -I india_exact4.py data/india/geoBoundaries-IND-ADM1_simplified.geojson > my_ie4.txt  # map-based shock families; several minutes
```

**Philippines, 25-province typhoon programme** (proxy of the GSIS / World Bank parametric programme):

```bash
# needs the IBTrACS download; about 14 min; WRITES phl_elt.npz (run in a copy)
python3 -I phl_typhoon.py data/philippines/geoBoundaries-PHL-ADM2_simplified.geojson data/ibtracs/ibtracs.WP.list.v04r01.csv
python3 phl_analysis.py phl_elt.npz > my_phl.txt               # width search alone took 1,123 s (about 19 min); add 'notries' to shorten it
```

**United States, 231 coastal counties Texas to Maine, hurricanes:**

```bash
# about 2 min; WRITES us_elt.npz (run in a copy). B=200 reproduces the saved table (the script's default is B=400)
python3 -I us_hurricane.py data/census/2024_Gaz_counties_national.zip data/noaa/hurdat2-1851-2025-02272026.txt B=200
python3 us_width.py > my_us_width.txt                          # widths of the 255-vector subset (us_elt_b3.npz, made with B=3); a few minutes or more
python3 phl_analysis.py us_elt.npz nowidth > my_us_analysis.txt  # simulation only; long (not timed in our check)
```

**India, districts, floods** (needs the DFO download): `python3 -I flood_footprints.py
data/india/geoBoundaries-IND-ADM2_simplified.geojson data/floods/dfo_india.geojson` (one line, seconds to minutes).

## What you should see

**Central Asia** (`event_set.txt`, `event_set_elim.txt`). The event-loss table has 0.180 paying events a year in 129
distinct step vectors; multi-country events occur 0.0273 times a year (106 vectors, 15 footprints). Exact elimination of
model A: width 18.6 bits, 1.18 s CPU for the loss distribution and every allocation; three-year 99.5% TVaR USD 138.2m,
P(≥ 2 countries exhausted) 2.71e-04, allocations (USD m) Tur 3.7, Afg 27.1, Uzb 34.9, Taj 30.5, Kyr 29.9, Kaz 12.0.
A plain simulation check (2,000,000 terms, 4.3 s) gives TVaR 138.1m and 2.73e-04 ± 1.2e-05, so simulation is also
adequate here. What the exact pass adds is a noise-free comparison of model classes: model C (one severity law per
country for all its events) is off by −11.1% on TVaR, −56.8% on P(≥ 2 exhausted) and −37.2% to +28.8% on allocations;
model B (one shock type per footprint) by −1.3%, +5.3% and −6.4% to +3.2%.

**India earthquakes.** At the calibrated trigger t1 = 5.25 (`india_event_set.txt`): 493 vectors, 415 of them multi-unit,
largest footprint 10 units; width 58.0 bits (`india_event_exact.txt`), so no full exact pass. Raising the trigger shrinks
footprints and width (`india_trigger_width.txt`): t1 5.75 gives largest footprint 6 and 30.2 bits; t1 6.25 gives 5 and
13.9 bits. At 6.25 (`india_full_exact.txt`) the exact pass takes 4.08 s against about 23 s for plain simulation and 6.3 s
for conditional Monte Carlo (every share within max(1%, USD 0.1m)). At 5.25, `india_hybrid.txt` does the local part
exactly (11.6 bits) and conditions on at most one wide event: 751.8 s in all, TVaR 225.76m; plain simulation needs about
393 s. `india_condmc_main.txt`: conditional MC reference TVaR 246.63m (the hybrid is −8.5%), every share to 1% in about
128 s. On the map-based families with caps of 4 (`india_exact4.txt`), all three families are exact (widths 16.3, 23.2,
20.9 bits); neighbourhood shocks raise P(≥ 10 exhausted) 419 times over independence (1.6626e-04 against 3.9638e-07).

**Philippines** (`phl_typhoon.txt`, `phl_analysis.txt`): 1,584 vectors (1,543 multi-unit), footprint size median 6, max 14;
best width 82.4 bits. Every share within 1%: plain simulation about 11.4 s, conditional simulation about 83.7 s.

**US hurricanes** (`us_hurricane.txt`, `us_width.txt`, `us_analysis.txt`): 8,957 vectors, footprints median 9, 90th
percentile 25, max 129. On the 255-vector subset, width falls with the largest footprint kept: all 66.6 bits, ≤ 20
counties 49.1, ≤ 10 26.9, ≤ 5 9.5. Every share within 1%: plain simulation about 186 s, conditional about 2,391 s.

**India floods** (`flood_footprints.txt`): 285 events 1985–2021 over 735 districts; districts per event median 24, 90th
percentile 97, max 324; only 8% of events cover three districts or fewer. No pool was built.

**Dependence from short records** (`dependence_uncertainty.txt`, trigger 4.60, 53 annual records): bordering-pair share
kappa MLE 0.23, posterior sd 0.044; three-year TVaR 184.3m under independence, 215.7m plug-in, 213.2m predictive;
predictive allocations sit 0.2–2.0% below plug-in.

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `event_set.py` | `event_set.txt` | Central Asia catalogue, event-loss table, models A / B / C, simulation check |
| `event_set_elim.py` | `event_set_elim.txt` | model A by exact min-fill elimination |
| `event_city.py`, `city_order.py` | `event_city.txt`, `city_order.txt` | same catalogue paid per city (37 cities): largest table 2^102 at best; infeasible |
| `india_event_set.py` | `india_event_set.txt`, `india_elt*.npz` | India catalogue and event-loss tables |
| `india_event_exact.py`, `india_trigger_width.py` | `india_event_exact.txt`, `india_trigger_width.txt` | widths at three triggers |
| `india_full_exact.py` | `india_full_exact.txt` | full exact pass at t1 6.25 vs simulation |
| `india_hybrid.py`, `india_condmc_main.py` | `india_hybrid.txt`, `india_condmc_main.txt` | calibrated trigger: hybrid and conditional MC |
| `india_exact4.py` (uses `india_adjacency.py`, `india_pool.py`) | `india_exact4.txt`, `india_adjacency.txt` | 67 bordering pairs; shock families, caps 4 |
| `phl_typhoon.py`, `phl_analysis.py` | `phl_typhoon.txt`, `phl_analysis.txt`, `phl_elt.npz` | Philippines programme proxy |
| `us_hurricane.py`, `us_width.py` | `us_hurricane.txt`, `us_hurricane_b3.txt`, `us_width.txt`, `us_elt*.npz` | US coastal counties |
| `phl_analysis.py` on `us_elt.npz` | `us_analysis.txt` | US simulation timings |
| `flood_footprints.py` | `flood_footprints.txt` | India district flood footprints |
| `usgs_pool.py`, `usgs_fit.py`, `dependence_uncertainty.py` | `usgs_pool*.txt`, `dependence_uncertainty.txt` | exact likelihood of 53 annual records; posterior over dependence |

## Caveats

- **Proxy triggers.** Payouts use a shaking or wind index at exposure points, not the bond's index or the Philippine
  programme's (non-public) loss model. In the Central Asian historical record at the bond's 3.9% attachment no single
  event paid two countries (1985 had Afghanistan and Tajikistan paying from separate quakes).
- **Two trigger settings.** Without a second argument `usgs_pool.py` calibrates the trigger to 3.9% (t1 = 4.95) and reproduces `usgs_pool_t039.txt`, where
  dependence is not identifiable (likelihood ratio 0.18; independence has the lowest AIC). The saved `usgs_pool.txt` (second argument `4.60`)
  and `dependence_uncertainty.txt` use t1 = 4.60, a sensitivity choice with more payouts (likelihood ratio 13.52 for
  bordering pairs). Read their dependence results as conditional on that choice.
- **Timings vary with load** (up to about 3×); the US conditional timings were measured under another user's load.
  `india_condmc_main.txt` prints `nan` for the allocation range (some reference allocations are zero); use its last line.
- **The hybrid's certified TVaR bound is loose** (+197.50m on 225.76m) and one-sided; the hybrid sits 8.5% below the
  conditional-MC reference because it drops terms with two or more wide events.
- Event sets are 50,000 years (Central Asia, India), 18,000 (Philippines) and 15,200 (US); catalogue resolution adds noise.
- Several scripts write `.npz` tables next to themselves; rebuild them in a copy so the shipped tables stay intact.

## Next

[Step 5 · Quantum circuits](5_quantum_circuits.md)
