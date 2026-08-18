# Step 6 Planetary Computer 2020+ bounded benchmark

Scientific equivalence: **PASS** across 12 exact products and 84 asset windows.

NASA single-worker: 126.21 rows/hour. Planetary Computer single-worker: 2052.60 rows/hour. Best healthy Planetary Computer configuration: 8 workers at 8973.13 rows/hour (71.09x; D. Major improvement).

The 2020+ primary population contains 108,881 rows, of which 108,875 remain pending, with 4,809,205 row-product associations. Projected pending-cohort time is 862.62 hours on the NASA benchmark path and 12.13 hours at the best healthy Planetary Computer rate.

Recommendation for 2020+: **use Planetary Computer**. No recommendation is made for pre-2020 data.

The population job remained paused; SQLite was opened read-only and no population rows were claimed or processed.
