# Step 5C — CMR query correctness diagnostic

## Executive summary

Step 5C succeeded without raster retrieval. The Step 5B zero-result cache was caused
by CMR-STAC's observed behavior for a GeoJSON `MultiPoint` containing separated
locations: two independent Point queries each returned its known HLS product, but a
single MultiPoint containing those same points returned zero. A BBox and an equivalent
Polygon returned both known products (33 discovery-superset items), proving that HTTP
200 alone did not establish MultiPoint union semantics.

Discovery transport was repaired to use target-year × spatial-group BBox queries,
followed by the unchanged exact local Point-footprint and `[D-90,D)` predicates. The
repair rediscovered 3/3 known-good Step 3 products, 24/24 deterministic Step 4 frame
fixtures, and produced exact candidate-set equality on 8/8 reference rows: 217
reference and 217 grouped candidates, precision 1.0, recall 1.0, no missing IDs, and
no extra IDs. A deterministic 24-row TRAIN-only metadata pilot found candidates for
24/24 rows (569 row-candidate associations, 555 unique products).

The old eight-group cache is explicitly `INVALID_QUERY_SEMANTICS` and remains blocked.
The repaired Step 5C cache is separately `VALIDATED_EQUIVALENT`; this does not authorize
the 480-row Fmask run. `eo_contract_v1` and the scientific selector are unchanged, and
Step 6 did not start.

## Why zero results were invalid

The invalid annual MultiPoint searches returned zero records for all eight target
years despite 10,021 S30/L30 candidate associations preserved in the Step 5 sample
from Step 4. Step 3 had also successfully read real HLS products at known TRAIN
coordinates. The contradiction ruled out interpreting the empty HTTP-200 responses
as archive absence.

## Known-good fixtures

Three Step 3 products that were discovered, authenticated, read, and embedded were
used as ground truth:

| Source row | Product | CMR-STAC collection | Sensing time | Tile | Rediscovered |
|---:|---|---|---|---|---|
| 107566 | `HLS.S30.T30SUD.2020234T105631.v2.0` | `HLSS30_2.0` | 2020-08-21T11:11:43.120190Z | T30SUD | yes |
| 607273 | `HLS.S30.T29SPS.2020027T111321.v2.0` | `HLSS30_2.0` | 2020-01-27T11:21:54.809650Z | T29SPS | yes |
| 727932 | `HLS.S30.T29RML.2020292T110959.v2.0` | `HLSS30_2.0` | 2020-10-18T11:23:48.896390Z | T29RML | yes |

The sensing time exposed by STAC differs by approximately 8–15 minutes from the time
encoded in these product names. Broad Step 5B annual intervals were unaffected, but
the diagnostic's exact-time fixture initially used the wrong representation and was
corrected to use the manifest/STAC sensing timestamp.

## Official collection identifiers

Official native CMR collection results and official CMR-STAC collection records
resolved the following distinct identities:

| Product | Short name | Version | Concept ID | CMR native ID | CMR-STAC collection ID | Provider |
|---|---|---|---|---|---|---|
| S30 | `HLSS30` | `2.0` | `C2021957295-LPCLOUD` | `HLSS30V2` | `HLSS30_2.0` | `LPCLOUD` |
| L30 | `HLSL30` | `2.0` | `C2021957657-LPCLOUD` | `HLSL30V2` | `HLSL30_2.0` | `LPCLOUD` |

Native CMR accepts short name + version + provider (or a collection concept ID).
CMR-STAC expects the provider path `/stac/LPCLOUD` and its STAC collection identifier.
The CMR native ID, concept ID, entry title, and STAC collection ID are not
interchangeable strings.

## Query ladder results

| Query | Representation | HTTP | Results | Known product present |
|---|---|---:|---:|---|
| A | exact CMR-STAC item identity | 200 | 1 | yes |
| B | collection + exact sensing-time interval; no spatial filter | 200 | 2 | yes |
| C | collection + time + Point | 200 | 1 | yes |
| D | collection + time + small BBox | 200 | 1 | yes |
| E | collection + time + one-point MultiPoint | 200 | 1 | yes |

The ladder shows that the first product loss is not collection, time, Point, BBox, or
a one-point MultiPoint. Product loss begins when spatially separated coordinates are
combined into one MultiPoint.

## STAC vs native CMR comparison

For source row 107566, CMR-STAC Point search returned the known product in 0.650 s.
The equivalent native CMR query using `HLSS30`, version `2.0`, provider `LPCLOUD`, the
same temporal interval, and `point=longitude,latitude` returned the same product in
0.373 s. Both returned its acquisition and footprint metadata. No imagery was read.

## Geometry audit

All eight invalid annual requests used syntactically valid GeoJSON MultiPoints. Point
counts, coordinate ranges, and complete serialized geometries are preserved in
`artifacts/step5c_geometry_temporal_audit.json`. All coordinates were inside geographic
ranges, Morocco did not cross the antimeridian, and WGS84/CRS84 semantics were used.

The repaired plan contains 17 target-year × spatial-group BBox groups for the bounded
pilot/regression union. BBoxes are discovery supersets only. Exact footprint
intersection with each row's Point occurs locally before a candidate can be consumed.

## Coordinate-order audit

Every invalid and repaired request serializes longitude before latitude. The invalid
coordinates have negative Moroccan longitudes and positive latitudes, and the known
Point queries rediscovered their products. Latitude/longitude reversal is ruled out.

## Temporal-query audit

Every grouped interval is valid UTC ISO-8601 with start before end. Group start is the
earliest row target minus the frozen 90-day lookback; group end is the latest target
day at 00:00 UTC. Exact local filtering enforces `[D-90,D)`, so no D or post-D item is
retained. All 569 pilot associations passed this local interval check.

The diagnostic also established that HLS product-name timestamps are not the exact
STAC sensing timestamps. Exact fixture searches must use the latter; this was not the
cause of the original annual zero-result response.

## Collection-filter audit

The invalid Step 5B request body correctly used
`collections: [HLSS30_2.0, HLSL30_2.0]` against the `LPCLOUD` STAC provider. Exact item,
Point, BBox, and one-point MultiPoint queries using `HLSS30_2.0` all succeeded.
Collection, provider, and version mismatch are ruled out as the zero-result cause.

## MultiPoint findings

With two known locations and one two-hour interval:

- Point at source 302142: 1 result, expected T30STE product present;
- Point at source 876056: 1 result, expected T29RMM product present;
- one MultiPoint containing both points: 0 results;
- BBox covering both points: 33 results, both expected products present;
- Polygon covering the same extent: 33 results, both expected products present.

Thus the actual CMR-STAC response does not implement the intended ANY-point union for
separated MultiPoint coordinates. The original annual groups effectively required an
impossible single HLS granule relationship across widely separated Moroccan points.

## Step 4 candidate regression

Twenty-four deterministic products from the Step 4 T4 frame manifest were evaluated
across station_04, station_08, station_12, and station_25. All 24 mathematically fell
inside their row-local frozen window and footprint and all 24 were returned by the
repaired grouped cache after exact local filtering. There were zero regression
failures.

The broader 10,021 Step 4 value remains a planning oracle expressed as candidate
counts, not a claim that all 10,021 product records were individually preserved.
Step 5C therefore used the 24 individually identified Step 4 products as the exact-ID
regression fixture.

## Root cause

**Root cause: MultiPoint semantics mismatch.** CMR-STAC accepted the GeoJSON and
returned HTTP 200, but a separated MultiPoint did not behave as the assumed union of
independent Point searches. Collection identifiers, provider, version, time syntax,
coordinate order, geometry validity, pagination, and local footprint filtering were
not responsible for the original all-zero result.

## Code change

`src/prithvi/grouped_cmr.py` now provides a deterministic target-year × spatial-group
BBox plan. Group queries may over-return catalog items, but the existing exact local
Point-footprint and `[D-90,D)` filter remains unchanged. The strategy keeps S30/L30
identity and does not touch sensor preference, fallback, T4, spacing, QA, or any EO
contract value.

An initial scientifically correct spatial-group BBox across all 2013–2020 dates was
stopped after 62 pages because it overfetched excessively. Its 25 MB partial cache is
preserved and explicitly `ABANDONED_OVERFETCH_TRANSPORT`. Adding target year to the
group key reduced the completed bounded plan to 40 pages across 17 groups.

## Reference-vs-grouped equivalence

Eight Point-reference rows (two per pilot spatial group) were normalized to stable
product IDs and compared with repaired grouped/local-filter results:

- reference candidates: 217;
- repaired grouped candidates: 217;
- exact rows: 8/8;
- precision relative to reference: 1.000;
- recall relative to reference: 1.000;
- missing IDs: 0;
- extra IDs: 0.

## Tiny corrected discovery pilot

The deterministic pilot contains 24 primary-TRAIN rows, six each from station_04,
station_08, station_12, and station_25, spanning 2013–2018 and 2020. It used catalog
metadata only.

- rows with nonzero candidates: 24/24;
- row-candidate associations: 569;
- unique products across rows: 555;
- S30 associations: 365;
- L30 associations: 204;
- per-row candidates: min 3, median 19, mean 23.71, max 69;
- all candidates inside `[D-90,D)`: 24/24 rows;
- deterministic repeated local result: 24/24 rows.

No Fmask, spectral band, chip, or embedding was retrieved.

## Cache-validity decision

- `artifacts/step5_cmr_group_cache/`: **INVALID_QUERY_SEMANTICS**; unusable.
- `artifacts/step5c_repaired_group_cache/`: **ABANDONED_OVERFETCH_TRANSPORT**;
  audit evidence only and unusable.
- `artifacts/step5c_repaired_year_spatial_group_cache/`:
  **VALIDATED_EQUIVALENT** for this bounded Step 5C evidence.

The existing Step 5 raster runner still reads the old validation gate, which is not
`validated`; therefore it continues to stop before authentication or raster access.

## CMR request count

The complete diagnostic history made 149 HTTP requests:

| Stage | Requests |
|---|---:|
| Initial identity, ladder, and spatial diagnostics | 19 |
| Stopped all-years BBox attempt, including four fixture/ladder pages | 66 |
| First year × spatial-group run and Point references | 56 |
| Corrected exact sensing-time fixture/ladder pages | 8 |
| **Total** | **149** |

Status summary: 146 HTTP 200, 3 HTTP 400 during early method/header syntax diagnosis,
0 HTTP 429, and 0 raster requests. The successful production diagnostic runs used
one worker, no concurrency, a 10-second minimum cadence, persistent page caches, and
no retries. The final correction reused 25 group/reference cache hits.

## HTTP status summary

No throttling recurred. `Retry-After` was absent in the controlled probes, total HTTP
429 count was zero, retry count was zero, and measured backoff was zero. The three
HTTP 400 responses were caused by applying STAC-style `Content-Type`/`Accept` headers
to native CMR collection GETs; method-specific official response headers resolved it.

## Tests

Step 5C tests cover immutable source/contract identity, canonical collection IDs,
known-good rediscovery, query ladder behavior, Point/BBox/MultiPoint evidence,
coordinate and temporal serialization, deterministic BBox planning, exact reference
equivalence, Step 4 regression products, TRAIN-only pilot membership, cache states,
and secret absence. The complete suite passed **60 tests** (44 third-party deprecation
warnings), `pip check` reported no broken requirements, and the Step 5 runner was
separately verified to stop before authentication on the old invalid-cache gate.

## Recommendation for resuming Step 5

The repaired discovery transport is scientifically correct on bounded evidence and
is suitable for review. Do not resume the 480-row Fmask run automatically. After
explicit approval, Step 5 should adopt the validated target-year × spatial-group BBox
cache path and retain the exact local Point/time guard. Catalog page volume (40 pages
for this 24-row/regression union) should be included in the operational plan.
