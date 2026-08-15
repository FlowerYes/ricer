# Historical HLS access analysis

## Executive finding

The authoritative historical source for this project is NASA EOSDIS LP DAAC's
Earthdata Cloud, discovered through the public NASA CMR STAC catalog at
`https://cmr.earthdata.nasa.gov/stac/LPCLOUD`. The exact collections are
`HLSS30_2.0` (concept `C2021957295-LPCLOUD`) and `HLSL30_2.0` (concept
`C2021957657-LPCLOUD`). Public metadata queries verified historical Morocco coverage
for both products. Science assets are per-band Cloud Optimized GeoTIFFs (COGs) with an
Fmask asset and stable HLS product IDs; authenticated byte-range reads can retrieve
only the blocks intersecting a 224×224 window.

NASA CMR metadata search is public. The protected reflectance/Fmask assets require a
NASA Earthdata Login. No Earthdata credential was configured on the research VM during
Step 4, so the bounded historical study used public catalog metadata and did not
pretend to perform sample-local Fmask reads. This is an operational credential
precondition, not an ambiguity about archive identity or the frozen retrieval method.

## Official sources consulted

- [NASA CMR STAC API documentation](https://cmr.earthdata.nasa.gov/stac/docs/index.html)
- [NASA CMR Search API documentation](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html)
- [CMR client traffic guidance](https://wiki.earthdata.nasa.gov/spaces/CMR/pages/50037330/CMR%2BClient%2BPartner%2BUser%2BGuide)
- [NASA/LP DAAC HLS v2 user guide](https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf)
- [LP DAAC HLS FAQ](https://forum.earthdata.nasa.gov/viewtopic.php?t=6661)
- [LP DAAC data-access FAQ](https://forum.earthdata.nasa.gov/viewtopic.php?t=6664)
- [HLSS30 historical-processing announcement](https://forum.earthdata.nasa.gov/viewtopic.php?t=4610)
- [HLSL30.002 DOI](https://doi.org/10.5067/HLS/HLSL30.002)
- [HLSS30.002 DOI](https://doi.org/10.5067/HLS/HLSS30.002)
- [LP DAAC CMR HLS bulk-query guide](https://git.earthdata.nasa.gov/projects/LPDUR/repos/cmr-api---hls-bulk-query/browse)
- [Planetary Computer HLS S30 collection](https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30)
- [Planetary Computer HLS L30 collection](https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-l30)

## Candidate access paths

| Interface | Role | Metadata auth | Asset auth | Historical suitability | Decision |
|---|---|---|---|---|---|
| NASA CMR STAC `LPCLOUD` | Collection/item discovery and stable assets | Public | Earthdata Login | Full HLS v2 history | Primary discovery API |
| NASA CMR Search REST | UMM/JSON/CSV collection and granule discovery | Public | Earthdata Login for linked assets | Full HLS v2 history | Supported metadata fallback |
| LP DAAC Earthdata Cloud HTTPS COGs | Per-band/Fmask range reads | N/A | Earthdata Login | Full HLS v2 history | Primary off-cloud asset path |
| LP DAAC protected S3, `us-west-2` | Direct COG range reads | N/A | Temporary Earthdata S3 credentials | Full HLS v2 history | Preferred when compute is in-region |
| Earthdata Search | Interactive discovery/download scripts | Public browse; login for access | Earthdata Login | Full history | Human audit only, not pipeline API |
| AppEEARS | Asynchronous point/area subsetting | Login | Login | HLS archive supported | Optional validation/subsetting service, not primary per-scene cache |
| Microsoft Planetary Computer | Public STAC plus signed Azure COGs | Public | Temporary SAS signing handled by client | Current collection records start 2020 | Diagnostic/Step 3 access only |

No undocumented interface or scraped page was used.

## NASA HLS collection facts

Facts returned directly by the official CMR STAC collection records on 2026-08-15:

| Property | S30 | L30 |
|---|---|---|
| STAC ID | `HLSS30_2.0` | `HLSL30_2.0` |
| CMR concept | `C2021957295-LPCLOUD` | `C2021957657-LPCLOUD` |
| Product | Sentinel-2 MSI surface reflectance | Landsat 8/9 OLI surface reflectance/TOA brightness |
| Temporal start | 2015-11-28 | 2013-04-11 |
| Temporal end | Open/current | Open/current |
| Spatial extent | Global collection extent | Global collection extent |
| Spatial resolution | 30 m | 30 m |
| Stable identity | `HLS.S30.<tile>.<datetime>.v2.0` | `HLS.L30.<tile>.<datetime>.v2.0` |
| QA | `Fmask` COG | `Fmask` COG |
| Protected bucket prefix | `s3://lp-prod-protected/HLSS30.020` | `s3://lp-prod-protected/HLSL30.020` |
| HTTPS prefix | `.../lp-prod-protected/HLSS30.020` | `.../lp-prod-protected/HLSL30.020` |

The collection records identify NASA EOSDIS as host and LPCLOUD as producer and expose
the credentials endpoint
`https://data.lpdaac.earthdatacloud.nasa.gov/s3credentials`.

The official S30 historical-processing announcement states that S30 v2 history runs
from 2015-11-28 onward. L30's official STAC record begins 2013-04-11, consistent with
Landsat 8 availability. Sentinel-derived HLS therefore cannot exist for the project's
2013–2014 dates or most of 2015.

## Morocco verification

Public point/time CMR STAC queries at a project coordinate near
`(latitude=35.317425, longitude=-5.475312)` returned:

- eight S30 granules in August 2017, including
  `HLS.S30.T30STE.2017214T105649.v2.0`;
- two L30 granules in August 2017, including
  `HLS.L30.T30STE.2017225T105648.v2.0`.

Their STAC items contained the required spectral assets and Fmask. This verifies
catalog-level historical coverage over Morocco rather than inferring it only from a
global bounding box.

## Bands and asset naming

S30 required assets are `B02`, `B03`, `B04`, `B8A`, `B11`, `B12`, and `Fmask`.
L30 required assets are `B02`, `B03`, `B04`, `B05`, `B06`, `B07`, and `Fmask`.
Each is a separate COG inside a granule directory whose path includes the stable HLS
product ID. CMR items also expose granule `eo:cloud_cover`, but that tile-level value
cannot replace a sample-local Fmask calculation.

## Authentication and reproducible access

Official fact: CMR query does not require a `.netrc`, but LP DAAC science-asset download
does require a valid NASA Earthdata Login. The LP DAAC bulk-query guide states this
distinction explicitly. For production:

1. Search the public CMR STAC endpoint with a stable `Client-Id`.
2. Authenticate through a secret-managed Earthdata token/netrc or use a supported
   Earthdata client; never commit credentials.
3. Outside AWS, use authenticated HTTPS COG range reads. Inside AWS `us-west-2`, obtain
   temporary S3 credentials and use `s3://lp-prod-protected/...`.
4. Persist collection, product ID, acquisition time, original asset identity, and file
   checksums—not cookies, tokens, temporary S3 credentials, or signed URLs.

An unauthenticated probe of a protected historical asset was intentionally not treated
as evidence of asset absence. It establishes that an access credential is required.

## Small-window capability

Official HLS documentation states that v2 bands are COGs and that clients capable of
HTTP range requests can access pieces of a file. Rasterio/GDAL can therefore read the
native blocks intersecting the required 224×224 window without saving a complete
109.8 km tile. The transferred byte count will be block-aligned and may exceed the
exact uncompressed window payload; it must be measured in the authenticated pilot.
No server-side resampling or undocumented cutout endpoint is required.

AppEEARS can perform point/area subsets through an official asynchronous API, but it
introduces a service job and possible transformations. It is useful for validation or
manual comparison, not the primary immutable per-granule cache.

## API stability and constraints

CMR supplies stable collection and granule identities, explicit spatial/temporal
queries, standard STAC/UMM responses, and official documentation. The CMR client guide
does not publish one universal request-per-second quota; it documents adaptive
throttling, HTTP 429 responses, and a `retry-after` header. The frozen client therefore
uses four workers, a named `Client-Id`, bounded exponential retries, pagination, and
honors `retry-after`.

CMR Search documentation permits large paged result sets; the CMR STAC implementation
returned 100 items per page during this study even when a higher limit was requested.
The implemented client follows `next` links and does not truncate matched granules.
LP DAAC does not publish a dependable high-concurrency HTTPS allowance; production
concurrency must remain conservative and be tuned from observed service responses.

## Planetary Computer comparison

Planetary Computer was excellent for the Step 3 smoke test and the 2020 T1/T4
diagnostic: public metadata, programmatic signing, identical HLS v2 product IDs, and
COG range reads. Its current HLS S30 and L30 collection records begin in 2020, however,
so it cannot be the sole historical archive for this 2013–2022 dataset. Temporary SAS
URLs are also unsuitable as persistent provenance. It remains a reproducible
diagnostic mirror, not the primary scale contract.

## Official facts versus inference

Official facts are the collection IDs, concept IDs, temporal extents, global collection
extent, 30 m resolution, asset names, COG format, authentication endpoints, and CMR
traffic behavior above. The following are project inferences/decisions:

- Morocco is operationally covered because point/time queries returned granules;
- COG block reads are the most direct native-grid implementation for this cache;
- S3 should outperform off-cloud HTTPS when compute is in `us-west-2`;
- AppEEARS transformations make it less suitable for byte-identical per-scene caching;
- conservative four-worker metadata querying is preferable until service behavior is
  characterized.

## Conclusion

Historical access is resolved at the contract level: public NASA CMR STAC discovery
plus authenticated LP DAAC Earthdata Cloud COG range reads. L30 can potentially serve
targets after 2013-04-11; S30 can potentially serve targets after 2015-11-28. The
next authenticated pilot must verify sample-local Fmask statistics and actual range
transfer volume on a bounded historical subset before any large job is authorized.

