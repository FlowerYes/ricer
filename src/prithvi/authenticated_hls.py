"""Authenticated historical HLS helpers for the bounded Step 5 pilot.

The functions in this module never accept the target label. Authentication is
non-interactive and never persisted by this code.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import netrc
import os
import random
import re
import stat
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np
import rasterio
import requests
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates

from .eo_retrieval import Observation, SceneChip


class EarthdataAuthenticationUnavailable(RuntimeError):
    """Raised before protected access when no secure credential source exists."""


@dataclass
class AuthenticatedRasterAccess:
    """Transient GDAL authorization state; the header file is deleted on close."""

    header_path: Path

    @property
    def gdal_options(self) -> dict[str, Any]:
        return {
            "GDAL_HTTP_HEADER_FILE": str(self.header_path),
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MULTIRANGE": "YES",
            "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
            # Process-local URL/range cache only; this improves adjacent-window reuse
            # without persisting protected assets or changing scientific content.
            "CPL_VSIL_CURL_CACHE_SIZE": 256 * 1024 * 1024,
        }

    def close(self) -> None:
        try:
            self.header_path.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass
class PlanetaryComputerRasterAccess:
    """Process-local access to public Azure HLS assets signed only in memory."""

    @property
    def gdal_options(self) -> dict[str, Any]:
        return {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MULTIRANGE": "YES",
            "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
            "CPL_VSIL_CURL_CACHE_SIZE": 256 * 1024 * 1024,
        }

    def close(self) -> None:
        _PLANETARY_ASSET_CACHE.clear()


@dataclass(frozen=True)
class AuthenticationState:
    available: bool
    method: str
    netrc_exists: bool
    netrc_permissions_safe: bool | None
    environment_token_present: bool
    environment_pair_present: bool
    credentials_persisted_by_step5: bool = False


@dataclass(frozen=True)
class HLSCandidate:
    product_id: str
    collection: str
    acquisition_time: datetime
    assets: dict[str, str]
    granule_cloud_percent: float | None
    stable_item_url: str


@dataclass(frozen=True)
class FmaskStatistics:
    valid_fraction: float
    cloud_fraction: float
    cirrus_fraction: float
    cloud_bit_fraction: float
    adjacent_fraction: float
    cloud_shadow_fraction: float
    snow_fraction: float
    water_fraction: float
    fmask_fill_fraction: float
    spectral_nodata_fraction: float
    operational_nodata_fraction: float
    nonfill_pixels: int
    total_pixels: int


@dataclass(frozen=True)
class AssetReadMetrics:
    elapsed_seconds: float
    bytes_read_by_client: int
    window_height: int
    window_width: int
    bytes_returned_to_rasterio: int = 0
    range_cache_hits: int = 0
    range_cache_misses: int = 0
    persistent_cache_hit: bool = False
    persistent_cache_miss: bool = False


@dataclass(frozen=True)
class CatalogRequestMetrics:
    request_count: int
    page_count: int
    http_429_count: int
    retry_count: int
    backoff_seconds: float
    metadata_cache_hit: bool = False


class PersistentCMRRateLimit(RuntimeError):
    """Raised after bounded retries without exposing request URLs or headers."""

    def __init__(self, metrics: CatalogRequestMetrics):
        super().__init__("NASA CMR remained rate-limited after bounded retries")
        self.metrics = metrics


@dataclass
class EvaluatedCandidate:
    candidate: HLSCandidate
    accepted: bool
    rejection_reason: str
    statistics: FmaskStatistics
    chip: SceneChip | None
    fmask_read: AssetReadMetrics
    six_band_read_seconds: float
    six_band_bytes_read_by_client: int
    qa_seconds: float = 0.0
    six_band_bytes_returned_to_rasterio: int = 0
    six_band_range_cache_hits: int = 0
    six_band_range_cache_misses: int = 0
    six_band_persistent_cache_hit: bool = False
    six_band_persistent_cache_miss: bool = False


class CountingReader:
    """Transparent seekable wrapper counting bytes returned to Rasterio."""

    def __init__(self, raw: BinaryIO):
        self.raw = raw
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        value = self.raw.read(size)
        self.bytes_read += len(value)
        return value

    def readinto(self, buffer: bytearray) -> int:
        count = self.raw.readinto(buffer)
        if count:
            self.bytes_read += count
        return count

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.raw.seek(offset, whence)

    def tell(self) -> int:
        return self.raw.tell()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def __enter__(self) -> "CountingReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.raw.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)


def inspect_authentication() -> AuthenticationState:
    """Report credential-source presence without returning or logging secrets."""

    token = bool(os.environ.get("EARTHDATA_TOKEN"))
    pair = bool(os.environ.get("EARTHDATA_USERNAME")) and bool(os.environ.get("EARTHDATA_PASSWORD"))
    netrc_path = Path(os.environ.get("NETRC", str(Path.home() / ".netrc")))
    exists = netrc_path.is_file()
    permissions_safe: bool | None = None
    has_machine = False
    if exists:
        permissions_safe = (stat.S_IMODE(netrc_path.stat().st_mode) & 0o077) == 0
        if permissions_safe:
            try:
                has_machine = netrc.netrc(str(netrc_path)).authenticators("urs.earthdata.nasa.gov") is not None
            except (netrc.NetrcParseError, OSError):
                has_machine = False
    if token or pair:
        method = "environment"
    elif exists and permissions_safe and has_machine:
        method = "netrc"
    else:
        method = "unavailable"
    return AuthenticationState(
        available=method != "unavailable",
        method=method,
        netrc_exists=exists,
        netrc_permissions_safe=permissions_safe,
        environment_token_present=token,
        environment_pair_present=pair,
    )


def write_authentication_status(path: Path, state: AuthenticationState) -> None:
    """Persist only secret-free authentication state for auditability."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(state) | {
        "status": "available_not_yet_validated" if state.available else "blocked_no_credentials",
        "contains_credentials": False,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def authenticated_https_filesystem() -> Any:
    """Create an Earthaccess HTTPS filesystem without prompting or persistence."""

    state = inspect_authentication()
    if not state.available:
        raise EarthdataAuthenticationUnavailable(
            "No Earthdata environment credential or permission-safe netrc entry is available"
        )
    try:
        import earthaccess
    except ImportError as exc:
        raise EarthdataAuthenticationUnavailable("earthaccess is not installed in the project environment") from exc
    auth = earthaccess.login(strategy=state.method, persist=False)
    if not bool(getattr(auth, "authenticated", True)):
        raise EarthdataAuthenticationUnavailable("Earthdata rejected the configured credential")
    return earthaccess.get_fsspec_https_session()


def authenticated_raster_access() -> AuthenticatedRasterAccess:
    """Create non-persistent Earthaccess authorization for native GDAL ranges."""

    state = inspect_authentication()
    if not state.available:
        raise EarthdataAuthenticationUnavailable(
            "No Earthdata environment credential or permission-safe netrc entry is available"
        )
    try:
        import earthaccess
    except ImportError as exc:
        raise EarthdataAuthenticationUnavailable("earthaccess is not installed in the project environment") from exc
    auth = earthaccess.login(strategy=state.method, persist=False)
    if not bool(getattr(auth, "authenticated", True)):
        raise EarthdataAuthenticationUnavailable("Earthdata rejected the configured credential")
    session = earthaccess.get_requests_https_session()
    authorization = session.headers.get("Authorization")
    if not authorization:
        raise EarthdataAuthenticationUnavailable("Earthaccess did not provide an in-memory authorization header")
    descriptor, name = tempfile.mkstemp(prefix="wildfire-earthdata-gdal-", dir="/tmp")
    try:
        os.fchmod(descriptor, 0o600)
        os.write(descriptor, f"Authorization: {authorization}\n".encode("utf-8"))
    finally:
        os.close(descriptor)
    return AuthenticatedRasterAccess(Path(name))


_PLANETARY_ASSET_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_PLANETARY_ASSET_CACHE_LOCK = threading.Lock()
_PLANETARY_BANDS = {
    "HLSS30_2.0": ("B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"),
    "HLSL30_2.0": ("B02", "B03", "B04", "B05", "B06", "B07", "Fmask"),
}


def planetary_computer_raster_access() -> PlanetaryComputerRasterAccess:
    """Return a secret-free Azure reader; asset SAS tokens are created lazily."""

    try:
        import planetary_computer  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("planetary-computer is not installed") from exc
    return PlanetaryComputerRasterAccess()


def _planetary_unsigned_assets(product_id: str, collection: str) -> dict[str, str]:
    """Derive official HLS2 Azure paths from an authoritative NASA product ID."""

    match = re.fullmatch(
        r"HLS\.(S30|L30)\.T([0-9]{2})([A-Z])([A-Z]{2})\.([0-9]{4})([0-9]{3})T[0-9]{6}\.v2\.0",
        product_id,
    )
    if match is None:
        raise ValueError("Unsupported HLS v2 product identity")
    family, zone, latitude_band, square, year, day_of_year = match.groups()
    expected_collection = "HLSS30_2.0" if family == "S30" else "HLSL30_2.0"
    if collection != expected_collection:
        raise ValueError("HLS product family and collection disagree")
    acquisition_date = datetime.strptime(year + day_of_year, "%Y%j").date()
    if acquisition_date.year < 2020:
        raise ValueError("Planetary Computer HLS2 production access is restricted to 2020+")
    base = (
        "https://hls2euwest.blob.core.windows.net/hls2/"
        f"{family}/{zone}/{latitude_band}/{square}/{acquisition_date:%Y/%m/%d}/"
        f"{product_id}"
    )
    return {
        asset: f"{base}/{product_id}.{asset}.tif"
        for asset in _PLANETARY_BANDS[collection]
    }


def planetary_computer_candidate(candidate: HLSCandidate) -> HLSCandidate:
    """Replace NASA asset URLs with transiently signed exact Azure mirrors."""

    key = (candidate.product_id, candidate.collection)
    with _PLANETARY_ASSET_CACHE_LOCK:
        assets = _PLANETARY_ASSET_CACHE.get(key)
        if assets is None:
            import planetary_computer

            unsigned = _planetary_unsigned_assets(*key)
            assets = {name: planetary_computer.sign_url(url) for name, url in unsigned.items()}
            _PLANETARY_ASSET_CACHE[key] = assets
    family = "hls2-s30" if candidate.collection == "HLSS30_2.0" else "hls2-l30"
    return HLSCandidate(
        product_id=candidate.product_id,
        collection=candidate.collection,
        acquisition_time=candidate.acquisition_time,
        assets=dict(assets),
        granule_cloud_percent=candidate.granule_cloud_percent,
        stable_item_url=(
            "https://planetarycomputer.microsoft.com/api/stac/v1/collections/"
            f"{family}/items/{candidate.product_id}"
        ),
    )


def _bit_set(values: np.ndarray, bit: int) -> np.ndarray:
    return (values & (1 << bit)) != 0


def fmask_statistics(
    fmask: np.ndarray,
    spectral_valid: np.ndarray | None = None,
    *,
    fill_value: int = 255,
) -> tuple[FmaskStatistics, np.ndarray]:
    """Decode HLS v2 Fmask and return frozen-rule statistics and valid pixels."""

    values = np.asarray(fmask, dtype=np.uint8)
    if values.ndim != 2:
        raise ValueError(f"Fmask must be 2-D, got shape {values.shape}")
    if spectral_valid is None:
        spectral = np.ones(values.shape, dtype=bool)
    else:
        spectral = np.asarray(spectral_valid, dtype=bool)
        if spectral.shape != values.shape:
            raise ValueError("Fmask and spectral-valid masks must share a pixel grid")
    fill = values == int(fill_value)
    nonfill = ~fill
    bits = {bit: _bit_set(values, bit) & nonfill for bit in range(6)}
    rejected = bits[0] | bits[1] | bits[2] | bits[3] | bits[4]
    valid = nonfill & ~rejected & spectral
    total = int(values.size)
    nonfill_count = int(nonfill.sum())

    def nonfill_fraction(mask: np.ndarray) -> float:
        return float(mask.sum() / nonfill_count) if nonfill_count else 0.0

    stats = FmaskStatistics(
        valid_fraction=float(valid.mean()),
        cloud_fraction=nonfill_fraction(bits[0] | bits[1] | bits[2] | bits[3]),
        cirrus_fraction=nonfill_fraction(bits[0]),
        cloud_bit_fraction=nonfill_fraction(bits[1]),
        adjacent_fraction=nonfill_fraction(bits[2]),
        cloud_shadow_fraction=nonfill_fraction(bits[3]),
        snow_fraction=nonfill_fraction(bits[4]),
        water_fraction=nonfill_fraction(bits[5]),
        fmask_fill_fraction=float(fill.mean()),
        spectral_nodata_fraction=float((~spectral).mean()),
        operational_nodata_fraction=float((fill | ~spectral).mean()),
        nonfill_pixels=nonfill_count,
        total_pixels=total,
    )
    return stats, valid


def frame_is_acceptable(
    statistics: FmaskStatistics,
    contract: dict[str, Any],
    *,
    required_assets_present: bool = True,
    grid_valid: bool = True,
) -> tuple[bool, str]:
    """Apply the frozen v1 chip thresholds, independent of label/sensor/year."""

    if not required_assets_present:
        return False, "missing_required_asset"
    if not grid_valid:
        return False, "asset_grid_mismatch"
    if statistics.valid_fraction < float(contract["minimum_valid_fraction"]):
        return False, "valid_fraction_below_0.90"
    if statistics.cloud_fraction > float(contract["cloud_policy"]["maximum_cloud_fraction"]):
        return False, "cloud_fraction_above_0.10"
    return True, ""


def required_assets(contract: dict[str, Any], collection: str) -> list[str]:
    if collection == contract["eo_primary_collection"]["id"]:
        return [band["s30_asset"] for band in contract["bands"]] + ["Fmask"]
    if collection == contract["eo_fallback_collection"]["id"]:
        return [band["l30_asset"] for band in contract["bands"]] + ["Fmask"]
    raise ValueError(f"Unsupported collection {collection}")


def parse_cmr_feature(feature: dict[str, Any], endpoint: str, contract: dict[str, Any]) -> HLSCandidate:
    acquisition = datetime.fromisoformat(feature["properties"]["datetime"].replace("Z", "+00:00"))
    collection = str(feature["collection"])
    assets = {
        name: str(feature["assets"][name]["href"])
        for name in required_assets(contract, collection)
        if name in feature.get("assets", {})
    }
    cloud = feature["properties"].get("eo:cloud_cover")
    return HLSCandidate(
        product_id=str(feature["id"]),
        collection=collection,
        acquisition_time=acquisition if acquisition.tzinfo else acquisition.replace(tzinfo=timezone.utc),
        assets=assets,
        granule_cloud_percent=float(cloud) if cloud is not None else None,
        stable_item_url=f"{endpoint.rstrip('/')}/collections/{collection}/items/{feature['id']}",
    )


def candidate_to_record(candidate: HLSCandidate) -> dict[str, Any]:
    """Serialize only stable, non-secret CMR identity and asset URLs."""

    return {
        "product_id": candidate.product_id,
        "collection": candidate.collection,
        "acquisition_time": candidate.acquisition_time.isoformat(),
        "assets": dict(sorted(candidate.assets.items())),
        "granule_cloud_percent": candidate.granule_cloud_percent,
        "stable_item_url": candidate.stable_item_url,
    }


def candidate_from_record(record: dict[str, Any]) -> HLSCandidate:
    acquisition = datetime.fromisoformat(str(record["acquisition_time"]).replace("Z", "+00:00"))
    return HLSCandidate(
        product_id=str(record["product_id"]),
        collection=str(record["collection"]),
        acquisition_time=acquisition if acquisition.tzinfo else acquisition.replace(tzinfo=timezone.utc),
        assets={str(key): str(value) for key, value in record["assets"].items()},
        granule_cloud_percent=(
            None if record.get("granule_cloud_percent") is None else float(record["granule_cloud_percent"])
        ),
        stable_item_url=str(record["stable_item_url"]),
    )


def query_cmr_candidates(
    observation: Observation,
    contract: dict[str, Any],
    catalog_config: dict[str, Any],
    *,
    session: requests.Session | None = None,
) -> tuple[list[HLSCandidate], float, float, CatalogRequestMetrics]:
    """Query public CMR STAC metadata for exactly the frozen pre-D interval."""

    target = datetime.combine(date.fromisoformat(observation.target_date), dt_time.min, timezone.utc)
    start = target - timedelta(days=int(contract["lookback_window_days"]))
    url = catalog_config["endpoint"].rstrip("/") + "/search"
    headers = {
        "Client-Id": catalog_config["client_id"],
        "User-Agent": "wildfire-prithvi-step5/1",
    }
    payload = {
        "collections": catalog_config["collections"],
        "intersects": {"type": "Point", "coordinates": [observation.longitude, observation.latitude]},
        "datetime": f"{start.isoformat()}/{target.isoformat()}",
        "limit": int(catalog_config["page_size"]),
    }
    client = session or requests.Session()
    catalog_seconds = 0.0
    request_count = 0
    page_count = 0
    http_429_count = 0
    retry_count = 0
    backoff_seconds = 0.0
    features: list[dict[str, Any]] = []
    next_url: str | None = url
    next_payload: dict[str, Any] | None = payload
    while next_url:
        response = None
        for attempt in range(int(catalog_config["max_retries"])):
            try:
                request_started = time.perf_counter()
                response = (
                    client.post(next_url, json=next_payload, headers=headers, timeout=int(catalog_config["request_timeout_seconds"]))
                    if next_payload is not None
                    else client.get(next_url, headers=headers, timeout=int(catalog_config["request_timeout_seconds"]))
                )
                request_count += 1
                catalog_seconds += time.perf_counter() - request_started
                if response.status_code == 429 or response.status_code >= 500:
                    if response.status_code == 429:
                        http_429_count += 1
                    retry_count += 1
                    base_delay = float(response.headers.get("retry-after", min(30, 2 ** attempt)))
                    delay = min(60.0, base_delay + random.SystemRandom().uniform(0.0, 0.75))
                    if attempt + 1 == int(catalog_config["max_retries"]):
                        if response.status_code == 429:
                            raise PersistentCMRRateLimit(
                                CatalogRequestMetrics(
                                    request_count=request_count,
                                    page_count=page_count,
                                    http_429_count=http_429_count,
                                    retry_count=retry_count,
                                    backoff_seconds=backoff_seconds,
                                )
                            )
                        response.raise_for_status()
                    backoff_seconds += delay
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt + 1 == int(catalog_config["max_retries"]):
                    raise
                retry_count += 1
                delay = min(30.0, float(2 ** attempt) + random.SystemRandom().uniform(0.0, 0.75))
                backoff_seconds += delay
                time.sleep(delay)
        if response is None:
            raise RuntimeError("CMR request produced no response")
        page = response.json()
        page_count += 1
        features.extend(page.get("features", []))
        links = [link.get("href") for link in page.get("links", []) if link.get("rel") == "next"]
        next_url = links[0] if links else None
        next_payload = None
    discovery_started = time.perf_counter()
    candidates = [parse_cmr_feature(feature, catalog_config["endpoint"], contract) for feature in features]
    candidates = [item for item in candidates if start <= item.acquisition_time < target]
    candidates.sort(key=lambda item: (-item.acquisition_time.timestamp(), item.product_id))
    return (
        candidates,
        catalog_seconds,
        time.perf_counter() - discovery_started,
        CatalogRequestMetrics(
            request_count=request_count,
            page_count=page_count,
            http_429_count=http_429_count,
            retry_count=retry_count,
            backoff_seconds=backoff_seconds,
        ),
    )


def _center_window(dataset: Any, observation: Observation, size: int) -> Window:
    xs, ys = transform_coordinates("EPSG:4326", dataset.crs, [observation.longitude], [observation.latitude])
    row, col = dataset.index(xs[0], ys[0])
    half = size // 2
    return Window(col - half, row - half, size, size)


def read_remote_window(
    filesystem: Any,
    href: str,
    observation: Observation,
    size: int,
    fill_value: int,
    *,
    block_size: int,
    cache_type: str,
    expected_crs: Any | None = None,
    expected_transform: Affine | None = None,
    persistent_block_cache_directory: str | None = None,
) -> tuple[np.ndarray, Affine, Any, AssetReadMetrics]:
    """Read only the source blocks needed for a native HLS chip."""

    native_access = isinstance(
        filesystem, (AuthenticatedRasterAccess, PlanetaryComputerRasterAccess)
    )
    if native_access and persistent_block_cache_directory:
        return _read_remote_window_block_cached(
            filesystem,
            href,
            observation,
            size,
            fill_value,
            Path(persistent_block_cache_directory),
            expected_crs=expected_crs,
            expected_transform=expected_transform,
        )
    started = time.perf_counter()
    if native_access:
        received_before = _network_received_bytes()
        with rasterio.Env(**filesystem.gdal_options):
            with rasterio.open(href) as src:
                window = _center_window(src, observation, size)
                array = src.read(1, window=window, boundless=True, fill_value=fill_value)
                transform = src.window_transform(window)
                crs = src.crs
                if expected_crs is not None and crs != expected_crs:
                    raise ValueError(f"Asset CRS mismatch: {crs} != {expected_crs}")
                if expected_transform is not None and not transform.almost_equals(expected_transform):
                    raise ValueError("Required HLS assets do not share the same native pixel grid")
        received_after = _network_received_bytes()
        metrics = AssetReadMetrics(
            time.perf_counter() - started,
            max(0, received_after - received_before),
            size,
            size,
            bytes_returned_to_rasterio=int(array.nbytes),
        )
        return array, transform, crs, metrics

    open_kwargs: dict[str, Any] = {"block_size": block_size, "cache_type": cache_type}
    signature = inspect.signature(filesystem.open)
    supported = {key: value for key, value in open_kwargs.items() if key in signature.parameters or "kwargs" in signature.parameters}
    with CountingReader(filesystem.open(href, "rb", **supported)) as handle:
        with rasterio.open(handle) as src:
            window = _center_window(src, observation, size)
            array = src.read(1, window=window, boundless=True, fill_value=fill_value)
            transform = src.window_transform(window)
            crs = src.crs
            if expected_crs is not None and crs != expected_crs:
                raise ValueError(f"Asset CRS mismatch: {crs} != {expected_crs}")
            if expected_transform is not None and not transform.almost_equals(expected_transform):
                raise ValueError("Required HLS assets do not share the same native pixel grid")
        cache = getattr(handle.raw, "cache", None)
        requested_bytes = int(getattr(cache, "total_requested_bytes", handle.bytes_read))
        metrics = AssetReadMetrics(
            time.perf_counter() - started,
            requested_bytes,
            size,
            size,
            bytes_returned_to_rasterio=handle.bytes_read,
            range_cache_hits=int(getattr(cache, "hit_count", 0)),
            range_cache_misses=int(getattr(cache, "miss_count", 0)),
        )
    return array, transform, crs, metrics


def _read_remote_window_block_cached(
    access: AuthenticatedRasterAccess,
    href: str,
    observation: Observation,
    size: int,
    fill_value: int,
    cache_directory: Path,
    *,
    expected_crs: Any | None,
    expected_transform: Affine | None,
) -> tuple[np.ndarray, Affine, Any, AssetReadMetrics]:
    """Losslessly reuse native COG blocks across overlapping chip windows."""

    started = time.perf_counter()
    received_before = _network_received_bytes()
    asset_key = hashlib.sha256(href.encode("utf-8")).hexdigest()
    asset_directory = cache_directory / asset_key[:2] / asset_key
    metadata_path = asset_directory / "metadata.json"
    metadata: dict[str, Any] | None = None
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata_path.touch()
        except (OSError, ValueError, KeyError):
            metadata = None
    source = None
    environment = rasterio.Env(**access.gdal_options)
    try:
        if metadata is None:
            environment.__enter__()
            source = rasterio.open(href)
            block_height, block_width = source.block_shapes[0]
            metadata = {
                "transform": list(tuple(source.transform)[:6]),
                "crs": source.crs.to_string(),
                "width": int(source.width),
                "height": int(source.height),
                "block_width": int(block_width),
                "block_height": int(block_height),
                "dtype": str(source.dtypes[0]),
            }
            asset_directory.mkdir(parents=True, exist_ok=True)
            temporary = metadata_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(metadata_path)
        transform = Affine(*[float(value) for value in metadata["transform"]])
        crs = rasterio.crs.CRS.from_string(str(metadata["crs"]))
        xs, ys = transform_coordinates(
            "EPSG:4326", crs, [observation.longitude], [observation.latitude]
        )
        row, col = rasterio.transform.rowcol(transform, xs[0], ys[0])
        half = size // 2
        requested = Window(int(col) - half, int(row) - half, size, size)
        block_height = int(metadata["block_height"])
        block_width = int(metadata["block_width"])
        height = int(metadata["height"])
        width = int(metadata["width"])
        output = np.full((size, size), fill_value, dtype=np.dtype(str(metadata["dtype"])))
        row_start = max(0, int(requested.row_off))
        col_start = max(0, int(requested.col_off))
        row_stop = min(height, int(requested.row_off + requested.height))
        col_stop = min(width, int(requested.col_off + requested.width))
        block_hits = 0
        block_misses = 0
        if row_start < row_stop and col_start < col_stop:
            block_rows = range(row_start // block_height, (row_stop - 1) // block_height + 1)
            block_cols = range(col_start // block_width, (col_stop - 1) // block_width + 1)
            for block_row in block_rows:
                for block_col in block_cols:
                    block_path = asset_directory / f"r{block_row:05d}_c{block_col:05d}.npy"
                    block_window = Window(
                        block_col * block_width,
                        block_row * block_height,
                        min(block_width, width - block_col * block_width),
                        min(block_height, height - block_row * block_height),
                    )
                    if block_path.exists():
                        block = np.load(block_path, allow_pickle=False)
                        block_path.touch()
                        block_hits += 1
                    else:
                        if source is None:
                            environment.__enter__()
                            source = rasterio.open(href)
                        block = source.read(1, window=block_window)
                        block_path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = block_path.with_suffix(".npy.tmp")
                        with temporary.open("wb") as stream:
                            np.save(stream, block, allow_pickle=False)
                        temporary.replace(block_path)
                        block_misses += 1
                    intersection_row_start = max(row_start, int(block_window.row_off))
                    intersection_col_start = max(col_start, int(block_window.col_off))
                    intersection_row_stop = min(row_stop, int(block_window.row_off + block_window.height))
                    intersection_col_stop = min(col_stop, int(block_window.col_off + block_window.width))
                    output[
                        intersection_row_start - int(requested.row_off):intersection_row_stop - int(requested.row_off),
                        intersection_col_start - int(requested.col_off):intersection_col_stop - int(requested.col_off),
                    ] = block[
                        intersection_row_start - int(block_window.row_off):intersection_row_stop - int(block_window.row_off),
                        intersection_col_start - int(block_window.col_off):intersection_col_stop - int(block_window.col_off),
                    ]
        chip_transform = rasterio.windows.transform(requested, transform)
        if expected_crs is not None and crs != expected_crs:
            raise ValueError(f"Asset CRS mismatch: {crs} != {expected_crs}")
        if expected_transform is not None and not chip_transform.almost_equals(expected_transform):
            raise ValueError("Required HLS assets do not share the same native pixel grid")
    finally:
        if source is not None:
            source.close()
            environment.__exit__(None, None, None)
    received_after = _network_received_bytes()
    return output, chip_transform, crs, AssetReadMetrics(
        time.perf_counter() - started,
        max(0, received_after - received_before),
        size,
        size,
        bytes_returned_to_rasterio=int(output.nbytes),
        range_cache_hits=block_hits,
        range_cache_misses=block_misses,
    )


def _network_received_bytes() -> int:
    """Return host-interface RX bytes; used as an explicitly approximate wire counter."""

    total = 0
    try:
        lines = Path("/proc/net/dev").read_text(encoding="utf-8").splitlines()[2:]
        for line in lines:
            _, values = line.split(":", 1)
            total += int(values.split()[0])
    except (OSError, ValueError, IndexError):
        return 0
    return total


def evaluate_candidate(
    candidate: HLSCandidate,
    observation: Observation,
    contract: dict[str, Any],
    filesystem: Any,
    retrieval_config: dict[str, Any],
) -> EvaluatedCandidate:
    """Read Fmask first, then six bands only when the candidate can still pass."""

    needed = required_assets(contract, candidate.collection)
    if any(name not in candidate.assets for name in needed):
        empty = np.full((contract["chip_height"], contract["chip_width"]), 255, dtype=np.uint8)
        stats, _ = fmask_statistics(empty)
        return EvaluatedCandidate(
            candidate, False, "missing_required_asset", stats, None,
            AssetReadMetrics(0.0, 0, contract["chip_height"], contract["chip_width"]), 0.0, 0, 0.0,
        )
    kwargs = {
        "block_size": int(retrieval_config["fsspec_block_size_bytes"]),
        "cache_type": str(retrieval_config["fsspec_cache_type"]),
    }
    if retrieval_config.get("persistent_cog_block_cache_directory"):
        kwargs["persistent_block_cache_directory"] = str(
            retrieval_config["persistent_cog_block_cache_directory"]
        )
    size = int(contract["chip_height"])
    cache_directory = retrieval_config.get("fmask_window_cache_directory")
    cache_path = None
    if cache_directory:
        cache_path = Path(str(cache_directory)) / f"{stable_provenance_key(candidate, observation, int(contract['contract_version']))}.npz"
    if cache_path is not None and cache_path.exists():
        cache_started = time.perf_counter()
        with np.load(cache_path, allow_pickle=False) as cached:
            fmask = cached["fmask"]
            transform = Affine(*cached["transform"].astype(float).tolist())
            crs = rasterio.crs.CRS.from_string(str(cached["crs"].item()))
        cache_path.touch()
        if fmask.shape != (size, size) or fmask.dtype != np.uint8:
            raise ValueError("Persistent Fmask cache failed shape/dtype validation")
        fmask_metrics = AssetReadMetrics(
            time.perf_counter() - cache_started,
            0,
            size,
            size,
            bytes_returned_to_rasterio=int(fmask.nbytes),
            persistent_cache_hit=True,
        )
    else:
        fmask, transform, crs, fmask_metrics = read_remote_window(
            filesystem, candidate.assets["Fmask"], observation, size, int(contract["qa_policy"]["fill_value"]), **kwargs
        )
        fmask_metrics = replace(fmask_metrics, persistent_cache_miss=cache_path is not None)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(
                cache_path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    fmask=fmask.astype(np.uint8, copy=False),
                    transform=np.asarray(tuple(transform)[:6], dtype=np.float64),
                    crs=np.asarray(crs.to_string()),
                )
            temporary.replace(cache_path)
    qa_started = time.perf_counter()
    preliminary, _ = fmask_statistics(fmask, fill_value=int(contract["qa_policy"]["fill_value"]))
    qa_seconds = time.perf_counter() - qa_started
    can_pass, reason = frame_is_acceptable(preliminary, contract)
    if bool(retrieval_config.get("population_fmask_only", False)):
        return EvaluatedCandidate(
            candidate,
            can_pass,
            reason,
            preliminary,
            None,
            fmask_metrics,
            0.0,
            0,
            qa_seconds,
        )
    if not can_pass and bool(retrieval_config["read_six_bands_only_after_fmask_can_pass"]):
        return EvaluatedCandidate(candidate, False, reason, preliminary, None, fmask_metrics, 0.0, 0, qa_seconds)

    band_names = needed[:-1]
    arrays: list[np.ndarray] = []
    spectral_valid = np.ones(fmask.shape, dtype=bool)
    band_seconds = 0.0
    band_bytes = 0
    band_returned_bytes = 0
    band_cache_hits = 0
    band_cache_misses = 0
    nodata = int(contract["nodata_value"])
    band_cache_path = None
    band_cache_directory = retrieval_config.get("six_band_window_cache_directory")
    if band_cache_directory:
        band_cache_path = Path(str(band_cache_directory)) / (
            stable_provenance_key(candidate, observation, int(contract["contract_version"])) + ".npz"
        )
    band_cache_hit = False
    band_cache_miss = band_cache_path is not None

    def read_band(asset: str) -> tuple[str, np.ndarray, AssetReadMetrics]:
        band, _, _, metrics = read_remote_window(
            filesystem, candidate.assets[asset], observation, size, nodata,
            expected_crs=crs, expected_transform=transform, **kwargs,
        )
        return asset, band, metrics

    band_started = time.perf_counter()
    if band_cache_path is not None and band_cache_path.exists():
        try:
            with np.load(band_cache_path, allow_pickle=False) as cached:
                cached_data = cached["data"]
                cached_assets = cached["band_assets"].astype(str).tolist()
            band_cache_path.touch()
            if cached_data.shape != (6, size, size) or cached_data.dtype != np.int16:
                raise ValueError("Persistent six-band cache failed shape/dtype validation")
            if cached_assets != band_names:
                raise ValueError("Persistent six-band cache failed frozen band-order validation")
            arrays = [cached_data[index] for index in range(6)]
            band_returned_bytes = int(cached_data.nbytes)
            band_cache_hit = True
            band_cache_miss = False
        except (OSError, ValueError, KeyError):
            band_cache_path.unlink(missing_ok=True)
    if not band_cache_hit:
        workers = max(1, int(retrieval_config.get("asset_read_workers", 1)))
        network_before = _network_received_bytes()
        if workers == 1:
            results = [read_band(asset) for asset in band_names]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {asset: pool.submit(read_band, asset) for asset in band_names}
                results = [futures[asset].result() for asset in band_names]
        network_after = _network_received_bytes()
        for asset, band, metrics in results:
            arrays.append(band.astype(np.int16, copy=False))
            if workers == 1:
                band_bytes += metrics.bytes_read_by_client
            band_returned_bytes += metrics.bytes_returned_to_rasterio
            band_cache_hits += metrics.range_cache_hits
            band_cache_misses += metrics.range_cache_misses
        if workers > 1:
            band_bytes = max(0, network_after - network_before)
        if band_cache_path is not None:
            band_cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = band_cache_path.with_suffix(
                band_cache_path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    data=np.stack(arrays).astype(np.int16, copy=False),
                    band_assets=np.asarray(band_names),
                )
            temporary.replace(band_cache_path)
    for band in arrays:
        spectral_valid &= np.isfinite(band) & (band != nodata)
    band_seconds = time.perf_counter() - band_started
    qa_started = time.perf_counter()
    stats, valid = fmask_statistics(
        fmask, spectral_valid, fill_value=int(contract["qa_policy"]["fill_value"])
    )
    qa_seconds += time.perf_counter() - qa_started
    accepted, reason = frame_is_acceptable(stats, contract)
    data = np.stack(arrays)
    data[:, ~valid] = nodata
    chip = SceneChip(
        product_id=candidate.product_id,
        collection=candidate.collection,
        acquisition_time=candidate.acquisition_time,
        stac_created="",
        stac_item_url=candidate.stable_item_url,
        band_assets=band_names,
        data=data,
        fmask=fmask.astype(np.uint8, copy=False),
        valid_mask=valid,
        valid_fraction=stats.valid_fraction,
        cloud_fraction=stats.cloud_fraction,
        transform=transform,
        crs=crs,
    )
    return EvaluatedCandidate(
        candidate,
        accepted,
        reason,
        stats,
        chip,
        fmask_metrics,
        band_seconds,
        band_bytes,
        qa_seconds,
        band_returned_bytes,
        band_cache_hits,
        band_cache_misses,
        band_cache_hit,
        band_cache_miss,
    )


def _spaced(acquisition: datetime, selected: list[EvaluatedCandidate], minimum_days: int) -> bool:
    return all(abs((acquisition.date() - item.candidate.acquisition_time.date()).days) >= minimum_days for item in selected)


def select_evaluated_candidates(
    evaluated: list[EvaluatedCandidate],
    target_date: str,
    contract: dict[str, Any],
) -> list[EvaluatedCandidate]:
    """Pure frozen selector over already evaluated candidates."""

    target = date.fromisoformat(target_date)
    start = target - timedelta(days=int(contract["lookback_window_days"]))
    collection_order = list(contract["temporal_selection_rule"]["collection_order"])
    selected: list[EvaluatedCandidate] = []
    for collection in collection_order:
        candidates = [
            item for item in evaluated
            if item.candidate.collection == collection
            and start <= item.candidate.acquisition_time.date() < target
        ]
        candidates.sort(key=lambda item: (-item.candidate.acquisition_time.timestamp(), item.candidate.product_id))
        for item in candidates:
            if not item.accepted:
                continue
            if not _spaced(item.candidate.acquisition_time, selected, int(contract["minimum_frame_separation_days"])):
                continue
            selected.append(item)
            if len(selected) == int(contract["num_frames"]):
                return sorted(selected, key=lambda value: value.candidate.acquisition_time)
    return sorted(selected, key=lambda value: value.candidate.acquisition_time)


def proxy_accepts(candidate: HLSCandidate, contract: dict[str, Any]) -> bool:
    cloud = candidate.granule_cloud_percent
    return (
        all(asset in candidate.assets for asset in required_assets(contract, candidate.collection))
        and cloud is not None
        and np.isfinite(cloud)
        and cloud <= 10.0
    )


def stable_provenance_key(candidate: HLSCandidate, observation: Observation, contract_version: int) -> str:
    payload = {
        "provider": "NASA EOSDIS LP DAAC Earthdata Cloud",
        "collection": candidate.collection,
        "product_id": candidate.product_id,
        "acquisition_time": candidate.acquisition_time.isoformat(),
        "center_longitude": round(observation.longitude, 8),
        "center_latitude": round(observation.latitude, 8),
        "chip_height": 224,
        "chip_width": 224,
        "contract_version": contract_version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
