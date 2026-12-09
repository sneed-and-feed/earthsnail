"""Low-level zero-dependency ctypes loader and wire-frame unpackers for earthsnail_wasm.

Exposes all 33 C-ABI symbols defined in `crates/earthsnail-wasm/include/earthsnail.h`
with zero-copy ctypes buffer helpers (`array.array`, `ctypes.Array`, `memoryview`, and
optional NumPy arrays via `__array_interface__` without importing NumPy) plus cached,
thread-safe `EsTauEngine` handle reuse.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import array
import ctypes
import os
import pathlib
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence, Tuple, Union


ES_OK = 0
ES_ABI_VERSION = 100
ES_WIRE_VERSION = 1
ES_FFI_ALIGN = 8

ES_ERR_NULL_PTR = -1
ES_ERR_INVALID_ARG = -2
ES_ERR_PARSE = -3
ES_ERR_NUMERICAL = -4
ES_ERR_ALLOC = -5
ES_ERR_UTF8 = -6

ES_FMT_UNKNOWN = 0
ES_FMT_SAC_BINARY_LE = 1
ES_FMT_SAC_BINARY_BE = 2
ES_FMT_SAC_ALPHA = 3
ES_FMT_MINISEED2 = 4
ES_FMT_MINISEED3 = 5
ES_FMT_GEOCSV = 6
ES_FMT_SLIST = 7
ES_FMT_TSPAIR = 8

ES_UNIT_DISP = 0
ES_UNIT_VEL = 1
ES_UNIT_ACC = 2

ES_PREPROC_DEMEAN = 1
ES_PREPROC_DETREND_LINEAR = 2
ES_PREPROC_TAPER = 4

ES_FILTER_BUTTERWORTH = 0
ES_FILTER_CHEBYSHEV1 = 1
ES_FILTER_CHEBYSHEV2 = 2
ES_FILTER_BESSEL_PHASE = 3
ES_FILTER_BESSEL_DELAY = 4
ES_FILTER_BESSEL_MAG = 5

ES_BAND_BANDPASS = 0
ES_BAND_LOWPASS = 1
ES_BAND_HIGHPASS = 2
ES_BAND_BANDSTOP = 3

ES_PHASE_CAUSAL = 0
ES_PHASE_OBSPY_2PASS = 1
ES_PHASE_SOSFILTFILT = 2

ES_PICK_CLASSIC_STA_LTA = 0
ES_PICK_RECURSIVE_STA_LTA = 1
ES_PICK_BAER = 2
ES_PICK_AIC = 3
ES_PICK_MORSE = 4

ES_ROT_ZNE_TO_ZRT = 0
ES_ROT_ZRT_TO_ZNE = 1
ES_ROT_ZNE_TO_LQT = 2
ES_ROT_LQT_TO_ZNE = 3
ES_ROT_ZNE_TO_UVW = 4

# Canonical ordered inventory of all 33 C-ABI symbols in earthsnail.h
ES_C_ABI_SYMBOLS: tuple[str, ...] = (
    # 1. Memory & Thread-Local Error Management (6)
    "es_abi_version",
    "es_alloc",
    "es_free",
    "es_last_error_ptr",
    "es_last_error_len",
    "es_clear_error",
    # 2. Waveform Auto-Sniffing Decode & Lossless Encode (6)
    "es_decode_waveforms",
    "es_decode_steim2_frames",
    "es_encode_steim2_frames",
    "es_encode_sac",
    "es_encode_mseed2_steim2",
    "es_encode_mseed3",
    # 3. Metadata & Antipodal-Safe Karney WGS84 Geodesics (3)
    "es_wgs84_geodesic",
    "es_parse_stationxml_eval_response",
    "es_parse_sacpz",
    # 4. Real-Time Digital Signal Processing (12)
    "es_demean_detrend_taper",
    "es_sos_filter",
    "es_remove_response",
    "es_rfft_psd",
    "es_stft_spectrogram",
    "es_nlnm_nhnm",
    "es_hilbert_envelope",
    "es_pick_arrivals",
    "es_rotate_3c",
    "es_flinn_polarization",
    "es_response_spectrum",
    "es_moment_tensor_decompose",
    # 5. Real-Time TauP Spherical Ray Engine & 4D Hypocenter Locator (6)
    "es_taup_engine_create",
    "es_taup_engine_free",
    "es_taup_travel_times",
    "es_taup_ray_paths",
    "es_taup_pierce_points",
    "es_locate_hypocenter",
)

_NATIVE_F64_TYPESTR = "<f8" if sys.byteorder == "little" else ">f8"
_NATIVE_I32_TYPESTR = "<i4" if sys.byteorder == "little" else ">i4"


class EarthSnailFFIError(RuntimeError):
    """Raised when an EarthSnail C-ABI call returns a non-zero error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"EarthSnail FFI error ({code}): {message}")
        self.code = code
        self.ffi_message = message


@dataclass(frozen=True)
class GeodesicResult:
    distance_m: float
    gcarc_deg: float
    distance_deg_spherical: float
    azimuth_deg: float
    back_azimuth_deg: float


@dataclass
class WaveformTrace:
    network: str
    station: str
    location: str
    channel: str
    sampling_rate_hz: float
    start_epoch_s: int
    start_subsec_ns: int
    calib: float
    samples: "array.array[float]"
    sac_meta: dict[str, float]
    format_code: int = 0

    @property
    def seed_id(self) -> str:
        return f"{self.network}.{self.station}.{self.location}.{self.channel}"

    @property
    def npts(self) -> int:
        return len(self.samples)


@dataclass(frozen=True)
class TauPArrival:
    name: str
    purist_name: str
    time_s: float
    ray_param_s_per_rad: float
    ray_param_s_per_deg: float
    takeoff_angle_deg: float
    incident_angle_deg: float
    distance_deg: float
    purist_distance_deg: float
    source_depth_km: float


@dataclass
class TauPRayPath:
    arrival: TauPArrival
    points: list[tuple[float, float, float, float]]  # (dist_deg, depth_km, radius_km, time_s)
    planet_radius_km: float
    moho_depth_km: float
    cmb_depth_km: float
    iocb_depth_km: float


@dataclass
class TauPPiercePath:
    arrival: TauPArrival
    points: list[tuple[float, float, float, float]]  # (dist_deg, depth_km, p_s_per_rad, time_s)
    planet_radius_km: float
    moho_depth_km: float
    cmb_depth_km: float
    iocb_depth_km: float


@dataclass
class PickResult:
    pick_sample: Optional[int]
    peak_metric: float
    characteristic_function: Optional["array.array[float]"] = None


@dataclass
class StationXmlResponseResult:
    response: list[complex]
    latitude: float
    longitude: float
    elevation_m: float
    depth_m: float
    azimuth_deg: float
    dip_deg: float
    sample_rate_hz: float


@dataclass
class SacPzResponseResult:
    response: list[complex]
    constant: float


@dataclass
class PsdResult:
    freqs_hz: "array.array[float]"
    psd: "array.array[float]"


@dataclass
class SpectrogramResult:
    n_frames: int
    n_bins: int
    dt_frame_s: float
    df_hz: float
    power_db: "array.array[float]"  # row-major [n_frames * n_bins]

    def frame(self, index: int) -> "array.array[float]":
        if index < 0:
            index += self.n_frames
        if not (0 <= index < self.n_frames):
            raise IndexError(f"spectrogram frame index {index} out of range (n_frames={self.n_frames})")
        start = index * self.n_bins
        return self.power_db[start : start + self.n_bins]

    @property
    def freqs_hz(self) -> list[float]:
        return [i * self.df_hz for i in range(self.n_bins)]

    @property
    def times_s(self) -> list[float]:
        return [i * self.dt_frame_s for i in range(self.n_frames)]


@dataclass
class NoiseModelResult:
    periods_s: "array.array[float]"
    nlnm_db: "array.array[float]"
    nhnm_db: "array.array[float]"


@dataclass(frozen=True)
class FlinnPolarizationResult:
    azimuth_deg: float
    incidence_deg: float
    rectilinearity: float
    planarity: float
    eigenvalues: tuple[float, float, float]


@dataclass
class ResponseSpectrumResult:
    periods_s: "array.array[float]"
    psa_m_s2: "array.array[float]"
    psv_m_s: Optional["array.array[float]"] = None
    sd_m: Optional["array.array[float]"] = None


@dataclass(frozen=True)
class NodalPlaneResult:
    strike_deg: float
    dip_deg: float
    rake_deg: float


@dataclass(frozen=True)
class PrincipalAxisResult:
    azimuth_deg: float
    plunge_deg: float
    length: float


@dataclass
class MomentTensorResult:
    iso_pct: float
    dc_pct: float
    clvd_pct: float
    m0_nm: float
    mw: float
    nodal_plane_1: NodalPlaneResult
    nodal_plane_2: NodalPlaneResult
    t_axis: PrincipalAxisResult
    p_axis: PrincipalAxisResult
    n_axis: PrincipalAxisResult
    grid_size: int = 0
    beachball_grid: Optional["array.array[float]"] = None


@dataclass(frozen=True)
class HypocenterLocationResult:
    lat_deg: float
    lon_deg: float
    depth_km: float
    origin_time_s: float
    weighted_rms_s: float
    azimuthal_gap_deg: float
    iterations: int
    semi_axes_95pct_km: tuple[float, float, float]
    cov_diag_nedt: tuple[float, float, float, float]
    variance_scale_s2: float
    used_obs_count: int


def _platform_lib_names() -> list[str]:
    if sys.platform == "win32":
        return ["earthsnail_wasm.dll"]
    if sys.platform == "darwin":
        return ["libearthsnail_wasm.dylib", "earthsnail_wasm.dylib"]
    return ["libearthsnail_wasm.so", "earthsnail_wasm.so"]


def find_native_library(explicit_path: Optional[Union[str, pathlib.Path]] = None) -> pathlib.Path:
    if explicit_path is not None:
        p = pathlib.Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit EarthSnail library not found: {p}")

    env_path = os.environ.get("EARTHSNAIL_LIB_PATH")
    if env_path:
        p = pathlib.Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"EARTHSNAIL_LIB_PATH does not point to a file: {p}")

    pkg_dir = pathlib.Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    names = _platform_lib_names()

    search_dirs: list[pathlib.Path] = [
        pkg_dir,
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    ]

    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand

    raise FileNotFoundError(
        f"Could not locate {names[0]}. Build with `cargo build -p earthsnail-wasm --release` "
        f"or set EARTHSNAIL_LIB_PATH."
    )


def _decode_cstr_padded(raw: bytes) -> str:
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="replace").strip()


def unpack_eswf(buf: bytes) -> list[WaveformTrace]:
    if len(buf) < 16 or buf[:4] != b"ESWF":
        raise ValueError("Invalid ESWF wire header")
    version, trace_count, fmt_code = struct.unpack_from("<III", buf, 4)
    if version != 1:
        raise ValueError(f"Unsupported ESWF wire version: {version}")

    offset = 16
    traces: list[WaveformTrace] = []
    meta_keys = (
        "stla",
        "stlo",
        "stel",
        "stdp",
        "evla",
        "evlo",
        "evdp",
        "mag",
        "dist",
        "az",
        "baz",
        "gcarc",
        "cmpaz",
        "cmpinc",
    )

    for _ in range(trace_count):
        npts, fs, epoch_s, subsec_ns, _res, calib = struct.unpack_from("<QdqIId", buf, offset)
        sac_vals = struct.unpack_from("<14d", buf, offset + 40)
        sac_meta = {k: v for k, v in zip(meta_keys, sac_vals)}
        net = _decode_cstr_padded(buf[offset + 152 : offset + 160])
        sta = _decode_cstr_padded(buf[offset + 160 : offset + 168])
        loc = _decode_cstr_padded(buf[offset + 168 : offset + 176])
        cha = _decode_cstr_padded(buf[offset + 176 : offset + 184])
        origin_off = struct.unpack_from("<d", buf, offset + 184)[0]
        sac_meta["origin_offset_s"] = origin_off

        samp_start = offset + 192
        samp_end = samp_start + npts * 8
        samples = array.array("d")
        if sys.byteorder == "little":
            samples.frombytes(buf[samp_start:samp_end])
        else:
            samples.fromlist(list(struct.unpack_from(f"<{npts}d", buf, samp_start)))
        offset = samp_end

        traces.append(
            WaveformTrace(
                network=net,
                station=sta,
                location=loc,
                channel=cha,
                sampling_rate_hz=fs,
                start_epoch_s=epoch_s,
                start_subsec_ns=subsec_ns,
                calib=calib,
                samples=samples,
                sac_meta=sac_meta,
                format_code=fmt_code,
            )
        )
    return traces


def unpack_estt(buf: bytes) -> list[TauPArrival]:
    if len(buf) < 16 or buf[:4] != b"ESTT":
        raise ValueError("Invalid ESTT wire header")
    version, count, _ = struct.unpack_from("<III", buf, 4)
    if version != 1:
        raise ValueError(f"Unsupported ESTT wire version: {version}")

    arrivals: list[TauPArrival] = []
    offset = 16
    for _ in range(count):
        (
            time_s,
            p_rad,
            p_deg,
            takeoff,
            incident,
            dist_deg,
            purist_dist,
            depth_km,
        ) = struct.unpack_from("<8d", buf, offset)
        name = _decode_cstr_padded(buf[offset + 64 : offset + 80])
        purist_name = _decode_cstr_padded(buf[offset + 80 : offset + 96])
        offset += 96
        arrivals.append(
            TauPArrival(
                name=name,
                purist_name=purist_name,
                time_s=time_s,
                ray_param_s_per_rad=p_rad,
                ray_param_s_per_deg=p_deg,
                takeoff_angle_deg=takeoff,
                incident_angle_deg=incident,
                distance_deg=dist_deg,
                purist_distance_deg=purist_dist,
                source_depth_km=depth_km,
            )
        )
    return arrivals


def unpack_esrp(buf: bytes, requested_dist_deg: float) -> list[TauPRayPath]:
    if len(buf) < 48 or buf[:4] not in (b"ESRP", b"ESPP"):
        raise ValueError("Invalid ESRP/ESPP wire header")
    version, count, _ = struct.unpack_from("<III", buf, 4)
    if version != 1:
        raise ValueError(f"Unsupported ESRP wire version: {version}")
    r_planet, moho, cmb, iocb = struct.unpack_from("<4d", buf, 16)

    offset = 48
    paths: list[TauPRayPath] = []
    for _ in range(count):
        time_s, p_rad, p_deg, takeoff, incident, purist_dist, n_pts = struct.unpack_from(
            "<6dQ", buf, offset
        )
        name = _decode_cstr_padded(buf[offset + 56 : offset + 72])
        depth_km = struct.unpack_from("<d", buf, offset + 72)[0]
        offset += 80
        pts: list[tuple[float, float, float, float]] = []
        for _ in range(n_pts):
            pts.append(struct.unpack_from("<4d", buf, offset))
            offset += 32
        arr = TauPArrival(
            name=name,
            purist_name=name,
            time_s=time_s,
            ray_param_s_per_rad=p_rad,
            ray_param_s_per_deg=p_deg,
            takeoff_angle_deg=takeoff,
            incident_angle_deg=incident,
            distance_deg=requested_dist_deg,
            purist_distance_deg=purist_dist,
            source_depth_km=depth_km,
        )
        paths.append(
            TauPRayPath(
                arrival=arr,
                points=pts,
                planet_radius_km=r_planet,
                moho_depth_km=moho,
                cmb_depth_km=cmb,
                iocb_depth_km=iocb,
            )
        )
    return paths


def unpack_espp(buf: bytes, requested_dist_deg: float) -> list[TauPPiercePath]:
    if len(buf) < 48 or buf[:4] != b"ESPP":
        raise ValueError("Invalid ESPP wire header")
    ray_paths = unpack_esrp(buf, requested_dist_deg)
    return [
        TauPPiercePath(
            arrival=rp.arrival,
            points=rp.points,
            planet_radius_km=rp.planet_radius_km,
            moho_depth_km=rp.moho_depth_km,
            cmb_depth_km=rp.cmb_depth_km,
            iocb_depth_km=rp.iocb_depth_km,
        )
        for rp in ray_paths
    ]


def unpack_essp(buf: bytes) -> SpectrogramResult:
    if len(buf) < 32 or buf[:4] != b"ESSP":
        raise ValueError("Invalid ESSP wire header")
    version, n_frames, n_bins = struct.unpack_from("<III", buf, 4)
    if version != 1:
        raise ValueError(f"Unsupported ESSP wire version: {version}")
    dt_frame_s, df_hz = struct.unpack_from("<dd", buf, 16)
    expected_len = 32 + n_frames * n_bins * 8
    if len(buf) < expected_len:
        raise ValueError(f"Truncated ESSP payload: expected {expected_len} bytes, got {len(buf)}")
    power_db = array.array("d")
    if sys.byteorder == "little":
        power_db.frombytes(buf[32:expected_len])
    else:
        power_db.fromlist(list(struct.unpack_from(f"<{n_frames * n_bins}d", buf, 32)))
    return SpectrogramResult(
        n_frames=n_frames,
        n_bins=n_bins,
        dt_frame_s=dt_frame_s,
        df_hz=df_hz,
        power_db=power_db,
    )


# ---------------------------------------------------------------------------
# Zero-Copy ctypes Buffer Helpers (Pure Python stdlib, NumPy-compatible)
# ---------------------------------------------------------------------------


def as_c_double_ptr(
    samples: Any,
) -> tuple[ctypes.POINTER(ctypes.c_double), int, Any, bool]:
    """Return `(ptr, n, keepalive_owner, is_zero_copy)` for read-only `const double*` FFI inputs.

    Avoids copying when `samples` is a contiguous 8-byte-aligned `array.array('d')`,
    `ctypes.Array` of `c_double`, `memoryview('d')`, or NumPy `float64` 1D C-contiguous
    array (detected via `__array_interface__` with zero NumPy import overhead).
    """
    if isinstance(samples, ctypes.Array) and getattr(samples, "_type_", None) is ctypes.c_double:
        n = len(samples)
        if n == 0:
            return ctypes.POINTER(ctypes.c_double)(), 0, samples, True
        addr = ctypes.addressof(samples)
        if (addr & 7) == 0:
            return ctypes.cast(samples, ctypes.POINTER(ctypes.c_double)), n, samples, True

    if isinstance(samples, array.array) and samples.typecode == "d":
        n = len(samples)
        if n == 0:
            return ctypes.POINTER(ctypes.c_double)(), 0, samples, True
        addr, _ = samples.buffer_info()
        if (addr & 7) == 0:
            try:
                view = (ctypes.c_double * n).from_buffer(samples)
                return ctypes.cast(view, ctypes.POINTER(ctypes.c_double)), n, (samples, view), True
            except (TypeError, BufferError, ValueError):
                pass

    ai = getattr(samples, "__array_interface__", None)
    if isinstance(ai, dict):
        shape = ai.get("shape")
        typestr = ai.get("typestr")
        strides = ai.get("strides")
        data_pair = ai.get("data")
        if (
            isinstance(shape, tuple)
            and len(shape) == 1
            and typestr in (_NATIVE_F64_TYPESTR, "=f8")
            and strides is None
            and isinstance(data_pair, tuple)
            and len(data_pair) >= 1
        ):
            n = int(shape[0])
            if n == 0:
                return ctypes.POINTER(ctypes.c_double)(), 0, samples, True
            addr = int(data_pair[0])
            if addr != 0 and (addr & 7) == 0:
                return ctypes.cast(addr, ctypes.POINTER(ctypes.c_double)), n, samples, True

    if isinstance(samples, memoryview) and samples.format == "d" and samples.c_contiguous and samples.ndim == 1:
        n = len(samples)
        if n == 0:
            return ctypes.POINTER(ctypes.c_double)(), 0, samples, True
        if not samples.readonly:
            try:
                view = (ctypes.c_double * n).from_buffer(samples)
                if (ctypes.addressof(view) & 7) == 0:
                    return ctypes.cast(view, ctypes.POINTER(ctypes.c_double)), n, (samples, view), True
            except (TypeError, BufferError, ValueError):
                pass

    # Fallback: C-level conversion into array.array('d') (orders of magnitude faster than ctypes varargs)
    buf = array.array("d", samples)
    n = len(buf)
    if n == 0:
        return ctypes.POINTER(ctypes.c_double)(), 0, buf, False
    addr, _ = buf.buffer_info()
    if (addr & 7) == 0:
        view = (ctypes.c_double * n).from_buffer(buf)
        return ctypes.cast(view, ctypes.POINTER(ctypes.c_double)), n, (buf, view), False
    c_arr = (ctypes.c_double * n)()
    ctypes.memmove(c_arr, addr, n * 8)
    return ctypes.cast(c_arr, ctypes.POINTER(ctypes.c_double)), n, c_arr, False


def as_c_int32_ptr(
    samples: Any,
) -> tuple[ctypes.POINTER(ctypes.c_int32), int, Any, bool]:
    """Return `(ptr, n, keepalive_owner, is_zero_copy)` for read-only `const int32_t*` FFI inputs."""
    if isinstance(samples, ctypes.Array) and getattr(samples, "_type_", None) is ctypes.c_int32:
        n = len(samples)
        if n == 0:
            return ctypes.POINTER(ctypes.c_int32)(), 0, samples, True
        if (ctypes.addressof(samples) & 3) == 0:
            return ctypes.cast(samples, ctypes.POINTER(ctypes.c_int32)), n, samples, True

    if isinstance(samples, array.array) and samples.typecode == "i" and samples.itemsize == 4:
        n = len(samples)
        if n == 0:
            return ctypes.POINTER(ctypes.c_int32)(), 0, samples, True
        addr, _ = samples.buffer_info()
        if (addr & 3) == 0:
            try:
                view = (ctypes.c_int32 * n).from_buffer(samples)
                return ctypes.cast(view, ctypes.POINTER(ctypes.c_int32)), n, (samples, view), True
            except (TypeError, BufferError, ValueError):
                pass

    ai = getattr(samples, "__array_interface__", None)
    if isinstance(ai, dict):
        shape = ai.get("shape")
        typestr = ai.get("typestr")
        strides = ai.get("strides")
        data_pair = ai.get("data")
        if (
            isinstance(shape, tuple)
            and len(shape) == 1
            and typestr in (_NATIVE_I32_TYPESTR, "=i4")
            and strides is None
            and isinstance(data_pair, tuple)
            and len(data_pair) >= 1
        ):
            n = int(shape[0])
            if n == 0:
                return ctypes.POINTER(ctypes.c_int32)(), 0, samples, True
            addr = int(data_pair[0])
            if addr != 0 and (addr & 3) == 0:
                return ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)), n, samples, True

    buf = array.array("i", (int(x) for x in samples))
    n = len(buf)
    if n == 0:
        return ctypes.POINTER(ctypes.c_int32)(), 0, buf, False
    view = (ctypes.c_int32 * n).from_buffer(buf)
    return ctypes.cast(view, ctypes.POINTER(ctypes.c_int32)), n, (buf, view), False


def as_c_u8_ptr(data: Union[bytes, bytearray, memoryview]) -> tuple[ctypes.c_void_p, int, Any, bool]:
    """Return `(void_ptr, n_bytes, keepalive_owner, is_zero_copy)` for binary/UTF-8 byte inputs."""
    if isinstance(data, bytes):
        n = len(data)
        if n == 0:
            return ctypes.c_void_p(0), 0, data, True
        c_p = ctypes.c_char_p(data)
        return ctypes.cast(c_p, ctypes.c_void_p), n, (data, c_p), True
    if isinstance(data, bytearray):
        n = len(data)
        if n == 0:
            return ctypes.c_void_p(0), 0, data, True
        view = (ctypes.c_uint8 * n).from_buffer(data)
        return ctypes.cast(view, ctypes.c_void_p), n, (data, view), True
    if isinstance(data, memoryview) and data.c_contiguous:
        bview = data.cast("B")
        n = len(bview)
        if n == 0:
            return ctypes.c_void_p(0), 0, data, True
        if not bview.readonly:
            view = (ctypes.c_uint8 * n).from_buffer(bview)
            return ctypes.cast(view, ctypes.c_void_p), n, (data, bview, view), True
    raw = bytes(data)
    n = len(raw)
    if n == 0:
        return ctypes.c_void_p(0), 0, raw, False
    c_p = ctypes.c_char_p(raw)
    return ctypes.cast(c_p, ctypes.c_void_p), n, (raw, c_p), False


def _alloc_f64_array(n: int) -> tuple["array.array[float]", ctypes.POINTER(ctypes.c_double), Any]:
    """Allocate a writable `array.array('d')` of length `n` and expose a zero-copy ctypes view."""
    out = array.array("d")
    if n <= 0:
        return out, ctypes.POINTER(ctypes.c_double)(), out
    out.frombytes(bytes(n * 8))
    addr, _ = out.buffer_info()
    if (addr & 7) == 0:
        view = (ctypes.c_double * n).from_buffer(out)
        return out, ctypes.cast(view, ctypes.POINTER(ctypes.c_double)), view
    c_arr = (ctypes.c_double * n)()
    return out, ctypes.cast(c_arr, ctypes.POINTER(ctypes.c_double)), c_arr


def _alloc_i32_array(n: int) -> tuple["array.array[int]", ctypes.POINTER(ctypes.c_int32), Any]:
    """Allocate a writable `array.array('i')` of length `n` and expose a zero-copy ctypes view."""
    out = array.array("i")
    if n <= 0:
        return out, ctypes.POINTER(ctypes.c_int32)(), out
    out.frombytes(bytes(n * 4))
    view = (ctypes.c_int32 * n).from_buffer(out)
    return out, ctypes.cast(view, ctypes.POINTER(ctypes.c_int32)), view


def _to_c_double_array(samples: Sequence[float]) -> tuple[ctypes.Array[ctypes.c_double], int]:
    """Backward-compatible helper returning a `(c_double * n, n)` array."""
    if isinstance(samples, array.array) and samples.typecode == "d":
        n = len(samples)
        if n == 0:
            return (ctypes.c_double * 0)(), 0
        try:
            return (ctypes.c_double * n).from_buffer(samples), n
        except (TypeError, BufferError, ValueError):
            addr, _ = samples.buffer_info()
            arr = (ctypes.c_double * n)()
            ctypes.memmove(arr, addr, n * 8)
            return arr, n
    buf = array.array("d", samples)
    n = len(buf)
    if n == 0:
        return (ctypes.c_double * 0)(), 0
    arr = (ctypes.c_double * n)()
    addr, _ = buf.buffer_info()
    ctypes.memmove(arr, addr, n * 8)
    return arr, n


def _parse_unit_code(target_unit: Union[int, str]) -> int:
    if isinstance(target_unit, int):
        return target_unit
    u_map = {
        "disp": ES_UNIT_DISP,
        "displacement": ES_UNIT_DISP,
        "vel": ES_UNIT_VEL,
        "velocity": ES_UNIT_VEL,
        "acc": ES_UNIT_ACC,
        "acceleration": ES_UNIT_ACC,
    }
    key = target_unit.strip().lower()
    if key not in u_map:
        raise ValueError(f"Unsupported target_unit: {target_unit!r} (expected DISP, VEL, or ACC)")
    return u_map[key]


class TauEngineHandle:
    """Managed, thread-safe wrapper around an opaque Rust `EsTauEngine*` handle.

    Reuses precomputed slowness/tau tables across repeated `travel_times`, `ray_paths`,
    and `pierce_points` queries instead of rebuilding the Earth velocity model every call.
    """

    def __init__(self, lib: "EarthSnailLib", model: str = "iasp91") -> None:
        self._lib = lib
        self.model = model
        self._lock = threading.RLock()
        m_bytes = model.encode("utf-8")
        m_ptr, m_len, _keep, _ = as_c_u8_ptr(m_bytes)
        handle = lib._dll.es_taup_engine_create(m_ptr, m_len)
        if not handle:
            lib._check(ES_ERR_INVALID_ARG)
            raise EarthSnailFFIError(ES_ERR_INVALID_ARG, f"Failed to create EsTauEngine for {model!r}")
        self._handle: Optional[int] = int(handle)

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    @property
    def raw_ptr(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("TauEngineHandle has been closed")
        return ctypes.c_void_p(self._handle)

    def travel_times(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "pP", "PP", "PcP", "S", "SKS", "PKIKP"),
    ) -> list[TauPArrival]:
        return self._lib.taup_travel_times(depth_km, distance_deg, phases, model=self.model, engine=self)

    def ray_paths(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
    ) -> list[TauPRayPath]:
        return self._lib.taup_ray_paths(depth_km, distance_deg, phases, model=self.model, engine=self)

    def pierce_points(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
    ) -> list[TauPPiercePath]:
        return self._lib.taup_pierce_points(depth_km, distance_deg, phases, model=self.model, engine=self)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                ptr = ctypes.c_void_p(self._handle)
                self._handle = None
                try:
                    self._lib._dll.es_taup_engine_free(ptr)
                except Exception:
                    pass

    def __enter__(self) -> "TauEngineHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class EarthSnailLib:
    """Bound ctypes wrapper exposing all 33 C-ABI entrypoints of `earthsnail_wasm`."""

    def __init__(self, lib_path: Optional[Union[str, pathlib.Path]] = None) -> None:
        self.path = find_native_library(lib_path)
        self._dll = ctypes.CDLL(str(self.path))
        self._tau_lock = threading.RLock()
        self._tau_engine_cache: dict[str, TauEngineHandle] = {}
        self._bind_signatures()
        abi = self._dll.es_abi_version()
        if abi != ES_ABI_VERSION:
            raise RuntimeError(f"ABI mismatch in {self.path}: expected {ES_ABI_VERSION}, got {abi}")

    def _bind_signatures(self) -> None:
        d = self._dll
        c_void_p = ctypes.c_void_p
        c_size = ctypes.c_size_t
        c_f64 = ctypes.c_double
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i32 = ctypes.c_int32
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u32 = ctypes.c_uint32
        c_i64 = ctypes.c_int64
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_void_pp = ctypes.POINTER(c_void_p)
        c_size_p = ctypes.POINTER(c_size)

        # 1. Memory & Thread-Local Error Management (6)
        d.es_abi_version.argtypes = []
        d.es_abi_version.restype = c_u32

        d.es_alloc.argtypes = [c_size]
        d.es_alloc.restype = c_void_p

        d.es_free.argtypes = [c_void_p, c_size]
        d.es_free.restype = None

        d.es_last_error_ptr.argtypes = []
        d.es_last_error_ptr.restype = c_void_p

        d.es_last_error_len.argtypes = []
        d.es_last_error_len.restype = c_size

        d.es_clear_error.argtypes = []
        d.es_clear_error.restype = None

        # 2. Waveform Auto-Sniffing Decode & Lossless Encode (6)
        d.es_decode_waveforms.argtypes = [c_void_p, c_size, c_void_pp, c_size_p]
        d.es_decode_waveforms.restype = c_i32

        d.es_decode_steim2_frames.argtypes = [c_void_p, c_size, c_size, c_i32_p]
        d.es_decode_steim2_frames.restype = c_i32

        d.es_encode_steim2_frames.argtypes = [c_i32_p, c_size, c_i32, c_void_pp, c_size_p]
        d.es_encode_steim2_frames.restype = c_i32

        d.es_encode_sac.argtypes = [
            c_void_p, c_size, c_i64, c_i32, c_f64, c_f64_p, c_size, c_u32, c_void_pp, c_size_p,
        ]
        d.es_encode_sac.restype = c_i32

        d.es_encode_mseed2_steim2.argtypes = [
            c_void_p, c_size, c_i64, c_i32, c_f64, c_f64_p, c_size, c_u32, c_void_pp, c_size_p,
        ]
        d.es_encode_mseed2_steim2.restype = c_i32

        d.es_encode_mseed3.argtypes = [
            c_void_p, c_size, c_i64, c_i32, c_f64, c_f64_p, c_size, c_u32, c_void_pp, c_size_p,
        ]
        d.es_encode_mseed3.restype = c_i32

        # 3. Metadata & Antipodal-Safe Karney WGS84 Geodesics (3)
        d.es_wgs84_geodesic.argtypes = [c_f64, c_f64, c_f64, c_f64, c_f64_p]
        d.es_wgs84_geodesic.restype = c_i32

        d.es_parse_stationxml_eval_response.argtypes = [
            c_void_p, c_size, c_void_p, c_size, c_i64, c_u32, c_f64_p, c_size, c_f64_p, c_f64_p,
        ]
        d.es_parse_stationxml_eval_response.restype = c_i32

        d.es_parse_sacpz.argtypes = [
            c_void_p, c_size, c_u32, c_f64_p, c_size, c_f64_p, c_f64_p,
        ]
        d.es_parse_sacpz.restype = c_i32

        # 4. Real-Time Digital Signal Processing (12)
        d.es_demean_detrend_taper.argtypes = [c_f64_p, c_size, c_u32, c_u32, c_f64]
        d.es_demean_detrend_taper.restype = c_i32

        d.es_sos_filter.argtypes = [
            c_f64_p, c_size, c_f64, c_u32, c_u32, c_u32, c_f64, c_f64, c_f64, c_u32, c_f64_p,
        ]
        d.es_sos_filter.restype = c_i32

        d.es_remove_response.argtypes = [
            c_f64_p, c_size, c_f64, c_void_p, c_size, c_u32, c_void_p, c_size, c_i64, c_u32,
            c_f64_p, c_f64, c_f64_p,
        ]
        d.es_remove_response.restype = c_i32

        d.es_rfft_psd.argtypes = [
            c_f64_p, c_size, c_f64, c_size, c_size, c_f64_p, c_f64_p, c_size, c_size_p,
        ]
        d.es_rfft_psd.restype = c_i32

        d.es_stft_spectrogram.argtypes = [
            c_f64_p, c_size, c_f64, c_size, c_size, c_void_pp, c_size_p,
        ]
        d.es_stft_spectrogram.restype = c_i32

        d.es_nlnm_nhnm.argtypes = [c_f64_p, c_size, c_f64_p, c_f64_p]
        d.es_nlnm_nhnm.restype = c_i32

        d.es_hilbert_envelope.argtypes = [c_f64_p, c_size, c_f64_p]
        d.es_hilbert_envelope.restype = c_i32

        d.es_pick_arrivals.argtypes = [
            c_f64_p, c_size, c_f64, c_u32, c_f64, c_f64, c_f64, c_i64_p, c_f64_p, c_f64_p,
        ]
        d.es_pick_arrivals.restype = c_i32

        d.es_rotate_3c.argtypes = [
            c_f64_p, c_f64_p, c_f64_p, c_size, c_u32, c_f64, c_f64, c_f64_p, c_f64_p, c_f64_p,
        ]
        d.es_rotate_3c.restype = c_i32

        d.es_flinn_polarization.argtypes = [
            c_f64_p, c_f64_p, c_f64_p, c_size, c_f64, c_f64_p,
        ]
        d.es_flinn_polarization.restype = c_i32

        d.es_response_spectrum.argtypes = [
            c_f64_p, c_size, c_f64, c_f64_p, c_size, c_f64, c_f64_p, c_f64_p, c_f64_p,
        ]
        d.es_response_spectrum.restype = c_i32

        d.es_moment_tensor_decompose.argtypes = [c_f64_p, c_u32, c_f64_p, c_size, c_f64_p]
        d.es_moment_tensor_decompose.restype = c_i32

        # 5. Real-Time TauP Spherical Ray Engine & 4D Hypocenter Locator (6)
        d.es_taup_engine_create.argtypes = [c_void_p, c_size]
        d.es_taup_engine_create.restype = c_void_p

        d.es_taup_engine_free.argtypes = [c_void_p]
        d.es_taup_engine_free.restype = None

        for fn_name in ("es_taup_travel_times", "es_taup_ray_paths", "es_taup_pierce_points"):
            fn = getattr(d, fn_name)
            fn.argtypes = [
                c_void_p, c_void_p, c_size, c_f64, c_f64, c_void_p, c_size, c_void_pp, c_size_p,
            ]
            fn.restype = c_i32

        d.es_locate_hypocenter.argtypes = [
            c_void_p, c_size, c_f64_p, c_void_p, c_size, c_size, c_u32, c_f64_p,
        ]
        d.es_locate_hypocenter.restype = c_i32

    # ------------------------------------------------------------------
    # 1. Memory & Error Management
    # ------------------------------------------------------------------

    def abi_version(self) -> int:
        return int(self._dll.es_abi_version())

    def alloc_raw(self, length: int) -> ctypes.c_void_p:
        ptr = self._dll.es_alloc(length)
        if not ptr:
            self._check(ES_ERR_ALLOC)
            raise EarthSnailFFIError(ES_ERR_ALLOC, f"es_alloc({length}) returned NULL")
        return ctypes.c_void_p(ptr)

    def free_raw(self, ptr: Optional[ctypes.c_void_p], length: int) -> None:
        if ptr is None or not getattr(ptr, "value", ptr) or length <= 0:
            return
        self._dll.es_free(ptr, length)

    def last_error(self) -> str:
        err_len = self._dll.es_last_error_len()
        err_ptr = self._dll.es_last_error_ptr()
        if err_ptr and err_len:
            return ctypes.string_at(err_ptr, err_len).decode("utf-8", errors="replace")
        return ""

    def clear_error(self) -> None:
        self._dll.es_clear_error()

    def _check(self, code: int) -> None:
        if code == ES_OK:
            return
        msg = self.last_error() or "unknown error"
        raise EarthSnailFFIError(code, msg)

    def _consume_owned(self, ptr: ctypes.c_void_p, length: ctypes.c_size_t) -> bytes:
        if not ptr.value or length.value == 0:
            return b""
        try:
            return ctypes.string_at(ptr.value, length.value)
        finally:
            self._dll.es_free(ptr, length)

    # ------------------------------------------------------------------
    # 2. Waveform Auto-Sniffing Decode & Lossless Encode
    # ------------------------------------------------------------------

    def read_waveforms(self, source: Union[bytes, bytearray, memoryview, str, pathlib.Path]) -> list[WaveformTrace]:
        raw: Union[bytes, bytearray, memoryview] = (
            pathlib.Path(source).read_bytes() if isinstance(source, (str, pathlib.Path)) else source
        )
        in_ptr, in_len, _keep, _ = as_c_u8_ptr(raw)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_decode_waveforms(in_ptr, in_len, ctypes.byref(out_ptr), ctypes.byref(out_len))
        self._check(rc)
        payload = self._consume_owned(out_ptr, out_len)
        return unpack_eswf(payload)

    def decode_steim2_frames(
        self, frames: Union[bytes, bytearray, memoryview], n_samples: int
    ) -> "array.array[int]":
        f_ptr, f_len, _keep, _ = as_c_u8_ptr(frames)
        out_arr, out_ptr, _out_keep = _alloc_i32_array(n_samples)
        rc = self._dll.es_decode_steim2_frames(f_ptr, f_len, n_samples, out_ptr)
        self._check(rc)
        return out_arr

    def encode_steim2_frames(self, samples_i32: Sequence[int], *, d0: int = 0) -> bytes:
        in_ptr, n, _keep, _ = as_c_int32_ptr(samples_i32)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_encode_steim2_frames(
            in_ptr, n, int(d0), ctypes.byref(out_ptr), ctypes.byref(out_len)
        )
        self._check(rc)
        return self._consume_owned(out_ptr, out_len)

    def encode_mseed2_steim2(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        *,
        channel: str = "XX.STA.00.BHZ",
        start_epoch_s: int = 1_700_000_000,
        start_subsec_ns: int = 0,
        record_len: int = 512,
    ) -> bytes:
        ch_ptr, ch_len, _ch_keep, _ = as_c_u8_ptr(channel.encode("utf-8"))
        c_ptr, n, _s_keep, _ = as_c_double_ptr(samples)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_encode_mseed2_steim2(
            ch_ptr, ch_len, start_epoch_s, start_subsec_ns, sampling_rate_hz,
            c_ptr, n, record_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        self._check(rc)
        return self._consume_owned(out_ptr, out_len)

    def encode_mseed3(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        *,
        channel: str = "XX.STA.00.BHZ",
        start_epoch_s: int = 1_700_000_000,
        start_subsec_ns: int = 0,
        encoding: Union[int, str] = "float64",
    ) -> bytes:
        enc_map = {
            "int16": 1,
            "int32": 3,
            "float32": 4,
            "float64": 5,
            "steim1": 10,
            "steim2": 11,
        }
        enc_code = encoding if isinstance(encoding, int) else enc_map[encoding.strip().lower()]
        ch_ptr, ch_len, _ch_keep, _ = as_c_u8_ptr(channel.encode("utf-8"))
        c_ptr, n, _s_keep, _ = as_c_double_ptr(samples)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_encode_mseed3(
            ch_ptr, ch_len, start_epoch_s, start_subsec_ns, sampling_rate_hz,
            c_ptr, n, enc_code, ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        self._check(rc)
        return self._consume_owned(out_ptr, out_len)

    def encode_sac(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        *,
        channel: str = "XX.STA.00.BHZ",
        start_epoch_s: int = 1_700_000_000,
        start_subsec_ns: int = 0,
        big_endian: bool = False,
        alpha: bool = False,
    ) -> bytes:
        fmt_mode = 2 if alpha else (1 if big_endian else 0)
        ch_ptr, ch_len, _ch_keep, _ = as_c_u8_ptr(channel.encode("utf-8"))
        c_ptr, n, _s_keep, _ = as_c_double_ptr(samples)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_encode_sac(
            ch_ptr, ch_len, start_epoch_s, start_subsec_ns, sampling_rate_hz,
            c_ptr, n, fmt_mode, ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        self._check(rc)
        return self._consume_owned(out_ptr, out_len)

    # ------------------------------------------------------------------
    # 3. Metadata & Antipodal-Safe Karney WGS84 Geodesics
    # ------------------------------------------------------------------

    def wgs84_geodesic(
        self, lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
    ) -> GeodesicResult:
        out5 = (ctypes.c_double * 5)()
        rc = self._dll.es_wgs84_geodesic(lat1_deg, lon1_deg, lat2_deg, lon2_deg, out5)
        self._check(rc)
        return GeodesicResult(
            distance_m=out5[0],
            gcarc_deg=out5[1],
            distance_deg_spherical=out5[2],
            azimuth_deg=out5[3],
            back_azimuth_deg=out5[4],
        )

    def parse_stationxml_eval_response(
        self,
        xml_source: Union[bytes, bytearray, memoryview, str, pathlib.Path],
        freqs_hz: Sequence[float] = (),
        *,
        channel: str = "",
        epoch_s: int = 0,
        target_unit: Union[int, str] = "VEL",
    ) -> StationXmlResponseResult:
        raw: Union[bytes, bytearray, memoryview]
        if isinstance(xml_source, pathlib.Path):
            raw = xml_source.read_bytes()
        elif isinstance(xml_source, str):
            raw = xml_source.encode("utf-8") if "<" in xml_source else pathlib.Path(xml_source).read_bytes()
        else:
            raw = xml_source
        xml_ptr, xml_len, _x_keep, _ = as_c_u8_ptr(raw)
        ch_ptr, ch_len, _c_keep, _ = as_c_u8_ptr(channel.encode("utf-8"))
        f_ptr, n_freqs, _f_keep, _ = as_c_double_ptr(freqs_hz)
        re_im_arr, re_im_ptr, _r_keep = _alloc_f64_array(2 * n_freqs)
        meta7 = (ctypes.c_double * 7)()
        unit_code = _parse_unit_code(target_unit)
        rc = self._dll.es_parse_stationxml_eval_response(
            xml_ptr, xml_len, ch_ptr, ch_len, epoch_s, unit_code, f_ptr, n_freqs, re_im_ptr, meta7
        )
        self._check(rc)
        resp = [complex(re_im_arr[2 * i], re_im_arr[2 * i + 1]) for i in range(n_freqs)]
        return StationXmlResponseResult(
            response=resp,
            latitude=float(meta7[0]),
            longitude=float(meta7[1]),
            elevation_m=float(meta7[2]),
            depth_m=float(meta7[3]),
            azimuth_deg=float(meta7[4]),
            dip_deg=float(meta7[5]),
            sample_rate_hz=float(meta7[6]),
        )

    def parse_sacpz(
        self,
        pz_source: Union[bytes, bytearray, memoryview, str, pathlib.Path],
        freqs_hz: Sequence[float] = (),
        *,
        target_unit: Union[int, str] = "VEL",
    ) -> SacPzResponseResult:
        raw: Union[bytes, bytearray, memoryview]
        if isinstance(pz_source, pathlib.Path):
            raw = pz_source.read_bytes()
        elif isinstance(pz_source, str):
            raw = pz_source.encode("utf-8") if "\n" in pz_source or "ZEROS" in pz_source.upper() else pathlib.Path(pz_source).read_bytes()
        else:
            raw = pz_source
        pz_ptr, pz_len, _p_keep, _ = as_c_u8_ptr(raw)
        f_ptr, n_freqs, _f_keep, _ = as_c_double_ptr(freqs_hz)
        re_im_arr, re_im_ptr, _r_keep = _alloc_f64_array(2 * n_freqs)
        const_val = ctypes.c_double(0.0)
        unit_code = _parse_unit_code(target_unit)
        rc = self._dll.es_parse_sacpz(
            pz_ptr, pz_len, unit_code, f_ptr, n_freqs, re_im_ptr, ctypes.byref(const_val)
        )
        self._check(rc)
        resp = [complex(re_im_arr[2 * i], re_im_arr[2 * i + 1]) for i in range(n_freqs)]
        return SacPzResponseResult(response=resp, constant=float(const_val.value))

    # ------------------------------------------------------------------
    # 4. Real-Time Digital Signal Processing (DSP)
    # ------------------------------------------------------------------

    def demean_detrend_taper(
        self,
        samples: Sequence[float],
        *,
        demean: bool = True,
        detrend_linear: bool = False,
        taper: bool = False,
        taper_type: Union[int, str] = "hann",
        taper_max_pct: float = 0.05,
        in_place: bool = False,
    ) -> "array.array[float]":
        flags = (
            (ES_PREPROC_DEMEAN if demean else 0)
            | (ES_PREPROC_DETREND_LINEAR if detrend_linear else 0)
            | (ES_PREPROC_TAPER if taper else 0)
        )
        tt_map = {
            "hann": 0,
            "hamming": 1,
            "cosine": 2,
            "saccosine": 3,
            "sac_cosine": 3,
            "blackman": 4,
            "kaiser": 5,
        }
        tt_code = taper_type if isinstance(taper_type, int) else tt_map[taper_type.strip().lower()]

        if in_place and isinstance(samples, array.array) and samples.typecode == "d":
            out_arr = samples
            n = len(out_arr)
            view = (ctypes.c_double * n).from_buffer(out_arr) if n > 0 else (ctypes.c_double * 0)()
            ptr = ctypes.cast(view, ctypes.POINTER(ctypes.c_double)) if n > 0 else ctypes.POINTER(ctypes.c_double)()
            rc = self._dll.es_demean_detrend_taper(ptr, n, flags, tt_code, float(taper_max_pct))
            self._check(rc)
            return out_arr

        out_arr = array.array("d", samples)
        n = len(out_arr)
        view = (ctypes.c_double * n).from_buffer(out_arr) if n > 0 else (ctypes.c_double * 0)()
        ptr = ctypes.cast(view, ctypes.POINTER(ctypes.c_double)) if n > 0 else ctypes.POINTER(ctypes.c_double)()
        rc = self._dll.es_demean_detrend_taper(ptr, n, flags, tt_code, float(taper_max_pct))
        self._check(rc)
        return out_arr

    def filter_trace(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        f_low_hz: float,
        f_high_hz: float = 0.0,
        *,
        order: int = 4,
        family: Union[int, str] = "butter",
        band: Union[int, str] = "bandpass",
        zero_phase: Union[bool, int, str] = True,
        ripple_db: float = 1.0,
    ) -> "array.array[float]":
        fam_map = {
            "butter": ES_FILTER_BUTTERWORTH,
            "butterworth": ES_FILTER_BUTTERWORTH,
            "cheby1": ES_FILTER_CHEBYSHEV1,
            "chebyshev1": ES_FILTER_CHEBYSHEV1,
            "cheby2": ES_FILTER_CHEBYSHEV2,
            "chebyshev2": ES_FILTER_CHEBYSHEV2,
            "bessel": ES_FILTER_BESSEL_PHASE,
            "bessel_phase": ES_FILTER_BESSEL_PHASE,
            "bessel_delay": ES_FILTER_BESSEL_DELAY,
            "bessel_mag": ES_FILTER_BESSEL_MAG,
        }
        band_map = {
            "bandpass": ES_BAND_BANDPASS,
            "bp": ES_BAND_BANDPASS,
            "lowpass": ES_BAND_LOWPASS,
            "lp": ES_BAND_LOWPASS,
            "highpass": ES_BAND_HIGHPASS,
            "hp": ES_BAND_HIGHPASS,
            "bandstop": ES_BAND_BANDSTOP,
            "bs": ES_BAND_BANDSTOP,
        }
        fam_code = family if isinstance(family, int) else fam_map[family.strip().lower()]
        band_code = band if isinstance(band, int) else band_map[band.strip().lower()]
        if isinstance(zero_phase, bool):
            zp_mode = ES_PHASE_OBSPY_2PASS if zero_phase else ES_PHASE_CAUSAL
        elif isinstance(zero_phase, int):
            zp_mode = zero_phase
        else:
            zp_mode = {
                "causal": ES_PHASE_CAUSAL,
                "obspy": ES_PHASE_OBSPY_2PASS,
                "sac": ES_PHASE_OBSPY_2PASS,
                "filtfilt": ES_PHASE_SOSFILTFILT,
                "sosfiltfilt": ES_PHASE_SOSFILTFILT,
            }[zero_phase.strip().lower()]

        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        out_arr, out_ptr, _out_keep = _alloc_f64_array(n)
        rc = self._dll.es_sos_filter(
            in_ptr, n, sampling_rate_hz, fam_code, band_code, order,
            f_low_hz, f_high_hz, ripple_db, zp_mode, out_ptr,
        )
        self._check(rc)
        return out_arr

    def remove_response(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        metadata: Union[bytes, bytearray, memoryview, str, pathlib.Path],
        *,
        meta_format: Union[int, str] = "auto",
        channel: str = "",
        epoch_s: int = 0,
        target_unit: Union[int, str] = "VEL",
        pre_filt: Optional[Tuple[float, float, float, float]] = None,
        water_level_db: float = 60.0,
    ) -> "array.array[float]":
        fmt_map = {"stationxml": 0, "xml": 0, "sacpz": 1, "pz": 1, "auto": 2}
        fmt_code = meta_format if isinstance(meta_format, int) else fmt_map[meta_format.strip().lower()]
        if isinstance(metadata, pathlib.Path):
            raw_meta: Union[bytes, bytearray, memoryview] = metadata.read_bytes()
        elif isinstance(metadata, str):
            raw_meta = metadata.encode("utf-8") if ("\n" in metadata or "<" in metadata) else pathlib.Path(metadata).read_bytes()
        else:
            raw_meta = metadata
        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        meta_ptr, meta_len, _m_keep, _ = as_c_u8_ptr(raw_meta)
        ch_ptr, ch_len, _c_keep, _ = as_c_u8_ptr(channel.encode("utf-8"))
        if pre_filt is not None:
            if len(pre_filt) != 4:
                raise ValueError("pre_filt must be a 4-tuple (f1, f2, f3, f4) Hz")
            pf_buf = (ctypes.c_double * 4)(*[float(x) for x in pre_filt])
            pf_ptr = ctypes.cast(pf_buf, ctypes.POINTER(ctypes.c_double))
        else:
            pf_buf = None
            pf_ptr = ctypes.POINTER(ctypes.c_double)()
        out_arr, out_ptr, _out_keep = _alloc_f64_array(n)
        unit_code = _parse_unit_code(target_unit)
        rc = self._dll.es_remove_response(
            in_ptr, n, sampling_rate_hz, meta_ptr, meta_len, fmt_code,
            ch_ptr, ch_len, epoch_s, unit_code, pf_ptr, float(water_level_db), out_ptr,
        )
        self._check(rc)
        return out_arr

    def rfft_psd(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        *,
        nperseg: int = 0,
        noverlap: int = 0,
    ) -> PsdResult:
        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        bins_needed = ctypes.c_size_t(0)
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = self._dll.es_rfft_psd(
            in_ptr, n, sampling_rate_hz, nperseg, noverlap,
            null_f64, null_f64, 0, ctypes.byref(bins_needed),
        )
        self._check(rc)
        k = int(bins_needed.value)
        freqs_arr, freqs_ptr, _fk = _alloc_f64_array(k)
        psd_arr, psd_ptr, _pk = _alloc_f64_array(k)
        written = ctypes.c_size_t(0)
        rc = self._dll.es_rfft_psd(
            in_ptr, n, sampling_rate_hz, nperseg, noverlap,
            freqs_ptr, psd_ptr, k, ctypes.byref(written),
        )
        self._check(rc)
        m = int(written.value)
        return PsdResult(freqs_hz=freqs_arr[:m], psd=psd_arr[:m])

    def stft_spectrogram(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float,
        *,
        win_len: int = 256,
        hop_len: int = 64,
    ) -> SpectrogramResult:
        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self._dll.es_stft_spectrogram(
            in_ptr, n, sampling_rate_hz, win_len, hop_len,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        self._check(rc)
        return unpack_essp(self._consume_owned(out_ptr, out_len))

    def nlnm_nhnm(self, periods_s: Sequence[float]) -> NoiseModelResult:
        p_ptr, n, _p_keep, _ = as_c_double_ptr(periods_s)
        lo_arr, lo_ptr, _lo_keep = _alloc_f64_array(n)
        hi_arr, hi_ptr, _hi_keep = _alloc_f64_array(n)
        rc = self._dll.es_nlnm_nhnm(p_ptr, n, lo_ptr, hi_ptr)
        self._check(rc)
        return NoiseModelResult(
            periods_s=array.array("d", periods_s),
            nlnm_db=lo_arr,
            nhnm_db=hi_arr,
        )

    def hilbert_envelope(self, samples: Sequence[float]) -> "array.array[float]":
        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        out_arr, out_ptr, _out_keep = _alloc_f64_array(n)
        rc = self._dll.es_hilbert_envelope(in_ptr, n, out_ptr)
        self._check(rc)
        return out_arr

    def pick_arrivals(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float = 100.0,
        *,
        algorithm: Union[int, str] = "morse",
        param1: float = 0.0,
        param2: float = 0.0,
        param3: float = 0.0,
        return_cf: bool = False,
    ) -> PickResult:
        alg_map = {
            "classic_sta_lta": ES_PICK_CLASSIC_STA_LTA,
            "sta_lta": ES_PICK_CLASSIC_STA_LTA,
            "recursive_sta_lta": ES_PICK_RECURSIVE_STA_LTA,
            "rec_sta_lta": ES_PICK_RECURSIVE_STA_LTA,
            "baer": ES_PICK_BAER,
            "pk_baer": ES_PICK_BAER,
            "aic": ES_PICK_AIC,
            "morse": ES_PICK_MORSE,
        }
        alg_code = algorithm if isinstance(algorithm, int) else alg_map[algorithm.strip().lower()]
        in_ptr, n, _in_keep, _ = as_c_double_ptr(samples)
        pick_idx = ctypes.c_int64(-1)
        peak = ctypes.c_double(0.0)
        if return_cf:
            cf_arr, cf_ptr, _cf_keep = _alloc_f64_array(n)
        else:
            cf_arr = None
            cf_ptr = ctypes.POINTER(ctypes.c_double)()
            _cf_keep = None
        rc = self._dll.es_pick_arrivals(
            in_ptr, n, sampling_rate_hz, alg_code, float(param1), float(param2), float(param3),
            ctypes.byref(pick_idx), ctypes.byref(peak), cf_ptr,
        )
        self._check(rc)
        return PickResult(
            pick_sample=None if pick_idx.value < 0 else int(pick_idx.value),
            peak_metric=float(peak.value),
            characteristic_function=cf_arr,
        )

    def pick_morse(
        self,
        samples: Sequence[float],
        sampling_rate_hz: float = 100.0,
        *,
        nsta: int = 0,
        nlta: int = 0,
        thr_on: float = 0.0,
        return_cf: bool = False,
    ) -> PickResult:
        return self.pick_arrivals(
            samples,
            sampling_rate_hz,
            algorithm=ES_PICK_MORSE,
            param1=float(nsta),
            param2=float(nlta),
            param3=float(thr_on),
            return_cf=return_cf,
        )

    def rotate_3c(
        self,
        c1: Sequence[float],
        c2: Sequence[float],
        c3: Sequence[float],
        *,
        mode: Union[int, str] = "zne_to_zrt",
        back_azimuth_deg: float = 0.0,
        incidence_deg: float = 0.0,
    ) -> tuple["array.array[float]", "array.array[float]", "array.array[float]"]:
        mode_map = {
            "zne_to_zrt": ES_ROT_ZNE_TO_ZRT,
            "zrt_to_zne": ES_ROT_ZRT_TO_ZNE,
            "zne_to_lqt": ES_ROT_ZNE_TO_LQT,
            "lqt_to_zne": ES_ROT_LQT_TO_ZNE,
            "zne_to_uvw": ES_ROT_ZNE_TO_UVW,
        }
        mode_code = mode if isinstance(mode, int) else mode_map[mode.strip().lower()]
        p1, n1, _k1, _ = as_c_double_ptr(c1)
        p2, n2, _k2, _ = as_c_double_ptr(c2)
        p3, n3, _k3, _ = as_c_double_ptr(c3)
        if not (n1 == n2 == n3):
            raise ValueError(f"3C traces must have equal length (got {n1}, {n2}, {n3})")
        o1, op1, _ok1 = _alloc_f64_array(n1)
        o2, op2, _ok2 = _alloc_f64_array(n1)
        o3, op3, _ok3 = _alloc_f64_array(n1)
        rc = self._dll.es_rotate_3c(
            p1, p2, p3, n1, mode_code, float(back_azimuth_deg), float(incidence_deg), op1, op2, op3
        )
        self._check(rc)
        return o1, o2, o3

    def flinn_polarization(
        self,
        z: Sequence[float],
        n: Sequence[float],
        e: Sequence[float],
        *,
        noise_thres: float = 0.0,
    ) -> FlinnPolarizationResult:
        pz, nz, _kz, _ = as_c_double_ptr(z)
        pn, nn, _kn, _ = as_c_double_ptr(n)
        pe, ne, _ke, _ = as_c_double_ptr(e)
        if not (nz == nn == ne):
            raise ValueError(f"Z, N, E traces must have equal length (got {nz}, {nn}, {ne})")
        out7 = (ctypes.c_double * 7)()
        rc = self._dll.es_flinn_polarization(pz, pn, pe, nz, float(noise_thres), out7)
        self._check(rc)
        return FlinnPolarizationResult(
            azimuth_deg=float(out7[0]),
            incidence_deg=float(out7[1]),
            rectilinearity=float(out7[2]),
            planarity=float(out7[3]),
            eigenvalues=(float(out7[4]), float(out7[5]), float(out7[6])),
        )

    def response_spectrum(
        self,
        acc: Sequence[float],
        dt_s: float,
        periods_s: Sequence[float],
        *,
        damping_ratio: float = 0.05,
        include_psv_sd: bool = True,
    ) -> ResponseSpectrumResult:
        a_ptr, n_acc, _ka, _ = as_c_double_ptr(acc)
        p_ptr, n_per, _kp, _ = as_c_double_ptr(periods_s)
        psa_arr, psa_ptr, _kpsa = _alloc_f64_array(n_per)
        if include_psv_sd:
            psv_arr, psv_ptr, _kpsv = _alloc_f64_array(n_per)
            sd_arr, sd_ptr, _ksd = _alloc_f64_array(n_per)
        else:
            psv_arr = None
            sd_arr = None
            psv_ptr = ctypes.POINTER(ctypes.c_double)()
            sd_ptr = ctypes.POINTER(ctypes.c_double)()
            _kpsv = _ksd = None
        rc = self._dll.es_response_spectrum(
            a_ptr, n_acc, float(dt_s), p_ptr, n_per, float(damping_ratio), psa_ptr, psv_ptr, sd_ptr
        )
        self._check(rc)
        return ResponseSpectrumResult(
            periods_s=array.array("d", periods_s),
            psa_m_s2=psa_arr,
            psv_m_s=psv_arr,
            sd_m=sd_arr,
        )

    def moment_tensor_decompose(
        self,
        mt_or_sdr_6: Sequence[float],
        *,
        input_mode: Union[int, str] = "mt6",
        grid_size: int = 0,
    ) -> MomentTensorResult:
        mode_map = {"mt6": 0, "mt": 0, "sdr": 1, "sdr_mix": 1}
        mode_code = input_mode if isinstance(input_mode, int) else mode_map[input_mode.strip().lower()]
        in_ptr, n_in, _ki, _ = as_c_double_ptr(mt_or_sdr_6)
        if n_in != 6:
            raise ValueError(f"mt_or_sdr_6 must have exactly 6 elements (got {n_in})")
        out20 = (ctypes.c_double * 20)()
        if grid_size > 0:
            grid_arr, grid_ptr, _kg = _alloc_f64_array(grid_size * grid_size)
        else:
            grid_arr = None
            grid_ptr = ctypes.POINTER(ctypes.c_double)()
            _kg = None
        rc = self._dll.es_moment_tensor_decompose(in_ptr, mode_code, out20, int(grid_size), grid_ptr)
        self._check(rc)
        return MomentTensorResult(
            iso_pct=float(out20[0]),
            dc_pct=float(out20[1]),
            clvd_pct=float(out20[2]),
            m0_nm=float(out20[3]),
            mw=float(out20[4]),
            nodal_plane_1=NodalPlaneResult(float(out20[5]), float(out20[6]), float(out20[7])),
            nodal_plane_2=NodalPlaneResult(float(out20[8]), float(out20[9]), float(out20[10])),
            t_axis=PrincipalAxisResult(float(out20[11]), float(out20[12]), float(out20[13])),
            p_axis=PrincipalAxisResult(float(out20[14]), float(out20[15]), float(out20[16])),
            n_axis=PrincipalAxisResult(float(out20[17]), float(out20[18]), float(out20[19])),
            grid_size=int(grid_size),
            beachball_grid=grid_arr,
        )

    # ------------------------------------------------------------------
    # 5. Real-Time TauP Spherical Ray Engine & 4D Hypocenter Locator
    # ------------------------------------------------------------------

    def create_taup_engine(self, model: str = "iasp91") -> TauEngineHandle:
        """Create a caller-owned reusable `EsTauEngine` handle."""
        return TauEngineHandle(self, model=model)

    def get_taup_engine(self, model: str = "iasp91") -> TauEngineHandle:
        """Return a cached reusable `EsTauEngine` handle for `model`, creating it once."""
        key = model.strip() or "iasp91"
        with self._tau_lock:
            cached = self._tau_engine_cache.get(key)
            if cached is None or not cached.is_open:
                cached = TauEngineHandle(self, model=key)
                self._tau_engine_cache[key] = cached
            return cached

    def clear_taup_cache(self) -> None:
        """Free all cached `EsTauEngine` handles held by this `EarthSnailLib` instance."""
        with self._tau_lock:
            handles = list(self._tau_engine_cache.values())
            self._tau_engine_cache.clear()
        for h in handles:
            h.close()

    def _resolve_tau_engine(
        self, model: str, engine: Optional[TauEngineHandle], use_cache: bool
    ) -> Optional[TauEngineHandle]:
        if engine is not None:
            return engine
        if use_cache:
            return self.get_taup_engine(model)
        return None

    def taup_travel_times(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "pP", "PP", "PcP", "S", "SKS", "PKIKP"),
        *,
        model: str = "iasp91",
        engine: Optional[TauEngineHandle] = None,
        use_cache: bool = True,
    ) -> list[TauPArrival]:
        eng = self._resolve_tau_engine(model, engine, use_cache)
        m_ptr, m_len, _mk, _ = as_c_u8_ptr(model.encode("utf-8"))
        ph_ptr, ph_len, _pk, _ = as_c_u8_ptr(",".join(phases).encode("utf-8"))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        if eng is not None:
            with eng._lock:
                rc = self._dll.es_taup_travel_times(
                    eng.raw_ptr, m_ptr, m_len, depth_km, distance_deg,
                    ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
                )
        else:
            rc = self._dll.es_taup_travel_times(
                None, m_ptr, m_len, depth_km, distance_deg,
                ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
            )
        self._check(rc)
        return unpack_estt(self._consume_owned(out_ptr, out_len))

    def taup_ray_paths(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
        *,
        model: str = "iasp91",
        engine: Optional[TauEngineHandle] = None,
        use_cache: bool = True,
    ) -> list[TauPRayPath]:
        eng = self._resolve_tau_engine(model, engine, use_cache)
        m_ptr, m_len, _mk, _ = as_c_u8_ptr(model.encode("utf-8"))
        ph_ptr, ph_len, _pk, _ = as_c_u8_ptr(",".join(phases).encode("utf-8"))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        if eng is not None:
            with eng._lock:
                rc = self._dll.es_taup_ray_paths(
                    eng.raw_ptr, m_ptr, m_len, depth_km, distance_deg,
                    ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
                )
        else:
            rc = self._dll.es_taup_ray_paths(
                None, m_ptr, m_len, depth_km, distance_deg,
                ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
            )
        self._check(rc)
        return unpack_esrp(self._consume_owned(out_ptr, out_len), distance_deg)

    def taup_pierce_points(
        self,
        depth_km: float,
        distance_deg: float,
        phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
        *,
        model: str = "iasp91",
        engine: Optional[TauEngineHandle] = None,
        use_cache: bool = True,
    ) -> list[TauPPiercePath]:
        eng = self._resolve_tau_engine(model, engine, use_cache)
        m_ptr, m_len, _mk, _ = as_c_u8_ptr(model.encode("utf-8"))
        ph_ptr, ph_len, _pk, _ = as_c_u8_ptr(",".join(phases).encode("utf-8"))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        if eng is not None:
            with eng._lock:
                rc = self._dll.es_taup_pierce_points(
                    eng.raw_ptr, m_ptr, m_len, depth_km, distance_deg,
                    ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
                )
        else:
            rc = self._dll.es_taup_pierce_points(
                None, m_ptr, m_len, depth_km, distance_deg,
                ph_ptr, ph_len, ctypes.byref(out_ptr), ctypes.byref(out_len),
            )
        self._check(rc)
        return unpack_espp(self._consume_owned(out_ptr, out_len), distance_deg)

    def locate_hypocenter(
        self,
        observations: Sequence[Any],
        phases: Union[str, Sequence[str]],
        *,
        model: str = "iasp91",
        apply_ellipticity: bool = True,
    ) -> HypocenterLocationResult:
        """Locate a 4D hypocenter from `n_obs >= 4` arrival observations.

        `observations` may be either:
        - a sequence of 5-tuples `(sta_lat_deg, sta_lon_deg, sta_elev_m, arrival_time_s, sigma_s)`, OR
        - a flat numeric buffer of length `5 * n_obs`.
        """
        if len(observations) > 0 and isinstance(observations[0], (tuple, list)):
            flat = array.array("d")
            for row in observations:
                if len(row) != 5:
                    raise ValueError("Each hypocenter observation must have 5 values: (lat, lon, elev_m, t_arr_s, sigma_s)")
                flat.extend(float(v) for v in row)
            n_obs = len(observations)
            obs_src: Any = flat
        else:
            obs_src = observations
            if len(observations) % 5 != 0:
                raise ValueError("Flat observations buffer length must be a multiple of 5")
            n_obs = len(observations) // 5

        obs_ptr, _, _ok, _ = as_c_double_ptr(obs_src)
        phases_csv = phases if isinstance(phases, str) else ",".join(phases)
        m_ptr, m_len, _mk, _ = as_c_u8_ptr(model.encode("utf-8"))
        ph_ptr, ph_len, _pk, _ = as_c_u8_ptr(phases_csv.encode("utf-8"))
        out16 = (ctypes.c_double * 16)()
        rc = self._dll.es_locate_hypocenter(
            m_ptr, m_len, obs_ptr, ph_ptr, ph_len, n_obs, 1 if apply_ellipticity else 0, out16
        )
        self._check(rc)
        return HypocenterLocationResult(
            lat_deg=float(out16[0]),
            lon_deg=float(out16[1]),
            depth_km=float(out16[2]),
            origin_time_s=float(out16[3]),
            weighted_rms_s=float(out16[4]),
            azimuthal_gap_deg=float(out16[5]),
            iterations=int(round(out16[6])),
            semi_axes_95pct_km=(float(out16[7]), float(out16[8]), float(out16[9])),
            cov_diag_nedt=(float(out16[10]), float(out16[11]), float(out16[12]), float(out16[13])),
            variance_scale_s2=float(out16[14]),
            used_obs_count=int(round(out16[15])),
        )

    def __del__(self) -> None:
        try:
            self.clear_taup_cache()
        except Exception:
            pass
