"""EarthSnail zero-bloat Python bindings powered by the Rust `earthsnail_wasm` C-ABI engine."""

from __future__ import annotations

import pathlib
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

from ._ffi import (
    ES_ABI_VERSION,
    ES_BAND_BANDPASS,
    ES_BAND_BANDSTOP,
    ES_BAND_HIGHPASS,
    ES_BAND_LOWPASS,
    ES_C_ABI_SYMBOLS,
    ES_ERR_ALLOC,
    ES_ERR_INVALID_ARG,
    ES_ERR_NULL_PTR,
    ES_ERR_NUMERICAL,
    ES_ERR_PARSE,
    ES_ERR_UTF8,
    ES_FFI_ALIGN,
    ES_FILTER_BESSEL_DELAY,
    ES_FILTER_BESSEL_MAG,
    ES_FILTER_BESSEL_PHASE,
    ES_FILTER_BUTTERWORTH,
    ES_FILTER_CHEBYSHEV1,
    ES_FILTER_CHEBYSHEV2,
    ES_FMT_GEOCSV,
    ES_FMT_MINISEED2,
    ES_FMT_MINISEED3,
    ES_FMT_SAC_ALPHA,
    ES_FMT_SAC_BINARY_BE,
    ES_FMT_SAC_BINARY_LE,
    ES_FMT_SLIST,
    ES_FMT_TSPAIR,
    ES_FMT_UNKNOWN,
    ES_OK,
    ES_PHASE_CAUSAL,
    ES_PHASE_OBSPY_2PASS,
    ES_PHASE_SOSFILTFILT,
    ES_PICK_AIC,
    ES_PICK_BAER,
    ES_PICK_CLASSIC_STA_LTA,
    ES_PICK_MORSE,
    ES_PICK_RECURSIVE_STA_LTA,
    ES_PREPROC_DEMEAN,
    ES_PREPROC_DETREND_LINEAR,
    ES_PREPROC_TAPER,
    ES_ROT_LQT_TO_ZNE,
    ES_ROT_ZNE_TO_LQT,
    ES_ROT_ZNE_TO_UVW,
    ES_ROT_ZNE_TO_ZRT,
    ES_ROT_ZRT_TO_ZNE,
    ES_UNIT_ACC,
    ES_UNIT_DISP,
    ES_UNIT_VEL,
    ES_WIRE_VERSION,
    EarthSnailFFIError,
    EarthSnailLib,
    FlinnPolarizationResult,
    GeodesicResult,
    HypocenterLocationResult,
    MomentTensorResult,
    NodalPlaneResult,
    NoiseModelResult,
    PickResult,
    PrincipalAxisResult,
    PsdResult,
    ResponseSpectrumResult,
    SacPzResponseResult,
    SpectrogramResult,
    StationXmlResponseResult,
    TauEngineHandle,
    TauPArrival,
    TauPPiercePath,
    TauPRayPath,
    WaveformTrace,
    as_c_double_ptr,
    as_c_int32_ptr,
    as_c_u8_ptr,
    find_native_library,
    unpack_espp,
    unpack_esrp,
    unpack_essp,
    unpack_estt,
    unpack_eswf,
)
from .earthsnail_https_proxy import (
    FDSN_PROVIDERS,
    CachedHttpResponse,
    ConditionalHttpsFetcher,
    FdsnHttpsClient,
    FdsnHttpsProxyServer,
    SqliteHttpCache,
    resolve_provider_base_url,
)

__version__ = "0.1.0"
__all__ = [
    "ES_ABI_VERSION",
    "ES_BAND_BANDPASS",
    "ES_BAND_BANDSTOP",
    "ES_BAND_HIGHPASS",
    "ES_BAND_LOWPASS",
    "ES_C_ABI_SYMBOLS",
    "ES_ERR_ALLOC",
    "ES_ERR_INVALID_ARG",
    "ES_ERR_NULL_PTR",
    "ES_ERR_NUMERICAL",
    "ES_ERR_PARSE",
    "ES_ERR_UTF8",
    "ES_FFI_ALIGN",
    "ES_FILTER_BESSEL_DELAY",
    "ES_FILTER_BESSEL_MAG",
    "ES_FILTER_BESSEL_PHASE",
    "ES_FILTER_BUTTERWORTH",
    "ES_FILTER_CHEBYSHEV1",
    "ES_FILTER_CHEBYSHEV2",
    "ES_FMT_GEOCSV",
    "ES_FMT_MINISEED2",
    "ES_FMT_MINISEED3",
    "ES_FMT_SAC_ALPHA",
    "ES_FMT_SAC_BINARY_BE",
    "ES_FMT_SAC_BINARY_LE",
    "ES_FMT_SLIST",
    "ES_FMT_TSPAIR",
    "ES_FMT_UNKNOWN",
    "ES_OK",
    "ES_PHASE_CAUSAL",
    "ES_PHASE_OBSPY_2PASS",
    "ES_PHASE_SOSFILTFILT",
    "ES_PICK_AIC",
    "ES_PICK_BAER",
    "ES_PICK_CLASSIC_STA_LTA",
    "ES_PICK_MORSE",
    "ES_PICK_RECURSIVE_STA_LTA",
    "ES_PREPROC_DEMEAN",
    "ES_PREPROC_DETREND_LINEAR",
    "ES_PREPROC_TAPER",
    "ES_ROT_LQT_TO_ZNE",
    "ES_ROT_ZNE_TO_LQT",
    "ES_ROT_ZNE_TO_UVW",
    "ES_ROT_ZNE_TO_ZRT",
    "ES_ROT_ZRT_TO_ZNE",
    "ES_UNIT_ACC",
    "ES_UNIT_DISP",
    "ES_UNIT_VEL",
    "ES_WIRE_VERSION",
    "FDSN_PROVIDERS",
    "CachedHttpResponse",
    "ConditionalHttpsFetcher",
    "EarthSnailFFIError",
    "EarthSnailLib",
    "FdsnHttpsClient",
    "FdsnHttpsProxyServer",
    "FlinnPolarizationResult",
    "GeodesicResult",
    "HypocenterLocationResult",
    "MomentTensorResult",
    "NodalPlaneResult",
    "NoiseModelResult",
    "PickResult",
    "PrincipalAxisResult",
    "PsdResult",
    "ResponseSpectrumResult",
    "SacPzResponseResult",
    "SpectrogramResult",
    "SqliteHttpCache",
    "StationXmlResponseResult",
    "TauEngineHandle",
    "TauPArrival",
    "TauPPiercePath",
    "TauPRayPath",
    "WaveformTrace",
    "as_c_double_ptr",
    "as_c_int32_ptr",
    "as_c_u8_ptr",
    "clear_error",
    "create_taup_engine",
    "decode_steim2_frames",
    "demean_detrend_taper",
    "encode_mseed2_steim2",
    "encode_mseed3",
    "encode_sac",
    "encode_steim2_frames",
    "filter_trace",
    "find_native_library",
    "flinn_polarization",
    "get_default_lib",
    "get_taup_engine",
    "hilbert_envelope",
    "locate_hypocenter",
    "moment_tensor_decompose",
    "nlnm_nhnm",
    "parse_sacpz",
    "parse_stationxml_eval_response",
    "pick_arrivals",
    "pick_morse",
    "read_waveforms",
    "remove_response",
    "resolve_provider_base_url",
    "response_spectrum",
    "rfft_psd",
    "rotate_3c",
    "stft_spectrogram",
    "taup_pierce_points",
    "taup_ray_paths",
    "taup_travel_times",
    "unpack_espp",
    "unpack_esrp",
    "unpack_essp",
    "unpack_estt",
    "unpack_eswf",
    "wgs84_geodesic",
]

_DEFAULT_LIB: Optional[EarthSnailLib] = None


def get_default_lib(lib_path: Optional[Union[str, pathlib.Path]] = None) -> EarthSnailLib:
    global _DEFAULT_LIB
    if lib_path is not None:
        return EarthSnailLib(lib_path)
    if _DEFAULT_LIB is None:
        _DEFAULT_LIB = EarthSnailLib()
    return _DEFAULT_LIB


def clear_error() -> None:
    """Clear the thread-local native C-ABI error message buffer."""
    get_default_lib().clear_error()


def read_waveforms(source: Union[bytes, bytearray, memoryview, str, pathlib.Path]) -> list[WaveformTrace]:
    """Auto-detect and decode SAC (LE/BE/Alpha), miniSEED v2/v3 (Steim-1/2/Int/Float), or GeoCSV."""
    return get_default_lib().read_waveforms(source)


def decode_steim2_frames(frames: Union[bytes, bytearray, memoryview], n_samples: int):
    """Decode raw 64-byte big-endian Steim-2 frames into exact 32-bit integers."""
    return get_default_lib().decode_steim2_frames(frames, n_samples)


def encode_steim2_frames(samples_i32: Sequence[int], *, d0: int = 0) -> bytes:
    """Encode 32-bit integer samples into lossless 64-byte big-endian Steim-2 frames."""
    return get_default_lib().encode_steim2_frames(samples_i32, d0=d0)


def encode_mseed2_steim2(
    samples: Sequence[float],
    sampling_rate_hz: float,
    *,
    channel: str = "XX.STA.00.BHZ",
    start_epoch_s: int = 1_700_000_000,
    start_subsec_ns: int = 0,
    record_len: int = 512,
) -> bytes:
    """Losslessly compress integer-valued waveform samples into SEED v2.4 Steim-2 records."""
    return get_default_lib().encode_mseed2_steim2(
        samples,
        sampling_rate_hz,
        channel=channel,
        start_epoch_s=start_epoch_s,
        start_subsec_ns=start_subsec_ns,
        record_len=record_len,
    )


def encode_mseed3(
    samples: Sequence[float],
    sampling_rate_hz: float,
    *,
    channel: str = "XX.STA.00.BHZ",
    start_epoch_s: int = 1_700_000_000,
    start_subsec_ns: int = 0,
    encoding: Union[int, str] = "float64",
) -> bytes:
    """Encode a waveform trace into FDSN miniSEED v3 with Castagnoli CRC-32C."""
    return get_default_lib().encode_mseed3(
        samples,
        sampling_rate_hz,
        channel=channel,
        start_epoch_s=start_epoch_s,
        start_subsec_ns=start_subsec_ns,
        encoding=encoding,
    )


def encode_sac(
    samples: Sequence[float],
    sampling_rate_hz: float,
    *,
    channel: str = "XX.STA.00.BHZ",
    start_epoch_s: int = 1_700_000_000,
    start_subsec_ns: int = 0,
    big_endian: bool = False,
    alpha: bool = False,
) -> bytes:
    """Encode a waveform trace into SAC binary (little/big-endian) or SAC Alpha."""
    return get_default_lib().encode_sac(
        samples,
        sampling_rate_hz,
        channel=channel,
        start_epoch_s=start_epoch_s,
        start_subsec_ns=start_subsec_ns,
        big_endian=big_endian,
        alpha=alpha,
    )


def parse_stationxml_eval_response(
    xml_source: Union[bytes, bytearray, memoryview, str, pathlib.Path],
    freqs_hz: Sequence[float] = (),
    *,
    channel: str = "",
    epoch_s: int = 0,
    target_unit: Union[int, str] = "VEL",
) -> StationXmlResponseResult:
    """Parse FDSN StationXML, extract channel metadata, and evaluate complex H(f)."""
    return get_default_lib().parse_stationxml_eval_response(
        xml_source, freqs_hz, channel=channel, epoch_s=epoch_s, target_unit=target_unit
    )


def parse_sacpz(
    pz_source: Union[bytes, bytearray, memoryview, str, pathlib.Path],
    freqs_hz: Sequence[float] = (),
    *,
    target_unit: Union[int, str] = "VEL",
) -> SacPzResponseResult:
    """Parse SACPZ pole-zero metadata and evaluate complex H(f)."""
    return get_default_lib().parse_sacpz(pz_source, freqs_hz, target_unit=target_unit)


def demean_detrend_taper(
    samples: Sequence[float],
    *,
    demean: bool = True,
    detrend_linear: bool = False,
    taper: bool = False,
    taper_type: Union[int, str] = "hann",
    taper_max_pct: float = 0.05,
    in_place: bool = False,
):
    """Apply demean, linear detrend, and/or window tapering via `es_demean_detrend_taper`."""
    return get_default_lib().demean_detrend_taper(
        samples,
        demean=demean,
        detrend_linear=detrend_linear,
        taper=taper,
        taper_type=taper_type,
        taper_max_pct=taper_max_pct,
        in_place=in_place,
    )


def filter_trace(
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
):
    """Apply a cascaded SOS Butterworth/Chebyshev/Bessel filter (causal or zero-phase)."""
    return get_default_lib().filter_trace(
        samples,
        sampling_rate_hz,
        f_low_hz,
        f_high_hz,
        order=order,
        family=family,
        band=band,
        zero_phase=zero_phase,
        ripple_db=ripple_db,
    )


def remove_response(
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
):
    """Spectrally deconvolve StationXML or SACPZ instrument response to DISP/VEL/ACC."""
    return get_default_lib().remove_response(
        samples,
        sampling_rate_hz,
        metadata,
        meta_format=meta_format,
        channel=channel,
        epoch_s=epoch_s,
        target_unit=target_unit,
        pre_filt=pre_filt,
        water_level_db=water_level_db,
    )


def rfft_psd(
    samples: Sequence[float],
    sampling_rate_hz: float,
    *,
    nperseg: int = 0,
    noverlap: int = 0,
) -> PsdResult:
    """Compute Welch one-sided Power Spectral Density via `es_rfft_psd`."""
    return get_default_lib().rfft_psd(samples, sampling_rate_hz, nperseg=nperseg, noverlap=noverlap)


def stft_spectrogram(
    samples: Sequence[float],
    sampling_rate_hz: float,
    *,
    win_len: int = 256,
    hop_len: int = 64,
) -> SpectrogramResult:
    """Compute a Hann-windowed STFT power spectrogram in dB (`ESSP`) via `es_stft_spectrogram`."""
    return get_default_lib().stft_spectrogram(samples, sampling_rate_hz, win_len=win_len, hop_len=hop_len)


def nlnm_nhnm(periods_s: Sequence[float]) -> NoiseModelResult:
    """Evaluate Peterson (1993) Global NLNM & NHNM noise curves in dB."""
    return get_default_lib().nlnm_nhnm(periods_s)


def hilbert_envelope(samples: Sequence[float]):
    """Compute the Marple FFT Hilbert analytic-signal amplitude envelope |z(t)|."""
    return get_default_lib().hilbert_envelope(samples)


def pick_arrivals(
    samples: Sequence[float],
    sampling_rate_hz: float = 100.0,
    *,
    algorithm: Union[int, str] = "morse",
    param1: float = 0.0,
    param2: float = 0.0,
    param3: float = 0.0,
    return_cf: bool = False,
) -> PickResult:
    """Run any EarthSnail arrival picker (`classic_sta_lta`, `recursive_sta_lta`, `baer`, `aic`, `morse`)."""
    return get_default_lib().pick_arrivals(
        samples,
        sampling_rate_hz,
        algorithm=algorithm,
        param1=param1,
        param2=param2,
        param3=param3,
        return_cf=return_cf,
    )


def pick_morse(
    samples: Sequence[float],
    sampling_rate_hz: float = 100.0,
    *,
    nsta: int = 0,
    nlta: int = 0,
    thr_on: float = 0.0,
    return_cf: bool = False,
) -> PickResult:
    """Run the 3-Point Discrete Morse Causal-Deferral glitch-immune onset picker."""
    return get_default_lib().pick_morse(
        samples,
        sampling_rate_hz,
        nsta=nsta,
        nlta=nlta,
        thr_on=thr_on,
        return_cf=return_cf,
    )


def rotate_3c(
    c1: Sequence[float],
    c2: Sequence[float],
    c3: Sequence[float],
    *,
    mode: Union[int, str] = "zne_to_zrt",
    back_azimuth_deg: float = 0.0,
    incidence_deg: float = 0.0,
):
    """Rotate 3-component seismograms (`zne_to_zrt`, `zrt_to_zne`, `zne_to_lqt`, `lqt_to_zne`, `zne_to_uvw`)."""
    return get_default_lib().rotate_3c(
        c1, c2, c3, mode=mode, back_azimuth_deg=back_azimuth_deg, incidence_deg=incidence_deg
    )


def flinn_polarization(
    z: Sequence[float],
    n: Sequence[float],
    e: Sequence[float],
    *,
    noise_thres: float = 0.0,
) -> FlinnPolarizationResult:
    """Compute Flinn (1965) 3C covariance polarization metrics."""
    return get_default_lib().flinn_polarization(z, n, e, noise_thres=noise_thres)


def response_spectrum(
    acc: Sequence[float],
    dt_s: float,
    periods_s: Sequence[float],
    *,
    damping_ratio: float = 0.05,
    include_psv_sd: bool = True,
) -> ResponseSpectrumResult:
    """Compute Nigam & Jennings (1969) damped SDOF response spectra (PSA/PSV/SD)."""
    return get_default_lib().response_spectrum(
        acc, dt_s, periods_s, damping_ratio=damping_ratio, include_psv_sd=include_psv_sd
    )


def moment_tensor_decompose(
    mt_or_sdr_6: Sequence[float],
    *,
    input_mode: Union[int, str] = "mt6",
    grid_size: int = 0,
) -> MomentTensorResult:
    """Decompose or synthesize a moment tensor into ISO+DC+CLVD, nodal planes, principal axes, and beachball grid."""
    return get_default_lib().moment_tensor_decompose(mt_or_sdr_6, input_mode=input_mode, grid_size=grid_size)


def create_taup_engine(model: str = "iasp91") -> TauEngineHandle:
    """Create a caller-owned reusable `EsTauEngine` handle."""
    return get_default_lib().create_taup_engine(model=model)


def get_taup_engine(model: str = "iasp91") -> TauEngineHandle:
    """Return the cached reusable `EsTauEngine` handle for `model`."""
    return get_default_lib().get_taup_engine(model=model)


def taup_travel_times(
    depth_km: float,
    distance_deg: float,
    phases: Iterable[str] = ("P", "pP", "PP", "PcP", "S", "SKS", "PKIKP"),
    *,
    model: str = "iasp91",
    engine: Optional[TauEngineHandle] = None,
    use_cache: bool = True,
) -> list[TauPArrival]:
    """Compute global spherical Earth travel times across `iasp91`, `ak135`, or `prem` using cached `EsTauEngine`."""
    return get_default_lib().taup_travel_times(
        depth_km, distance_deg, phases, model=model, engine=engine, use_cache=use_cache
    )


def taup_ray_paths(
    depth_km: float,
    distance_deg: float,
    phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
    *,
    model: str = "iasp91",
    engine: Optional[TauEngineHandle] = None,
    use_cache: bool = True,
) -> list[TauPRayPath]:
    """Compute spherical Earth ray-path trajectories across `iasp91`, `ak135`, or `prem` using cached `EsTauEngine`."""
    return get_default_lib().taup_ray_paths(
        depth_km, distance_deg, phases, model=model, engine=engine, use_cache=use_cache
    )


def taup_pierce_points(
    depth_km: float,
    distance_deg: float,
    phases: Iterable[str] = ("P", "S", "PcP", "PKIKP"),
    *,
    model: str = "iasp91",
    engine: Optional[TauEngineHandle] = None,
    use_cache: bool = True,
) -> list[TauPPiercePath]:
    """Compute spherical Earth discontinuity & turning-point pierce tables using cached `EsTauEngine`."""
    return get_default_lib().taup_pierce_points(
        depth_km, distance_deg, phases, model=model, engine=engine, use_cache=use_cache
    )


def locate_hypocenter(
    observations: Sequence[Any],
    phases: Union[str, Sequence[str]],
    *,
    model: str = "iasp91",
    apply_ellipticity: bool = True,
) -> HypocenterLocationResult:
    """Run the damped Huber-IRLS 4D hypocenter locator via `es_locate_hypocenter`."""
    return get_default_lib().locate_hypocenter(
        observations, phases, model=model, apply_ellipticity=apply_ellipticity
    )


def wgs84_geodesic(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
) -> GeodesicResult:
    """Solve the exact Karney WGS84 ellipsoidal inverse geodesic."""
    return get_default_lib().wgs84_geodesic(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
