/**
 * @file earthsnail.h
 * @brief ANSI C99/C11/C++17 C-ABI Header for sneed-and-feed/earthsnail (`earthsnail_wasm`).
 *
 * Exposes all 33 Miri-verified `extern "C"` entrypoints for lossless waveform I/O
 * (SAC, miniSEED v2/v3, Steim-2, GeoCSV), FDSN StationXML/SACPZ response evaluation
 * and deconvolution, Karney WGS84 geodesics, cascaded SOS IIR filtering, Welch PSD,
 * STFT spectrograms, Peterson NLNM/NHNM noise models, Hilbert envelopes, 3-point
 * Discrete Morse / Baer / AIC / STA-LTA picking, 3C rotations & Flinn polarization,
 * Nigam-Jennings response spectra, ISO+DC+CLVD moment tensor decomposition, global
 * Buland-Chapman TauP ray tracing (iasp91/ak135/prem), and damped Huber-IRLS 4D
 * hypocenter location.
 *
 * Wire-frame binary payloads (`ESWF`, `ESTT`, `ESRP`, `ESPP`, `ESSP`) are little-endian,
 * 8-byte aligned, allocated via `es_alloc()`, and MUST be released via `es_free()`.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef EARTHSNAIL_H
#define EARTHSNAIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Status Codes, ABI Version & Wire Protocol Constants                       */
/* ========================================================================= */

/** ABI version (`100` = v0.1.0). */
#define ES_ABI_VERSION 100U

/** Wire protocol version (`1`). */
#define ES_WIRE_VERSION 1U

/** Guaranteed alignment (bytes) for all buffers returned by es_alloc(). */
#define ES_FFI_ALIGN 8U

/** Defensive single-allocation cap (512 MiB). */
#define ES_MAX_FFI_BYTES ((size_t)(512U * 1024U * 1024U))

/** Success return code. */
#define ES_OK 0
/** Null or misaligned pointer passed across C-ABI boundary. */
#define ES_ERR_NULL_PTR (-1)
/** Invalid parameter, length, or enum discriminant. */
#define ES_ERR_INVALID_ARG (-2)
/** Binary/XML/ASCII format or compression error. */
#define ES_ERR_PARSE (-3)
/** Numerical, matrix, or convergence error. */
#define ES_ERR_NUMERICAL (-4)
/** Allocation failure or capacity cap exceeded. */
#define ES_ERR_ALLOC (-5)
/** Invalid UTF-8 string slice. */
#define ES_ERR_UTF8 (-6)

/** Waveform format codes carried in ESWF headers. */
#define ES_FMT_UNKNOWN 0U
#define ES_FMT_SAC_BINARY_LE 1U
#define ES_FMT_SAC_BINARY_BE 2U
#define ES_FMT_SAC_ALPHA 3U
#define ES_FMT_MINISEED2 4U
#define ES_FMT_MINISEED3 5U
#define ES_FMT_GEOCSV 6U
#define ES_FMT_SLIST 7U
#define ES_FMT_TSPAIR 8U

/** Kinematic ground-motion output units. */
#define ES_UNIT_DISP 0U
#define ES_UNIT_VEL 1U
#define ES_UNIT_ACC 2U

/** Preprocessing bitmask flags for es_demean_detrend_taper(). */
#define ES_PREPROC_DEMEAN 1U
#define ES_PREPROC_DETREND_LINEAR 2U
#define ES_PREPROC_TAPER 4U

/** Filter family codes for es_sos_filter(). */
#define ES_FILTER_BUTTERWORTH 0U
#define ES_FILTER_CHEBYSHEV1 1U
#define ES_FILTER_CHEBYSHEV2 2U
#define ES_FILTER_BESSEL_PHASE 3U
#define ES_FILTER_BESSEL_DELAY 4U
#define ES_FILTER_BESSEL_MAG 5U

/** Filter band codes for es_sos_filter(). */
#define ES_BAND_BANDPASS 0U
#define ES_BAND_LOWPASS 1U
#define ES_BAND_HIGHPASS 2U
#define ES_BAND_BANDSTOP 3U

/** Zero-phase execution modes for es_sos_filter(). */
#define ES_PHASE_CAUSAL 0U
#define ES_PHASE_OBSPY_2PASS 1U
#define ES_PHASE_SOSFILTFILT 2U

/** Phase picker algorithm codes for es_pick_arrivals(). */
#define ES_PICK_CLASSIC_STA_LTA 0U
#define ES_PICK_RECURSIVE_STA_LTA 1U
#define ES_PICK_BAER 2U
#define ES_PICK_AIC 3U
#define ES_PICK_MORSE 4U

/** 3-component rotation modes for es_rotate_3c(). */
#define ES_ROT_ZNE_TO_ZRT 0U
#define ES_ROT_ZRT_TO_ZNE 1U
#define ES_ROT_ZNE_TO_LQT 2U
#define ES_ROT_LQT_TO_ZNE 3U
#define ES_ROT_ZNE_TO_UVW 4U

/** Opaque handle wrapping a cached TauP travel-time/ray-path engine. */
typedef struct EsTauEngine EsTauEngine;

/* ========================================================================= */
/* 1. Memory & Thread-Local Error Management                                 */
/* ========================================================================= */

/** Returns the EarthSnail C-ABI version (`ES_ABI_VERSION` = 100). */
uint32_t es_abi_version(void);

/**
 * Allocates `len` zero-initialized, 8-byte-aligned bytes (`1 <= len <= ES_MAX_FFI_BYTES`).
 * Returns NULL on invalid length or OOM. Free with `es_free(ptr, len)`.
 */
uint8_t *es_alloc(size_t len);

/**
 * Releases a buffer previously allocated by `es_alloc(len)` or returned via `out_buf_ptr`.
 * Passing NULL or `len == 0` is a safe no-op.
 */
void es_free(uint8_t *ptr, size_t len);

/** Returns a pointer to the thread-local UTF-8 error message buffer. */
const uint8_t *es_last_error_ptr(void);

/** Returns the byte length of the thread-local UTF-8 error message (`0` if clear). */
size_t es_last_error_len(void);

/** Clears the thread-local error buffer. */
void es_clear_error(void);

/* ========================================================================= */
/* 2. Waveform Auto-Sniffing Decode & Lossless Encode                        */
/* ========================================================================= */

/**
 * Auto-detects and decodes SAC (LE/BE/Alpha), miniSEED v2/v3, GeoCSV, SLIST, or TSPAIR
 * into an owned `ESWF` v1 binary buffer (`es_free(*out_buf_ptr, *out_buf_len)`).
 */
int32_t es_decode_waveforms(
    const uint8_t *input_ptr,
    size_t input_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/** Decodes raw 64-byte big-endian Steim-2 frames directly into `n_samples` `int32_t` values. */
int32_t es_decode_steim2_frames(
    const uint8_t *frames_ptr,
    size_t frames_len,
    size_t n_samples,
    int32_t *out_i32_ptr
);

/** Encodes `n_samples` `int32_t` values into owned 64-byte big-endian Steim-2 frames. */
int32_t es_encode_steim2_frames(
    const int32_t *samples_i32_ptr,
    size_t n_samples,
    int32_t d0,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/**
 * Encodes a single `double` trace into SAC format (`format_mode`: 0=LE, 1=BE, 2=Alpha).
 */
int32_t es_encode_sac(
    const uint8_t *chan_ptr,
    size_t chan_len,
    int64_t start_epoch_s,
    int32_t start_subsec_ns,
    double sampling_rate_hz,
    const double *samples_ptr,
    size_t npts,
    uint32_t format_mode,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/**
 * Encodes an integer-valued trace into SEED v2.4 miniSEED with lossless Steim-2 compression
 * (`record_len = 0` defaults to 512 bytes).
 */
int32_t es_encode_mseed2_steim2(
    const uint8_t *chan_ptr,
    size_t chan_len,
    int64_t start_epoch_s,
    int32_t start_subsec_ns,
    double sampling_rate_hz,
    const double *samples_ptr,
    size_t npts,
    uint32_t record_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/**
 * Encodes a trace into FDSN miniSEED v3 with Castagnoli CRC-32C
 * (`encoding_code`: 1=Int16, 3=Int32, 4=Float32, 0|5=Float64, 10=Steim1, 11=Steim2).
 */
int32_t es_encode_mseed3(
    const uint8_t *chan_ptr,
    size_t chan_len,
    int64_t start_epoch_s,
    int32_t start_subsec_ns,
    double sampling_rate_hz,
    const double *samples_ptr,
    size_t npts,
    uint32_t encoding_code,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/* ========================================================================= */
/* 3. Metadata & Antipodal-Safe Karney WGS84 Geodesics                       */
/* ========================================================================= */

/**
 * Solves the Karney WGS84 inverse geodesic, writing 5 doubles into `out_5_f64`:
 * `[distance_m, gcarc_deg, distance_deg_spherical, azimuth_deg, back_azimuth_deg]`.
 */
int32_t es_wgs84_geodesic(
    double lat1_deg,
    double lon1_deg,
    double lat2_deg,
    double lon2_deg,
    double *out_5_f64
);

/**
 * Parses FDSN StationXML, writes optional 7-double channel metadata into `out_meta_7_f64`,
 * and evaluates complex H(f) at `freqs_ptr[0..n_freqs]` into interleaved `[re, im, ...]`.
 */
int32_t es_parse_stationxml_eval_response(
    const uint8_t *xml_ptr,
    size_t xml_len,
    const uint8_t *chan_ptr,
    size_t chan_len,
    int64_t epoch_s,
    uint32_t target_unit,
    const double *freqs_ptr,
    size_t n_freqs,
    double *out_re_im_ptr,
    double *out_meta_7_f64
);

/**
 * Parses SACPZ, writes optional `CONSTANT` to `*out_constant_f64`, and evaluates complex H(f)
 * at `freqs_ptr[0..n_freqs]` into interleaved `[re, im, ...]`.
 */
int32_t es_parse_sacpz(
    const uint8_t *pz_ptr,
    size_t pz_len,
    uint32_t target_unit,
    const double *freqs_ptr,
    size_t n_freqs,
    double *out_re_im_ptr,
    double *out_constant_f64
);

/* ========================================================================= */
/* 4. Real-Time Digital Signal Processing (DSP)                              */
/* ========================================================================= */

/** In-place preprocessing (`mode_flags`: ES_PREPROC_* bitmask; `taper_type`: 0..=5). */
int32_t es_demean_detrend_taper(
    double *data_ptr,
    size_t npts,
    uint32_t mode_flags,
    uint32_t taper_type,
    double taper_max_pct
);

/**
 * Synthesizes and executes a cascaded SOS IIR filter (safe when `input_ptr == out_ptr`).
 */
int32_t es_sos_filter(
    const double *input_ptr,
    size_t npts,
    double sampling_rate_hz,
    uint32_t family,
    uint32_t band_type,
    uint32_t order,
    double f_low_hz,
    double f_high_hz,
    double ripple_db,
    uint32_t zero_phase_mode,
    double *out_ptr
);

/**
 * Spectral instrument response removal (`meta_format`: 0=StationXML, 1=SACPZ, 2=Auto).
 */
int32_t es_remove_response(
    const double *input_ptr,
    size_t npts,
    double sampling_rate_hz,
    const uint8_t *meta_ptr,
    size_t meta_len,
    uint32_t meta_format,
    const uint8_t *chan_ptr,
    size_t chan_len,
    int64_t epoch_s,
    uint32_t target_unit,
    const double *pre_filt_4_f64,
    double water_level_db,
    double *out_ptr
);

/**
 * Computes Welch one-sided PSD (Hann window, linear detrend). Pass `max_bins = 0` to query
 * required bin count via `*out_bins_written`.
 */
int32_t es_rfft_psd(
    const double *input_ptr,
    size_t npts,
    double sampling_rate_hz,
    size_t nperseg,
    size_t noverlap,
    double *out_freqs_ptr,
    double *out_psd_ptr,
    size_t max_bins,
    size_t *out_bins_written
);

/** Computes a Hann-windowed STFT spectrogram in dB (`ESSP` owned wire buffer). */
int32_t es_stft_spectrogram(
    const double *input_ptr,
    size_t npts,
    double sampling_rate_hz,
    size_t win_len,
    size_t hop_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/** Evaluates Peterson (1993) NLNM and NHNM noise curves in dB rel. 1 (m/s^2)^2/Hz. */
int32_t es_nlnm_nhnm(
    const double *periods_ptr,
    size_t n_periods,
    double *out_nlnm_db_ptr,
    double *out_nhnm_db_ptr
);

/** Computes the Marple FFT Hilbert analytic-signal amplitude envelope `|z(t)|`. */
int32_t es_hilbert_envelope(
    const double *input_ptr,
    size_t npts,
    double *out_ptr
);

/**
 * Automatic phase onset picker (`algorithm`: ES_PICK_*). Writes `-1` to `*out_pick_index`
 * if unpicked, peak CF/ratio to `*out_peak_metric`, and optional CF curve to `out_cf_ptr`.
 */
int32_t es_pick_arrivals(
    const double *input_ptr,
    size_t npts,
    double sampling_rate_hz,
    uint32_t algorithm,
    double param1,
    double param2,
    double param3,
    int64_t *out_pick_index,
    double *out_peak_metric,
    double *out_cf_ptr
);

/** 3-component coordinate rotation (`mode`: ES_ROT_*; safe against input/output aliasing). */
int32_t es_rotate_3c(
    const double *c1_ptr,
    const double *c2_ptr,
    const double *c3_ptr,
    size_t npts,
    uint32_t mode,
    double back_azimuth_deg,
    double incidence_deg,
    double *out1_ptr,
    double *out2_ptr,
    double *out3_ptr
);

/**
 * Flinn (1965) 3C covariance polarization metrics into `out_7_f64`:
 * `[azimuth_deg, incidence_deg, rectilinearity, planarity, eval0, eval1, eval2]`.
 */
int32_t es_flinn_polarization(
    const double *z_ptr,
    const double *n_ptr,
    const double *e_ptr,
    size_t npts,
    double noise_thres,
    double *out_7_f64
);

/** Nigam & Jennings (1969) damped SDOF response spectra (PSA, optional PSV & SD). */
int32_t es_response_spectrum(
    const double *acc_ptr,
    size_t npts,
    double dt_s,
    const double *periods_ptr,
    size_t n_periods,
    double damping_ratio,
    double *out_psa_ptr,
    double *out_psv_ptr,
    double *out_sd_ptr
);

/**
 * Moment tensor decomposition (`input_mode`: 0=MT6, 1=SDR+mix) writing 20 doubles into
 * `out_20_f64` and an optional `grid_size * grid_size` equal-area beachball radiation grid.
 */
int32_t es_moment_tensor_decompose(
    const double *mt_or_sdr_6_f64,
    uint32_t input_mode,
    double *out_20_f64,
    size_t grid_size,
    double *out_beachball_ptr
);

/* ========================================================================= */
/* 5. Real-Time TauP Spherical Ray Engine & 4D Hypocenter Locator            */
/* ========================================================================= */

/**
 * Creates a cached `EsTauEngine` handle for `"iasp91"`, `"ak135"`, `"prem"`, or `"nd:..."`.
 * Release with `es_taup_engine_free()`.
 */
EsTauEngine *es_taup_engine_create(const uint8_t *model_ptr, size_t model_len);

/** Destroys an `EsTauEngine` handle (NULL is a safe no-op). */
void es_taup_engine_free(EsTauEngine *engine);

/** Computes TauP travel times into an owned `ESTT` v1 wire buffer. */
int32_t es_taup_travel_times(
    EsTauEngine *engine_or_null,
    const uint8_t *model_ptr,
    size_t model_len,
    double depth_km,
    double distance_deg,
    const uint8_t *phases_ptr,
    size_t phases_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/** Computes dense spherical TauP ray paths into an owned `ESRP` v1 wire buffer. */
int32_t es_taup_ray_paths(
    EsTauEngine *engine_or_null,
    const uint8_t *model_ptr,
    size_t model_len,
    double depth_km,
    double distance_deg,
    const uint8_t *phases_ptr,
    size_t phases_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/** Computes TauP discontinuity & turning-point pierce tables into an owned `ESPP` v1 buffer. */
int32_t es_taup_pierce_points(
    EsTauEngine *engine_or_null,
    const uint8_t *model_ptr,
    size_t model_len,
    double depth_km,
    double distance_deg,
    const uint8_t *phases_ptr,
    size_t phases_len,
    uint8_t **out_buf_ptr,
    size_t *out_buf_len
);

/**
 * Runs the damped Huber-IRLS 4D hypocenter locator on `n_obs >= 4` arrival observations
 * (`obs_f64_ptr`: `n_obs * 5` doubles `[lat, lon, elev_m, t_arr_s, sigma_s]`), writing 16
 * solution/covariance doubles into `out_16_f64`.
 */
int32_t es_locate_hypocenter(
    const uint8_t *model_ptr,
    size_t model_len,
    const double *obs_f64_ptr,
    const uint8_t *obs_phases_ptr,
    size_t obs_phases_len,
    size_t n_obs,
    uint32_t apply_ellipticity,
    double *out_16_f64
);

#ifdef __cplusplus
}
#endif

#endif /* EARTHSNAIL_H */
