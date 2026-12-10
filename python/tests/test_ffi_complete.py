"""Comprehensive tests for all 33 EarthSnail C-ABI symbols, zero-copy buffers, and EsTauEngine caching.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import array
import ctypes
import math
import pathlib
import re
import sys
import unittest

_PY_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

import earthsnail as es  # noqa: E402


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER_PATH = REPO_ROOT / "crates" / "earthsnail-wasm" / "include" / "earthsnail.h"
FIXTURES_IO = REPO_ROOT / "tests" / "fixtures" / "io"


class EarthSnailFFICompleteTest(unittest.TestCase):
    def test_all_33_header_symbols_are_bound_in_python(self) -> None:
        header_text = HEADER_PATH.read_text(encoding="utf-8")
        # Match every C-ABI function declaration `es_<name>(` in earthsnail.h
        header_syms = sorted(set(re.findall(r"\b(es_[a-z0-9_]+)\s*\(", header_text)))
        assert len(header_syms) == 33, f"Expected 33 symbols in earthsnail.h, found {len(header_syms)}: {header_syms}"
        assert sorted(es.ES_C_ABI_SYMBOLS) == header_syms

        lib = es.get_default_lib()
        for sym in es.ES_C_ABI_SYMBOLS:
            fn = getattr(lib._dll, sym)
            assert fn is not None
            assert fn.argtypes is not None, f"Missing argtypes binding for {sym}"

    def test_memory_and_error_management_symbols(self) -> None:
        lib = es.get_default_lib()
        assert lib.abi_version() == es.ES_ABI_VERSION

        ptr = lib.alloc_raw(64)
        assert ptr.value is not None and (ptr.value % es.ES_FFI_ALIGN) == 0
        lib.free_raw(ptr, 64)

        with self.assertRaises(es.EarthSnailFFIError):
            lib.wgs84_geodesic(float("nan"), 0.0, 10.0, 20.0)
        assert len(lib.last_error()) > 0
        es.clear_error()
        assert lib.last_error() == ""

    def test_zero_copy_ctypes_buffer_helpers(self) -> None:
        arr_d = array.array("d", [1.0, 2.5, -3.25, 4.75])
        ptr_d, n_d, keep_d, zc_d = es.as_c_double_ptr(arr_d)
        assert n_d == 4
        assert zc_d is True
        assert ctypes.cast(ptr_d, ctypes.c_void_p).value == arr_d.buffer_info()[0]
        del keep_d

        # Synthetic __array_interface__ object (same contract as numpy.ndarray float64)
        class _FakeNdArray:
            def __init__(self, backing: array.array) -> None:
                addr, length = backing.buffer_info()
                self._backing = backing
                self.__array_interface__ = {
                    "shape": (length,),
                    "typestr": "<f8",
                    "strides": None,
                    "data": (addr, False),
                    "version": 3,
                }

        fake = _FakeNdArray(arr_d)
        ptr_np, n_np, keep_np, zc_np = es.as_c_double_ptr(fake)
        assert n_np == 4
        assert zc_np is True
        assert ctypes.cast(ptr_np, ctypes.c_void_p).value == arr_d.buffer_info()[0]
        del keep_np

        arr_i = array.array("i", [10, 20, -30, 40])
        ptr_i, n_i, keep_i, zc_i = es.as_c_int32_ptr(arr_i)
        assert n_i == 4
        assert zc_i is True
        assert ctypes.cast(ptr_i, ctypes.c_void_p).value == arr_i.buffer_info()[0]
        del keep_i

        ba = bytearray(b"hello earthsnail")
        ptr_b, n_b, keep_b, zc_b = es.as_c_u8_ptr(ba)
        assert n_b == len(ba)
        assert zc_b is True
        assert ptr_b.value is not None
        del keep_b

    def test_steim2_mseed3_and_sac_alpha_codecs(self) -> None:
        ints = array.array("i", [100 + (i * 13 - (i % 5) * 47) for i in range(180)])
        frames = es.encode_steim2_frames(ints, d0=0)
        assert len(frames) > 0 and len(frames) % 64 == 0
        decoded = es.decode_steim2_frames(frames, len(ints))
        assert list(decoded) == list(ints)

        floats = array.array("d", [math.sin(0.1 * i) * 100.0 for i in range(128)])
        ms3 = es.encode_mseed3(floats, 50.0, channel="IU.ANMO.00.BHZ", encoding="float64")
        traces_ms3 = es.read_waveforms(ms3)
        assert len(traces_ms3) == 1
        assert traces_ms3[0].format_code == es.ES_FMT_MINISEED3
        for a, b in zip(traces_ms3[0].samples, floats):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

        sac_alpha = es.encode_sac(floats[:40], 20.0, channel="IU.ANMO.00.BHZ", alpha=True)
        traces_alpha = es.read_waveforms(sac_alpha)
        assert len(traces_alpha) == 1
        assert traces_alpha[0].format_code == es.ES_FMT_SAC_ALPHA
        assert traces_alpha[0].npts == 40

    def test_stationxml_sacpz_and_remove_response(self) -> None:
        xml_path = FIXTURES_IO / "iu_anmo_bhz.xml"
        pz_path = FIXTURES_IO / "iu_anmo_bhz.sacpz"
        freqs = [0.05, 0.2, 1.0, 5.0]

        sxml = es.parse_stationxml_eval_response(xml_path, freqs, channel="IU.ANMO.00.BHZ", target_unit="VEL")
        assert len(sxml.response) == len(freqs)
        assert all(abs(h) > 0.0 for h in sxml.response)
        assert math.isfinite(sxml.latitude) and math.isfinite(sxml.longitude)

        pz = es.parse_sacpz(pz_path, freqs, target_unit="VEL")
        assert len(pz.response) == len(freqs)
        assert pz.constant > 0.0
        assert all(abs(h) > 0.0 for h in pz.response)

        fs = 40.0
        n = 512
        sig = array.array("d", [1000.0 * math.sin(2.0 * math.pi * 1.0 * (i / fs)) for i in range(n)])
        deconv = es.remove_response(
            sig,
            fs,
            pz_path,
            meta_format="auto",
            target_unit="VEL",
            pre_filt=(0.05, 0.1, 10.0, 15.0),
            water_level_db=60.0,
        )
        assert len(deconv) == n
        assert all(math.isfinite(v) for v in deconv)
        assert max(abs(v) for v in deconv) > 0.0

    def test_dsp_preprocess_psd_stft_nlnm_hilbert_and_all_pickers(self) -> None:
        fs = 100.0
        n = 1024
        # Signal with DC offset + linear drift + 5 Hz carrier
        raw = array.array(
            "d",
            [50.0 + 0.02 * i + 2.0 * math.sin(2.0 * math.pi * 5.0 * (i / fs)) for i in range(n)],
        )
        cleaned = es.demean_detrend_taper(raw, demean=True, detrend_linear=True, taper=True, taper_type="hann", taper_max_pct=0.05)
        assert abs(sum(cleaned) / n) < 0.05
        assert abs(cleaned[0]) < 1e-9 and abs(cleaned[-1]) < 1e-9

        # Welch PSD peaks at 5 Hz
        psd_res = es.rfft_psd(cleaned, fs, nperseg=256, noverlap=128)
        assert len(psd_res.freqs_hz) == 129
        assert len(psd_res.psd) == 129
        peak_bin = max(range(len(psd_res.psd)), key=lambda k: psd_res.psd[k])
        assert abs(psd_res.freqs_hz[peak_bin] - 5.0) < 0.6

        # STFT spectrogram (ESSP)
        spec = es.stft_spectrogram(cleaned, fs, win_len=128, hop_len=32)
        assert spec.n_bins == 65
        assert spec.n_frames == (n - 128) // 32 + 1
        assert len(spec.power_db) == spec.n_frames * spec.n_bins
        assert len(spec.frame(0)) == spec.n_bins

        # Peterson NLNM / NHNM
        nm = es.nlnm_nhnm([0.1, 1.0, 10.0, 100.0])
        assert len(nm.nlnm_db) == 4 and len(nm.nhnm_db) == 4
        for lo, hi in zip(nm.nlnm_db, nm.nhnm_db):
            assert lo < hi

        # Hilbert envelope of constant-amplitude 5 Hz sine ~ 2.0 in interior
        pure_sine = array.array("d", [2.0 * math.sin(2.0 * math.pi * 5.0 * (i / fs)) for i in range(n)])
        env = es.hilbert_envelope(pure_sine)
        assert len(env) == n
        mid_vals = env[n // 4 : 3 * n // 4]
        assert abs(sum(mid_vals) / len(mid_vals) - 2.0) < 0.05

        # All 5 arrival pickers on a clean onset waveform
        onset = 550
        wave = array.array("d")
        for i in range(n):
            t = i / fs
            v = 0.01 * math.sin(2.0 * math.pi * 3.7 * t)
            if i >= onset:
                v += 5.0 * math.sin(2.0 * math.pi * 8.0 * (t - onset / fs))
            wave.append(v)

        picker_specs = [
            ("classic_sta_lta", 15.0, 150.0, 3.5),
            ("recursive_sta_lta", 15.0, 150.0, 3.5),
            ("baer", 7.0, 12.0, 10.0),
            ("aic", 0.0, 0.0, 0.0),
            ("morse", 15.0, 150.0, 4.0),
        ]
        for alg, p1, p2, p3 in picker_specs:
            res = es.pick_arrivals(wave, fs, algorithm=alg, param1=p1, param2=p2, param3=p3, return_cf=True)
            assert res.characteristic_function is not None
            assert len(res.characteristic_function) == n
            assert res.pick_sample is not None
            assert abs(res.pick_sample - onset) < 80, f"Picker {alg} picked {res.pick_sample} vs onset {onset}"

    def test_3c_rotation_flinn_response_spectrum_moment_tensor_and_locate(self) -> None:
        fs = 50.0
        n = 256
        z = array.array("d", [math.sin(2.0 * math.pi * 2.0 * i / fs) for i in range(n)])
        n_comp = array.array("d", [0.8 * math.sin(2.0 * math.pi * 2.0 * i / fs) for i in range(n)])
        e_comp = array.array("d", [0.6 * math.sin(2.0 * math.pi * 2.0 * i / fs) for i in range(n)])

        z_out, r_out, t_out = es.rotate_3c(z, n_comp, e_comp, mode="zne_to_zrt", back_azimuth_deg=216.87)
        z2, n2, e2 = es.rotate_3c(z_out, r_out, t_out, mode="zrt_to_zne", back_azimuth_deg=216.87)
        for a, b in zip(n_comp, n2):
            assert math.isclose(a, b, abs_tol=1e-9)
        for a, b in zip(e_comp, e2):
            assert math.isclose(a, b, abs_tol=1e-9)

        pol = es.flinn_polarization(z, n_comp, e_comp)
        assert pol.rectilinearity > 0.95
        assert pol.eigenvalues[0] >= pol.eigenvalues[1] >= pol.eigenvalues[2]

        rs = es.response_spectrum(z, 1.0 / fs, [0.1, 0.5, 1.0, 2.0], damping_ratio=0.05)
        assert len(rs.psa_m_s2) == 4
        assert rs.psv_m_s is not None and len(rs.psv_m_s) == 4
        assert rs.sd_m is not None and len(rs.sd_m) == 4
        assert all(v > 0.0 for v in rs.psa_m_s2)

        mt = es.moment_tensor_decompose([30.0, 60.0, 90.0, 1.0e20, 0.0, 0.0], input_mode="sdr", grid_size=16)
        assert abs(mt.dc_pct - 100.0) < 1.0
        assert abs(mt.iso_pct) < 1.0
        assert mt.beachball_grid is not None and len(mt.beachball_grid) == 256

        # Synthetic 4D hypocenter location using exact TauP P and S arrival times
        true_lat, true_lon, true_depth, true_t0 = 38.297, 142.373, 35.0, 12.5
        station_specs = [
            (42.0, 143.0, "P"),
            (35.0, 139.0, "P"),
            (38.0, 128.0, "P"),
            (50.0, 155.0, "P"),
            (35.0, 139.0, "S"),
        ]
        obs = []
        phases = []
        for slat, slon, ph in station_specs:
            geo = es.wgs84_geodesic(true_lat, true_lon, slat, slon)
            arrs = es.taup_travel_times(true_depth, geo.gcarc_deg, (ph,), model="iasp91")
            ph_arr = next(a for a in arrs if a.name == ph)
            obs.append((slat, slon, 0.0, true_t0 + ph_arr.time_s, 0.05))
            phases.append(ph)

        loc = es.locate_hypocenter(obs, phases, model="iasp91", apply_ellipticity=False)
        assert abs(loc.lat_deg - true_lat) < 0.05
        assert abs(loc.lon_deg - true_lon) < 0.05
        assert abs(loc.depth_km - true_depth) < 1.5
        assert abs(loc.origin_time_s - true_t0) < 0.25
        assert loc.used_obs_count >= 4

    def test_taup_engine_caching_and_pierce_points(self) -> None:
        lib = es.get_default_lib()
        lib.clear_taup_cache()

        eng1 = lib.get_taup_engine("iasp91")
        eng2 = lib.get_taup_engine("iasp91")
        assert eng1 is eng2
        assert eng1.is_open

        cached_tt = lib.taup_travel_times(35.0, 60.0, ("P", "PcP", "S"), model="iasp91", use_cache=True)
        uncached_tt = lib.taup_travel_times(35.0, 60.0, ("P", "PcP", "S"), model="iasp91", use_cache=False)
        assert [(a.name, round(a.time_s, 9)) for a in cached_tt] == [
            (a.name, round(a.time_s, 9)) for a in uncached_tt
        ]

        pierces = es.taup_pierce_points(35.0, 60.0, ("P", "PcP"), model="iasp91")
        assert len(pierces) >= 2
        assert all(len(p.points) >= 2 for p in pierces)

        with es.create_taup_engine("ak135") as custom_eng:
            arrs = custom_eng.travel_times(50.0, 75.0, ("P", "S"))
            assert any(a.name == "P" for a in arrs)
        assert not custom_eng.is_open


if __name__ == "__main__":
    unittest.main()
