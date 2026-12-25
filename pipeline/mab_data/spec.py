"""The offshore wave spectrum that feeds MAB-HR and the street-by-street surf model.

1. Shape. GFS-Wave gives each partition as height, mean period and direction. It is rebuilt as JONSWAP in frequency
   (integrated over each frequency bin, the end bins taking the tails, so a 3-4 s wind sea keeps all its energy)
   x cos^2s in direction with the settings that best match the NDBC 44091 directional spectra over 11-13 Dec 2026
   (37 model/buoy pairs, leads 0-36 h): Tp = 1.15 Tm, peak enhancement 2.0 for swell and 3.3 for wind sea,
   spreading s = 15 (swell) and 8 (wind sea). The energy-weighted band error fell from 0.58 to 0.47 (log units)
   against the old settings (Tp = 1.2 Tm, 3.3, s = 15 / 4).
2. Nesting. The partitions are scaled together so their total matches NOAA NWPS at the same spot and time, so our
   nearshore field continues NWPS instead of jumping at its edge.
3. Buoy correction. Against the last 12 h of the 44091 directional spectrum: shoreward-travelling energy is corrected
   band by band (>12.5, 10-12.5, 8.3-10, 6.7-8.3, <6.7 s) and seaward-travelling energy as one number. Only bands where
   both buoy and model hold real energy count, each ratio is held to 0.4-4, and one last small factor (0.8-1.25) makes
   the total energy match the buoy's (as the buoy-corrected NWPS map does). The corrections fade over 18 h of lead time.
"""
from __future__ import annotations

import datetime as dt
import math
import re

import numpy as np

from .surf import model_at

UTC = dt.timezone.utc
CAL = dict(tp_over_tm=1.15, gamma_sw=2.0, gamma_ww=3.3, s_sw=15, s_ww=8)
AZ = 108.0                                     # central NJ coast: shore-normal (seaward) azimuth
BANDS = [(0.0, .08), (.08, .10), (.10, .12), (.12, .15), (.15, .30)]
FADE_H = 18.0
LONB = -73.833                                 # where the offshore spectrum is taken (about 20 km off the coast)
FINE = np.linspace(0.02, 1.0, 1961)                # JONSWAP is normalised over 0.02-1 Hz so short wind sea keeps its energy


def jonswap(f, fp, gamma):
    s = np.where(f <= fp, 0.07, 0.09)
    e = f**-5 * np.exp(-1.25 * (fp / f) ** 4) * gamma ** np.exp(-((f - fp) ** 2) / (2 * s**2 * fp**2))
    return e / max(np.trapezoid(e, f), 1e-12)


def bin_fractions(FR, fp, gamma):
    """Share of one partition's energy in each frequency bin around FR (bin edges at the midpoints). The first and last
    bins take everything below and above them, so no energy is lost however short or long the waves are."""
    FR = np.asarray(FR, float); e = jonswap(FINE, fp, gamma)
    C = np.concatenate([[0.0], np.cumsum((e[1:] + e[:-1]) / 2 * np.diff(FINE))]); C /= C[-1]
    edges = np.concatenate([[-np.inf], (FR[1:] + FR[:-1]) / 2, [np.inf]])
    return np.diff(np.interp(edges, FINE, C, left=0.0, right=1.0))


def bin_widths(FR):
    FR = np.asarray(FR, float); d = np.diff(FR)
    return np.concatenate([[d[0]], (d[1:] + d[:-1]) / 2, [d[-1]]]) if len(FR) > 1 else np.ones(1)


def tail_fp(parts, FR, f_sw=1.0, f_ww=1.0):
    """Peak frequency of the partition that puts the most energy into the top frequency bin (NaN if none does)."""
    best, fp_b = 0.0, np.nan
    for kind, H, T, D in parts:
        sw = kind == "sw"; fp = 1 / (CAL["tp_over_tm"] * T)
        e = (H * (f_sw if sw else f_ww)) ** 2 * bin_fractions(FR, fp, CAL["gamma_sw"] if sw else CAL["gamma_ww"])[-1]
        if e > best:
            best, fp_b = e, fp
    return fp_b


def peak_freq(Ef, FR, fp_tail=None):
    """Peak frequency from binned spectra Ef[..., f]: parabolic between bins; a peak in the top bin takes fp_tail."""
    FR = np.asarray(FR, float); dF = FR[1] - FR[0]; k = np.argmax(Ef, -1); n = len(FR)
    km, kp = np.clip(k - 1, 0, n - 1), np.clip(k + 1, 0, n - 1)
    y0 = np.take_along_axis(Ef, km[..., None], -1)[..., 0]; y1 = np.take_along_axis(Ef, k[..., None], -1)[..., 0]; y2 = np.take_along_axis(Ef, kp[..., None], -1)[..., 0]
    den = y0 - 2 * y1 + y2; d = np.where((den < 0) & (k > 0) & (k < n - 1), 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
    fp = FR[k] + np.clip(d, -0.5, 0.5) * dF
    if fp_tail is not None:
        ft = np.broadcast_to(np.asarray(fp_tail, float), fp.shape); fp = np.where((k == n - 1) & np.isfinite(ft), np.maximum(ft, FR[-1]), fp)
    return fp


def partitions(gw, gws, lon, lat, i):
    out = []
    for kind, hk, tk, dk in [("ww", "wwh", "wwt", "wwd"), ("sw", "sw1h", "sw1t", "sw1d"), ("sw", "sw2h", "sw2t", "sw2d")]:
        H = float(model_at(gw, gws, hk, np.array([lon]), np.array([lat]), i)[0]); T = float(model_at(gw, gws, tk, np.array([lon]), np.array([lat]), i)[0])
        D = float(model_at(gw, gws, dk, np.array([lon]), np.array([lat]), i)[0])
        if np.isfinite(H) and np.isfinite(T) and np.isfinite(D) and H >= .02:
            out.append((kind, H, T, D))
    # where the model stops calling a sea "wind sea" and files it as "swell", a point between two grid cells gets it twice:
    # the parts together may not hold more energy than the model's own total height
    tot = float(model_at(gw, gws, "hs", np.array([lon]), np.array([lat]), i)[0]); s = math.sqrt(sum(q[1] ** 2 for q in out))
    if np.isfinite(tot) and tot > .05 and s > 1.05 * tot: out = [(k, H * tot / s, T, D) for k, H, T, D in out]
    return out


def nwps_at(nw, nws, lon, lat, t):
    """NWPS total and combined-swell height at a point, linear in time between its steps."""
    if nw is None:
        return np.nan, np.nan
    tms = nw["tms"]
    if t < tms[0] - 1800 or t > tms[-1] + 1800:
        return np.nan, np.nan
    j = int(np.clip(np.searchsorted(tms, t) - 1, 0, len(tms) - 2)); w = float(np.clip((t - tms[j]) / max(tms[j + 1] - tms[j], 1), 0, 1))
    def g(k, jj):
        return float(model_at(nw, nws, k, np.array([lon]), np.array([lat]), jj)[0])
    hs = (1 - w) * g("hs", j) + w * g("hs", j + 1); sw = (1 - w) * g("sw", j) + w * g("sw", j + 1)
    return hs, sw


def nwps_tp_at(nw, nws, lon, lat, t):
    """NWPS peak period at a point, linear in time between its steps (NaN outside its time range or domain)."""
    if nw is None or t < nw["tms"][0] - 1800 or t > nw["tms"][-1] + 1800:
        return np.nan
    tms = nw["tms"]; j = int(np.clip(np.searchsorted(tms, t) - 1, 0, len(tms) - 2)); w = float(np.clip((t - tms[j]) / max(tms[j + 1] - tms[j], 1), 0, 1))
    g = lambda jj: float(model_at(nw, nws, "tp", np.array([lon]), np.array([lat]), jj)[0])
    return (1 - w) * g(j) + w * g(j + 1)


def period_factor(tp_ours, tp_nwps, lo=0.8, hi=1.25):
    """Factor that brings our peak period to NWPS's at the nesting line, so the period and power maps join too.
    Only when the two point at the same wave train (ratio within lo-hi); when one model peaks on the swell and the
    other on the wind sea, periods are left alone."""
    if not (np.isfinite(tp_ours) and np.isfinite(tp_nwps)) or tp_ours <= 0:
        return 1.0
    r = tp_nwps / tp_ours
    return float(r) if lo <= r <= hi else 1.0


NEST_FADE_H = 24.0


def nest_weight(nw, t):
    """How much of the nesting in NWPS holds at time t: all of it until a day before NWPS ends, nothing at its last step.
    On day six NWPS and GFS-Wave can be half a metre apart (Dec 29 2026: 1.95 against 1.25 m); without this the forecast
    fell by that much in one step."""
    return 0.0 if nw is None else float(np.clip((nw["tms"][-1] - t) / 3600 / NEST_FADE_H, 0, 1))


def nest_factors(parts, hs_n, sw_n, w=1.0):
    """(swell factor, wind-sea factor) that make the GFS partitions match NWPS here. One factor for both, from total Hs:
    the two models often file the same 9-10 s waves differently (GFS "swell", NWPS "wind sea" when a local wind is
    driving them), so matching component by component can wipe out real energy."""
    if not np.isfinite(hs_n):
        return 1.0, 1.0
    hs_g = math.sqrt(sum(H * H for k, H, T, D in parts))
    f = float(np.clip(hs_n / hs_g, 0.4, 2.5)) ** w if hs_g > .15 and hs_n > .05 else 1.0
    return f, f


def spectrum(parts, FR, TH, f_sw=1.0, f_ww=1.0):
    """E[f, theta] (m^2/Hz/rad) on frequencies FR and directions TH (deg, from)."""
    E = np.zeros((len(FR), len(TH))); dth = np.radians(TH[1] - TH[0]) if len(TH) > 1 else 1.0; wf = bin_widths(FR)
    for kind, H, T, D in parts:
        sw = kind == "sw"; H = H * (f_sw if sw else f_ww)
        ef = bin_fractions(FR, 1 / (CAL["tp_over_tm"] * T), CAL["gamma_sw"] if sw else CAL["gamma_ww"]) / wf   # energy-conserving bins
        dd = np.radians((TH - D + 180) % 360 - 180); Dd = np.cos(dd / 2) ** (2 * (CAL["s_sw"] if sw else CAL["s_ww"])); Dd /= Dd.sum() * dth
        E += H**2 / 16 * ef[:, None] * Dd[None]
    return E


def correction_grid(corr, FR, TH, lead_h):
    """Multiplier on E[f, theta]: band ratios for shoreward directions, one ratio for seaward ones, faded with lead."""
    w = math.exp(-abs(lead_h) / FADE_H); out = np.ones((len(FR), len(TH)))      # symmetric in time, like the map correction
    inc = np.cos(np.radians(TH - AZ)) > 0
    for (lo, hi), r in zip(BANDS, corr["r_in"]):
        m = (FR >= lo) & (FR < hi); out[np.ix_(m, inc)] = 1 + (r - 1) * w
    out[:, ~inc] = 1 + (corr["r_out"] - 1) * w
    return out * (1 + (corr.get("r_tot", 1.0) - 1) * w)


def buoy_correction(gw, gws, nw, nws, log=print, station="44091", lon=-73.769, lat=39.772, S=None, now=None):
    """Directional correction from the buoy: dict(r_in=[per band], r_out, n, t_obs).
    S: the buoy's spectra as {"data_spec"|"swdir"|"swdir2"|"swr1"|"swr2": {epoch s: (values, freqs)}}, default NDBC
    realtime2 as of now; now: the issue time in epoch s (default: the clock). The Phase 2 replay passes both, with S
    already cut at its issue time so no later reading can reach the correction."""
    from .net import get
    TH = np.arange(0, 360, 5.0); THr = np.radians(TH); cosw = np.cos(np.radians(TH - AZ)); win = np.clip(cosw, 0, None); wout = np.clip(-cosw, 0, None)
    def rows(ext):
        out = {}
        for line in get(f"https://www.ndbc.noaa.gov/data/realtime2/{station}.{ext}", 60).text.splitlines():
            if line.startswith("#"):
                continue
            p = line.split(); t = dt.datetime(int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), tzinfo=UTC).timestamp()
            pr = re.findall(r"([-\d.]+)\s+\(([\d.]+)\)", line); out[t] = (np.array([float(a) for a, b in pr]), np.array([float(b) for a, b in pr]))
        return out
    if S is None:
        S = {e: rows(e) for e in ["data_spec", "swdir", "swdir2", "swr1", "swr2"]}
    now = dt.datetime.now(UTC).timestamp() if now is None else now; obs = {}
    for t, (e, f) in S["data_spec"].items():
        if t < now - 13 * 3600 or any(t not in S[k] for k in ["swdir", "swdir2", "swr1", "swr2"]):
            continue
        a1, a2, r1, r2 = np.radians(S["swdir"][t][0]), np.radians(S["swdir2"][t][0]), S["swr1"][t][0], S["swr2"][t][0]
        if len(a1) != len(e):
            continue
        Dd = np.clip((0.5 + r1[:, None] * np.cos(THr[None] - a1[:, None]) + r2[:, None] * np.cos(2 * (THr[None] - a2[:, None]))) / np.pi, 0, None)
        Dd /= np.maximum(Dd.sum(1, keepdims=True) * np.radians(5), 1e-9)
        ed = np.concatenate([[f[0] - (f[1] - f[0]) / 2], (f[1:] + f[:-1]) / 2, [f[-1] + (f[-1] - f[-2]) / 2]]); df = np.diff(ed)
        E = np.clip(e, 0, None)[:, None] * Dd * df[:, None] * np.radians(5); ok = f < .3
        obs[t] = dict(i=[float((E[(f >= lo) & (f < hi)] * win[None]).sum()) for lo, hi in BANDS], o=float((E[ok] * wout[None]).sum()))
    fr2 = np.round(np.arange(0.035, 0.3001, 0.0025), 5); ratios = [[] for _ in BANDS]; rout = []; pairs = []
    for i, t in enumerate(gw["tms"]):
        if t > now or t < now - 13 * 3600:
            continue
        near = [o for to, o in obs.items() if abs(to - t) <= 2700]
        if not near:
            continue
        parts = partitions(gw, gws, lon, lat, i); f_sw, f_ww = nest_factors(parts, *nwps_at(nw, nws, lon, lat, t))
        E = spectrum(parts, fr2, TH, f_sw, f_ww) * 0.0025 * np.radians(5)
        mi = [float((E[(fr2 >= lo) & (fr2 < hi)] * win[None]).sum()) for lo, hi in BANDS]; mo = float((E[fr2 < .3] * wout[None]).sum())
        for b in range(len(BANDS)):
            ob = np.mean([o["i"][b] for o in near])
            if ob > 1e-3 and mi[b] > 1e-3:
                ratios[b].append(ob / mi[b])
        oo = np.mean([o["o"] for o in near])
        if oo > 2e-3 and mo > 2e-3:
            rout.append(oo / mo)
        pairs.append((mi, mo, [np.mean([o["i"][b] for o in near]) for b in range(len(BANDS))], oo))
    r_in = [float(np.clip(np.median(r), 0.4, 4.0)) if r else 1.0 for r in ratios]
    r_out = float(np.clip(np.median(rout), 0.4, 2.5)) if rout else 1.0
    # what the clipped band ratios leave over: one factor on everything so the corrected model holds the buoy's total
    # energy, as the buoy-corrected NWPS map does, and the two meet without a step
    rt = [(sum(ob) + oo) / (sum(m * r for m, r in zip(mi, r_in)) + mo * r_out) for mi, mo, ob, oo in pairs if sum(mi) + mo > 2e-3 and sum(ob) + oo > 2e-3]
    r_tot = float(np.clip(np.median(rt), 0.8, 1.25)) if rt else 1.0
    t_obs = max(obs) if obs else now
    log(f"buoy {station} directional correction: shoreward by band {[round(r, 2) for r in r_in]}, seaward {round(r_out, 2)}, then x{r_tot:.2f} on all "
        f"(raw band medians {[round(float(np.median(r)), 2) if r else None for r in ratios]}, {len(pairs)} times)")
    return dict(station=station, r_in=r_in, r_out=r_out, r_tot=r_tot, bands_hz=BANDS, fade_h=FADE_H, t_obs=t_obs)
