"""The 40 existing, human-readable ECG features ("clinical markers") measured from one 12-lead ECG.

In the report these are called the "existing features (40)": they are the kind of
measurements a cardiologist already reads off an ECG (intervals, wave heights, axes).

Input : array of shape (2500, 12), i.e. 10 s at 250 Hz, EchoNext normalisation.
Output: dict with the 40 markers (MARKERS) and 2 quality columns (QC).
        A value that cannot be measured reliably is NaN, never a guessed number.

Method (simple on purpose, and independent of wave polarity):
  1. Band-pass filter 0.5-40 Hz to remove baseline drift and high-frequency noise.
  2. Find the heartbeats as peaks of the "spatial velocity", i.e. how fast the
     signal changes summed over all 12 leads. This works whatever the QRS shape.
  3. Cut a window around every beat, keep the beats that look like the typical
     beat, and take their median: one clean "median beat" per lead.
  4. On the median beat: QRS start/end from the spatial velocity, T-wave end from
     the RMS over the 12 leads, wave heights read directly.

Known limits (also discussed in the report):
  * The lead order is assumed to be the standard one (I, II, III, aVR, aVL, aVF, V1-V6).
  * EchoNext amplitudes are normalised, so wave heights are relative units, not mV.
  * The PR interval is not measured (P-wave onset is unreliable); P height is used instead.
  * The T-wave end (and so QT) is the least reliable boundary. On LUDB the T-end was
    found within tolerance 73% of the time, against 92-99% for heartbeats and QRS.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 250                                    # EchoNext sampling rate (Hz)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
L = {name: i for i, name in enumerate(LEADS)}   # lead name -> column index

# 3rd-order Butterworth band-pass 0.5-40 Hz, stored as second-order sections for
# numerical stability. sosfiltfilt runs it forward and backward (zero phase shift),
# so wave positions are not moved by the filter.
_SOS = butter(3, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")

PRE = int(0.30 * FS)    # samples kept BEFORE each beat's fiducial point (300 ms)
POST = int(0.50 * FS)   # samples kept AFTER it (500 ms), enough to contain the T wave

# Names of the 40 markers, in the column order used in every feature table.
MARKERS = (
    # rhythm (8): heart rate, beat-to-beat interval and its variability, beat counts
    ["hr_bpm", "rr_mean_ms", "sdnn_ms", "rmssd_ms", "rr_cv", "pnn50",
     "n_beats_detected", "n_beats_used",
     # intervals (4): QRS duration, QT and two heart-rate corrected QT formulas
     "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms"]
    # wave heights (21): R and S waves of the QRS, T waves, in the leads used clinically
    + ["r_" + n for n in ("I", "II", "aVL", "aVF", "V1", "V5", "V6")]
    + ["s_" + n for n in ("V1", "V2", "V3", "V5")]
    + ["t_" + n for n in ("I", "II", "aVL", "V1", "V2", "V4", "V5", "V6")]
    # P heights, voltage criteria for a thick wall, electrical axes, energies (7)
    + ["p_II", "p_V1", "sokolow_lyon", "cornell",
       "qrs_axis_deg", "t_axis_deg", "qrs_t_angle_deg",
       "qrs_vector_energy", "t_vector_peak"]
)
QC = ["qc_noise", "qc_ok"]                   # quality columns (not used as features)
assert len(MARKERS) == 40, len(MARKERS)
NAN = {k: np.nan for k in MARKERS + QC}      # template: everything missing


def _wrap180(angle):
    """Absolute angle difference folded into [0, 180] degrees."""
    return abs((angle + 180.0) % 360.0 - 180.0)


def extract_markers(sig):
    """Measure the 40 markers of one ECG.

    sig: array (2500, 12). Returns a dict with all MARKERS and QC keys; markers that
    could not be measured stay NaN.
    """
    out = dict(NAN)
    x = np.asarray(sig, dtype=np.float64).T          # -> (12 leads, N samples)
    # A flat or corrupted recording gives no markers at all.
    if not np.isfinite(x).all() or x.std() == 0:
        return out
    x = sosfiltfilt(_SOS, x, axis=1)
    n = x.shape[1]

    # ------------------------------------------------------------ 1. find the beats
    # Spatial velocity: size of the sample-to-sample change, combined over the 12 leads.
    # It is largest during the QRS complex, so its peaks mark the heartbeats.
    sv = np.sqrt((np.diff(x, axis=1) ** 2).sum(axis=0))
    sv = np.convolve(sv, np.ones(3) / 3, mode="same")      # light 3-sample smoothing
    thr = 0.35 * np.percentile(sv, 99.5)                    # robust height threshold
    # At least 250 ms between two beats (i.e. at most 240 beats per minute).
    pk, _ = find_peaks(sv, height=thr, distance=int(0.25 * FS))
    out["n_beats_detected"] = float(len(pk))
    if len(pk) < 3:
        return out

    # Rhythm markers from the beat-to-beat (RR) intervals, in milliseconds.
    rr = np.diff(pk) / FS * 1000.0
    rr_ok = rr[(rr > 300) & (rr < 2000)]                    # drop impossible intervals
    if len(rr_ok) >= 2:
        out["rr_mean_ms"] = rr_ok.mean()
        out["hr_bpm"] = 60000.0 / np.median(rr_ok)          # median is robust to one missed beat
        out["sdnn_ms"] = rr_ok.std(ddof=1)                  # overall variability
        out["rr_cv"] = rr_ok.std(ddof=1) / rr_ok.mean()     # variability relative to the mean
        d = np.abs(np.diff(rr_ok))
        out["rmssd_ms"] = np.sqrt(np.mean(np.diff(rr_ok) ** 2))   # beat-to-beat variability
        out["pnn50"] = float((d > 50).mean())               # share of changes above 50 ms

    # ------------------------------------------------------------ 2. median beat
    # Keep only beats whose whole window fits inside the 10 s recording.
    keep = [p for p in pk if p - PRE >= 0 and p + POST < n]
    if len(keep) < 3:
        return out
    beats = np.stack([x[:, p - PRE:p + POST] for p in keep])       # (beats, 12, window)
    flat = beats.reshape(len(keep), -1)
    tmpl = np.median(flat, axis=0)                                   # typical beat
    # Correlation of each beat with the typical beat; noisy or ectopic beats score low.
    cc = np.array([np.corrcoef(f, tmpl)[0, 1] for f in flat])
    good = cc > 0.8
    out["n_beats_used"] = float(good.sum())
    if good.sum() < 3:
        return out
    mb = np.median(beats[good], axis=0)                              # median beat (12, window)

    # Noise level: how much the individual beats differ from the median beat.
    resid = beats[good] - mb
    out["qc_noise"] = float(resid.std() / (mb.std() + 1e-9))

    # Baseline: the flat PR segment 70-110 ms before the fiducial point is set to zero,
    # so wave heights are measured from the isoelectric line.
    t0 = PRE
    b0, b1 = t0 - int(0.110 * FS), t0 - int(0.070 * FS)
    mb = mb - mb[:, b0:b1].mean(axis=1, keepdims=True)

    # ------------------------------------------------------------ 3. QRS boundaries
    # Spatial velocity of the median beat; the QRS is where it is above 7% of its peak.
    v = np.sqrt((np.diff(mb, axis=1) ** 2).sum(axis=0))
    vmax_i = int(np.argmax(v[t0 - 20:t0 + 20])) + t0 - 20            # peak near the fiducial
    vthr = 0.07 * v[vmax_i]   # 7% was tuned on a validation sample against the machine QRS (bias about -3 ms)
    on = vmax_i
    while on > 0 and v[on] > vthr:            # walk left to the QRS start
        on -= 1
    off = vmax_i
    while off < len(v) - 1 and v[off] > vthr:  # walk right to the QRS end
        off += 1
    qrs_ms = (off - on) / FS * 1000.0
    if not (40 <= qrs_ms <= 200):             # outside the physiological range: give up
        return out
    out["qrs_ms"] = qrs_ms

    # ------------------------------------------------------------ 4. wave heights
    q = mb[:, on:off + 1]                      # the QRS part of the median beat
    for nme in ("I", "II", "aVL", "aVF", "V1", "V5", "V6"):
        out["r_" + nme] = float(q[L[nme]].max())      # R wave = most positive point
    for nme in ("V1", "V2", "V3", "V5"):
        out["s_" + nme] = float(q[L[nme]].min())      # S wave = most negative point
    # Total QRS "energy": area under the spatial magnitude over the QRS.
    out["qrs_vector_energy"] = float(np.sqrt((q ** 2).sum(axis=0)).sum() / FS)
    # Classic voltage criteria for a thick left-ventricular wall.
    out["sokolow_lyon"] = abs(out["s_V1"]) + max(out["r_V5"], out["r_V6"])
    out["cornell"] = out["r_aVL"] + abs(out["s_V3"])

    # P wave height: largest deflection 40-220 ms before the QRS starts.
    pa, pb = max(on - int(0.22 * FS), 0), max(on - int(0.04 * FS), 1)
    for nme in ("II", "V1"):
        seg = mb[L[nme], pa:pb]
        out["p_" + nme] = float(seg[np.argmax(np.abs(seg))]) if len(seg) else np.nan

    # ------------------------------------------------------------ 5. T wave, QT, axes
    # The T wave is searched 40-300 ms after the QRS ends.
    ta, tb = off + int(0.04 * FS), min(off + int(0.30 * FS), mb.shape[1] - 1)
    if tb - ta > 10:
        tw = mb[:, ta:tb]
        for nme in ("I", "II", "aVL", "V1", "V2", "V4", "V5", "V6"):
            seg = tw[L[nme]]
            out["t_" + nme] = float(seg[np.argmax(np.abs(seg))])   # signed T height
        rms = np.sqrt((mb ** 2).mean(axis=0))                      # RMS over the 12 leads
        tp = ta + int(np.argmax(rms[ta:tb]))                       # T-wave peak
        out["t_vector_peak"] = float(rms[tp])
        # T-wave end: first point after the peak where the RMS falls to 15% of the peak.
        te = tp
        while te < len(rms) - 1 and rms[te] > 0.15 * rms[tp]:
            te += 1
        qt_ms = (te - on) / FS * 1000.0
        if 250 <= qt_ms <= 600 and te < len(rms) - 2:              # plausible QT only
            out["qt_ms"] = qt_ms
            rr_s = (out["rr_mean_ms"] / 1000.0) if np.isfinite(out["rr_mean_ms"]) else np.nan
            if np.isfinite(rr_s):
                out["qtc_bazett_ms"] = qt_ms / np.sqrt(rr_s)       # QT / sqrt(RR)
                out["qtc_fridericia_ms"] = qt_ms / np.cbrt(rr_s)   # QT / cube root(RR)

        # Electrical axes in the frontal plane, from the net area in leads I and aVF
        # (lead I is the horizontal direction, aVF the vertical one).
        qa_I, qa_F = q[L["I"]].sum(), q[L["aVF"]].sum()
        ta_I, ta_F = tw[L["I"]].sum(), tw[L["aVF"]].sum()
        if np.hypot(qa_I, qa_F) > 1e-3:
            out["qrs_axis_deg"] = float(np.degrees(np.arctan2(qa_F, qa_I)))
        if np.hypot(ta_I, ta_F) > 1e-3:
            out["t_axis_deg"] = float(np.degrees(np.arctan2(ta_F, ta_I)))
        # A wide angle between the QRS and T directions is a sign of heart disease.
        if np.isfinite(out["qrs_axis_deg"]) and np.isfinite(out["t_axis_deg"]):
            out["qrs_t_angle_deg"] = float(_wrap180(out["qrs_axis_deg"] - out["t_axis_deg"]))

    # Overall quality flag: low noise and at least 5 clean beats.
    out["qc_ok"] = float(out["qc_noise"] < 1.0 and out["n_beats_used"] >= 5)
    return out
