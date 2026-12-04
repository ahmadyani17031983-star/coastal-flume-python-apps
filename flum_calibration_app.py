import os
import streamlit as st
import re
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, correlate, welch
from scipy.optimize import fsolve

# =========================================================================
# PAGE CONFIGURATION & AUTHOR CREDENTIALS
# =========================================================================
st.set_page_config(
    page_title="Wave Flume Calibration & Wavemaker Recommender",
    page_icon="🎛️",
    layout="wide"
)

AUTHOR_NAME = "Ahmad Yani, S.T."
AUTHOR_TITLE = (
    "Water Resources Engineer | Former Hydraulics & Coastal Engineering "
    "Lab Technician (Universitas Hasanuddin) | Engineering Python Developer"
)

G = 981.0  # Gravitational acceleration (cm/s^2)

# =========================================================================
# 1. THEORETICAL BIESEL TRANSFER & SIGNAL PROCESSING FUNCTIONS
# =========================================================================
def compute_biesel_theory(d, T, S_scale, z_pit=15.0, lever_height=60.0, cm_per_scale=2.0):
    """Computes theoretical wavelength L (dispersion) and wave height H (Biesel pit flap)."""
    if d <= 0 or T <= 0:
        return 0.0, 0.0, 0.0

    omega = 2.0 * np.pi / T
    k_init = (omega**2) / G

    k_test = float(fsolve(lambda k_val: G * k_val * np.tanh(k_val * d) - omega**2, k_init)[0])
    L_theory = 2.0 * np.pi / k_test

    d_flap = d + z_pit
    k_flap = float(fsolve(lambda k_val: G * k_val * np.tanh(k_val * d_flap) - omega**2, k_init)[0])

    S_rod = S_scale * cm_per_scale
    S_water = S_rod * (d_flap / lever_height)

    kd_flap = k_flap * d_flap
    f1 = (4.0 * np.sinh(kd_flap)) / (np.sinh(2.0 * kd_flap) + 2.0 * kd_flap)
    f2 = np.sinh(kd_flap) + ((1.0 - np.cosh(kd_flap)) / kd_flap)
    H_biesel = (f1 * f2) * S_water

    return L_theory, H_biesel, S_water

def bandpass_lowpass_filter(data, fs=100.0, cutoff=3.0):
    nyq = 0.5 * fs
    b, a = butter(4, cutoff / nyq, btype='low', analog=False)
    filtered = filtfilt(b, a, data)
    return filtered - np.mean(filtered)

def compute_wave_fft(eta, fs=100.0):
    N = len(eta)
    window = np.hanning(N)
    fft_vals = np.fft.rfft(eta * window)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    
    amplitudes = (2.0 / np.sum(window)) * np.abs(fft_vals) * 2.0
    mask = freqs >= 0.1
    if not np.any(mask):
        return 0.0, 0.0
    H_fft_peak = float(amplitudes[mask][np.argmax(amplitudes[mask])])
    
    f_psd, psd = welch(eta, fs=fs, nperseg=min(N, 1024))
    m0 = np.trapezoid(psd, f_psd) if hasattr(np, 'trapezoid') else np.trapz(psd, f_psd)
    H_m0 = float(4.0 * np.sqrt(max(0.0, m0)))
    return H_fft_peak, H_m0

def compute_wave_zup(eta, fs=100.0):
    zc = np.where((eta[:-1] < 0) & (eta[1:] >= 0))[0]
    H_list, T_list = [], []
    for i in range(len(zc) - 1):
        i1, i2 = zc[i], zc[i+1]
        seg = eta[i1:i2]
        if len(seg) > 10:
            H_list.append(round(float(np.max(seg) - np.min(seg)), 3))
            T_list.append(round(float((i2 - i1) / fs), 3))
    if not H_list:
        return 0.0, 0.0, 0.0
    H_mean = float(np.mean(H_list))
    T_mean = float(np.mean(T_list))
    H_sorted = sorted(H_list, reverse=True)
    H_sig = float(np.mean(H_sorted[:max(1, int(np.ceil(len(H_sorted) / 3.0)))]))
    return H_mean, H_sig, T_mean

def validate_phase_and_L(eta1, eta2, T_target, L_theory, fs=100.0):
    corr = correlate(eta2, eta1, mode='full')
    lags = np.arange(-len(eta1) + 1, len(eta1)) / fs
    mask = (lags >= 0.5 * T_target) & (lags <= 1.5 * T_target)
    if not np.any(mask):
        return 0.0, 0.0, 0.0
    t_travel = float(lags[mask][np.argmax(corr[mask])])
    C_actual = L_theory / t_travel if t_travel > 0 else 0.0
    L_actual = C_actual * T_target
    phase_diff_deg = ((t_travel - T_target) / T_target) * 360.0
    error_L_pct = (abs(L_actual - L_theory) / L_theory) * 100.0 if L_theory > 0 else 0.0
    return L_actual, phase_diff_deg, error_L_pct
def generate_synthetic_calibration_dataset(params):
    """Generates realistic 2-probe calibration dataset (1L spacing) based on Biesel theory."""
    np.random.seed(101)
    depths = [21.0, 25.0, 28.0, 32.0, 35.0]
    periods = [1.1, 1.3, 1.5]
    strokes = [3.0, 5.0, 7.0, 9.0]
    
    rows = []
    for d_val in depths:
        for t_val in periods:
            for s_val in strokes:
                L_th, H_b, _ = compute_biesel_theory(
                    d_val, t_val, s_val,
                    params['z_pit'], params['lever_height'], params['cm_per_scale']
                )
                # Realistic ~99.2% efficiency with minor experimental scatter
                H_fft = max(0.5, H_b * np.random.normal(0.992, 0.045))
                H_zup = max(0.5, H_fft * np.random.normal(0.985, 0.015))
                H_sig = H_zup * 1.04
                T_act = t_val + np.random.normal(0, 0.01)
                L_act = L_th * np.random.normal(1.01, 0.025)
                error_L = abs(L_act - L_th) / L_th * 100.0
                phase_deg = ((L_th / L_act - 1.0) * 360.0)
                
                H_ref = H_fft if params['ref_method'] == "FFT" else H_zup
                eff_pct = (H_ref / H_b * 100.0) if H_b > 0 else 0.0
                phase_status = "In-Phase (Valid)" if abs(phase_deg) <= 15.0 else f"Shift {phase_deg:.1f}°"
                
                if (d_val + H_ref / 2.0) > (params['flume_height'] - 5.0):
                    op_status = "Overflow Risk (>40 cm)"
                elif L_th > 0 and (H_ref / L_th) > 0.12:
                    op_status = "Near Breaking Limit"
                else:
                    op_status = "Safe & Stable"
                    
                rows.append({
                    "Water Depth d (cm)": d_val,
                    "Target Period T (s)": t_val,
                    "Stroke Scale (0-10)": s_val,
                    "Measured H Mean (cm)": round(H_ref, 2),
                    "Comparison H ZUP (cm)": round(H_zup, 2),
                    "Significant H1/3 (cm)": round(H_sig, 2),
                    "Measured Period T (s)": round(T_act, 2),
                    "Theoretical L (cm)": round(L_th, 2),
                    "Measured L 2-Probe (cm)": round(L_act, 2),
                    "Wavelength Error (%)": round(error_L, 2),
                    "Phase Diff (°)": round(phase_deg, 1),
                    "1L Phase Validation": phase_status,
                    "Biesel Theory H (cm)": round(H_b, 2),
                    "Actual/Biesel Ratio (%)": round(eff_pct, 1),
                    "Operational Status": op_status
                })
    return pd.DataFrame(rows)

def process_uploaded_csv(file_content, file_name, params):
    match = re.search(r'[dD]_?(\d+(?:[.,]\d+)?)[\s_]+[tT]_?(\d+(?:[.,]\d+)?)[\s_]+(?:ST|st|S|s)_?(\d+(?:[.,]\d+)?)', file_name)
    if not match:
        return None
    d_val = float(match.group(1).replace(',', '.'))
    t_val = float(match.group(2).replace(',', '.'))
    s_val = float(match.group(3).replace(',', '.'))
    
    lines = file_content.splitlines()
    header_idx = next((idx for idx, line in enumerate(lines[:10]) if "Ch 1" in line), -1)
    if header_idx == -1:
        return None
        
    sep = ';' if ';' in lines[header_idx] else (',' if ',' in lines[header_idx] else r'\s+')
    df_raw = pd.read_csv(io.StringIO(file_content), skiprows=header_idx, sep=sep, engine='python')
    df_raw.columns = df_raw.columns.str.strip()
    if df_raw.shape[0] > 0 and str(df_raw['Ch 1'].iloc[0]).strip() == 'V':
        df_raw = df_raw.drop(0).reset_index(drop=True)
        
    for col in ['Ch 1', 'Ch 2']:
        df_raw[col] = pd.to_numeric(df_raw[col].astype(str).str.strip().str.replace(',', '.'), errors='coerce')
    df_raw = df_raw.dropna(subset=['Ch 1', 'Ch 2']).reset_index(drop=True)
    
    fs = params['fs']
    idx_start, idx_end = int(10.0 * fs), int((params['duration'] - 5.0) * fs)
    if len(df_raw) < idx_end:
        idx_start, idx_end = int(0.15 * len(df_raw)), int(0.95 * len(df_raw))
        
    v1 = df_raw['Ch 1'].values[idx_start:idx_end]
    v2 = df_raw['Ch 2'].values[idx_start:idx_end]
    N = min(len(v1), len(v2))
    if N < 100:
        return None
        
    eta1 = bandpass_lowpass_filter(params['m1'] * v1[:N] + params['c1'], fs=fs)
    eta2 = bandpass_lowpass_filter(params['m2'] * v2[:N] + params['c2'], fs=fs)
    
    H1_zup, H1_s, T1_m = compute_wave_zup(eta1, fs=fs)
    H2_zup, H2_s, T2_m = compute_wave_zup(eta2, fs=fs)
    H_avg_zup = (H1_zup + H2_zup) / 2.0
    
    H1_fft, _ = compute_wave_fft(eta1, fs=fs)
    H2_fft, _ = compute_wave_fft(eta2, fs=fs)
    H_avg_fft = (H1_fft + H2_fft) / 2.0
    
    H_ref = H_avg_fft if params['ref_method'] == "FFT" else H_avg_zup
    L_th, H_b, _ = compute_biesel_theory(d_val, t_val, s_val, params['z_pit'], params['lever_height'], params['cm_per_scale'])
    L_act, phase_deg, err_L = validate_phase_and_L(eta1, eta2, t_val, L_th, fs=fs)
    eff_pct = (H_ref / H_b * 100.0) if H_b > 0 else 0.0
    
    phase_status = "In-Phase (Valid)" if abs(phase_deg) <= 15.0 else f"Shift {phase_deg:.1f}°"
    if (d_val + H_ref / 2.0) > (params['flume_height'] - 5.0):
        op_status = "Overflow Risk (>40 cm)"
    elif L_th > 0 and (H_ref / L_th) > 0.12:
        op_status = "Near Breaking Limit"
    else:
        op_status = "Safe & Stable"
        
    return {
        "Water Depth d (cm)": d_val,
        "Target Period T (s)": t_val,
        "Stroke Scale (0-10)": s_val,
        "Measured H Mean (cm)": round(H_ref, 2),
        "Comparison H ZUP (cm)": round(H_avg_zup, 2),
        "Significant H1/3 (cm)": round((H1_s + H2_s) / 2.0, 2),
        "Measured Period T (s)": round((T1_m + T2_m) / 2.0, 2),
        "Theoretical L (cm)": round(L_th, 2),
        "Measured L 2-Probe (cm)": round(L_act, 2),
        "Wavelength Error (%)": round(err_L, 2),
        "Phase Diff (°)": round(phase_deg, 1),
        "1L Phase Validation": phase_status,
        "Biesel Theory H (cm)": round(H_b, 2),
        "Actual/Biesel Ratio (%)": round(eff_pct, 1),
        "Operational Status": op_status
    }
# =========================================================================
# 2. SIDEBAR PARAMETERS
# =========================================================================
st.sidebar.header("⚙️ Wavemaker & Flume Geometry")
fs = st.sidebar.number_input("Sampling Frequency, fs (Hz)", value=100.0, step=10.0)
duration = st.sidebar.number_input("Recording Duration (s)", value=60.0, step=10.0)
flume_height = st.sidebar.number_input("Main Flume Wall Height (cm)", value=45.0, step=1.0)
ref_method = st.sidebar.selectbox("Reference Wave Height Method", ["FFT", "ZUP"])

st.sidebar.subheader("🦾 Flap Mechanical Dimensions")
z_pit = st.sidebar.number_input("Flap Pit Depth Below Floor, z_pit (cm)", value=15.0, step=1.0)
lever_height = st.sidebar.number_input("Flap Hinge-to-Rod Lever Height (cm)", value=60.0, step=1.0)
cm_per_scale = st.sidebar.number_input("Horizontal Rod Travel per Scale (cm/scale)", value=2.0, step=0.1)

st.sidebar.subheader("🔌 Linear Probe Calibration (y = m·V + c)")
m1 = st.sidebar.number_input("Probe 1 Gradient m1 (cm/V)", value=-39.670, format="%.3f")
c1 = st.sidebar.number_input("Probe 1 Offset c1 (cm)", value=41.829, format="%.3f")
m2 = st.sidebar.number_input("Probe 2 Gradient m2 (cm/V)", value=-75.779, format="%.3f")
c2 = st.sidebar.number_input("Probe 2 Offset c2 (cm)", value=42.973, format="%.3f")

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Developed by:** {AUTHOR_NAME}\n\n"
    f"{AUTHOR_TITLE}\n\n"
    "Specializing in Physical Hydraulic Modeling, Wavemaker Calibration, and Python Automation."
)

# =========================================================================
# 3. MAIN INTERFACE
# =========================================================================
st.title("🎛️ Wave Flume Calibration & Wavemaker Setting Recommender")
st.markdown(
    "Validates laboratory wavemaker performance against **Biesel Pit-Flap Transfer Theory** and "
    "**2-Probe Wavelength Phase Matching (1L)**, featuring an interactive **Setting Recommender** for experimental planning."
)

LOCAL_FOLDER_2 = "raw_datalogger_input"
has_local_2 = os.path.exists(LOCAL_FOLDER_2) and os.path.isdir(LOCAL_FOLDER_2)

source_options_2 = ["Synthetic 60-Run Demo Dataset", "Upload CSV Files"]
if has_local_2:
    source_options_2.insert(0, f"Local Folder ({LOCAL_FOLDER_2})")

source_mode_2 = st.radio("Select Calibration Data Source:", source_options_2, horizontal=True)

uploaded_files = None
if source_mode_2 == "Upload CSV Files":
    uploaded_files = st.file_uploader(
        "Upload 2-Probe Calibration CSV Files (e.g., d25_T1.3_S5.csv)",
        type=["csv"],
        accept_multiple_files=True
    )

params = {
    "fs": fs, "duration": duration, "flume_height": flume_height,
    "ref_method": ref_method, "z_pit": z_pit, "lever_height": lever_height,
    "cm_per_scale": cm_per_scale, "m1": m1, "c1": c1, "m2": m2, "c2": c2
}

df_cal = pd.DataFrame()
if source_mode_2.startswith("Local Folder") and has_local_2:
    rows = []
    for fname in sorted(os.listdir(LOCAL_FOLDER_2)):
        if fname.lower().endswith(".csv"):
            with open(os.path.join(LOCAL_FOLDER_2, fname), "r", encoding="utf-8", errors="ignore") as f:
                res = process_uploaded_csv(f.read(), fname, params)
                if res:
                    rows.append(res)
    if rows:
        df_cal = pd.DataFrame(rows)
        st.success(f"Loaded {len(df_cal)} calibration files from local folder `{LOCAL_FOLDER_2}`.")
elif source_mode_2 == "Upload CSV Files" and uploaded_files:
    rows = []
    for f in uploaded_files:
        content = f.read().decode("utf-8", errors="ignore")
        res = process_uploaded_csv(content, f.name, params)
        if res:
            rows.append(res)
    if rows:
        df_cal = pd.DataFrame(rows)
        st.success(f"Processed {len(df_cal)} uploaded calibration CSV files.")
elif source_mode_2 == "Synthetic 60-Run Demo Dataset":
    df_cal = generate_synthetic_calibration_dataset(params)
    st.info(f"Running on synthetic 60-run laboratory calibration dataset ({len(df_cal)} combinations).")


if not df_cal.empty:
    df_cal = df_cal.sort_values(by=["Measured H Mean (cm)", "Water Depth d (cm)", "Target Period T (s)"]).reset_index(drop=True)

    # Key Summary Metrics
    r2_h = float(np.corrcoef(df_cal["Biesel Theory H (cm)"], df_cal["Measured H Mean (cm)"]).flat[1]) ** 2
    r2_l = float(np.corrcoef(df_cal["Theoretical L (cm)"], df_cal["Measured L 2-Probe (cm)"]).flat[1]) ** 2
    mean_eff = df_cal["Actual/Biesel Ratio (%)"].mean()
    mean_err_l = df_cal["Wavelength Error (%)"].mean()

    m1_col, m2_col, m3_col, m4_col = st.columns(4)
    m1_col.metric("Biesel Fit R² (Wave Height)", f"{r2_h:.3f}")
    m2_col.metric("Mean Wavemaker Efficiency", f"{mean_eff:.1f}%")
    m3_col.metric("Wavelength Fit R² (1L Probes)", f"{r2_l:.3f}")
    m4_col.metric("Mean Wavelength Error", f"{mean_err_l:.2f}%")

    tab_rec, tab_val, tab_db = st.tabs([
        "🎯 Wavemaker Setting Recommender",
        "📊 Biesel & Wavelength Validation Plots",
        "📋 Calibration Database & Export"
    ])

    # --- TAB 1: INTERACTIVE SETTING RECOMMENDER ---
    with tab_rec:
        st.subheader("Find Optimal Flume & Flap Settings for Target Wave Conditions")
        c_in1, c_in2, c_in3 = st.columns(3)
        with c_in1:
            target_H = st.number_input("Target Wave Height H (cm)", value=8.0, min_value=0.5, max_value=25.0, step=0.5)
        with c_in2:
            filter_T = st.checkbox("Specify Target Wave Period T (s)", value=True)
            target_T = st.number_input("Target Wave Period T (s)", value=1.3, min_value=0.5, max_value=3.0, step=0.1, disabled=not filter_T)
        with c_in3:
            only_safe = st.checkbox("Only Show 'Safe & Stable' Settings", value=True)

        df_search = df_cal[df_cal["Operational Status"] == "Safe & Stable"].copy() if only_safe else df_cal.copy()
        if df_search.empty:
            df_search = df_cal.copy()

        # Priority weight (* 10) on Period T so matching period is prioritized first
        if filter_T:
            df_search["Match Score"] = abs(df_search["Measured H Mean (cm)"] - target_H) + (abs(df_search["Target Period T (s)"] - target_T) * 10.0)
        else:
            df_search["Match Score"] = abs(df_search["Measured H Mean (cm)"] - target_H)

        top_5 = df_search.sort_values(by="Match Score").head(5).drop(columns=["Match Score"]).reset_index(drop=True)
        top_5.insert(0, "Rank", [f"Option #{i}" for i in range(1, len(top_5) + 1)])

        st.markdown("#### 🏆 Top 5 Recommended Wavemaker Settings")
        st.dataframe(top_5, use_container_width=True)

    # --- TAB 2: VALIDATION PLOTS ---
    with tab_val:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
        max_h = max(df_cal["Biesel Theory H (cm)"].max(), df_cal["Measured H Mean (cm)"].max()) * 1.1
        ax1.scatter(df_cal["Biesel Theory H (cm)"], df_cal["Measured H Mean (cm)"], color="#1f77b4", alpha=0.75, edgecolors="k",
                    label=f"Samples ({ref_method}) | R² = {r2_h:.3f} | Eff = {mean_eff:.1f}%")
        ax1.plot([0, max_h], [0, max_h], "r--", linewidth=1.5, label="Ideal 1:1 Line (100% Efficiency)")
        ax1.set_title(f"Wave Height Validation: Measured ({ref_method}) vs Biesel Theory", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Biesel Theoretical Wave Height (cm)")
        ax1.set_ylabel(f"Measured Wave Height {ref_method} (cm)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper left", fontsize=8.5)

        max_l = max(df_cal["Theoretical L (cm)"].max(), df_cal["Measured L 2-Probe (cm)"].max()) * 1.1
        ax2.scatter(df_cal["Theoretical L (cm)"], df_cal["Measured L 2-Probe (cm)"], color="#2ca02c", alpha=0.75, edgecolors="k",
                    label=f"2-Probe (1L) | R² = {r2_l:.3f} | Mean Error = {mean_err_l:.1f}%")
        ax2.plot([0, max_l], [0, max_l], "r--", linewidth=1.5, label="Ideal In-Phase Line (L_meas = L_theory)")
        ax2.set_title("Wavelength Validation (L) via 2 Probes Spaced at 1L", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Dispersion Theoretical Wavelength (cm)")
        ax2.set_ylabel("Measured 2-Probe Wavelength (cm)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper left", fontsize=8.5)

        plt.tight_layout()
        st.pyplot(fig)

    # --- TAB 3: FULL DATABASE & EXPORT ---
    with tab_db:
        st.dataframe(df_cal, use_container_width=True)
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            df_cal.to_excel(writer, sheet_name="Calibration_Database", index=False)
        st.download_button(
            "📊 Download Calibration Database (.xlsx)",
            data=excel_buf.getvalue(),
            file_name="Wave_Flume_Calibration_Database.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
