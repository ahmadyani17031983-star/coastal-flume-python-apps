import os
import streamlit as st
import re
import io
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================================
# PAGE CONFIGURATION & AUTHOR CREDENTIALS
# =========================================================================
st.set_page_config(
    page_title="Wave Flume 3-Probe Spectral & Breakwater Analyzer",
    page_icon="🌊",
    layout="wide"
)

AUTHOR_NAME = "Ahmad Yani, S.T."
AUTHOR_TITLE = (
    "Water Resources Engineer | Former Hydraulics & Coastal Engineering "
    "Lab Technician (Universitas Hasanuddin) | Engineering Python Developer"
)

# =========================================================================
# 1. PHYSICS, DISPERSION & SYNTHETIC DATA FUNCTIONS
# =========================================================================
def solve_wavenumber(f, d, g=981.0):
    """Solves linear dispersion relation for wavenumber k (1/cm) using Newton-Raphson."""
    if f <= 0 or d <= 0:
        return 0.0
    sigma = 2.0 * np.pi * f
    k = sigma**2 / g
    for _ in range(100):
        f_k = g * k * np.tanh(k * d) - sigma**2
        df_k = g * np.tanh(k * d) + g * k * d * (1.0 - np.tanh(k * d)**2)
        k_new = k - f_k / df_k
        if abs(k_new - k) < 1e-7:
            return k_new
        k = k_new
    return k

def compute_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

def generate_synthetic_batch(fs=100.0, dx=22.0, cal_m=None):
    """Generates 3-configuration synthetic laboratory wave gauge files (AD0810 CSV format)."""
    if cal_m is None:
        cal_m = {'Ch 1': -39.670, 'Ch 2': -75.779, 'Ch 3': -64.293}
    
    np.random.seed(42)
    g = 981.0
    duration = 32.0
    n_samples = int(fs * duration)
    t = np.arange(n_samples) / fs
    
    configs = [
        ("Random_1800", "Random", 1.80, 27.8, 0.30, 0.18),
        ("Upright_2000", "Upright", 2.00, 28.0, 0.42, 0.14),
        ("Flat_2200", "Flat", 2.20, 27.6, 0.36, 0.16),
    ]
    
    synthetic_files = []
    for folder_tag, arrangement, gamma_r, h_struct, base_kr, base_kt in configs:
        for d_val in [21.0, 25.0, 32.0]:
            for T_val in [1.1, 1.3, 1.5]:
                fname = f"{folder_tag}__d{int(d_val)}_T{T_val}_S7.csv"
                k = solve_wavenumber(1.0 / T_val, d_val, g)
                omega = 2.0 * np.pi / T_val
                
                a_i = 2.5 + 0.4 * (d_val - 21.0) / 11.0
                overtop_boost = 0.25 if d_val > h_struct else 0.0
                kr = np.clip(base_kr - 0.10 * overtop_boost + 0.04 * (T_val - 1.2), 0.10, 0.85)
                kt = np.clip(base_kt + overtop_boost + 0.03 * (T_val - 1.2), 0.05, 0.75)
                a_r, a_t = kr * a_i, kt * a_i
                
                eta1 = a_i * np.cos(omega * t) + a_r * np.cos(omega * t) + np.random.normal(0, 0.08, n_samples)
                eta2 = a_i * np.cos(omega * t - k * dx) + a_r * np.cos(omega * t + k * dx) + np.random.normal(0, 0.08, n_samples)
                eta3 = a_t * np.cos(omega * t - k * 100.0) + np.random.normal(0, 0.06, n_samples)
                
                v1 = 0.50 + eta1 / cal_m['Ch 1']
                v2 = 0.25 + eta2 / cal_m['Ch 2']
                v3 = 0.32 + eta3 / cal_m['Ch 3']
                
                header = "AD0810,Analog Datalogger,\nDate - Time,04/12/2026,11:30\n----------,,\nCh 1,Ch 2,Ch 3\nV,V,V\n"
                df_sim = pd.DataFrame({"Ch 1": np.round(v1, 4), "Ch 2": np.round(v2, 4), "Ch 3": np.round(v3, 4)})
                buf = io.StringIO()
                buf.write(header)
                df_sim.to_csv(buf, index=False, header=False)
                synthetic_files.append({"name": fname, "content": buf.getvalue()})
    return synthetic_files
def process_single_csv(file_content, file_name, params):
    """
    Processes a single 3-probe datalogger CSV using FFT and bin-by-bin Goda & Suzuki separation.
    Physical layout: Wave Maker -> Probe 1 (front) -> Probe 2 (near structure) -> Breakwater -> Probe 3.
    """
    fs = params['fs']
    g = 981.0
    rho_w = params['rho_w']
    dx = params['dx']
    cal_m = params['cal_m']
    
    match_file = re.search(r'[dD]_?(\d+(?:[.,]\d+)?)[_\s]+[tT]_?(\d+(?:[.,]\d+)?)[_\s]+[sS]_?(\d+(?:[.,]\d+)?)', file_name)
    if match_file:
        d_val = float(match_file.group(1).replace(',', '.'))
        T_val = float(match_file.group(2).replace(',', '.'))
        S_val = float(match_file.group(3).replace(',', '.'))
    else:
        d_val, T_val, S_val = params['default_d'], params['default_T'], params['default_S']
        
    h_map = {'Random': 27.8, 'Upright': 28.0, 'Flat': 27.6}
    if "__" in file_name:
        config_code = file_name.split("__")[0]
        match_cfg = re.search(r'^([a-zA-Z]+)_(\d+)$', config_code)
        if match_cfg:
            arrangement = match_cfg.group(1).capitalize()
            gamma_r = float(match_cfg.group(2)) / 1000.0
            h_active = h_map.get(arrangement, params['h_struct'])
        else:
            arrangement, gamma_r, h_active = params['arrangement'], params['gamma_r'], params['h_struct']
    else:
        arrangement, gamma_r, h_active = params['arrangement'], params['gamma_r'], params['h_struct']
        config_code = f"{arrangement}_{int(gamma_r * 1000)}"
        
    f_target = 1.0 / T_val
    k_target = solve_wavenumber(f_target, d_val, g)
    L_val = 2.0 * np.pi / k_target
    
    lines = file_content.splitlines()
    header_idx = next((idx for idx, line in enumerate(lines) if "Ch 1" in line), -1)
    if header_idx == -1:
        return None
        
    df_raw = pd.read_csv(io.StringIO(file_content), skiprows=header_idx, sep=None, engine='python')
    df_raw.columns = df_raw.columns.str.strip()
    if not ({'Ch 1', 'Ch 2', 'Ch 3'}.issubset(df_raw.columns)):
        return None
        
    v1_all = pd.to_numeric(df_raw['Ch 1'], errors='coerce').dropna().values
    v2_all = pd.to_numeric(df_raw['Ch 2'], errors='coerce').dropna().values
    v3_all = pd.to_numeric(df_raw['Ch 3'], errors='coerce').dropna().values
    
    N_total = min(len(v1_all), len(v2_all), len(v3_all))
    idx_start, idx_end = int(params['t_start'] * fs), int(params['t_end'] * fs)
    
    if N_total > idx_end and idx_end > idx_start:
        v1, v2, v3 = v1_all[idx_start:idx_end], v2_all[idx_start:idx_end], v3_all[idx_start:idx_end]
    else:
        v1, v2, v3 = v1_all[:N_total], v2_all[:N_total], v3_all[:N_total]
        
    N = len(v1)
    if N < 10:
        return None
        
    eta1 = (v1 - np.mean(v1)) * cal_m['Ch 1']
    eta2 = (v2 - np.mean(v2)) * cal_m['Ch 2']
    eta3 = (v3 - np.mean(v3)) * cal_m['Ch 3']
    
    win = np.hanning(N)
    kor_win = np.sqrt(8.0 / 3.0)
    
    fft1 = (np.fft.rfft(eta1 * win) / N) * kor_win
    fft2 = (np.fft.rfft(eta2 * win) / N) * kor_win
    fft3 = (np.fft.rfft(eta3 * win) / N) * kor_win
    freqs_pos = np.fft.rfftfreq(N, 1.0 / fs)
    
    idx_band = np.where((freqs_pos >= max(0.1, f_target - params['df_filter'])) & (freqs_pos <= f_target + params['df_filter']))[0]
    if len(idx_band) == 0:
        return None
        
    dx_L_ratio = dx / L_val
    status = "Valid"
    if dx_L_ratio < 0.05 or dx_L_ratio > 0.45:
        status = "Warning: Near Spatial Singularity (dx/L)"
        
    Ei, Er, E3 = 0.0, 0.0, 0.0
    for idx_f in idx_band:
        f_bin = freqs_pos[idx_f]
        k_bin = solve_wavenumber(f_bin, d_val, g)
        sin_kdx = np.sin(k_bin * dx)
        if abs(sin_kdx) < 0.11:
            sin_kdx = np.sign(sin_kdx) * 0.11 if sin_kdx != 0 else 0.11
            
        denom = 2j * sin_kdx
        X1_f, X2_f, X3_f = fft1[idx_f], fft2[idx_f], fft3[idx_f]
        
        C_inc = (X1_f * np.exp(1j * k_bin * dx) - X2_f) / denom
        C_ref = (X2_f - X1_f * np.exp(-1j * k_bin * dx)) / denom
        
        Ei += 2.0 * (np.abs(C_inc)**2)
        Er += 2.0 * (np.abs(C_ref)**2)
        E3 += 2.0 * (np.abs(X3_f)**2)
        
    H_i, H_r, H_t = np.sqrt(8.0 * Ei), np.sqrt(8.0 * Er), np.sqrt(8.0 * E3)
    H_rms_12 = np.sqrt(0.5 * (np.var(eta1) + np.var(eta2))) * np.sqrt(8.0)
    if H_i < 0.2:
        H_i, H_r = H_rms_12, 0.0
        status = "Time-Domain RMS Fallback"
    if H_t > H_i:
        status = "Check Calibration / Overtopping (Ht > Hi)"
        
    Kr = min(1.0, H_r / H_i) if H_i > 0 else 0.0
    Kt = min(1.0, H_t / H_i) if H_i > 0 else 0.0
    E_diss = max(0.0, rho_w * g * (Ei - Er - E3))
    Ed_ratio = max(0.0, min(1.0, 1.0 - (Kr**2) - (Kt**2)))
    
    dh_ratio = d_val / h_active
    if dh_ratio < 0.99:
        regime = "Emerged (d < h)"
    elif dh_ratio <= 1.01:
        regime = "Crest Level (d ≈ h)"
    else:
        regime = "Submerged / Overtopping (d > h)"
        
    W_gram = gamma_r * params['vol_model']
    delta = (gamma_r / rho_w) - 1.0
    Dn_model = params['vol_model'] ** (1.0 / 3.0)
    Ns_val = H_i / (delta * Dn_model) if delta > 0 else 0.0
    KD_val = (gamma_r * (H_i ** 3)) / (W_gram * (delta ** 3) * params['cot_theta']) if (delta > 0 and W_gram > 0) else 0.0
    
    return {
        "Config Code": config_code, "Armour Placement": arrangement,
        "Unit Density γr (g/cm³)": gamma_r, "Structure Height h (cm)": h_active,
        "Hydraulic Regime": regime, "File Name": file_name.split("__")[-1],
        "Validation Status": status, "Water Depth d (cm)": d_val,
        "Wave Period T (s)": T_val, "Stroke Scale S (cm)": S_val,
        "Wavelength L (cm)": round(L_val, 2), "dx/L": round(dx_L_ratio, 3),
        "Hi Incident (cm)": round(H_i, 2), "Hr Reflected (cm)": round(H_r, 2),
        "Ht Transmitted (cm)": round(H_t, 2), "Reflection Coeff Kr": round(Kr, 3),
        "Transmission Coeff Kt": round(Kt, 3), "Dissipated Energy Ed (erg/cm²)": round(E_diss, 2),
        "Energy Dissipation Ratio (Ed_ratio)": round(Ed_ratio, 3),
        "Unit Volume V (cm³)": params['vol_model'], "Unit Mass W (g)": round(W_gram, 2),
        "Stability Number Ns": round(Ns_val, 3), "Calculated KD (Operational)": round(KD_val, 3),
        "Hi/L": round(H_i / L_val, 5), "d/L": round(d_val / L_val, 5), "d/h": round(dh_ratio, 4)
    }
# =========================================================================
# 2. SIDEBAR PARAMETERS
# =========================================================================
st.sidebar.header("⚙️ Flume & Sensor Calibration")
fs = st.sidebar.number_input("Sampling Frequency, fs (Hz)", value=100.0, min_value=1.0, step=10.0)
dx = st.sidebar.number_input("Probe 1–2 Spacing, Δx (cm)", value=22.0, min_value=1.0, step=1.0)

st.sidebar.subheader("🔌 Static Calibration Gradients (cm/V)")
cal_ch1 = st.sidebar.number_input("Ch 1 Gradient (cm/V)", value=-39.670, step=0.1, format="%.3f")
cal_ch2 = st.sidebar.number_input("Ch 2 Gradient (cm/V)", value=-75.779, step=0.1, format="%.3f")
cal_ch3 = st.sidebar.number_input("Ch 3 Gradient (cm/V)", value=-64.293, step=0.1, format="%.3f")

st.sidebar.subheader("🧱 Breakwater Armour Properties")
arrangement_default = st.sidebar.selectbox("Armour Placement", ["Random", "Upright", "Flat"])
gamma_r_default = st.sidebar.number_input("Armour Specific Gravity, γr (g/cm³)", value=2.00, min_value=1.1, step=0.05)
h_struct_default = st.sidebar.number_input("Structure Height, h (cm)", value=27.8, min_value=5.0, step=0.2)
vol_model = st.sidebar.number_input("Armour Unit Volume, V (cm³)", value=180.0, min_value=1.0, step=10.0)
cot_theta = st.sidebar.number_input("Slope Cotangent (cot θ)", value=2.0, min_value=0.5, step=0.5)
rho_w = st.sidebar.number_input("Water Density, ρw (g/cm³)", value=1.00, min_value=0.9, step=0.01)

st.sidebar.subheader("⏱️ FFT Window & Filter")
t_start = st.sidebar.number_input("Steady Window Start (s)", value=8.0, min_value=0.0, step=1.0)
t_end = st.sidebar.number_input("Steady Window End (s)", value=28.0, min_value=5.0, step=1.0)
df_filter = st.sidebar.number_input("Bandpass Half-Width Δf (Hz)", value=0.15, min_value=0.02, step=0.05)

st.sidebar.subheader("📌 Fallback Parameters (if not in filename)")
default_d = st.sidebar.number_input("Default Water Depth d (cm)", value=21.0, step=1.0)
default_T = st.sidebar.number_input("Default Wave Period T (s)", value=1.1, step=0.1)
default_S = st.sidebar.number_input("Default Stroke S (cm)", value=7.0, step=1.0)

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Developed by:** {AUTHOR_NAME}\n\n"
    f"{AUTHOR_TITLE}\n\n"
    "Available for custom hydraulic/coastal engineering software & laboratory data automation."
)

# =========================================================================
# 3. MAIN INTERFACE
# =========================================================================
st.title("🌊 Wave Flume 3-Probe Spectral & Breakwater Stability Analyzer")
st.markdown(
    "Automated batch processing for 3-probe laboratory wave gauge logs (*Analog Datalogger AD0810* CSV format) "
    "using **Bin-by-Bin FFT Spectral Separation (Goda & Suzuki, 1976)**, **Wave Transmission ($K_t$)**, "
    "**Energy Dissipation ($E_d$)**, and **Hudson Armour Stability ($K_D$)**."
)

LOCAL_FOLDER_1 = "raw_datalogger_input"
has_local_1 = os.path.exists(LOCAL_FOLDER_1) and os.path.isdir(LOCAL_FOLDER_1)

source_options = ["Synthetic 27-Run Demo Dataset", "Upload CSV Files"]
if has_local_1:
    source_options.insert(0, f"Local Folder ({LOCAL_FOLDER_1})")

source_mode = st.radio("Select Data Source:", source_options, horizontal=True)

uploaded_files = None
if source_mode == "Upload CSV Files":
    uploaded_files = st.file_uploader(
        "Upload One or Multiple Datalogger CSV Files (e.g., d21_T1.1_S7.csv)",
        type=["csv"],
        accept_multiple_files=True
    )

params = {
    "fs": fs, "dx": dx, "rho_w": rho_w,
    "cal_m": {"Ch 1": cal_ch1, "Ch 2": cal_ch2, "Ch 3": cal_ch3},
    "arrangement": arrangement_default, "gamma_r": gamma_r_default,
    "h_struct": h_struct_default, "vol_model": vol_model, "cot_theta": cot_theta,
    "t_start": t_start, "t_end": t_end, "df_filter": df_filter,
    "default_d": default_d, "default_T": default_T, "default_S": default_S
}

records = []
if source_mode.startswith("Local Folder") and has_local_1:
    # Membaca seluruh subfolder konfigurasi (misal: Acak_1800, Berdiri_2000, dll.)
    for root, _, files in os.walk(LOCAL_FOLDER_1):
        folder_name = os.path.basename(root)
        for fname in sorted(files):
            if fname.lower().endswith(".csv"):
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                # Sisipkan nama subfolder agar susunan & berat jenis otomatis terdeteksi
                tagged_name = f"{folder_name}__{fname}" if folder_name != LOCAL_FOLDER_1 else fname
                res = process_single_csv(content, tagged_name, params)
                if res:
                    records.append(res)
    st.success(f"Loaded {len(records)} runs directly from local folder `{LOCAL_FOLDER_1}`.")
elif source_mode == "Upload CSV Files" and uploaded_files:
    for f in uploaded_files:
        content = f.read().decode("utf-8", errors="ignore")
        res = process_single_csv(content, f.name, params)
        if res:
            records.append(res)
    st.success(f"Successfully processed {len(records)} uploaded CSV files.")
elif source_mode == "Synthetic 27-Run Demo Dataset":
    demo_files = generate_synthetic_batch(fs=fs, dx=dx, cal_m=params["cal_m"])
    for item in demo_files:
        res = process_single_csv(item["content"], item["name"], params)
        if res:
            records.append(res)
    st.info(f"Running on synthetic 3-configuration laboratory dataset ({len(records)} simulated runs).")


if records:
    df_final = pd.DataFrame(records).sort_values(by=[
        "Armour Placement", "Unit Density γr (g/cm³)",
        "Water Depth d (cm)", "Wave Period T (s)", "Stroke Scale S (cm)"
    ]).reset_index(drop=True)
    df_final.insert(0, "No", range(1, len(df_final) + 1))

    kd_summary_rows = []
    for (cfg_code, arr, g_val, h_val), df_grp in df_final.groupby(
        ["Config Code", "Armour Placement", "Unit Density γr (g/cm³)", "Structure Height h (cm)"]
    ):
        df_em = df_grp[df_grp["Water Depth d (cm)"] <= h_val]
        if len(df_em) > 0:
            r_em = df_em.loc[df_em["Hi Incident (cm)"].idxmax()]
            hi_em, ns_em, kd_em, fn_em = r_em["Hi Incident (cm)"], r_em["Stability Number Ns"], r_em["Calculated KD (Operational)"], r_em["File Name"]
        else:
            hi_em, ns_em, kd_em, fn_em = np.nan, np.nan, np.nan, "-"
        kd_summary_rows.append({
            "Config Code": cfg_code, "Armour Placement": arr,
            "Unit Density γr (g/cm³)": g_val, "Structure Height h (cm)": h_val,
            "Max Hi Emerged (d<=h) (cm)": hi_em, "Max Ns Emerged": ns_em,
            "KD_min Emerged (Hudson)": kd_em, "Critical Emerged Run": fn_em,
            "Mean Kr": round(df_grp["Reflection Coeff Kr"].mean(), 3),
            "Mean Kt": round(df_grp["Transmission Coeff Kt"].mean(), 3),
            "Mean Ed_ratio": round(df_grp["Energy Dissipation Ratio (Ed_ratio)"].mean(), 3)
        })
    df_kd_summary = pd.DataFrame(kd_summary_rows)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Runs Analyzed", f"{len(df_final)}")
    m2.metric("Mean Incident Hi", f"{df_final['Hi Incident (cm)'].mean():.2f} cm")
    m3.metric("Mean Reflection Kr", f"{df_final['Reflection Coeff Kr'].mean():.3f}")
    m4.metric("Mean Transmission Kt", f"{df_final['Transmission Coeff Kt'].mean():.3f}")
    m5.metric("Mean Dissipation Ed", f"{df_final['Energy Dissipation Ratio (Ed_ratio)'].mean()*100:.1f}%")
    tab_tbl, tab_quad, tab_lin, tab_stab, tab_exp = st.tabs([
        "📋 Processed Tables & KD_min",
        "📈 Quadratic Regression (Kr & Kt)",
        "📏 Linear Regression (Kr & Kt)",
        "🧱 Stability & Energy Dissipation",
        "📥 Export Excel & Charts (ZIP)"
    ])

    with tab_tbl:
        st.subheader("Minimum Stability Coefficient Summary (Non-Overtopping d ≤ h)")
        st.dataframe(df_kd_summary, use_container_width=True)
        st.subheader("Complete Processed Dataset")
        st.dataframe(df_final, use_container_width=True)

    plot_configs = [
        {"x": "Hi/L", "y": "Reflection Coeff Kr", "fname": "01_HiL_vs_Kr.png", "title": "Wave Steepness (Hi/L) vs Reflection Coefficient (Kr)", "xlabel": "Wave Steepness (Hi/L)", "ylabel": "Reflection Coefficient (Kr)"},
        {"x": "Hi/L", "y": "Transmission Coeff Kt", "fname": "02_HiL_vs_Kt.png", "title": "Wave Steepness (Hi/L) vs Transmission Coefficient (Kt)", "xlabel": "Wave Steepness (Hi/L)", "ylabel": "Transmission Coefficient (Kt)"},
        {"x": "d/L", "y": "Reflection Coeff Kr", "fname": "03_dL_vs_Kr.png", "title": "Relative Depth (d/L) vs Reflection Coefficient (Kr)", "xlabel": "Relative Depth (d/L)", "ylabel": "Reflection Coefficient (Kr)"},
        {"x": "d/L", "y": "Transmission Coeff Kt", "fname": "04_dL_vs_Kt.png", "title": "Relative Depth (d/L) vs Transmission Coefficient (Kt)", "xlabel": "Relative Depth (d/L)", "ylabel": "Transmission Coefficient (Kt)"},
        {"x": "d/h", "y": "Reflection Coeff Kr", "fname": "05_dh_vs_Kr.png", "title": "Relative Submergence (d/h) vs Reflection Coefficient (Kr)", "xlabel": "Relative Submergence (d/h)", "ylabel": "Reflection Coefficient (Kr)"},
        {"x": "d/h", "y": "Transmission Coeff Kt", "fname": "06_dh_vs_Kt.png", "title": "Relative Submergence (d/h) vs Transmission Coefficient (Kt)", "xlabel": "Relative Submergence (d/h)", "ylabel": "Transmission Coefficient (Kt)"}
    ]
    palette = {"Random": "#1f77b4", "Upright": "#2ca02c", "Flat": "#ff7f0e"}
    generated_figures = {}

    with tab_quad:
        cols_q = st.columns(2)
        for idx, cfg in enumerate(plot_configs):
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for arr, df_sub in df_final.groupby("Armour Placement"):
                X, Y = df_sub[cfg["x"]].values, df_sub[cfg["y"]].values
                c = palette.get(arr, "purple")
                if len(X) > 2:
                    coeffs = np.polyfit(X, Y, 2)
                    poly = np.poly1d(coeffs)
                    r2 = compute_r2(Y, poly(X))
                    eq = f"y={coeffs[0]:.2f}x²{coeffs[1]:+.2f}x{coeffs[2]:+.2f} (R²={r2:.2f})"
                    ax.scatter(X, Y, color=c, alpha=0.75, edgecolors="k", s=40, label=f"{arr}: {eq}")
                    x_s = np.linspace(X.min(), X.max(), 100)
                    ax.plot(x_s, poly(x_s), color=c, linestyle="--", linewidth=1.6)
                else:
                    ax.scatter(X, Y, color=c, alpha=0.75, edgecolors="k", s=40, label=arr)
            if cfg["x"] == "d/h":
                ax.axvline(1.0, color="red", linestyle=":", linewidth=1.4, label="Overtopping Limit (d/h=1)")
            ax.set_title(f"{cfg['title']} [Quadratic]", fontsize=10, fontweight="bold")
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(cfg["ylabel"])
            ax.set_ylim(0, 1.05)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(fontsize=7.5)
            plt.tight_layout()
            generated_figures[f"Quadratic_{cfg['fname']}"] = fig
            with cols_q[idx % 2]:
                st.pyplot(fig)

    with tab_lin:
        cols_l = st.columns(2)
        for idx, cfg in enumerate(plot_configs):
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for arr, df_sub in df_final.groupby("Armour Placement"):
                X, Y = df_sub[cfg["x"]].values, df_sub[cfg["y"]].values
                c = palette.get(arr, "purple")
                if len(X) > 1:
                    coeffs = np.polyfit(X, Y, 1)
                    poly = np.poly1d(coeffs)
                    r2 = compute_r2(Y, poly(X))
                    eq = f"y={coeffs[0]:.2f}x{coeffs[1]:+.2f} (R²={r2:.2f})"
                    ax.scatter(X, Y, color=c, alpha=0.75, edgecolors="k", s=40, label=f"{arr}: {eq}")
                    x_s = np.linspace(X.min(), X.max(), 100)
                    ax.plot(x_s, poly(x_s), color=c, linestyle="-", linewidth=1.6)
                else:
                    ax.scatter(X, Y, color=c, alpha=0.75, edgecolors="k", s=40, label=arr)
            if cfg["x"] == "d/h":
                ax.axvline(1.0, color="red", linestyle=":", linewidth=1.4, label="Overtopping Limit (d/h=1)")
            ax.set_title(f"{cfg['title']} [Linear]", fontsize=10, fontweight="bold")
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(cfg["ylabel"])
            ax.set_ylim(0, 1.05)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(fontsize=7.5)
            plt.tight_layout()
            generated_figures[f"Linear_{cfg['fname']}"] = fig
            with cols_l[idx % 2]:
                st.pyplot(fig)

    with tab_stab:
        c_st1, c_st2 = st.columns(2)
        with c_st1:
            fig_bar, ax_bar = plt.subplots(figsize=(7, 4.8))
            ax_bar.bar(df_kd_summary["Config Code"], df_kd_summary["KD_min Emerged (Hudson)"], color="#2b5c8f", edgecolor="k")
            ax_bar.set_title("Lower-Bound Hudson Stability Coefficient (KD_min, d ≤ h)", fontsize=10, fontweight="bold")
            ax_bar.set_ylabel("Minimum Stability Coefficient KD_min")
            ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6)
            plt.xticks(rotation=15)
            plt.tight_layout()
            generated_figures["07_KD_Minimum_Comparison.png"] = fig_bar
            st.pyplot(fig_bar)

        with c_st2:
            fig_ns, ax_ns = plt.subplots(figsize=(7, 4.8))
            for arr, df_sub in df_final.groupby("Armour Placement"):
                X_ns, Y_ed = df_sub["Stability Number Ns"].values, df_sub["Energy Dissipation Ratio (Ed_ratio)"].values
                c = palette.get(arr, "purple")
                if len(X_ns) > 1:
                    coeffs = np.polyfit(X_ns, Y_ed, 1)
                    poly = np.poly1d(coeffs)
                    r2 = compute_r2(Y_ed, poly(X_ns))
                    ax_ns.scatter(X_ns, Y_ed, color=c, alpha=0.75, edgecolors="k", label=f"{arr}: y={coeffs[0]:.2f}x{coeffs[1]:+.2f} (R²={r2:.2f})")
                    x_s = np.linspace(X_ns.min(), X_ns.max(), 100)
                    ax_ns.plot(x_s, poly(x_s), color=c, linestyle="--")
            ax_ns.set_title("Stability Number (Ns) vs Energy Dissipation Ratio (Ed_ratio)", fontsize=10, fontweight="bold")
            ax_ns.set_xlabel("Stability Number Ns = Hi / (Δ Dn)")
            ax_ns.set_ylabel("Energy Dissipation Ratio (Ed_ratio)")
            ax_ns.set_ylim(0, 1.05)
            ax_ns.grid(True, linestyle=":", alpha=0.6)
            ax_ns.legend(fontsize=8)
            plt.tight_layout()
            generated_figures["08_Ns_vs_Energy_Dissipation.png"] = fig_ns
            st.pyplot(fig_ns)

    with tab_exp:
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            df_kd_summary.to_excel(writer, sheet_name="KD_Minimum_Summary", index=False)
            df_final.to_excel(writer, sheet_name="All_Combined_Data", index=False)
            for cfg_code, df_grp in df_final.groupby("Config Code"):
                df_grp.to_excel(writer, sheet_name=str(cfg_code)[:31], index=False)

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("Wave_Flume_Breakwater_Report.xlsx", excel_buf.getvalue())
            for fname, fig in generated_figures.items():
                img_b = io.BytesIO()
                fig.savefig(img_b, format="png", dpi=300)
                zf.writestr(f"Charts/{fname}", img_b.getvalue())

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                "📊 Download Excel Workbook (.xlsx)",
                data=excel_buf.getvalue(),
                file_name="Wave_Flume_Breakwater_Report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        with col_d2:
            st.download_button(
                "📦 Download All Charts + Excel (.zip)",
                data=zip_buf.getvalue(),
                file_name="Wave_Flume_Complete_Package.zip",
                mime="application/zip"
            )
