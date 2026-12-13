import os
import math
import importlib.util
import streamlit as st

st.set_page_config(page_title="ANQANI-OIL Engine", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..")) if os.path.basename(BASE_DIR) == "app-demo" else BASE_DIR

@st.cache_resource
def fetch_symbol(symbol_name):
    for folder, _, items in os.walk(ROOT_DIR):
        if any(skip in folder for skip in (".git", "__pycache__", "app-demo")):
            continue
        for fname in items:
            if fname.endswith(".py"):
                full_path = os.path.join(folder, fname)
                try:
                    with open(full_path, "r", encoding="utf-8") as src:
                        text = src.read()
                    if f"class {symbol_name}" in text or f"def {symbol_name}" in text:
                        mod_id = os.path.splitext(fname)[0]
                        spec = importlib.util.spec_from_file_location(mod_id, full_path)
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        return getattr(mod, symbol_name)
                except Exception:
                    continue
    return None


# Load Core & Geoscience Symbols
LadderReg = fetch_symbol("DiscreteLadderRegressor")
AzimuthReg = fetch_symbol("AzimuthLadderRegressor")
FactorialClf = fetch_symbol("FactorialRadialClassifier")
LogLearner = fetch_symbol("DiscreteLogarithmLearner")
AntilogLearner = fetch_symbol("DiscreteAntilogLearner")
PhiPerceptron = fetch_symbol("PhiHarmonicPerceptron")
TaylorSolver = fetch_symbol("GrindingTaylorSolver")
AeqdMapper = fetch_symbol("AzimuthalEquidistantMapper")
PaleoAeqd = fetch_symbol("PaleoWellboreAEQD")

# Load Econ, Geometry & Wave ML Symbols
TradeReg = fetch_symbol("TradeExponentRegressor")
RootReg = fetch_symbol("RationalRootBracketingRegressor")
ChainLearner = fetch_symbol("CrossRootChainLearner")
SplitLearner = fetch_symbol("SplitLadderAntilogLearner")
EulerLadder = fetch_symbol("EulerGeometricScalingLadder")
PythPhiReg = fetch_symbol("PythagoreanPhiRegressor")
KeplerClf = fetch_symbol("KeplerTriangleClassifier")
PopForecaster = fetch_symbol("FibonacciPopulationForecaster")
BinetEstimator = fetch_symbol("BinetLogVolumeEstimator")
AcousticLearner = fetch_symbol("PhiAcousticWaveLearner")
RfPowerReg = fetch_symbol("DcAcRfPowerRegressor")
DriveReg = fetch_symbol("DrivetrainDynamicsRegressor")
FibLogReg = fetch_symbol("FibLogPythagoreanRegressor")

st.title("ANQANI-OIL")
st.caption("Geoscience, Directional Drilling & Discrete Computational Suite")

section = st.sidebar.radio(
    "Select Domain Module",
    [
        "1. Core Discrete Math (Tabs 1–6)",
        "2. Geoscience & Drilling",
        "3. Econ, Finance & Banking",
        "4. Pythagoras–φ–Kepler Geometry",
        "5. φ-Waves & Drivetrains",
    ],
)
@st.cache_resource
def train_wave_models(_ac_cls, _rf_cls, _dr_cls, _fl_cls):
    import inspect
    def init_safe(cls, rate, steps, **extra):
        sig = inspect.signature(cls.__init__).parameters
        kw = {k: v for k, v in extra.items() if k in sig}
        if "learning_rate" in sig: kw["learning_rate"] = rate
        elif "lr" in sig: kw["lr"] = rate
        if "epochs" in sig: kw["epochs"] = steps
        return cls(**kw)
    t_data = [i * 0.25 for i in range(25)]
    y_wave = [2.4 + 3.5 * math.cos(t) + 1.2 * math.cos(1.6180339887 * t) for t in t_data]
    m_ac = init_safe(_ac_cls, 0.01, 1200).fit(t_data, y_wave) if _ac_cls else None
    x_power = [(12.0, 950.0), (12.0, 1000.0), (12.0, 1050.0), (24.0, 980.0), (24.0, 1000.0), (24.0, 1020.0)]
    y_power = [18.5, 48.0, 19.2, 75.0, 192.0, 78.0]
    m_rf = init_safe(_rf_cls, 0.005, 1200).fit(x_power, y_power) if _rf_cls else None
    x_drive = [(1500, 1), (2500, 2), (3000, 3), (3500, 4), (4000, 5), (4500, 5)]
    y_drive = [85.0, 130.0, 165.0, 195.0, 225.0, 255.0]
    m_dr = init_safe(_dr_cls, 0.01, 1200).fit(x_drive, y_drive) if _dr_cls else None
    x_fib = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    y_fib = [5.1, 8.9, 13.5, 19.2, 26.8]
    m_fl = init_safe(_fl_cls, 0.005, 1200).fit(x_fib, y_fib) if _fl_cls else None
    return (m_ac, t_data, y_wave), (m_rf, x_power, y_power), (m_dr, x_drive, y_drive), (m_fl, x_fib, y_fib)
# ==============================================================================
# SECTION 1: CORE DISCRETE MATH (TABS 1–6)
# ==============================================================================
if section == "1. Core Discrete Math (Tabs 1–6)":
    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Ladder",
        "Azimuth",
        "Factorial",
        "Logarithm",
        "Antilog",
        "φ-Perceptron",
    ])

    with t1:
        st.subheader("Discrete Ladder Model")
        lvl = st.slider("Ladder Depth (n)", 2, 5, 3, key="s1_lvl")
        val_x = st.number_input("Query Value (x):", value=6.0, step=0.5, key="s1_x")
        if LadderReg:
            reg = LadderReg(max_level=lvl)
            reg.fit([1, 2, 3, 4, 5, 7, 8], [3, 14, 45, 112, 235, 735, 1152])
            st.metric("Predicted Value", f"{reg.predict([val_x])[0]:.4f}")

    with t2:
        st.subheader("Circular Azimuth Model")
        st_depth = st.number_input("Station Depth:", value=6.0, step=0.5, key="s1_depth")
        if AzimuthReg:
            az_reg = AzimuthReg(max_level=3)
            az_reg.fit([1, 2, 3, 4, 5, 7, 8], [346.0, 351.0, 356.0, 1.0, 6.0, 16.0, 21.0])
            st.metric("Bearing Angle", f"{az_reg.predict_azimuth([st_depth])[0]:.2f} °")

    with t3:
        st.subheader("Factorial Radial Classifier")
        dim_k = st.slider("Container Order (n!)", 3, 12, 8, key="s1_dim")
        q_pt = st.number_input("Sample Point:", value=2.02, step=0.1, key="s1_cls")
        if FactorialClf:
            f_clf = FactorialClf(max_dimension=dim_k)
            f_clf.fit(
                [1.1, 1.5, 1.9, 6.8, 7.2, 7.7],
                ["Low_State", "Low_State", "Low_State", "High_State", "High_State", "High_State"],
            )
            st.metric("Assigned State", f"{f_clf.predict([q_pt])[0]}")

    with t4:
        st.subheader("Discrete Log Layer Solver")
        b_log = st.number_input("Base:", min_value=2.0, value=10.0, step=1.0, key="s1_b_log")
        y_val = st.number_input("Power Output (Y):", min_value=0.1, value=41.5, step=1.0, key="s1_y_log")
        if LogLearner:
            out_log = LogLearner(base=b_log, decimal_precision=8).extract_discrete_log_layers(y_val)
            c1, c2 = st.columns(2)
            c1.metric("Solved Exponent", f"{out_log['learned_exponent_n']:.6f}")
            c2.metric("Layer Ratio (Y/x)", f"{out_log['differential_x_n_minus_1']:.4f}")

    with t5:
        st.subheader("Discrete Antilog Solver")
        b_anti = st.number_input("Base:", min_value=2.0, value=10.0, step=1.0, key="s1_b_anti")
        n_exp = st.number_input("Exponent:", value=1.618048, step=0.1, format="%.6f", key="s1_n_anti")
        if AntilogLearner:
            out_anti = AntilogLearner(base=b_anti).sum_of_squares_antilog(n_exp)
            c1, c2 = st.columns(2)
            c1.metric("Reconstructed Value", f"{out_anti['antilog_result_Y']:.4f}")
            c2.metric("Upper Bound", f"{out_anti['upper_boundary_x_n_minus_1']:.2f}")

    with t6:
        st.subheader("Golden Ratio Perceptron")
        f_in = st.number_input("Frequency Input:", value=1.618, step=0.05, key="s1_freq")
        a_in = st.number_input("Amplitude Input:", value=2.016, step=0.05, key="s1_amp")
        if PhiPerceptron:
            p_net = PhiPerceptron(learning_rate=0.08, epochs=200)
            p_net.fit([[0.5, 1.118], [0.6, 1.250], [1.618, 2.016], [2.0, 2.618]], [0, 0, 1, 1])
            c1, c2 = st.columns(2)
            c1.metric("Predicted Class", f"Class {p_net.predict([[f_in, a_in]])[0]}")
            c2.metric("Activation Score", f"{p_net.predict_proba([[f_in, a_in]])[0]:.4f}")


# ==============================================================================
# SECTION 2: GEOSCIENCE & DRILLING
# ==============================================================================
elif section == "2. Geoscience & Drilling":
    g1, g2 = st.tabs(["Taylor Trajectory", "Paleo vs Reservoir AEQD"])

    with g1:
        st.subheader("Decelerating Drill-Bit Path")
        left, right = st.columns(2)
        with left:
            e0 = st.number_input("Rig Easting (m)", value=0.0, step=50.0, key="g_e0")
            n0 = st.number_input("Rig Northing (m)", value=0.0, step=50.0, key="g_n0")
            e1 = st.number_input("Pocket Easting (m)", value=600.0, step=50.0, key="g_e1")
            n1 = st.number_input("Pocket Northing (m)", value=800.0, step=50.0, key="g_n1")
        with right:
            spd0 = st.slider("Start Speed (m/hr)", 20.0, 300.0, 160.0, 10.0, key="g_v0")
            brk0 = st.slider("Braking Rate (m/hr²)", 0.0, 40.0, 12.0, 1.0, key="g_a0")
            jrk0 = st.slider("Touchdown Jerk (m/hr³)", 0.0, 2.0, 0.2, 0.05, key="g_j0")
            dur = st.slider("Duration (hrs)", 2.0, 24.0, 10.0, 1.0, key="g_dur")
            stg = st.slider("Stages", 3, 12, 5, key="g_stg")

        if TaylorSolver:
            sim = TaylorSolver(e0, n0, e1, n1)
            runs = sim.simulate_approach(
                initial_speed_v0=spd0, braking_a0=brk0, jerk_j0=jrk0, total_time=dur, steps=stg
            )
            k1, k2, k3 = st.columns(3)
            k1.metric("Bearing", f"{sim.azimuth_deg:.2f} °")
            k2.metric("Planar Span", f"{sim.D0:.2f} m")
            k3.metric("Remaining Gap", f"{runs[-1]['remaining_distance'] if runs else 0.0:.2f} m")
            if runs:
                st.dataframe(runs, use_container_width=True)
                series = {
                    f"S{r['stage']} ({r['cumulative_time_t']:.1f}h)": {
                        "Speed": r["grinding_speed"],
                        "Gap": r["remaining_distance"],
                    }
                    for r in runs
                }
                st.line_chart(series)

    with g2:
        st.subheader("Source Age vs Reservoir Bearing")
        ca, cb, cc = st.columns(3)
        with ca:
            w_lat = st.number_input("Rig Lat (°)", value=10.2800, format="%.4f", key="p_wlat")
            w_lon = st.number_input("Rig Lon (°)", value=-61.4600, format="%.4f", key="p_wlon")
        with cb:
            ma_age = st.number_input("Source Age (Ma)", 1.0, 500.0, 88.0, 1.0, key="p_age")
            s_lat = st.number_input("Source Lat (°)", value=10.2200, format="%.4f", key="p_slat")
            s_lon = st.number_input("Source Lon (°)", value=-61.5100, format="%.4f", key="p_slon")
        with cc:
            z_m = st.number_input("Pay Depth (m)", 100.0, 10000.0, 2850.0, 50.0, key="p_zm")
            r_lat = st.number_input("Target Lat (°)", value=10.3350, format="%.4f", key="p_rlat")
            r_lon = st.number_input("Target Lon (°)", value=-61.4150, format="%.4f", key="p_rlon")

        if PaleoAeqd:
            res = PaleoAeqd(w_lat, w_lon).compare_paleo_vs_reservoir(s_lat, s_lon, ma_age, r_lat, r_lon, z_m)
            src_d, tgt_d = res["paleo_source"], res["modern_reservoir"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Target Bearing", f"{tgt_d['azimuth_deg']:.2f} °", f"{tgt_d['distance_m']:.0f} m")
            m2.metric("Source Bearing", f"{src_d['azimuth_deg']:.2f} °", f"{res['geological_age_ma']:.0f} Ma")
            m3.metric("Migration Shift", f"{res['migration_azimuth_deg']:.2f} °", f"{res['migration_distance_m']:.0f} m")
            m4.metric("Angle Delta", f"{res['angular_offset_deg']:.2f} °", f"{res['migration_rate_m_per_ma']:.1f} m/Ma")

            try:
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=(6, 6))
                ax = fig.add_subplot(111, projection="polar")
                ax.set_theta_zero_location("N")
                ax.set_theta_direction(-1)
                ax.scatter([0], [0], color="black", s=80, label="Rig")
                p_rad, r_rad = math.radians(src_d["azimuth_deg"]), math.radians(tgt_d["azimuth_deg"])
                ax.scatter([p_rad], [src_d["distance_m"]], color="#d97706", s=100, marker="s", label="Source")
                ax.scatter([r_rad], [tgt_d["distance_m"]], color="#059669", s=120, marker="*", label="Target")
                ax.plot([0, r_rad], [0, tgt_d["distance_m"]], color="#059669", lw=2)
                ax.plot([p_rad, r_rad], [src_d["distance_m"], tgt_d["distance_m"]], ls=":", color="#2563eb")
                ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
                st.pyplot(fig)
            except ImportError:
                st.info("Install matplotlib to display the compass chart.")

# ==============================================================================
# SECTION 3: ECON, FINANCE & BANKING
# ==============================================================================
elif section == "3. Econ, Finance & Banking":
    e1, e2, e3, e4 = st.tabs([
        "Trade Exponent (P.12)",
        "Rational Root (P.13)",
        "Cross-Root Chain (P.15)",
        "Split-Ladder & Euler (P.17)",
    ])

    with e1:
        st.subheader("Base-10 Trade Revenue Regressor")
        q_exp = st.number_input("Quantity Exponent (10^a):", value=8.1, step=0.1, key="e1_q")
        p_exp = st.number_input("Price Exponent (10^b):", value=0.9, step=0.1, key="e1_p")
        if TradeReg:
            X_tr = [(10**2.0, 10**1.0), (10**4.5, 10**1.5), (10**6.0, 10**0.5), (10**7.2, 10**1.8), (10**8.1, 10**0.9)]
            y_tr = [q * p for q, p in X_tr]
            tr_m = TradeReg(lr=0.01, epochs=2000).fit(X_tr, y_tr)
            pred_rev = tr_m.predict([(10**q_exp, 10**p_exp)])[0]
            c1, c2 = st.columns(2)
            c1.metric("Predicted Revenue", f"{pred_rev:,.2f}")
            c2.metric("Log-Space R²", f"{tr_m.score(X_tr, y_tr):.6f}")

    with e2:
        st.subheader("Rational Root Bracketing Regressor")
        target_v = st.number_input("Target Value:", min_value=1.0, value=10.0, step=1.0, key="e2_val")
        root_k = st.number_input("Root Degree (k):", min_value=2, max_value=20, value=10, step=1, key="e2_k")
        if RootReg:
            X_rt = [(1000, 10), (60, 10), (10, 10), (100, 5), (32, 5)]
            y_rt = [t ** (1.0 / k) for t, k in X_rt]
            rt_m = RootReg(max_denominator=16, refine_steps=30).fit(X_rt, y_rt)
            r_hat = rt_m.predict([(target_v, root_k)])[0]
            c1, c2 = st.columns(2)
            c1.metric(f"Estimated {root_k}-th Root", f"{r_hat:.6f}")
            c2.metric("Derived log10(root)", f"{rt_m.predict_log10(r_hat, root_k):.4f}")

    with e3:
        st.subheader("Cross-Root & Log Chain Learner")
        exp_in = st.number_input("Base-10 Exponent (e):", value=0.9, step=0.1, format="%.4f", key="e3_exp")
        inv_val = st.number_input("Value for Inverse log10:", min_value=0.1, value=12.5, step=0.5, key="e3_inv")
        if ChainLearner:
            X_ch = [0.1, 0.3, 0.6, 0.9, 1.0, 10.0 / 9.0]
            y_ch = [1.25, 2.0, 4.0, 8.0, 10.0, 12.5]
            ch_m = ChainLearner(lr=0.0001, epochs=3000).fit(X_ch, y_ch)
            c1, c2, c3 = st.columns(3)
            c1.metric("Learned 10^0.1 Step", f"{ch_m.step_base:.6f}")
            c2.metric(f"Predicted 10^{exp_in:.2f}", f"{ch_m.predict([exp_in])[0]:.4f}")
            c3.metric(f"Inferred log10({inv_val})", f"{ch_m.inverse_log10([inv_val])[0]:.4f}")

    with e4:
        st.subheader("Split-Ladder Antilog & Euler Geometric Ladder")
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Split-Ladder & Antilog (Page 17)**")
            n_val = st.slider("Identity Order (n):", 2, 10, 5, key="e4_n")
            dec_d = st.number_input("Decimal Exponent (d):", value=0.9, step=0.1, key="e4_d")
            if SplitLearner:
                n_tr = list(range(1, 11))
                y_tr = [n ** (n - 1) for n in n_tr]
                sp_m = SplitLearner(lr=0.005, epochs=3000).fit(
                    n_tr, y_tr, antilog_pairs=[(0.1, 10**0.1), (0.5, 10**0.5), (0.9, 10**0.9)]
                )
                st.metric(f"Split Product n={n_val}", f"{sp_m.predict([n_val])[0]:,.2f}")
                st.metric(f"Antilog({dec_d})", f"{sp_m.predict_antilog([dec_d])[0]:.4f}")

        with col_r:
            st.markdown("**Euler Discrete Ladder (Base x = e)**")
            max_lvl_e = st.slider("Collapse Levels (max_n):", 2, 7, 5, key="e4_max_n")
            if EulerLadder:
                from decimal import Decimal
                el = EulerLadder(e_val="2.718")
                rows = []
                b_cur = Decimal("1.0000")
                for lv in range(1, max_lvl_e + 1):
                    i_sum = b_cur + b_cur
                    d_sum = b_cur * el.dec_times
                    s_en = i_sum + d_sum
                    rows.append({
                        "Level (n)": lv,
                        "Boundary e^(n-1)": f"{b_cur:.4f}",
                        "2*e^(n-1) + 0.718*e^(n-1)": f"{i_sum:.4f} + {d_sum:.4f}",
                        "State (e^n)": f"{s_en:.4f}",
                    })
                    b_cur = s_en
                st.dataframe(rows, use_container_width=True)
# ==============================================================================
# SECTION 4: PYTHAGORAS–φ–KEPLER GEOMETRY
# ==============================================================================
elif section == "4. Pythagoras–φ–Kepler Geometry":
    k1, k2, k3, k4 = st.tabs([
        "Pythagorean-φ (P.121)",
        "Kepler Classifier (P.128)",
        "Population Forecaster (P.129)",
        "Binet Log-Volume (P.130)",
    ])

    with k1:
        st.subheader("Pythagorean-Golden Ratio Regressor")
        leg_a = st.number_input("Base Leg (a):", min_value=0.1, value=2.0, step=0.25, key="k1_a")
        leg_b = st.number_input("Height Leg (b):", min_value=0.1, value=0.5, step=0.25, key="k1_b")
        if PythPhiReg:
            import inspect
            X_p = [(1.0, 0.25), (2.0, 0.5), (3.0, 0.75), (4.0, 1.0), (5.0, 1.25)]
            y_p = [2.06155, 4.12311, 6.18466, 8.24621, 10.30776]
            p_params = inspect.signature(PythPhiReg.__init__).parameters
            p_kw = {k: v for k, v in [("learning_rate", 0.01), ("lr", 0.01), ("epochs", 1200)] if k in p_params}
            pm = PythPhiReg(**p_kw)
            pm.fit(X_p, y_p)
            c1, c2 = st.columns(2)
            c1.metric("Predicted Hypotenuse", f"{pm.predict([(leg_a, leg_b)])[0]:.5f}")
            c2.metric("R² Score", f"{pm.score(X_p, y_p):.6f}")


    with k2:
        st.subheader("Kepler Triangle Identity Classifier (1 + φ = φ²)")
        ka = st.number_input("Short Leg (a):", min_value=0.1, value=0.5, step=0.1, key="k2_a")
        kc = st.number_input("Hypotenuse (c):", min_value=0.2, value=1.118034, step=0.1, format="%.6f", key="k2_c")
        if KeplerClf:
            X_k = [(0.5, 1.118), (1.0, 1.618), (2.0, 3.236), (2.0, 4.5), (3.0, 5.0), (4.0, 4.1)]
            y_k = [1, 1, 1, 0, 0, 0]
            kclf = KeplerClf(n_scale=7.70).fit(X_k, y_k)
            c1, c2 = st.columns(2)
            c1.metric("Kepler Resonance Score", f"{kclf.predict_proba([(ka, kc)])[0]:.4f}")
            c2.metric("Classification", "Kepler-Resonant (1)" if kclf.predict([(ka, kc)])[0] == 1 else "Non-Resonant (0)")

    with k3:
        st.subheader("Fibonacci & Power-Law Population Forecaster")
        pop_x = st.number_input("Base Variable (x):", min_value=0.5, value=3.0, step=0.5, key="k3_x")
        pop_n = st.number_input("Exponent Step (n):", min_value=0.5, value=4.0, step=0.5, key="k3_n")
        if PopForecaster:
            X_pop = [(2.0, 2.0), (2.0, 3.0), (3.0, 2.0), (3.0, 3.0), (4.0, 2.0), (4.0, 3.0)]
            y_pop = [8.2, 16.5, 18.4, 54.8, 32.5, 129.0]
            pf = PopForecaster(lr=0.005, epochs=1500).fit(X_pop, y_pop)
            c1, c2 = st.columns(2)
            c1.metric("Forecasted Value", f"{pf.predict([(pop_x, pop_n)])[0]:.2f}")
            c2.metric("R² Score", f"{pf.score(X_pop, y_pop):.6f}")

    with k4:
        st.subheader("Binet Closed-Form & Log-Volume Estimator")
        bin_n = st.slider("Fibonacci Index (n):", 1, 25, 10, key="k4_n")
        vol_v = st.number_input("Volume Input (V):", min_value=1.0, value=1000.0, step=100.0, key="k4_v")
        if BinetEstimator:
            X_b = [(5, 10.0), (8, 100.0), (10, 1000.0), (12, 10000.0), (15, 100000.0)]
            y_b = [10.0, 42.0, 165.0, 576.0, 3050.0]
            bm = BinetEstimator(lr=0.005, epochs=1500).fit(X_b, y_b)
            c1, c2 = st.columns(2)
            c1.metric(f"Binet Exact F({bin_n})", f"{bm.binet_fib(bin_n):.0f}")
            c2.metric("Combined Log-Volume Estimate", f"{bm.predict([(bin_n, vol_v)])[0]:.2f}")

# ==============================================================================
# SECTION 5: φ-WAVES & DRIVETRAINS
# ==============================================================================
@st.cache_resource
def train_wave_models(_ac_cls, _rf_cls, _dr_cls, _fl_cls):
    import inspect
    def init_safe(cls, rate, steps, **extra):
        sig = inspect.signature(cls.__init__).parameters
        kw = {k: v for k, v in extra.items() if k in sig}
        if "learning_rate" in sig: kw["learning_rate"] = rate
        elif "lr" in sig: kw["lr"] = rate
        if "epochs" in sig: kw["epochs"] = steps
        return cls(**kw)
    t_data = [i * 0.25 for i in range(25)]
    y_wave = [2.4 + 3.5 * math.cos(t) + 1.2 * math.cos(1.6180339887 * t) for t in t_data]
    m_ac = init_safe(_ac_cls, 0.01, 1200).fit(t_data, y_wave) if _ac_cls else None
    x_power = [(12.0, 950.0), (12.0, 1000.0), (12.0, 1050.0), (24.0, 980.0), (24.0, 1000.0), (24.0, 1020.0)]
    y_power = [18.5, 48.0, 19.2, 75.0, 192.0, 78.0]
    m_rf = init_safe(_rf_cls, 0.005, 1200).fit(x_power, y_power) if _rf_cls else None
    x_drive = [(1500, 1), (2500, 2), (3000, 3), (3500, 4), (4000, 5), (4500, 5)]
    y_drive = [85.0, 130.0, 165.0, 195.0, 225.0, 255.0]
    m_dr = init_safe(_dr_cls, 0.01, 1200).fit(x_drive, y_drive) if _dr_cls else None
    x_fib = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    y_fib = [5.1, 8.9, 13.5, 19.2, 26.8]
    m_fl = init_safe(_fl_cls, 0.005, 1200).fit(x_fib, y_fib) if _fl_cls else None
    return (m_ac, t_data, y_wave), (m_rf, x_power, y_power), (m_dr, x_drive, y_drive), (m_fl, x_fib, y_fib)
    
elif section == "5. φ-Waves & Drivetrains":
    (ac_m, t_tr, y_tr), (rf_m, X_rf, y_rf), (dr_m, X_dr, y_dr), (fl_m, X_fl, y_fl) = train_wave_models(
        AcousticLearner, RfPowerReg, DriveReg, FibLogReg
    )
    w1, w2, w3, w4 = st.tabs([
        "φ-Acoustic Wave (P.29)",
        "DC/AC RF Power (P.30)",
        "Drivetrain Dynamics (P.32)",
        "Fib-Log Pythagorean (P.27)",
    ])

    with w1:
        st.subheader("Golden-Ratio Acoustic Wave Learner")
        t_step = st.slider("Time Step (t):", 0.0, 6.28, 1.5, 0.1, key="w1_t")
        if ac_m:
            c1, c2 = st.columns(2)
            c1.metric(f"Predicted Amplitude at t={t_step}", f"{ac_m.predict([t_step])[0]:.4f}")
            c2.metric("R² Score", f"{ac_m.score(t_tr, y_tr):.6f}")

    with w2:
        st.subheader("DC Feedback, AC RMS & RF Resonance Regressor")
        v_in = st.number_input("Input Voltage (V):", value=12.0, step=1.0, key="w2_v")
        f_hz = st.number_input("Carrier Frequency (Hz):", value=1000.0, step=50.0, key="w2_f")
        if rf_m:
            c1, c2 = st.columns(2)
            c1.metric("Predicted Circuit Power (W)", f"{rf_m.predict([(v_in, f_hz)])[0]:.4f}")
            c2.metric("R² Score", f"{rf_m.score(X_rf, y_rf):.6f}")

    with w3:
        st.subheader("Drivetrain & Cubic Aerodynamic Drag Regressor")
        rpm_val = st.number_input("Engine Speed (RPM):", min_value=500.0, value=3200.0, step=100.0, key="w3_rpm")
        gear_val = st.selectbox("Selected Gear:", [1, 2, 3, 4, 5], index=2, key="w3_gear")
        if dr_m:
            c1, c2 = st.columns(2)
            c1.metric("Predicted Wheel Force / Power", f"{dr_m.predict([(rpm_val, gear_val)])[0]:.2f}")
            c2.metric("R² Score", f"{dr_m.score(X_dr, y_dr):.6f}")

    with w4:
        st.subheader("Fibonacci-Log Pythagorean Regressor")
        fa = st.number_input("Leg a:", min_value=0.1, value=3.0, step=0.5, key="w4_a")
        fb = st.number_input("Leg b:", min_value=0.1, value=4.0, step=0.5, key="w4_b")
        if fl_m:
            c1, c2 = st.columns(2)
            c1.metric("Predicted Hybrid Output", f"{fl_m.predict([(fa, fb)])[0]:.4f}")
            c2.metric("R² Score", f"{fl_m.score(X_fl, y_fl):.6f}")




            c1.metric("Predicted Hybrid Output", f"{fl_m.predict([(fa, fb)])[0]:.4f}")
            c2.metric("R² Score", f"{fl_m.score(X_fl, y_fl):.6f}")


