import streamlit as st

# Safe imports handling both Title_Case and snake_case filenames on GitHub
try:
    from Discrete_Ladder_Regressor import DiscreteLadderRegressor
except ModuleNotFoundError:
    from discrete_ladder_regressor import DiscreteLadderRegressor

try:
    from Azimuth_Ladder_Regressor import AzimuthLadderRegressor
except ModuleNotFoundError:
    from azimuth_ladder_regressor import AzimuthLadderRegressor

try:
    from Factorial_Radial_Classifier import FactorialRadialClassifier
except ModuleNotFoundError:
    from factorial_classifier import FactorialRadialClassifier

try:
    from Discrete_log_fn import DiscreteLogarithmLearner
except ModuleNotFoundError:
    from discrete_log_fn import DiscreteLogarithmLearner

try:
    from Discrete_antilog_learner import DiscreteAntilogLearner
except ModuleNotFoundError:
    from discrete_antilog_learner import DiscreteAntilogLearner

try:
    from Phi_Harmonic_Perceptron import PhiHarmonicPerceptron
except ModuleNotFoundError:
    from phi_harmonic_perceptron import PhiHarmonicPerceptron

import os
import importlib.util
import streamlit as st

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..")) if os.path.basename(CURRENT_DIR) == "app-demo" else CURRENT_DIR

def load_class_from_repo(class_name):
    """Scans the entire deployed branch for a .py file defining class_name."""
    for root, _, files in os.walk(REPO_ROOT):
        if ".git" in root or "__pycache__" in root:
            continue
        for filename in files:
            if filename.endswith(".py") and filename != "app.py":
                filepath = os.path.join(root, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        if f"class {class_name}" not in f.read():
                            continue
                    module_name = os.path.splitext(filename)[0]
                    spec = importlib.util.spec_from_file_location(module_name, filepath)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return getattr(module, class_name)
                except Exception:
                    continue
    return None

GrindingTaylorSolver = load_class_from_repo("GrindingTaylorSolver")
AzimuthalEquidistantMapper = load_class_from_repo("AzimuthalEquidistantMapper")
PaleoWellboreAEQD = load_class_from_repo("PaleoWellboreAEQD")

if GrindingTaylorSolver is None:
    st.error(f"Could not find GrindingTaylorSolver. Root contents: {os.listdir(REPO_ROOT)}")
    st.stop()

st.title("ANQANI-OIL")
st.caption("Geoscience, Directional Drilling and Discrete Computational Engine")
st.write("Interactive browser demo powered by discrete summation ladders, Golden Ratio (φ) harmonics, and factorial containers.")

tab1, tab2, tab3, tab4, tab5, tab6, tab_geo = st.tabs([
    "Ladder Regressor",
    "Azimuth Predictor",
    "Factorial Classifier",
    "Discrete Log",
    "Discrete Antilog",
    "φ-Harmonic Perceptron",
    "Geoscience and Grinding Taylor"
])

# --- TAB 1: DISCRETE LADDER REGRESSOR ---
with tab1:
    st.subheader("Discrete Ladder Regressor")
    max_lvl = st.slider("Escalating Ladder Level (n)", min_value=2, max_value=5, value=3)
    test_x = st.number_input("Enter an input value (x) to predict:", value=6.0, step=0.5, key="ladder_x")

    X_train = [1, 2, 3, 4, 5, 7, 8]
    y_train = [3, 14, 45, 112, 235, 735, 1152]

    model = DiscreteLadderRegressor(max_level=max_lvl)
    model.fit(X_train, y_train)
    pred = model.predict([test_x])[0]

    st.metric(label=f"Predicted Output for x = {test_x}", value=f"{pred:.4f}")

# --- TAB 2: AZIMUTH PREDICTOR ---
with tab2:
    st.subheader("Wellbore Circular Azimuth Predictor")
    depth_in = st.number_input("Target Depth Station:", value=6.0, step=0.5, key="az_depth")

    depths_train = [1, 2, 3, 4, 5, 7, 8]
    azimuths_train = [346.0, 351.0, 356.0, 1.0, 6.0, 16.0, 21.0]

    az_model = AzimuthLadderRegressor(max_level=3)
    az_model.fit(depths_train, azimuths_train)
    pred_az = az_model.predict_azimuth([depth_in])[0]

    st.metric(label=f"Predicted Azimuth at Station {depth_in}", value=f"{pred_az:.2f}°")

# --- TAB 3: FACTORIAL RADIAL CLASSIFIER ---
with tab3:
    st.subheader("Factorial-Bounded Radial Classifier")
    max_dim = st.slider("Max Factorial Container Dimension (n!)", min_value=3, max_value=12, value=8)
    sample_val = st.number_input("Enter a numeric value to classify:", value=2.02, step=0.1, key="fact_x")

    X_cls = [1.1, 1.5, 1.9, 6.8, 7.2, 7.7]
    y_cls = ["Low_State", "Low_State", "Low_State", "High_State", "High_State", "High_State"]

    clf = FactorialRadialClassifier(max_dimension=max_dim)
    clf.fit(X_cls, y_cls)
    label = clf.predict([sample_val])[0]

    st.metric(label="Predicted Class State", value=label)

# --- TAB 4: DISCRETE LOGARITHM LEARNER ---
with tab4:
    st.subheader("Discrete Logarithm Learner (Layer Peeling)")
    log_base = st.number_input("Logarithm Base (x):", min_value=2.0, value=10.0, step=1.0, key="log_base")
    target_y = st.number_input("Target Exponential Value (Y = x^n):", min_value=0.1, value=41.5, step=1.0, key="log_y")

    log_learner = DiscreteLogarithmLearner(base=log_base, decimal_precision=8)
    res_log = log_learner.extract_discrete_log_layers(target_y)

    col1, col2 = st.columns(2)
    col1.metric(label=f"Solved Logarithm log_{int(log_base)}({target_y})", value=f"{res_log['learned_exponent_n']:.6f}")
    col2.metric(label="Discrete Differential (Y / x)", value=f"{res_log['differential_x_n_minus_1']:.4f}")

# --- TAB 5: DISCRETE ANTILOG LEARNER ---
with tab5:
    st.subheader("Discrete Antilogarithm Learner (Sum-of-Squares Collapse)")
    anti_base = st.number_input("Base (x):", min_value=2.0, value=10.0, step=1.0, key="anti_base")
    exp_n = st.number_input("Logarithm Exponent (n):", value=1.618048, step=0.1, format="%.6f", key="anti_n")

    antilog_learner = DiscreteAntilogLearner(base=anti_base)
    res_anti = antilog_learner.sum_of_squares_antilog(exp_n)

    col1, col2 = st.columns(2)
    col1.metric(label=f"Reconstructed Antilog ({int(anti_base)}^n)", value=f"{res_anti['antilog_result_Y']:.4f}")
    col2.metric(label="Upper Boundary (x^(n-1))", value=f"{res_anti['upper_boundary_x_n_minus_1']:.2f}")

# --- TAB 6: PHI-HARMONIC PERCEPTRON ---
with tab6:
    st.subheader("Golden Ratio (φ) Harmonic Perceptron")
    freq_ratio = st.number_input("Frequency Ratio:", value=1.618, step=0.05, key="phi_freq")
    amp_ratio = st.number_input("Amplitude Ratio:", value=2.016, step=0.05, key="phi_amp")

    X_phi = [
        [0.5, 1.118],
        [0.6, 1.250],
        [1.618, 2.016],
        [2.0, 2.618]
    ]
    y_phi = [0, 0, 1, 1]

    perceptron = PhiHarmonicPerceptron(learning_rate=0.08, epochs=200)
    perceptron.fit(X_phi, y_phi)

    prob = perceptron.predict_proba([[freq_ratio, amp_ratio]])[0]
    cls_pred = perceptron.predict([[freq_ratio, amp_ratio]])[0]

# --- TAB 7: GEOSCIENCE AND DRILLING ---
with tab_geo:
    st.header("Azimuthal Equidistant Mapper & Grinding Taylor Solver")
    st.write("Model planar wellbore trajectory, target azimuth, and decelerating drill-bit grinding speed toward a reservoir pocket.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Wellhead & Target Coordinates (Meters)")
        start_east = st.number_input("Start Easting (m)", value=0.0, step=50.0)
        start_north = st.number_input("Start Northing (m)", value=0.0, step=50.0)
        target_east = st.number_input("Target Reservoir Easting (m)", value=600.0, step=50.0)
        target_north = st.number_input("Target Reservoir Northing (m)", value=800.0, step=50.0)

    with col2:
        st.subheader("2. Taylor Grinding Parameters")
        v0 = st.slider("Initial Grinding Speed v0 (m/hr)", min_value=20.0, max_value=300.0, value=160.0, step=10.0)
        a0 = st.slider("Rock Resistance / Braking a0 (m/hr²)", min_value=0.0, max_value=40.0, value=12.0, step=1.0)
        j0 = st.slider("Touchdown Jerk j0 (m/hr³)", min_value=0.0, max_value=2.0, value=0.2, step=0.05)
        total_time = st.slider("Total Drilling Time (hrs)", min_value=2.0, max_value=24.0, value=10.0, step=1.0)
        steps = st.slider("Discrete Time Stages", min_value=3, max_value=12, value=5)

    # Run GrindingTaylorSolver
    drill = GrindingTaylorSolver(start_east, start_north, target_east, target_north)
    trajectory = drill.simulate_approach(
        initial_speed_v0=v0,
        braking_a0=a0,
        jerk_j0=j0,
        total_time=total_time,
        steps=steps
    )

    # Top Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Target Azimuth", f"{drill.azimuth_deg:.2f}°")
    m2.metric("Initial Planar Distance (D0)", f"{drill.D0:.2f} m")
    final_rem = trajectory[-1]["remaining_distance"] if trajectory else 0.0
    m3.metric("Final Remaining Distance", f"{final_rem:.2f} m")

    # Display Stage-by-Stage Table
    if trajectory:
        st.subheader("Stage-by-Stage Decelerating Approach")
        st.dataframe(trajectory, use_container_width=True)

        # Built-in Streamlit Charts (Zero extra plotting libraries needed)
        chart_data = {
            f"Stage {r['stage']} ({r['cumulative_time_t']:.1f}h)": {
                "Grinding Speed (m/hr)": r["grinding_speed"],
                "Remaining Distance (m)": r["remaining_distance"]
            }
            for r in trajectory
        }
        st.subheader("Speed vs. Remaining Distance Over Time")
        st.line_chart(chart_data)

    # Optional Azimuthal Equidistant Lat/Lon Check if mapper is present
    if AzimuthalEquidistantMapper is not None:
        st.divider()
        st.subheader("Azimuthal Equidistant Geographic Projection")
        c_lat = st.number_input("Center Wellhead Latitude (°)", value=10.28, format="%.4f")
        c_lon = st.number_input("Center Wellhead Longitude (°)", value=-61.46, format="%.4f")
        t_lat = st.number_input("Target Pocket Latitude (°)", value=10.35, format="%.4f")
        t_lon = st.number_input("Target Pocket Longitude (°)", value=-61.40, format="%.4f")

        mapper = AzimuthalEquidistantMapper(c_lat, c_lon)
        mapper = AzimuthalEquidistantMapper(c_lat, c_lon)
        
        # Automatically find the projection method inside AzimuthalEquidistantMapper
        proj = None
        for method_name in ("project", "forward", "latlon_to_xy", "to_planar", "transform", "compute"):
            if hasattr(mapper, method_name):
                proj = getattr(mapper, method_name)(t_lat, t_lon)
                break
        
        if proj is not None:
            st.write("**Projected Planar Coordinates & Azimuth:**", proj)
        else:
            available = [m for m in dir(mapper) if not m.startswith("_")]
            st.warning(f"Available mapper methods: {available}")

        st.write("**Projected Planar Coordinates & Azimuth:**", proj)

        # --- APPENDED SECTION: PALEO SOURCE AGE VS. MODERN WELLBORE AZIMUTH ---
    if PaleoWellboreAEQD is not None:
        st.divider()
        st.subheader("Geological Age & Source Location vs. Modern Wellbore Azimuth (AEQD)")
        st.write("Compare ancient hydrocarbon source formation timing and location against the modern concentrated reservoir target on an Azimuthal Equidistant plane centered at the rig.")

        c_rig, c_paleo, c_res = st.columns(3)

        with c_rig:
            st.markdown("**1. Surface Wellhead (Origin)**")
            rig_lat = st.number_input("Wellhead Latitude (°)", value=10.2800, format="%.4f", key="aeqd_rig_lat")
            rig_lon = st.number_input("Wellhead Longitude (°)", value=-61.4600, format="%.4f", key="aeqd_rig_lon")

        with c_paleo:
            st.markdown("**2. Paleo-Source Formation**")
            age_ma = st.number_input("Formation Age (Ma)", min_value=1.0, max_value=500.0, value=88.0, step=1.0, key="aeqd_age_ma")
            paleo_lat = st.number_input("Source Rock Latitude (°)", value=10.2200, format="%.4f", key="aeqd_paleo_lat")
            paleo_lon = st.number_input("Source Rock Longitude (°)", value=-61.5100, format="%.4f", key="aeqd_paleo_lon")

        with c_res:
            st.markdown("**3. Modern Reservoir Target**")
            res_depth = st.number_input("Target Pay-Zone Depth (m)", min_value=100.0, max_value=10000.0, value=2850.0, step=50.0, key="aeqd_res_depth")
            res_lat = st.number_input("Reservoir Center Latitude (°)", value=10.3350, format="%.4f", key="aeqd_res_lat")
            res_lon = st.number_input("Reservoir Center Longitude (°)", value=-61.4150, format="%.4f", key="aeqd_res_lon")

        aeqd = PaleoWellboreAEQD(rig_lat, rig_lon)
        comp = aeqd.compare_paleo_vs_reservoir(paleo_lat, paleo_lon, age_ma, res_lat, res_lon, res_depth)

        p_info = comp["paleo_source"]
        r_info = comp["modern_reservoir"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Modern Drilling Azimuth", f"{r_info['azimuth_deg']:.2f}°", f"{r_info['distance_m']:.0f} m planar")
        k2.metric("Paleo-Source Bearing", f"{p_info['azimuth_deg']:.2f}°", f"{comp['geological_age_ma']:.0f} Ma")
        k3.metric("Migration Azimuth", f"{comp['migration_azimuth_deg']:.2f}°", f"{comp['migration_distance_m']:.0f} m shift")
        k4.metric("Azimuthal Offset", f"{comp['angular_offset_deg']:.2f}°", f"{comp['migration_rate_m_per_ma']:.1f} m/Ma")

        try:
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(6.5, 6.5))
            ax = fig.add_subplot(111, projection="polar")
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)

            ax.scatter([0], [0], color="black", s=90, zorder=5, label="Wellhead Origin (0 m)")

            p_theta = math.radians(p_info["azimuth_deg"])
            ax.scatter([p_theta], [p_info["distance_m"]], color="#d97706", s=110, marker="s", zorder=5,
                       label=f"Paleo Source ({age_ma:.0f} Ma | {p_info['azimuth_deg']:.1f}°)")
            ax.plot([0, p_theta], [0, p_info["distance_m"]], linestyle="--", color="#d97706", alpha=0.7)

            r_theta = math.radians(r_info["azimuth_deg"])
            ax.scatter([r_theta], [r_info["distance_m"]], color="#059669", s=130, marker="*", zorder=6,
                       label=f"Modern Reservoir Target ({r_info['azimuth_deg']:.1f}°)")
            ax.plot([0, r_theta], [0, r_info["distance_m"]], linewidth=2.2, color="#059669",
                    label="Modern Wellbore Azimuth")

            ax.plot([p_theta, r_theta], [p_info["distance_m"], r_info["distance_m"]],
                    linestyle=":", linewidth=1.8, color="#2563eb",
                    label=f"Historical Migration ({comp['migration_azimuth_deg']:.1f}°)")

            ax.set_title("Azimuthal Equidistant (AEQD) Map: Paleo Source vs. Modern Target", pad=20)
            ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)
            st.pyplot(fig)
        except ImportError:
            st.info("Tip: Add `matplotlib` to requirements.txt to render the interactive polar AEQD compass chart.")

        _v0 = locals().get("v0", 160.0)
        _a0 = locals().get("a0", 12.0)
        _j0 = locals().get("j0", 0.2)
        _t_total = locals().get("total_time", 10.0)
        _steps = locals().get("steps", 5)

        st.markdown("**Linked Grinding Taylor Trajectory to Projected Reservoir Target**")
        linked_drill = GrindingTaylorSolver(0.0, 0.0, r_info["east_m"], r_info["north_m"])
        linked_run = linked_drill.simulate_approach(
            initial_speed_v0=_v0,
            braking_a0=_a0,
            jerk_j0=_j0,
            total_time=_t_total,
            steps=_steps
        )
        st.dataframe(linked_run, use_container_width=True)

    col1, col2 = st.columns(2)
    col1.metric(label="Predicted Class", value=f"Class {cls_pred}")
    col2.metric(label="φ-Harmonic Activation Score", value=f"{prob:.4f}")

