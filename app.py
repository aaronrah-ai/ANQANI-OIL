import streamlit as st
from Discrete_Ladder_Regressor import DiscreteLadderRegressor
from azimuth_ladder_regressor import AzimuthLadderRegressor
from factorial_classifier import FactorialRadialClassifier

st.set_page_config(page_title="Kitana Discrete ML Engine", layout="centered")
st.title("Kitana: Discrete Geometric ML Engine")
st.write("Interactive browser demo powered by discrete summation ladders, 28-digit Decimal Gaussian elimination, and factorial containers.")

tab1, tab2, tab3 = st.tabs(["Ladder Regressor", "Azimuth Predictor", "Factorial Classifier"])

with tab1:
    st.subheader("Discrete Ladder Regressor")
    max_lvl = st.slider("Escalating Ladder Level (n)", min_value=2, max_value=5, value=3)
    test_x = st.number_input("Enter an input value (x) to predict:", value=6.0, step=0.5)

    X_train = [1, 2, 3, 4, 5]
    y_train = [3, 12, 33, 72, 135]

    model = DiscreteLadderRegressor(max_level=max_lvl)
    model.fit(X_train, y_train)
    pred = model.predict([test_x])[0]

    st.metric(label=f"Predicted Output for x = {test_x}", value=f"{pred:.4f}")

with tab2:
    st.subheader("Wellbore Circular Azimuth Predictor")
    depth_in = st.number_input("Target Depth Station:", value=6.0, step=0.5)

    depths_train = [1, 2, 3, 4, 5]
    azimuths_train = [350.0, 356.0, 2.0, 9.0, 18.0]

    az_model = AzimuthLadderRegressor(max_level=3)
    az_model.fit(depths_train, azimuths_train)
    pred_az = az_model.predict_azimuth([depth_in])[0]

    st.metric(label=f"Predicted Azimuth at Station {depth_in}", value=f"{pred_az:.2f}°")

with tab3:
    st.subheader("Factorial-Bounded Radial Classifier")
    sample_val = st.number_input("Enter a numeric value to classify:", value=2.02, step=0.1)

    X_cls = [1.1, 1.5, 1.9, 7.5, 8.0, 8.5]
    y_cls = ["Low_State", "Low_State", "Low_State", "High_State", "High_State", "High_State"]

    clf = FactorialRadialClassifier(max_dimension=8)
    clf.fit(X_cls, y_cls)
    label = clf.predict([sample_val])[0]

    st.metric(label="Predicted State", value=label)
