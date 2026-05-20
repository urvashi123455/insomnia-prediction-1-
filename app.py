import streamlit as st
import joblib
import numpy as np
from scipy.signal import welch
import mne
import tempfile
import os

# Load model
model = joblib.load("xgboost_model.pkl")
scaler = joblib.load("scaler.pkl")

labels = {
    0: "Wake",
    1: "N1",
    2: "N2",
    3: "Deep Sleep",
    4: "REM"
}

# Title
st.title("🧠 AI Sleep Stage Detection System")

st.write(
    "End Semester Project using EEG Signal Processing and XGBoost"
)

# Upload
uploaded_file = st.file_uploader(
    "Upload EDF File",
    type=["edf"]
)

if uploaded_file is not None:

    st.info("Processing EEG file...")

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".edf"
        ) as tmp:

            tmp.write(uploaded_file.read())

            temp_path = tmp.name

        raw = mne.io.read_raw_edf(
            temp_path,
            preload=True,
            verbose=False
        )

        signal = raw.get_data(
            start=0,
            stop=3000
        )[0]

        freqs, psd = welch(
            signal,
            fs=raw.info['sfreq']
        )

        delta = np.mean(
            psd[(freqs >= 0.5) & (freqs < 4)]
        )

        theta = np.mean(
            psd[(freqs >= 4) & (freqs < 8)]
        )

        alpha = np.mean(
            psd[(freqs >= 8) & (freqs < 13)]
        )

        beta = np.mean(
            psd[(freqs >= 13) & (freqs < 30)]
        )

        features = [[
            np.mean(signal),
            np.std(signal),
            np.var(signal),
            delta,
            theta,
            alpha,
            beta
        ]]

        X_scaled = scaler.transform(features)

        prediction = model.predict(X_scaled)[0]

        result = labels.get(
            int(prediction),
            "Unknown"
        )

        st.success(
            f"Predicted Sleep Stage: {result}"
        )

    except Exception as e:

        st.error(str(e))

    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)