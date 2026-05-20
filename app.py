import streamlit as st
        st.markdown("---")

        # ====================================================
        # EEG SIGNAL GRAPH
        # ====================================================

        st.subheader("📈 EEG Signal Visualization")

        signal_df = pd.DataFrame({
            "Samples": np.arange(len(signal)),
            "Amplitude": signal
        })

        fig_signal = px.line(
            signal_df,
            x="Samples",
            y="Amplitude",
            title="EEG Signal"
        )

        st.plotly_chart(fig_signal, use_container_width=True)

        # ====================================================
        # FREQUENCY BANDS CHART
        # ====================================================

        st.subheader("📉 Brainwave Band Power")

        band_df = pd.DataFrame({
            "Band": ["Delta", "Theta", "Alpha", "Beta"],
            "Power": [delta, theta, alpha, beta]
        })

        fig_band = px.bar(
            band_df,
            x="Band",
            y="Power",
            title="Frequency Band Distribution"
        )

        st.plotly_chart(fig_band, use_container_width=True)

        # ====================================================
        # FEATURE TABLE
        # ====================================================

        st.subheader("🧮 Extracted Features")

        feature_table = pd.DataFrame({
            "Feature": [
                "Mean",
                "Standard Deviation",
                "Variance",
                "Delta",
                "Theta",
                "Alpha",
                "Beta"
            ],
            "Value": [
                np.mean(signal),
                np.std(signal),
                np.var(signal),
                delta,
                theta,
                alpha,
                beta
            ]
        })

        st.dataframe(feature_table)

        # ====================================================
        # FINAL STATUS
        # ====================================================

        st.success("Sleep Stage Prediction Completed Successfully")

    except Exception as e:

        st.error(f"Error: {str(e)}")

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)