                        "The median absolute rank-biserial effect is very close to 1, "
                        "indicating near-complete rank separation between the two groups "
                        "for the typical tested indicator."
                    )
                elif median_abs_effect >= 0.70:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates strong group separation."
                    )
                elif median_abs_effect >= 0.50:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates substantial group separation."
                    )
                else:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates limited-to-moderate group separation."
                    )
            else:
                effect_text = ""

            if sig_text:
                st.success(sig_text)
            if effect_text:
                st.write(effect_text)

            st.caption(
                "Why this test is used: it checks whether the rule-defined highlighted trees "
                "are numerically distinct from valid comparison trees across the orchard. "
                "Because the same indicators also contribute to the rule used to define the groups, "
                "this is a descriptive group-separation check, not independent biological validation."
            )

            keep_cols = [
                c for c in [
                    "Indicator",
                    "Highlighted n",
                    "Comparison n",
                    "Highlighted median",
                    "Comparison median",
                    "Median difference",
                    "Mann–Whitney p",
                    "Rank-biserial effect",
                ]
                if c in simple_stats.columns
            ]

            with st.expander("Show detailed Mann–Whitney results", expanded=False):
                st.dataframe(
                    simple_stats[keep_cols].round(5),
                    hide_index=True,
                    use_container_width=True,
                )


with tab_methods:
    st.header("How the system decides")
    st.markdown("""
    **Water anomaly** — WBI is one direct block; NDMI2 + NDSI-RWC form one correlated SWIR block; PRI is additional support only.  
    **Biochemical anomaly** — NDRE + CI red-edge + REP form the chlorophyll/red-edge block; PSRI + SIPI form the pigment/senescence block; ARI1 is additional support.  
    **Low canopy stature** — shown only when LAS H-P95 and raster CHM P95 both satisfy their orchard-relative low-stature conditions. This is a conservative two-measurement structural rule.  
    **Cross-domain integration** — Water + Biochemical is shown as a two-domain combination, while Water + Biochemical + Low Canopy Stature is the three-domain combination. Raw indices are never counted as extra domains.

**Spectral validation display** — VNIR and SWIR consensus curves are descriptive validation layers only. SWIR water-rule bands are shown at their exact Headwall centres; spectral curves do not create additional classification votes.
    """)

    st.subheader("Validation framework")
    st.write(
        "Validation has two parts. First, five displayed ground spectra are compared with their corresponding UAV tree spectra using Pearson correlation, spectral angle (SAM) and RMSE. "
        "Second, internal statistical robustness is checked by bootstrap re-estimation of the operational P25 thresholds with Jaccard overlap, together with Mann–Whitney U and rank-biserial effect size as descriptive highlighted-versus-comparison group-separation statistics. "
        "Detailed index checks remain available only on demand."
    )

    st.subheader("Operational thresholds")
    st.info("These are frozen **P25-derived orchard-relative thresholds** calculated from the complete 386-tree reference population using the harmonized final estimators. They are operational screening thresholds for this dataset, not universal citrus hard thresholds.")
    rows = [
        ["Water", "WBI", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['WBI_LOW_MAX']:.6f}", "Direct water block"],
        ["Water", "NDMI2", f"≥ {WATER_SENSITIVITY_THRESHOLDS['P25']['NDMI2_HIGH_MIN']:.6f}", "SWIR block"],
        ["Water", "NDSI-RWC", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['NDSI_RWC_LOW_MAX']:.6f}", "SWIR block"],
        ["Water", "PRI", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['PRI_LOW_MAX']:.6f}", "Additional support only"],
        ["Biochemical", "NDRE", f"≤ {BIO_THRESHOLDS['NDRE_LOW_MAX']:.6f}", "Chlorophyll / red-edge"],
        ["Biochemical", "CI red-edge", f"≤ {BIO_THRESHOLDS['CIRED_LOW_MAX']:.6f}", "Chlorophyll / red-edge"],
        ["Biochemical", "REP", f"≤ {BIO_THRESHOLDS['REP_LOW_MAX_NM']:.3f} nm", "Chlorophyll / red-edge"],
        ["Biochemical", "PSRI", f"≥ {BIO_THRESHOLDS['PSRI_HIGH_MIN']:.6f}", "Pigment / senescence"],
        ["Biochemical", "SIPI", f"≥ {BIO_THRESHOLDS['SIPI_HIGH_MIN']:.6f}", "Pigment / senescence"],
        ["Biochemical", "ARI1", f"≥ {BIO_THRESHOLDS['ARI1_HIGH_MIN']:.6f}", "Additional support only"],
        ["Structure", "LAS H-P95", f"≤ {STRUCTURE_THRESHOLDS['H_P95_P25_M']:.3f} m", "Required structural condition"],
        ["Structure", "Raster CHM P95", f"≤ {STRUCTURE_THRESHOLDS['RASTER_CHM_P95_P25_M']:.3f} m", "Required corroborating structural condition"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Domain", "Indicator", "Operational condition", "Role"]), hide_index=True, use_container_width=True)

    st.subheader("Upstream quality control")
    st.write("Quality-control and missing-data checks remain active in the scientific processing chain, but the public map presents only supported findings that pass the finalized rule framework.")
    st.info("For Structure, the public map deliberately uses the stricter LAS + raster agreement rule. This increases confidence in the displayed low-stature set but can exclude some genuine low-stature trees when the coarser raster does not agree; it is therefore a conservative supported-evidence view, not a complete census of every possible low tree.")
    st.info("A structurally unassessable tree is retained as data-limited and is never treated as evidence of normal stature or as a negative structural result.")
    st.info("The app is downstream of the finalized processing workflow. It does not rerun strip QC, index QC, SWIR consensus, or LAS processing.")


# =============================================================================
# 10. OPTIONAL LLM — DOWNSTREAM EXPLANATION ONLY
# =============================================================================
with st.sidebar.expander("🤖 Field assistant", expanded=False):
    st.caption("Optional natural-language explanation. It cannot change the deterministic classification.")
    if not GEMINI_AVAILABLE:
        st.info("google-generativeai is not installed; all scientific functions remain available.")
    else:
        api_key = st.text_input("Gemini API key", type="password")
        model_name = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
        if st.button("Explain current scenario"):
            if not api_key:
                st.warning("Enter an API key first.")
            else:
                prompt = (
                    f"Current view: {VIEW_OPTIONS[view]}; highlighted trees: {len(target_gdf)} of {len(gdf)}. "
                    "Explain this supported finding to a field user in simple language. Do not diagnose disease, do not infer causality, "
                    "and do not introduce unsupported categories."
                )
                try:
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel(model_name)
                    response = model.generate_content(prompt)
                    st.markdown(response.text)
                except Exception as exc:
                    st.error(f"Assistant error: {exc}")

