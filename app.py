import streamlit as st
import xarray as xr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
import os

st.set_page_config(
    page_title="Climate Data Explorer",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Climate Data Explorer")
st.markdown("Visualize climate data from NetCDF files using Xarray and Plotly.")


def generate_sample_dataset(scenario: str) -> xr.Dataset:
    """Generate synthetic climate datasets for demonstration."""
    np.random.seed(42)

    lons = np.linspace(-180, 175, 72)
    lats = np.linspace(-90, 90, 37)
    times = pd.date_range("2000-01-01", periods=120, freq="MS")

    if scenario == "Temperature & Precipitation":
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        base_temp = 15 - 0.5 * np.abs(lat_grid)

        temp_data = np.zeros((len(times), len(lats), len(lons)))
        precip_data = np.zeros((len(times), len(lats), len(lons)))

        for t_idx, t in enumerate(times):
            month = t.month
            seasonal = 10 * np.cos(2 * np.pi * (month - 7) / 12) * np.sign(lat_grid)
            noise = np.random.normal(0, 1.5, (len(lats), len(lons)))
            trend = t_idx * 0.02
            temp_data[t_idx] = base_temp + seasonal + noise + trend

            precip_base = 80 * np.cos(np.radians(lat_grid)) ** 2
            precip_seasonal = 20 * np.sin(2 * np.pi * month / 12)
            precip_noise = np.abs(np.random.normal(0, 20, (len(lats), len(lons))))
            precip_data[t_idx] = np.clip(precip_base + precip_seasonal + precip_noise, 0, None)

        ds = xr.Dataset(
            {
                "temperature": (["time", "lat", "lon"], temp_data, {"units": "°C", "long_name": "Surface Air Temperature"}),
                "precipitation": (["time", "lat", "lon"], precip_data, {"units": "mm/month", "long_name": "Monthly Precipitation"}),
            },
            coords={"time": times, "lat": lats, "lon": lons},
            attrs={"title": "Synthetic Global Climate Data", "source": "Generated for demonstration"},
        )

    elif scenario == "Sea Surface Temperature":
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        ocean_mask = np.ones((len(lats), len(lons)))
        ocean_mask[np.abs(lat_grid) > 70] = np.nan

        sst_data = np.zeros((len(times), len(lats), len(lons)))
        for t_idx, t in enumerate(times):
            month = t.month
            base_sst = 25 * np.exp(-np.abs(lat_grid) / 35) + 2
            enso = 1.5 * np.sin(2 * np.pi * t_idx / 48) * np.exp(-np.abs(lon_grid) / 60)
            seasonal = 3 * np.cos(2 * np.pi * (month - 8) / 12) * np.sign(lat_grid)
            noise = np.random.normal(0, 0.3, (len(lats), len(lons)))
            sst_data[t_idx] = (base_sst + enso + seasonal + noise) * ocean_mask

        ds = xr.Dataset(
            {
                "sst": (["time", "lat", "lon"], sst_data, {"units": "°C", "long_name": "Sea Surface Temperature"}),
            },
            coords={"time": times, "lat": lats, "lon": lons},
            attrs={"title": "Synthetic Sea Surface Temperature", "source": "Generated for demonstration"},
        )

    else:
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        wind_u = np.zeros((len(times), len(lats), len(lons)))
        wind_v = np.zeros((len(times), len(lats), len(lons)))
        pressure = np.zeros((len(times), len(lats), len(lons)))

        for t_idx, t in enumerate(times):
            month = t.month
            base_u = -5 * np.cos(np.radians(lat_grid)) + 3 * np.sin(np.radians(2 * lat_grid))
            base_v = 2 * np.sin(np.radians(lon_grid / 3))
            base_p = 1013 - 3 * np.cos(np.radians(lat_grid * 2))
            seasonal = 1.5 * np.sin(2 * np.pi * month / 12)
            noise_u = np.random.normal(0, 1, (len(lats), len(lons)))
            noise_v = np.random.normal(0, 1, (len(lats), len(lons)))
            noise_p = np.random.normal(0, 2, (len(lats), len(lons)))
            wind_u[t_idx] = base_u + seasonal + noise_u
            wind_v[t_idx] = base_v + noise_v
            pressure[t_idx] = base_p + noise_p

        ds = xr.Dataset(
            {
                "wind_u": (["time", "lat", "lon"], wind_u, {"units": "m/s", "long_name": "Zonal Wind"}),
                "wind_v": (["time", "lat", "lon"], wind_v, {"units": "m/s", "long_name": "Meridional Wind"}),
                "pressure": (["time", "lat", "lon"], pressure, {"units": "hPa", "long_name": "Sea Level Pressure"}),
            },
            coords={"time": times, "lat": lats, "lon": lons},
            attrs={"title": "Synthetic Atmospheric Circulation", "source": "Generated for demonstration"},
        )

    return ds


@st.cache_data
def load_netcdf(file_bytes: bytes, filename: str) -> xr.Dataset:
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        ds = xr.open_dataset(tmp_path)
        ds.load()
    finally:
        os.unlink(tmp_path)
    return ds


def dataset_info(ds: xr.Dataset):
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Variables", len(ds.data_vars))
    with col2:
        st.metric("Dimensions", len(ds.dims))
    with col3:
        total_size = sum(ds[v].size for v in ds.data_vars)
        st.metric("Total Data Points", f"{total_size:,}")

    if ds.attrs:
        with st.expander("Global Attributes"):
            for key, val in ds.attrs.items():
                st.write(f"**{key}**: {val}")

    with st.expander("Dimensions & Coordinates", expanded=True):
        dim_df = pd.DataFrame(
            [{"Dimension": k, "Size": v} for k, v in ds.dims.items()]
        )
        st.dataframe(dim_df, use_container_width=True)

    with st.expander("Variables", expanded=True):
        var_rows = []
        for var in ds.data_vars:
            da = ds[var]
            units = da.attrs.get("units", "—")
            long_name = da.attrs.get("long_name", var)
            var_rows.append({
                "Variable": var,
                "Long Name": long_name,
                "Shape": str(da.shape),
                "Units": units,
                "Min": f"{float(np.nanmin(da.values)):.3f}" if da.size > 0 else "—",
                "Max": f"{float(np.nanmax(da.values)):.3f}" if da.size > 0 else "—",
                "Mean": f"{float(np.nanmean(da.values)):.3f}" if da.size > 0 else "—",
            })
        st.dataframe(pd.DataFrame(var_rows), use_container_width=True)


def detect_dims(ds: xr.Dataset, var: str):
    da = ds[var]
    dims = list(da.dims)
    lat_dim = next((d for d in dims if d.lower() in ("lat", "latitude", "y")), None)
    lon_dim = next((d for d in dims if d.lower() in ("lon", "longitude", "x")), None)
    time_dim = next((d for d in dims if d.lower() in ("time", "t")), None)
    return lat_dim, lon_dim, time_dim


def map_view(ds: xr.Dataset):
    st.subheader("🗺️ Spatial Map")
    var = st.selectbox("Variable", list(ds.data_vars), key="map_var")
    da = ds[var]
    lat_dim, lon_dim, time_dim = detect_dims(ds, var)

    if lat_dim is None or lon_dim is None:
        st.warning("Could not detect latitude/longitude dimensions for this variable.")
        return

    slice_kwargs = {}
    if time_dim:
        times_raw = ds[time_dim].values
        try:
            times_str = [str(pd.Timestamp(t).date()) for t in times_raw]
        except Exception:
            times_str = [str(t) for t in times_raw]
        selected_time_label = st.select_slider(
            "Time step",
            options=times_str,
            value=times_str[0],
            key="map_time",
        )
        time_idx = times_str.index(selected_time_label)
        slice_kwargs[time_dim] = time_idx

    extra_dims = [d for d in da.dims if d not in (lat_dim, lon_dim, time_dim) and d is not None]
    for edim in extra_dims:
        idx = st.slider(f"{edim} index", 0, len(ds[edim]) - 1, 0, key=f"map_{edim}")
        slice_kwargs[edim] = idx

    sliced = da.isel(**slice_kwargs) if slice_kwargs else da

    lats = ds[lat_dim].values
    lons = ds[lon_dim].values
    data_2d = sliced.values

    if data_2d.ndim != 2:
        st.warning(f"Expected 2D data after slicing but got shape {data_2d.shape}.")
        return

    units = da.attrs.get("units", "")
    long_name = da.attrs.get("long_name", var)
    colorscale = st.selectbox(
        "Color scale",
        ["RdBu_r", "Viridis", "Plasma", "Cividis", "Turbo", "RdYlBu_r", "Blues", "Reds"],
        key="map_colorscale",
    )

    fig = go.Figure(
        go.Heatmap(
            z=data_2d,
            x=lons,
            y=lats,
            colorscale=colorscale,
            colorbar=dict(title=f"{var}<br>({units})" if units else var),
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title=f"{long_name}",
        xaxis_title="Longitude (°)",
        yaxis_title="Latitude (°)",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


def time_series_view(ds: xr.Dataset):
    st.subheader("📈 Time Series")
    var_options = [v for v in ds.data_vars]
    selected_vars = st.multiselect("Variables to plot", var_options, default=[var_options[0]], key="ts_vars")

    if not selected_vars:
        st.info("Select at least one variable.")
        return

    lat_dim, lon_dim, time_dim = detect_dims(ds, selected_vars[0])

    if time_dim is None:
        st.warning("No time dimension detected.")
        return

    agg_method = st.radio("Spatial aggregation", ["Global mean", "Regional mean", "Single point"], horizontal=True, key="ts_agg")

    slice_kwargs = {}
    if agg_method == "Regional mean":
        col1, col2 = st.columns(2)
        with col1:
            lat_range = st.slider("Latitude range", -90.0, 90.0, (-30.0, 30.0), key="ts_lat")
        with col2:
            lon_range = st.slider("Longitude range", -180.0, 180.0, (-60.0, 60.0), key="ts_lon")
    elif agg_method == "Single point":
        col1, col2 = st.columns(2)
        lats_all = ds[lat_dim].values if lat_dim else np.array([0])
        lons_all = ds[lon_dim].values if lon_dim else np.array([0])
        with col1:
            chosen_lat = st.slider("Latitude", float(lats_all.min()), float(lats_all.max()), 0.0, key="ts_point_lat")
        with col2:
            chosen_lon = st.slider("Longitude", float(lons_all.min()), float(lons_all.max()), 0.0, key="ts_point_lon")

    fig = go.Figure()
    for var in selected_vars:
        da = ds[var]
        lat_d, lon_d, time_d = detect_dims(ds, var)
        times = ds[time_d].values

        try:
            times_ts = pd.to_datetime(times)
        except Exception:
            times_ts = np.arange(len(times))

        if agg_method == "Global mean":
            dims_to_mean = [d for d in [lat_d, lon_d] if d is not None]
            series = da.mean(dim=dims_to_mean).values if dims_to_mean else da.values
        elif agg_method == "Regional mean":
            tmp = da
            if lat_d:
                tmp = tmp.sel({lat_d: slice(lat_range[0], lat_range[1])})
            if lon_d:
                tmp = tmp.sel({lon_d: slice(lon_range[0], lon_range[1])})
            dims_to_mean = [d for d in [lat_d, lon_d] if d is not None]
            series = tmp.mean(dim=dims_to_mean).values if dims_to_mean else tmp.values
        else:
            tmp = da
            if lat_d:
                tmp = tmp.sel({lat_d: chosen_lat}, method="nearest")
            if lon_d:
                tmp = tmp.sel({lon_d: chosen_lon}, method="nearest")
            series = tmp.values

        units = da.attrs.get("units", "")
        fig.add_trace(
            go.Scatter(
                x=times_ts,
                y=series,
                mode="lines",
                name=f"{var}" + (f" ({units})" if units else ""),
            )
        )

    fig.update_layout(
        title="Time Series",
        xaxis_title="Time",
        yaxis_title="Value",
        height=450,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05),
    )
    st.plotly_chart(fig, use_container_width=True)


def statistics_view(ds: xr.Dataset):
    st.subheader("📊 Statistics & Distributions")
    var = st.selectbox("Variable", list(ds.data_vars), key="stats_var")
    da = ds[var]
    lat_dim, lon_dim, time_dim = detect_dims(ds, var)

    flat_data = da.values.flatten()
    flat_data = flat_data[~np.isnan(flat_data)]

    tab1, tab2, tab3 = st.tabs(["Histogram", "Seasonal Cycle", "Lat/Lon Profile"])

    with tab1:
        units = da.attrs.get("units", "")
        fig = px.histogram(
            x=flat_data,
            nbins=60,
            labels={"x": f"{var} ({units})" if units else var},
            title=f"Distribution of {var}",
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", f"{np.mean(flat_data):.3f}")
        col2.metric("Std Dev", f"{np.std(flat_data):.3f}")
        col3.metric("Min", f"{np.min(flat_data):.3f}")
        col4.metric("Max", f"{np.max(flat_data):.3f}")

    with tab2:
        if time_dim is None:
            st.info("No time dimension detected — seasonal cycle unavailable.")
        else:
            times_raw = ds[time_dim].values
            try:
                months = [pd.Timestamp(t).month for t in times_raw]
                dims_to_mean = [d for d in [lat_dim, lon_dim] if d is not None]
                if dims_to_mean:
                    global_mean = da.mean(dim=dims_to_mean).values
                else:
                    global_mean = da.values

                seasonal_df = pd.DataFrame({"month": months, "value": global_mean})
                monthly_mean = seasonal_df.groupby("month")["value"].mean().reset_index()
                monthly_std = seasonal_df.groupby("month")["value"].std().reset_index()

                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                monthly_mean["month_name"] = monthly_mean["month"].apply(lambda m: month_names[m - 1])

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=monthly_mean["month_name"],
                    y=monthly_mean["value"],
                    error_y=dict(type="data", array=monthly_std["value"].values),
                    name=var,
                ))
                units = da.attrs.get("units", "")
                fig.update_layout(
                    title="Seasonal Cycle (Global Mean)",
                    xaxis_title="Month",
                    yaxis_title=f"{var} ({units})" if units else var,
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.info("Could not parse time dimension as dates for seasonal analysis.")

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            if lat_dim:
                dims_for_lat = [d for d in da.dims if d != lat_dim]
                lat_profile = da.mean(dim=dims_for_lat).values
                lats = ds[lat_dim].values
                units = da.attrs.get("units", "")
                fig_lat = go.Figure(go.Scatter(
                    x=lat_profile,
                    y=lats,
                    mode="lines",
                    fill="tozerox",
                ))
                fig_lat.update_layout(
                    title="Zonal Mean Profile",
                    xaxis_title=f"{var} ({units})" if units else var,
                    yaxis_title="Latitude (°)",
                    height=400,
                )
                st.plotly_chart(fig_lat, use_container_width=True)
            else:
                st.info("No latitude dimension detected.")

        with col2:
            if lon_dim:
                dims_for_lon = [d for d in da.dims if d != lon_dim]
                lon_profile = da.mean(dim=dims_for_lon).values
                lons = ds[lon_dim].values
                units = da.attrs.get("units", "")
                fig_lon = go.Figure(go.Scatter(
                    x=lons,
                    y=lon_profile,
                    mode="lines",
                    fill="tozeroy",
                ))
                fig_lon.update_layout(
                    title="Meridional Mean Profile",
                    xaxis_title="Longitude (°)",
                    yaxis_title=f"{var} ({units})" if units else var,
                    height=400,
                )
                st.plotly_chart(fig_lon, use_container_width=True)
            else:
                st.info("No longitude dimension detected.")


def correlation_view(ds: xr.Dataset):
    st.subheader("🔗 Variable Correlation")
    vars_list = list(ds.data_vars)
    if len(vars_list) < 2:
        st.info("This dataset has only one variable. Upload a multi-variable dataset to see correlations.")
        return

    col1, col2 = st.columns(2)
    with col1:
        var_x = st.selectbox("X variable", vars_list, key="corr_x")
    with col2:
        var_y = st.selectbox("Y variable", [v for v in vars_list if v != var_x], key="corr_y")

    da_x = ds[var_x]
    da_y = ds[var_y]

    lat_x, lon_x, time_x = detect_dims(ds, var_x)
    lat_y, lon_y, time_y = detect_dims(ds, var_y)

    dims_x = [d for d in [lat_x, lon_x] if d is not None]
    dims_y = [d for d in [lat_y, lon_y] if d is not None]

    if dims_x:
        series_x = da_x.mean(dim=dims_x).values.flatten()
    else:
        series_x = da_x.values.flatten()

    if dims_y:
        series_y = da_y.mean(dim=dims_y).values.flatten()
    else:
        series_y = da_y.values.flatten()

    min_len = min(len(series_x), len(series_y))
    series_x = series_x[:min_len]
    series_y = series_y[:min_len]

    mask = ~np.isnan(series_x) & ~np.isnan(series_y)
    series_x = series_x[mask]
    series_y = series_y[mask]

    corr = np.corrcoef(series_x, series_y)[0, 1]
    st.metric("Pearson Correlation", f"{corr:.4f}")

    units_x = da_x.attrs.get("units", "")
    units_y = da_y.attrs.get("units", "")

    fig = px.scatter(
        x=series_x,
        y=series_y,
        labels={
            "x": f"{var_x} ({units_x})" if units_x else var_x,
            "y": f"{var_y} ({units_y})" if units_y else var_y,
        },
        trendline="ols",
        title=f"Scatter: {var_x} vs {var_y}",
    )
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)


def main():
    SCENARIOS = ["Temperature & Precipitation", "Sea Surface Temperature", "Atmospheric Circulation"]

    if "dataset" not in st.session_state:
        with st.spinner("Loading sample climate data..."):
            st.session_state["dataset"] = generate_sample_dataset(SCENARIOS[0])
            st.session_state["dataset_name"] = SCENARIOS[0]

    with st.sidebar:
        st.header("Data Source")
        data_source = st.radio("Choose data source", ["Sample Dataset", "Upload NetCDF File"])

        ds = None

        if data_source == "Sample Dataset":
            scenario = st.selectbox(
                "Sample scenario",
                SCENARIOS,
                index=SCENARIOS.index(st.session_state.get("dataset_name", SCENARIOS[0]))
                if st.session_state.get("dataset_name") in SCENARIOS else 0,
            )
            if scenario != st.session_state.get("dataset_name"):
                with st.spinner(f"Loading {scenario}..."):
                    st.session_state["dataset"] = generate_sample_dataset(scenario)
                    st.session_state["dataset_name"] = scenario
                st.rerun()

        else:
            uploaded_file = st.file_uploader(
                "Upload a NetCDF file (.nc, .nc4)",
                type=["nc", "nc4"],
                help="Upload a NetCDF climate data file to explore it interactively.",
            )
            if uploaded_file is not None:
                with st.spinner("Loading NetCDF file..."):
                    try:
                        ds = load_netcdf(uploaded_file.read(), uploaded_file.name)
                        st.session_state["dataset"] = ds
                        st.session_state["dataset_name"] = uploaded_file.name
                        st.success(f"Loaded: {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Failed to load file: {e}")

        if "dataset" in st.session_state:
            st.divider()
            st.write(f"**Active dataset:** {st.session_state.get('dataset_name', 'Unknown')}")
            if st.button("Clear Dataset"):
                del st.session_state["dataset"]
                del st.session_state["dataset_name"]
                st.rerun()

    ds = st.session_state["dataset"]
    dataset_info(ds)

    st.divider()
    tab_map, tab_ts, tab_stats, tab_corr = st.tabs(
        ["🗺️ Spatial Map", "📈 Time Series", "📊 Statistics", "🔗 Correlation"]
    )

    with tab_map:
        map_view(ds)

    with tab_ts:
        time_series_view(ds)

    with tab_stats:
        statistics_view(ds)

    with tab_corr:
        correlation_view(ds)


if __name__ == "__main__":
    main()
