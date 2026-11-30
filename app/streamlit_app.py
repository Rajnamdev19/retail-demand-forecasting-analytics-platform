"""Retail Demand Intelligence Streamlit application."""

import datetime
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.dashboard_utils import (  # noqa: E402
    DashboardInputError,
    check_api_status,
    forecast_csv_bytes,
    validate_batch_csv,
)
from pipeline_lib import (  # noqa: E402
    ACTIVE_STAGE6_MODEL_DIR,
    ACTIVE_STAGE6_RUN_ID,
    FEATURE_NAMES_PATH,
    FINAL_PIPELINE_PATH,
    MODEL_METADATA_PATH,
    N_ITEMS,
    N_STORES,
    RAW_DATA_FILE,
    REPORTS_DIR,
    verify_model_artifacts,
)

logger = logging.getLogger(__name__)
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
RUN_ID = ACTIVE_STAGE6_RUN_ID
STAGE6_METADATA_PATH = ACTIVE_STAGE6_MODEL_DIR / "model_metadata.json"
MODEL_NAME = "LightGBM"
NAVIGATION = (
    "Executive Overview",
    "Demand Forecasting",
    "Batch Forecasting",
    "Model Intelligence",
)

st.set_page_config(
    page_title="Retail Demand Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --navy: #102a43;
        --navy-soft: #243f5a;
        --blue: #2874a6;
        --teal: #148a8a;
        --ink: #172b3a;
        --muted: #647789;
        --line: #dce5ec;
        --canvas: #f3f6f9;
        --surface: #ffffff;
    }
    [data-testid="stAppViewContainer"] { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
    #MainMenu, footer {
        visibility: hidden;
        height: 0;
    }
    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--line);
        width: 16rem !important;
        min-width: 16rem !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
    .block-container { max-width: 1440px; padding: 1.35rem 2rem 2.5rem; }
    html, body, [class*="st-"] {
        font-family: Inter, "Segoe UI", Arial, sans-serif;
        color: var(--ink);
    }
    h1, h2, h3 { color: var(--navy); letter-spacing: -0.025em; }
    h1 { font-size: 1.72rem !important; font-weight: 650 !important; }
    h2 { font-size: 1.32rem !important; font-weight: 640 !important; }
    h3 { font-size: 1.02rem !important; font-weight: 630 !important; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    .brand-lockup { display: flex; align-items: center; gap: 0.8rem; margin: 0.1rem 0 1.15rem; }
    .brand-mark {
        display: grid; place-items: center; width: 2.35rem; height: 2.35rem;
        border-radius: 6px; background: var(--navy); color: white;
        font-size: 0.82rem; font-weight: 700; letter-spacing: 0.04em;
    }
    .brand-name { color: var(--navy); font-size: 1.02rem; font-weight: 680; line-height: 1.2; }
    .brand-subtitle { color: var(--muted); font-size: 0.73rem; margin-top: 0.2rem; }
    .eyebrow {
        color: var(--teal); font-size: 0.72rem; font-weight: 700;
        letter-spacing: 0.12em; text-transform: uppercase;
    }
    .page-heading {
        color: var(--navy); font-size: 1.62rem; font-weight: 680;
        letter-spacing: -0.035em; margin: 0.25rem 0 0.2rem;
    }
    .page-description { color: var(--muted); font-size: 0.92rem; margin: 0 0 1.2rem; }
    .section-label {
        color: var(--navy); font-size: 0.76rem; font-weight: 700;
        letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.5rem;
    }
    .status-line {
        display: flex; align-items: center; gap: 0.45rem; color: var(--muted);
        font-size: 0.78rem; margin: 0.4rem 0 0.8rem;
    }
    .status-dot { display: inline-block; width: 0.48rem; height: 0.48rem; border-radius: 50%; }
    .status-ok { background: #18866b; }
    .status-warn { background: #c58a27; }
    .status-bad { background: #b94a48; }
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--line); border-radius: 5px;
        padding: 0.9rem 1rem; box-shadow: 0 1px 2px rgba(16, 42, 67, 0.035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: 0.78rem; }
    [data-testid="stMetricValue"] { color: var(--navy); font-size: 1.45rem; font-weight: 670; }
    [data-testid="stForm"], [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        border-radius: 5px;
    }
    [data-testid="stForm"] {
        background: var(--surface); border: 1px solid var(--line); padding: 1rem 1.05rem 0.55rem;
    }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 0.2rem; }
    [data-testid="stRadio"] label {
        border-radius: 5px; padding: 0.38rem 0.5rem; color: var(--navy-soft);
    }
    [data-testid="stRadio"] label:has(input:checked) {
        background: #eaf2f8; color: var(--navy); font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
        gap: 0.55rem; padding: 0.48rem 0.65rem; border: 1px solid transparent;
        border-left: 3px solid transparent; border-radius: 4px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        display: none;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
        background: #f5f8fa;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
        background: #eaf2f8; border-left-color: var(--teal); color: var(--navy);
        font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:focus-within {
        outline: 2px solid #8fc7c4; outline-offset: 1px;
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        background: var(--surface); border: 1px solid var(--line);
    }
    [data-testid="stButton"] > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 5px; border: 1px solid var(--navy); background: var(--navy);
        color: white; font-weight: 620; min-height: 2.55rem;
    }
    [data-testid="stButton"] > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        background: var(--navy-soft); border-color: var(--navy-soft); color: white;
    }
    [data-testid="stDownloadButton"] > button {
        border-radius: 5px; border: 1px solid var(--line); color: var(--navy);
        background: white; font-weight: 600;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: white; border: 1px dashed #9eb4c5; border-radius: 6px;
    }
    [data-testid="stAlert"] { border-radius: 5px; }
    [data-testid="stDivider"] { border-color: var(--line); }
    @media (max-width: 760px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .page-heading { font-size: 1.4rem; }
    }
    @media (max-width: 1024px) {
        [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]),
        [data-testid="stHorizontalBlock"]:has([data-testid="stForm"]) {
            flex-wrap: wrap !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"])
        > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has([data-testid="stForm"])
        > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _load_model_cached(
    pipeline_path: str,
    feature_names_path: str,
    metadata_path: str,
    artifact_signature: tuple,
):
    del artifact_signature
    metadata = verify_model_artifacts(
        pipeline_path,
        feature_names_path,
        metadata_path,
    )
    feature_names = joblib.load(feature_names_path)
    if not isinstance(feature_names, (list, tuple, np.ndarray)):
        raise ValueError("The Stage 6 feature-name artifact must contain a sequence.")
    model = joblib.load(pipeline_path)
    regressor = getattr(model, "named_steps", {}).get("regressor")
    if (
        metadata.get("best_model") != MODEL_NAME
        or regressor is None
        or not type(regressor).__module__.startswith("lightgbm")
        or not hasattr(regressor, "booster_")
    ):
        raise ValueError("The verified Stage 6 artifact is not a fitted LightGBM pipeline.")
    return model


def load_local_model():
    try:
        paths = (FINAL_PIPELINE_PATH, FEATURE_NAMES_PATH, MODEL_METADATA_PATH)
        signature = tuple(
            (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
            for path in paths
        )
        model = _load_model_cached(
            str(FINAL_PIPELINE_PATH),
            str(FEATURE_NAMES_PATH),
            str(MODEL_METADATA_PATH),
            signature,
        )
        return model, None
    except (OSError, ValueError, TypeError, AttributeError, EOFError) as exc:
        logger.warning(
            "Could not load verified forecasting pipeline from %s: %s",
            FINAL_PIPELINE_PATH,
            exc,
        )
        return None, f"The Stage 6 model is unavailable or failed integrity verification: {exc}"


@st.cache_data
def _load_json_cached(path: str, modified_ns: int) -> dict:
    del modified_ns
    with Path(path).open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def load_json(path: Path) -> tuple[dict | None, str | None]:
    if not path.is_file():
        return None, f"Required report is not available: {path}."
    try:
        return _load_json_cached(str(path), path.stat().st_mtime_ns), None
    except (OSError, json.JSONDecodeError, ValueError):
        logger.exception("Could not read JSON report at %s", path)
        return None, f"Could not read report {path.name}."


@st.cache_data(ttl=15)
def check_api(api_url: str) -> tuple[bool, str]:
    return check_api_status(api_url)


@st.cache_data
def _load_history_cached(
    data_path: str,
    modified_ns: int,
    store: int,
    item: int,
    before_date: str,
) -> pd.DataFrame:
    del modified_ns
    history = pd.read_csv(
        data_path,
        usecols=["date", "store", "item", "sales"],
        parse_dates=["date"],
    )
    history = history.loc[
        (history["store"] == store)
        & (history["item"] == item)
        & (history["date"] < pd.Timestamp(before_date))
    ]
    return history.sort_values("date").tail(365)


def load_history(store: int, item: int, before_date: datetime.date) -> pd.DataFrame | None:
    if not RAW_DATA_FILE.is_file():
        return None
    try:
        stat = RAW_DATA_FILE.stat()
        return _load_history_cached(
            str(RAW_DATA_FILE),
            stat.st_mtime_ns,
            store,
            item,
            before_date.isoformat(),
        )
    except (OSError, ValueError, pd.errors.ParserError):
        logger.exception("Could not load local demand history from %s", RAW_DATA_FILE)
        return None


def is_lightgbm_champion(model, metadata: dict) -> bool:
    if not model or metadata.get("best_model") != MODEL_NAME:
        return False
    regressor = getattr(model, "named_steps", {}).get("regressor")
    return (
        regressor is not None
        and type(regressor).__module__.startswith("lightgbm")
        and hasattr(regressor, "booster_")
    )


def _response_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"API returned status {response.status_code}."
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, dict):
        detail = detail.get("message", str(detail))
    if isinstance(detail, list):
        detail = "; ".join(str(item) for item in detail[:3])
    return f"API rejected the request ({response.status_code}): {detail}"


def _fallback_prediction(model, record: dict) -> dict:
    dataframe = pd.DataFrame([record])
    prediction = float(np.clip(model.predict(dataframe)[0], 0, None))
    if not np.isfinite(prediction):
        raise ValueError("The loaded model returned a non-finite forecast.")
    feature_engineer = model.named_steps["features"]
    lookup = feature_engineer.store_item_mean_
    matches = lookup.loc[
        (lookup["store"] == record["store"]) & (lookup["item"] == record["item"]),
        "store_item_mean",
    ]
    baseline = (
        float(matches.iloc[0]) if not matches.empty else float(feature_engineer.global_mean_)
    )
    ratio = prediction / baseline if baseline > 0 else None
    demand_level = (
        "Unknown"
        if ratio is None
        else "Low"
        if ratio < 0.8
        else "High"
        if ratio > 1.2
        else "Normal"
    )
    return {"predicted_sales": round(prediction, 2), "demand_level": demand_level}


def predict_single(record: dict, model) -> tuple[dict | None, str | None, str | None]:
    try:
        response = requests.post(f"{API_URL}/predict", json=record, timeout=(3, 10))
    except requests.RequestException:
        if model is None:
            return None, "API is unavailable and no local champion model is loaded.", None
        try:
            return _fallback_prediction(model, record), None, "Local model (API unavailable)"
        except (ValueError, KeyError, TypeError):
            logger.exception("Local fallback prediction failed")
            return None, "The local model could not produce a forecast.", None

    if not response.ok:
        if response.status_code == 503 and model is not None:
            try:
                return _fallback_prediction(model, record), None, "Local model (API model not ready)"
            except (ValueError, KeyError, TypeError):
                logger.exception("Local fallback prediction failed while the API model was not ready")
                return None, "The local model could not produce a forecast.", None
        return None, _response_detail(response), None
    try:
        result = response.json()
        prediction = float(result["predicted_sales"])
        if not np.isfinite(prediction) or prediction < 0:
            raise ValueError("API returned an invalid predicted_sales value.")
        return result, None, "FastAPI"
    except (ValueError, KeyError, TypeError):
        logger.exception("API returned an invalid single prediction response")
        return None, "The API returned an invalid forecast response.", None


def _plot_layout(figure: go.Figure, height: int = 410) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 16, "r": 18, "t": 38, "b": 12},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "color": "#243f5a", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#102a43", "font_color": "white"},
    )
    figure.update_xaxes(showgrid=False, linecolor="#dce5ec", zeroline=False)
    figure.update_yaxes(
        showgrid=True,
        gridcolor="#e8eef3",
        gridwidth=1,
        linecolor="#dce5ec",
        zeroline=False,
    )
    return figure


def render_forecast_chart(
    store: int,
    item: int,
    start_date: datetime.date,
    horizon_days: int,
    predictions: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    dates = pd.date_range(start=start_date, periods=horizon_days, freq="D")
    forecast_inputs = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "store": store, "item": item}
    )
    predictions = np.asarray(predictions, dtype=float)
    if len(predictions) != len(forecast_inputs):
        raise ValueError("The forecast count does not match the selected horizon.")
    predictions = np.clip(predictions, 0, None)
    if not np.isfinite(predictions).all():
        raise ValueError("The loaded model returned non-finite forecast values.")

    figure = go.Figure()
    history = load_history(store, item, start_date)
    if history is not None and not history.empty:
        figure.add_trace(
            go.Scatter(
                x=history["date"],
                y=history["sales"],
                mode="lines",
                name="Observed demand",
                line={"color": "#8fa2b2", "width": 1.5},
                hovertemplate="%{x|%d %b %Y}<br>Actual: %{y:,.0f} units<extra></extra>",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=predictions,
            mode="lines",
            name="LightGBM forecast",
            line={"color": "#148a8a", "width": 2.5},
            hovertemplate="%{x|%d %b %Y}<br>Forecast: %{y:,.2f} units<extra></extra>",
        )
    )
    figure.update_layout(
        title={"text": f"Store {store} / Item {item}", "x": 0.02, "font": {"size": 15}},
        yaxis_title="Units per day",
        xaxis_title="",
    )
    _plot_layout(figure, height=440)
    st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})
    return forecast_inputs, predictions


def render_branding(api_ok: bool, model_ok: bool, api_status: str) -> None:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-mark">RD</div>
          <div>
            <div class="brand-name">Retail Demand Intelligence</div>
            <div class="brand-subtitle">Retail Demand Forecasting and Analytics Platform</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.radio(
        "Sections",
        NAVIGATION,
        label_visibility="collapsed",
        key="active_section",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        '<div class="section-label">SYSTEM STATUS</div>',
        unsafe_allow_html=True,
    )
    model_class = "status-ok" if model_ok else "status-bad"
    model_text = "LightGBM champion loaded" if model_ok else "Champion model unavailable"
    api_class = (
        "status-ok"
        if api_ok
        else "status-bad"
        if api_status == "API unreachable"
        else "status-warn"
    )
    api_text = api_status
    st.sidebar.markdown(
        f'<div class="status-line"><span class="status-dot {model_class}"></span>{model_text}</div>'
        f'<div class="status-line"><span class="status-dot {api_class}"></span>{api_text}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Project owner · Raj Namdev")


def render_page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<div class="page-heading">{title}</div>'
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True,
    )


def render_overview(
    model_ok: bool,
    api_ok: bool,
    metadata: dict,
    test_metrics: dict,
) -> None:
    render_page_heading(
        "EXECUTIVE OVERVIEW",
        "Retail demand, clearly in view.",
        "A forecasting workspace for daily demand across the 10-store, 50-item portfolio.",
    )
    status_text = (
        "Ready"
        if model_ok
        else "API available"
        if api_ok
        else "Unavailable"
    )
    model_name = (
        MODEL_NAME
        if model_ok
        else "API-backed"
        if api_ok
        else "Unavailable"
    )
    model_cols = st.columns(2)
    model_cols[0].metric("Active model", model_name)
    model_cols[1].metric("Status", status_text)
    coverage_cols = st.columns(2)
    coverage_cols[0].metric("Stores covered", f"{N_STORES}")
    coverage_cols[1].metric("Items covered", f"{N_ITEMS}")

    st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">HELD-OUT TEST PERFORMANCE</div>', unsafe_allow_html=True)
    metric_rows = [st.columns(2), st.columns(2)]
    for index, (label, key) in enumerate(
        zip(
            ("SMAPE", "MAE", "RMSE", "R²"),
            ("smape", "mae", "rmse", "r2"),
            strict=True,
        )
    ):
        value = test_metrics.get(key, metadata.get(f"test_{key}"))
        metric_rows[index // 2][index % 2].metric(
            label,
            f"{float(value):.4f}" if value is not None else "Unavailable",
        )
    st.caption(
        "Historical evaluation only. The held-out test period has been reused in earlier project "
        "analysis; it is not an untouched estimate of future production performance."
    )

    left, right = st.columns([1.45, 1])
    with left:
        st.subheader("A focused forecasting workflow")
        st.write(
            "Retail Demand Intelligence combines a point-in-time feature pipeline with a "
            "validation-selected LightGBM model. Use the forecasting workspaces to score a "
            "single store-item series or a validated CSV batch."
        )
    with right:
        st.subheader("Coverage and operating context")
        st.markdown(
            "- **Forecast grain:** one store, one item, one calendar day\n"
            "- **Portfolio coverage:** 10 stores × 50 items\n"
            "- **Serving:** FastAPI with local champion fallback for single forecasts\n"
            "- **Project owner:** Raj Namdev"
        )
    if not model_ok and not api_ok:
        st.warning(
            f"{metadata.get('_model_error', 'The fitted model could not be loaded.')}"
            " Set `MODEL_ARTIFACT_DIR` to the authorized Stage 6 artifact directory."
        )


def render_demand_forecasting(model, model_ok: bool, api_ok: bool) -> None:
    render_page_heading(
        "DEMAND FORECASTING",
        "Forecast a store-item series",
        "Set the forecast context, generate a daily outlook, then inspect or export the result.",
    )
    control_col, chart_col = st.columns([0.85, 2.15], gap="large")
    with control_col:
        st.markdown('<div class="section-label">FORECAST PARAMETERS</div>', unsafe_allow_html=True)
        with st.form("single_forecast_form"):
            forecast_date = st.date_input(
                "Forecast start date",
                value=datetime.date(2018, 1, 15),
                min_value=datetime.date(2013, 1, 1),
                max_value=datetime.date(2020, 12, 31),
            )
            store = st.selectbox("Store", range(1, N_STORES + 1))
            item = st.selectbox("Item", range(1, N_ITEMS + 1))
            horizon = st.select_slider(
                "Forecast horizon",
                options=[7, 14, 30, 60, 90],
                value=30,
                format_func=lambda days: f"{days} days",
            )
            submitted = st.form_submit_button(
                "Generate forecast",
                type="primary",
                use_container_width=True,
                disabled=not (model_ok or api_ok),
            )
        st.caption("Model pipeline accepts daily dates from the supported historical range.")

    request_key = "single_forecast_result"
    if submitted:
        record = {"date": forecast_date.isoformat(), "store": int(store), "item": int(item)}
        result, error, source = predict_single(record, model)
        if error:
            st.session_state.pop(request_key, None)
            st.error(error)
        else:
            st.session_state[request_key] = {
                "record": record,
                "horizon": int(horizon),
                "result": result,
                "source": source,
            }

    forecast_state = st.session_state.get(request_key)
    if not model_ok and not api_ok:
        with chart_col:
            st.info("Forecasting requires either a ready API or a loaded local champion.")
        return
    if not forecast_state:
        with chart_col:
            st.markdown('<div class="section-label">FORECAST PREVIEW</div>', unsafe_allow_html=True)
            st.info("Choose the series and forecast horizon, then generate an outlook.")
        return

    record = forecast_state["record"]
    horizon_days = forecast_state["horizon"]
    try:
        with chart_col:
            forecast_dates = pd.date_range(
                start=record["date"],
                periods=horizon_days,
                freq="D",
            )
            forecast_inputs = pd.DataFrame(
                {
                    "date": forecast_dates.strftime("%Y-%m-%d"),
                    "store": record["store"],
                    "item": record["item"],
                }
            )
            if model is not None:
                predictions = np.clip(model.predict(forecast_inputs), 0, None)
            else:
                batch_predictions, error = _predict_batch_via_api(
                    forecast_inputs.to_csv(index=False).encode("utf-8"),
                    "forecast_horizon.csv",
                )
                if error:
                    st.error(error)
                    return
                if batch_predictions is None or len(batch_predictions) != horizon_days:
                    st.error("The API did not return one forecast for every horizon date.")
                    return
                predictions = np.array(
                    [float(item["predicted_sales"]) for item in batch_predictions],
                    dtype=float,
                )
            forecast_inputs, predictions = render_forecast_chart(
                record["store"],
                record["item"],
                datetime.date.fromisoformat(record["date"]),
                horizon_days,
                predictions,
            )
            st.caption(
                f"Forecast generated via {forecast_state['source']}. "
                "Observed history is shown only for dates before the forecast start."
            )
            result = forecast_state["result"]
            summary_cols = st.columns(2)
            summary_cols[0].metric(
                "First-day forecast", f"{float(result['predicted_sales']):,.2f} units"
            )
            summary_cols[1].metric("Horizon total", f"{float(predictions.sum()):,.1f} units")
            average_col = st.columns(1)[0]
            average_col.metric("Daily average", f"{float(predictions.mean()):,.2f} units")
            export = forecast_inputs.assign(predicted_sales=np.round(predictions, 2))
            st.download_button(
                "Download forecast CSV",
                data=forecast_csv_bytes(export),
                file_name=f"forecast_store{record['store']}_item{record['item']}.csv",
                mime="text/csv",
            )
            if not RAW_DATA_FILE.is_file():
                st.caption("Local actual-demand history is unavailable; the chart shows forecasts only.")
            if forecast_state["source"] == "Local model (API unavailable)":
                st.warning("The API was unreachable. This forecast was generated by the loaded local model.")
    except (ValueError, KeyError, TypeError):
        logger.exception("Could not render the forecast visualization")
        with chart_col:
            st.error("The forecast was returned, but its chart could not be rendered.")


def _predict_batch_via_api(contents: bytes, filename: str) -> tuple[list[dict] | None, str | None]:
    try:
        response = requests.post(
            f"{API_URL}/predict/batch",
            files={"file": (filename, contents, "text/csv")},
            timeout=(5, 180),
        )
    except requests.RequestException:
        return None, "API unavailable"
    if not response.ok:
        return None, _response_detail(response)
    try:
        payload = response.json()
        predictions = payload["predictions"]
        if payload["total_processed"] != len(predictions):
            raise ValueError("API response row count does not match.")
        values = [float(item["predicted_sales"]) for item in predictions]
        if not np.isfinite(values).all() or any(value < 0 for value in values):
            raise ValueError("API response contains invalid predictions.")
        return predictions, None
    except (ValueError, KeyError, TypeError):
        logger.exception("API returned an invalid batch prediction response")
        return None, "The API returned an invalid batch forecast response."


def _predict_batch_locally(model, dataframe: pd.DataFrame) -> list[dict]:
    inputs = dataframe[["date", "store", "item"]]
    predictions = np.clip(model.predict(inputs), 0, None)
    if not np.isfinite(predictions).all():
        raise ValueError("The loaded model returned non-finite forecast values.")
    results = []
    feature_engineer = model.named_steps["features"]
    lookup = feature_engineer.store_item_mean_
    for row, prediction in zip(inputs.to_dict(orient="records"), predictions, strict=True):
        matches = lookup.loc[
            (lookup["store"] == row["store"]) & (lookup["item"] == row["item"]),
            "store_item_mean",
        ]
        baseline = (
            float(matches.iloc[0]) if not matches.empty else float(feature_engineer.global_mean_)
        )
        ratio = float(prediction) / baseline if baseline > 0 else None
        level = (
            "Unknown"
            if ratio is None
            else "Low"
            if ratio < 0.8
            else "High"
            if ratio > 1.2
            else "Normal"
        )
        results.append({"predicted_sales": round(float(prediction), 2), "demand_level": level})
    return results


def render_batch_forecasting(model, model_ok: bool, api_ok: bool) -> None:
    render_page_heading(
        "BATCH FORECASTING",
        "Score a file of forecast requests",
        "Upload a structured CSV, review the validated rows, and download forecasts for every record.",
    )
    intro, limit_col = st.columns([1.5, 1])
    with intro:
        st.markdown('<div class="section-label">INPUT SCHEMA</div>', unsafe_allow_html=True)
        st.markdown("Required columns: `date`, `store`, `item`")
        st.caption(
            "Use ISO dates (`YYYY-MM-DD`), store IDs 1–10, and item IDs 1–50. "
            "Extra columns are preserved."
        )
    with limit_col:
        st.markdown('<div class="section-label">UPLOAD LIMITS</div>', unsafe_allow_html=True)
        st.caption("Same limits as the API: 10 MiB and 50,000 rows by default.")

    uploaded_file = st.file_uploader(
        "Drop a CSV file here or browse",
        type=["csv"],
        help="The dashboard validates every forecast row before sending it to the API.",
    )
    if uploaded_file is None:
        st.info("Upload a CSV with the required columns to begin.")
        return

    contents = uploaded_file.getvalue()
    signature = hashlib.sha256(contents).hexdigest()
    if st.session_state.get("batch_signature") != signature:
        st.session_state["batch_signature"] = signature
        st.session_state.pop("batch_result", None)
    try:
        dataframe = validate_batch_csv(contents)
    except (DashboardInputError, ValueError) as exc:
        st.error(str(exc))
        return

    preview_col, details_col = st.columns([1.5, 1])
    with preview_col:
        st.markdown('<div class="section-label">VALIDATED PREVIEW</div>', unsafe_allow_html=True)
        st.dataframe(dataframe.head(10), hide_index=True, use_container_width=True)
    with details_col:
        st.metric("Valid records", f"{len(dataframe):,}")
        st.caption(f"File: {uploaded_file.name}")
        if len(dataframe) > 10:
            st.caption(f"Showing 10 of {len(dataframe):,} validated rows.")

    run_col, _ = st.columns([1, 3])
    with run_col:
        execute = st.button(
            "Generate batch forecasts",
            type="primary",
            disabled=not (model_ok or api_ok),
            use_container_width=True,
        )
    if not model_ok and not api_ok:
        st.warning("Batch forecasting requires either a ready API or a loaded local champion.")
        return
    if execute:
        with st.spinner(f"Forecasting {len(dataframe):,} validated rows…"):
            predictions, error = _predict_batch_via_api(contents, uploaded_file.name)
            source = "FastAPI"
            if error == "API unavailable" or (
                error is not None and error.startswith("API rejected the request (503)")
            ):
                if model is None:
                    st.error(error)
                    return
                try:
                    predictions = _predict_batch_locally(model, dataframe)
                    source = (
                        "Local model (API model not ready)"
                        if error != "API unavailable"
                        else "Local model (API unavailable)"
                    )
                except (ValueError, KeyError, TypeError):
                    logger.exception("Local batch fallback failed")
                    st.error("The API is unavailable and the local model could not score this file.")
                    return
            elif error:
                st.error(error)
                return

            if predictions is None or len(predictions) != len(dataframe):
                st.error("The forecast response did not contain one result for every input row.")
                return
            results = dataframe.copy()
            results["predicted_sales"] = [
                round(float(item["predicted_sales"]), 2) for item in predictions
            ]
            results["demand_level"] = [item["demand_level"] for item in predictions]
            st.session_state["batch_result"] = {
                "signature": signature,
                "data": results,
                "source": source,
            }

    result_state = st.session_state.get("batch_result")
    if result_state and result_state["signature"] == signature:
        results = result_state["data"]
        st.divider()
        st.markdown('<div class="section-label">FORECAST RESULTS</div>', unsafe_allow_html=True)
        summary = st.columns(2)
        summary[0].metric("Rows forecast", f"{len(results):,}")
        summary[1].metric("Total predicted units", f"{results['predicted_sales'].sum():,.1f}")
        average_col = st.columns(1)[0]
        average_col.metric("Average per row", f"{results['predicted_sales'].mean():,.2f}")
        st.caption(f"Results produced by {result_state['source']}.")
        st.dataframe(results, hide_index=True, use_container_width=True)
        st.download_button(
            "Download forecast results",
            data=forecast_csv_bytes(results),
            file_name="retail_demand_forecasts.csv",
            mime="text/csv",
        )


def _load_test_metrics(metadata: dict) -> dict:
    report_path = REPORTS_DIR / "stage6" / RUN_ID / "champion_test_metrics.json"
    report, _ = load_json(report_path)
    if report:
        return report
    return {
        "smape": metadata.get("test_smape"),
        "mae": metadata.get("test_mae"),
        "rmse": metadata.get("test_rmse"),
        "r2": metadata.get("test_r2"),
        "bias_pct": metadata.get("test_bias_pct"),
    }


def _feature_importance(model) -> pd.DataFrame:
    regressor = model.named_steps["regressor"]
    booster = regressor.booster_
    names = list(model.named_steps["preprocessor"].get_feature_names_out())
    gain = booster.feature_importance(importance_type="gain")
    if len(names) != len(gain):
        raise ValueError("LightGBM feature names do not align with its gain values.")
    total_gain = float(np.sum(gain))
    if not np.isfinite(gain).all() or total_gain <= 0:
        raise ValueError("LightGBM returned invalid gain importance values.")
    frame = pd.DataFrame(
        {
            "feature": [name.replace("num__", "").replace("cat__", "") for name in names],
            "gain": gain,
            "share_pct": gain / total_gain * 100,
        }
    )
    return frame.sort_values("gain", ascending=False).head(12)


def render_model_intelligence(model, model_ok: bool, metadata: dict, test_metrics: dict) -> None:
    render_page_heading(
        "MODEL INTELLIGENCE",
        "Performance, importance, provenance",
        "Saved evaluation evidence and native importance from the fitted Stage 6 champion.",
    )
    metric_rows = [st.columns(2), st.columns(2)]
    for index, (label, key) in enumerate(
        zip(
            ("Test SMAPE", "Test MAE", "Test RMSE", "Test R²"),
            ("smape", "mae", "rmse", "r2"),
            strict=True,
        )
    ):
        value = test_metrics.get(key)
        metric_rows[index // 2][index % 2].metric(
            label,
            f"{float(value):.4f}" if value is not None else "Unavailable",
        )
    st.caption(
        "Historical test results are reported for transparency. Earlier project analysis reused "
        "the test period; these figures are not a fresh independent estimate."
    )

    importance_col, comparison_col = st.columns([1.05, 1.2], gap="large")
    with importance_col:
        st.subheader("LightGBM feature importance")
        if not model_ok:
            st.info(
                "The verified LightGBM model is not available. Saved Stage 6 metrics and "
                "validation comparisons remain available below."
            )
        else:
            try:
                importance = _feature_importance(model).sort_values("share_pct", ascending=True)
                figure = go.Figure(
                    go.Bar(
                        x=importance["share_pct"],
                        y=importance["feature"],
                        orientation="h",
                        marker={"color": "#2874a6"},
                        customdata=importance["gain"],
                        hovertemplate=(
                            "%{y}<br>Share of total gain: %{x:.2f}%"
                            "<br>Raw gain: %{customdata:,.0f}<extra></extra>"
                        ),
                    )
                )
                figure.update_layout(
                    xaxis_title="Share of total split gain",
                    yaxis_title="",
                    showlegend=False,
                )
                _plot_layout(figure, height=430)
                figure.update_xaxes(ticksuffix="%", rangemode="tozero")
                st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})
                st.caption(
                    "Native LightGBM gain importance from the loaded champion; global importance is "
                    "not a per-prediction explanation or a causal effect."
                )
            except (AttributeError, KeyError, ValueError):
                logger.exception("Could not read native LightGBM feature importance")
                st.warning("Feature importance is unavailable for the loaded LightGBM model.")

    with comparison_col:
        st.subheader("Validation model comparison")
        comparison_path = REPORTS_DIR / "stage6" / RUN_ID / "model_comparison.csv"
        try:
            comparison = pd.read_csv(comparison_path)
            required = {"model", "cv_smape", "val_smape"}
            if not required.issubset(comparison.columns):
                raise ValueError("The saved comparison report is missing required metric columns.")
            comparison = comparison.sort_values("val_smape")
            figure = go.Figure()
            for metric, label, color in (
                ("cv_smape", "CV SMAPE", "#8fa2b2"),
                ("val_smape", "Validation SMAPE", "#148a8a"),
            ):
                figure.add_trace(
                    go.Bar(
                        x=comparison["model"],
                        y=comparison[metric],
                        name=label,
                        marker_color=color,
                        hovertemplate="%{x}<br>" + label + ": %{y:.4f}%<extra></extra>",
                    )
                )
            figure.update_layout(
                barmode="group",
                yaxis_title="SMAPE (%) · lower is better",
                xaxis_title="",
                legend={"orientation": "h", "y": 1.14, "x": 0},
            )
            _plot_layout(figure, height=350)
            figure.update_yaxes(rangemode="tozero")
            st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})
            table_columns = [
                column
                for column in (
                    "model",
                    "cv_smape",
                    "val_smape",
                    "val_mae",
                    "val_rmse",
                    "val_r2",
                    "val_bias_pct",
                )
                if column in comparison.columns
            ]
            st.dataframe(
                comparison[table_columns].rename(
                    columns={
                        "model": "Model",
                        "cv_smape": "CV SMAPE",
                        "val_smape": "Validation SMAPE",
                        "val_mae": "Validation MAE",
                        "val_rmse": "Validation RMSE",
                        "val_r2": "Validation R²",
                        "val_bias_pct": "Validation bias (%)",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Champion selection used validation SMAPE only. The saved comparison contains "
                "XGBoost, LightGBM, and HistGradientBoosting."
            )
        except (OSError, pd.errors.ParserError, ValueError):
            logger.exception("Could not load the saved model comparison report")
            st.warning("The saved Stage 6 validation comparison is unavailable.")

    st.divider()
    st.subheader("Model provenance")
    provenance_cols = st.columns(4)
    provenance_cols[0].metric("Champion", metadata.get("best_model", "Unavailable"))
    provenance_cols[1].metric("Validation SMAPE", f"{metadata.get('val_smape', float('nan')):.4f}")
    provenance_cols[2].metric("CV folds", str(len(metadata.get("provenance", {}).get("cv_folds", []))))
    provenance_cols[3].metric("Training rows", f"{metadata.get('n_training_rows', 0):,}")
    st.markdown(
        "- **Selection:** lowest saved validation SMAPE among the three approved models.\n"
        "- **Validation window:** 2017-07-01 through 2017-09-30.\n"
        "- **Held-out test window:** 2017-10-01 through 2017-12-31.\n"
        "- **Feature process:** calendar and training-derived aggregates are transformed through "
        "the persisted point-in-time-aware pipeline."
    )
    provenance = metadata.get("provenance", {})
    with st.expander("Artifact and data provenance"):
        st.code(f"Run ID: {RUN_ID}\nPipeline: {FINAL_PIPELINE_PATH}", language="text")
        st.write(
            {
                "trained_at_utc": metadata.get("trained_at_utc"),
                "train_end_date": metadata.get("train_end_date"),
                "dataset_sha256": provenance.get("dataset", {}).get("sha256"),
                "pipeline_sha256": provenance.get("model_artifacts", {})
                .get("pipeline", {})
                .get("sha256"),
                "feature_names_sha256": provenance.get("model_artifacts", {})
                .get("feature_names", {})
                .get("sha256"),
            }
        )
    st.caption(
        "No SHAP plot is presented here. The visualization above is genuine native LightGBM gain "
        "importance, not SHAP."
    )


def main() -> None:
    model, model_error = load_local_model()
    metadata, metadata_error = load_json(STAGE6_METADATA_PATH)
    metadata = metadata or {}
    if metadata_error:
        logger.warning("%s", metadata_error)
    model_ok = is_lightgbm_champion(model, metadata)
    api_ok, api_status = check_api(API_URL)
    render_branding(api_ok, model_ok, api_status)
    model = model if model_ok else None
    if model is None:
        metadata["_model_error"] = model_error or "The champion model is unavailable."
    elif not model_ok:
        metadata["_model_error"] = (
            "The configured artifact does not identify a fitted LightGBM champion. "
            "Check MODEL_ARTIFACT_DIR and its metadata."
        )

    selected = st.session_state.get("active_section", NAVIGATION[0])
    test_metrics = _load_test_metrics(metadata)
    if selected == "Executive Overview":
        render_overview(model_ok, api_ok, metadata, test_metrics)
    elif selected == "Demand Forecasting":
        render_demand_forecasting(model, model_ok, api_ok)
    elif selected == "Batch Forecasting":
        render_batch_forecasting(model, model_ok, api_ok)
    else:
        render_model_intelligence(model, model_ok, metadata, test_metrics)


main()
