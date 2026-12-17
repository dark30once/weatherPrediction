import csv
import json
import logging
import os

logger = logging.getLogger(__name__)
import gspread
import pandas as pd
from google.oauth2.service_account import Credentials

SHEET_NAME = "NIR_Weather_Logs"
HEADERS = [
    "execution_time", "location", "data_source",
    "current_temp", "target_time", "predicted_temp", "predicted_rain_prob",
    "actual_precip_mm"
]
RETRAIN_TAB_NAME = "RETRAIN_LOGS"
RETRAIN_HEADERS = [
    "retrain_timestamp", "model_version", "location",
    "window_start", "window_end", "sample_count",
    "rain_pos_rate", "val_temp_mae", "val_rain_brier",
    "feature_importances"
]
RETRAIN_LOCAL_CSV = os.path.join("outputs", "retrain_history.csv")

SCOPES = [
    "".join(["https://", "www.", "googleapis.com", "/auth/spreadsheets"]),
    "".join(["https://", "www.", "googleapis.com", "/auth/drive"])
]


def _read_local_csv(path: str) -> pd.DataFrame:
    """Safely reads local CSVs even when legacy 7-column rows and new 8-column rows coexist."""
    if not os.path.exists(path):
        return pd.DataFrame()

    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return pd.DataFrame()
        for row in reader:
            if not row:
                continue
            if len(row) < len(HEADERS):
                row = row + ["0.0"] * (len(HEADERS) - len(row))
            rows.append(row[:len(HEADERS)])

    if not rows:
        return pd.DataFrame(columns=HEADERS)

    df = pd.DataFrame(rows, columns=HEADERS)
    for num_col in ["current_temp", "predicted_temp", "predicted_rain_prob", "actual_precip_mm"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)
    return df


def _get_spreadsheet():
    creds_dict = None

    try:
        import streamlit as st
        if "gcp_service_account" in st.secrets:
            creds_dict = dict(st.secrets["gcp_service_account"])
    except Exception as exc:
        logger.debug("Sheets lookup skipped: %s - %s", type(exc).__name__, exc)

    if creds_dict is None and os.environ.get("GCP_SERVICE_ACCOUNT_JSON"):
        creds_dict = json.loads(os.environ["GCP_SERVICE_ACCOUNT_JSON"])

    if creds_dict is None and os.path.exists("service_account.json"):
        with open("service_account.json", "r") as f:
            creds_dict = json.load(f)

    if creds_dict is None:
        return None, "No Google credentials found."

    if "private_key" in creds_dict:
        creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")

    creds = Credentials.from_service_account_info(creds_dict, scopes=SCOPES)
    client = gspread.authorize(creds)
    return client.open(SHEET_NAME), "OK"


def _get_or_create_tab(spreadsheet, tab_name: str):
    """Opens the town's worksheet tab, creating or upgrading headers to 8 columns if needed."""
    try:
        ws = spreadsheet.worksheet(tab_name)
        existing_headers = ws.row_values(1)
        if existing_headers and "actual_precip_mm" not in existing_headers:
            ws.update_cell(1, len(existing_headers) + 1, "actual_precip_mm")
        return ws
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=tab_name, rows=1000, cols=len(HEADERS))
        ws.append_row(HEADERS, value_input_option="USER_ENTERED")
        return ws


def _get_or_create_retrain_tab(spreadsheet):
    """Opens or creates the RETRAIN_LOGS worksheet tab for weekly model retrain metrics."""
    try:
        return spreadsheet.worksheet(RETRAIN_TAB_NAME)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=RETRAIN_TAB_NAME, rows=2000, cols=len(RETRAIN_HEADERS))
        ws.append_row(RETRAIN_HEADERS, value_input_option="USER_ENTERED")
        return ws


def append_forecast_records(records: list[dict], location: str) -> str:
    if not records:
        return "No records to save."

    loc_clean = location.lower().replace(" ", "_")
    tab_name = loc_clean.upper()
    local_csv_path = os.path.join("outputs", f"history_{loc_clean}.csv")

    new_df = pd.DataFrame(records).drop_duplicates(subset=["execution_time", "target_time"], keep="last")
    if "actual_precip_mm" not in new_df.columns:
        new_df["actual_precip_mm"] = 0.0

    # 1. Deduplicated & Schema-Normalized Local CSV Storage
    os.makedirs(os.path.dirname(local_csv_path), exist_ok=True)
    if os.path.exists(local_csv_path):
        existing_df = _read_local_csv(local_csv_path)
        combined_df = pd.concat([existing_df, new_df[HEADERS]], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["execution_time", "target_time"], keep="last")
        combined_df.to_csv(local_csv_path, index=False)
    else:
        new_df[HEADERS].to_csv(local_csv_path, index=False)

    # 2. Deduplicated Google Sheets Storage
    try:
        sh, msg = _get_spreadsheet()
        if sh is None:
            return f"Local CSV only ({msg})"
        ws = _get_or_create_tab(sh, tab_name)

        batch_exec_hour = str(new_df["execution_time"].iloc[0])[:13]
        existing_col_a = [str(v)[:13] for v in ws.col_values(1)[-60:]]
        if batch_exec_hour in existing_col_a:
            return f"Duplicate hourly batch skipped for [{tab_name}]!"

        rows = new_df[HEADERS].astype(str).values.tolist()
        ws.append_rows(rows, value_input_option="USER_ENTERED")
        return f"Synced to Google Sheets tab [{tab_name}]!"
    except Exception as e:
        return f"Google Sheets Error: {type(e).__name__} - {e}"


def load_forecast_history(location: str) -> pd.DataFrame:
    loc_clean = location.lower().replace(" ", "_")
    tab_name = loc_clean.upper()
    local_csv_path = os.path.join("outputs", f"history_{loc_clean}.csv")

    df = pd.DataFrame()
    try:
        sh, _ = _get_spreadsheet()
        if sh is not None:
            ws = sh.worksheet(tab_name)
            data = ws.get_all_records()
            if data:
                df = pd.DataFrame(data)
    except Exception as exc:
        logger.debug("Sheets lookup skipped: %s - %s", type(exc).__name__, exc)

    if df.empty and os.path.exists(local_csv_path):
        df = _read_local_csv(local_csv_path)

    if not df.empty:
        if "actual_precip_mm" not in df.columns:
            df["actual_precip_mm"] = 0.0
        else:
            df["actual_precip_mm"] = pd.to_numeric(df["actual_precip_mm"], errors="coerce").fillna(0.0)

        if {"execution_time", "target_time"}.issubset(df.columns):
            df["_exec_hr"] = df["execution_time"].astype(str).str[:13]
            df["_targ_hr"] = df["target_time"].astype(str).str[:13]
            df = (
                df.drop_duplicates(subset=["_exec_hr", "_targ_hr"], keep="last")
                .drop(columns=["_exec_hr", "_targ_hr"])
                .reset_index(drop=True)
            )

    return df


def append_retrain_record(record: dict) -> str:
    """Persists a single town's weekly retrain summary to Google Sheets (RETRAIN_LOGS) and local CSV."""
    row_values = [str(record.get(col, "")) for col in RETRAIN_HEADERS]

    # 1. Local CSV fallback / cache
    os.makedirs(os.path.dirname(RETRAIN_LOCAL_CSV), exist_ok=True)
    file_exists = os.path.exists(RETRAIN_LOCAL_CSV)
    with open(RETRAIN_LOCAL_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(RETRAIN_HEADERS)
        writer.writerow(row_values)

    # 2. Google Sheets sync
    try:
        sh, msg = _get_spreadsheet()
        if sh is None:
            return f"Saved locally only ({msg})"
        ws = _get_or_create_retrain_tab(sh)
        ws.append_row(row_values, value_input_option="USER_ENTERED")
        return f"Synced retrain log to [{RETRAIN_TAB_NAME}]!"
    except Exception as e:
        return f"Google Sheets Retrain Log Error: {type(e).__name__} - {e}"


def load_retrain_history(location: str | None = None) -> pd.DataFrame:
    """Loads weekly retrain metadata from Google Sheets (with local CSV fallback)."""
    df = pd.DataFrame()
    try:
        sh, _ = _get_spreadsheet()
        if sh is not None:
            ws = sh.worksheet(RETRAIN_TAB_NAME)
            records = ws.get_all_records()
            if records:
                df = pd.DataFrame(records)
    except Exception as exc:
        logger.debug("Sheets lookup skipped: %s - %s", type(exc).__name__, exc)

    if df.empty and os.path.exists(RETRAIN_LOCAL_CSV):
        df = pd.read_csv(RETRAIN_LOCAL_CSV)

    if df.empty:
        return pd.DataFrame(columns=RETRAIN_HEADERS)

    for num_col in ["sample_count", "rain_pos_rate", "val_temp_mae", "val_rain_brier"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)

    if location and "location" in df.columns:
        df = df[df["location"].astype(str).str.upper() == location.upper()].copy()

    return df
