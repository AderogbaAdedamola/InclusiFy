from pathlib import Path
import pandas as pd

from InclusiFy.old_scalfold.config import COLUMN_ALIASES, COUNTRIES, INDICATOR_COLUMNS, PROCESSED_DIR, RAW_DIR, TARGET_LEAKAGE_FIELDS

class DataSetupError(RuntimeError):
    """Actionable error for missing or incompatible input data."""


def _normalize_name(value):
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def expected_schema_text():
    return (
        "Required Findex fields (accepted aliases in parentheses): "
        "account (account/has_account), age, female, education (educ), "
        "income_quintile (inc_q), employment (emp_in), urban_rural or rural/urban, "
        "mobile_phone (mobile), internet, country (economy), survey_weight (wgt). "
        "Do not substitute account_fin, account_mob, debit-card, or wage-into-account fields. "
        "Country indicator columns: " + ", ".join(INDICATOR_COLUMNS) + "."
    )


def find_findex_path():
    for path in (RAW_DIR / "findex.csv", RAW_DIR / "findex.dta"):
        if path.is_file():
            return path
    raise DataSetupError(
        "Missing Findex microdata. Supply exactly one of data/raw/findex.csv or "
        "data/raw/findex.dta. " + expected_schema_text()
    )


def _read_findex(path, columns=None):
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, usecols=columns, low_memory=False) if columns else pd.read_csv(path, low_memory=False)
        return pd.read_stata(path, columns=columns, convert_categoricals=False) if columns else pd.read_stata(path, convert_categoricals=False)
    except ImportError as exc:
        raise DataSetupError(f"Could not read {path.relative_to(path.parents[1])}: install pyreadstat to load Stata files.") from exc


def _column_mapping(columns):
    normalized = {_normalize_name(col): col for col in columns}
    mapping = {}
    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if _normalize_name(alias) in normalized:
                mapping[standard] = normalized[_normalize_name(alias)]
                break
    return mapping


def _country_name(value):
    import re
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    try:
        numeric = float(text)
        if numeric.is_integer():
            text = str(int(numeric))
    except ValueError:
        pass
    compact = re.sub(r"[^A-Z0-9]", "", text)
    aliases = {
        "NGA": "NIGERIA", "566": "NIGERIA", "NIGERIA": "NIGERIA",
        "KEN": "KENYA", "404": "KENYA", "KENYA": "KENYA",
        "GHA": "GHANA", "288": "GHANA", "GHANA": "GHANA",
        "ZAF": "SOUTH AFRICA", "710": "SOUTH AFRICA", "SOUTHAFRICA": "SOUTH AFRICA",
        "RSA": "SOUTH AFRICA",
    }
    return aliases.get(compact, text)


def _yes_no(series, field, source_name):
    def convert(value):
        if pd.isna(value):
            return pd.NA
        text = str(value).strip().lower()
        if text in {"1", "1.0", "yes", "y", "true", "female", "woman", "urban", "employed", "has access"}:
            return 1
        if text in {"0", "0.0", "no", "n", "false", "male", "man", "not employed", "does not have access"}:
            return 0
        if text in {"2", "2.0"}:
            return 0
        if text in {"female", "woman"}:
            return 1
        if text in {"male", "man"}:
            return 0
        return pd.NA
    result = series.map(convert).astype("Float64")
    if field == "account" and not result.dropna().isin([0, 1]).all():
        raise DataSetupError("Account target must encode yes/no as 1/0, 1/2, or recognizable yes/no labels.")
    return result


def _binary(series, field):
    if field == "account":
        return _yes_no(series, field, "")
    return _yes_no(series, field, "")


def _location(series, source_column):
    source = _normalize_name(source_column)
    def convert(value):
        if pd.isna(value):
            return pd.NA
        text = str(value).strip().lower()
        if text in {"urban", "city", "urban area"}:
            return "Urban"
        if text in {"rural", "countryside", "rural area"}:
            return "Rural"
        try:
            n = float(text)
            if source == "rural":
                if n == 1: return "Rural"
                if n in (0, 2): return "Urban"
            else:
                if n in (1, 0): return "Urban" if n == 1 else "Rural"
                if n == 2: return "Rural"
        except ValueError:
            pass
        return str(value).strip().title()
    return series.map(convert).astype("string")


def _validate_required(mapping):
    missing = [standard for standard in COLUMN_ALIASES if standard not in mapping]
    if missing:
        raise DataSetupError(
            f"Findex file is missing required fields after codebook-name matching: {', '.join(missing)}. "
            + expected_schema_text()
        )


def load_findex():
    path = find_findex_path()
    if path.suffix.lower() == ".csv":
        source_columns = pd.read_csv(path, nrows=0).columns
        raw = None
    else:
        raw = _read_findex(path)
        source_columns = raw.columns
    mapping = _column_mapping(source_columns)
    _validate_required(mapping)
    selected = {standard: mapping[standard] for standard in COLUMN_ALIASES}
    optional_proxy_aliases = {
        "digital_payments": ["digital_payments", "digital_payment", "made_digital_payment", "pay_digital", "any_dig_payment", "anydigpayment", "any_digital_payment"],
        "formal_saving": ["formal_saving", "saved_formally", "saved_at_financial_institution", "saved_financial_institution", "save_fins", "save_financial_institution"],
        "digital_utility_payment": ["digital_utility_payment", "paid_utility_bills_digitally", "utility_bills_digital", "utility_payment_digital", "paid_utility_bill_dig", "pay_util_bill_digital"],
    }
    normalized_columns = {_normalize_name(column): column for column in source_columns}
    proxy_sources = {}
    for proxy_field, aliases in optional_proxy_aliases.items():
        source = next((normalized_columns[_normalize_name(alias)] for alias in aliases if _normalize_name(alias) in normalized_columns), None)
        if source is not None:
            proxy_sources[proxy_field] = source
    source_fields = list(dict.fromkeys(list(selected.values()) + list(proxy_sources.values())))
    if raw is None:
        raw = _read_findex(path, columns=source_fields)
    data = raw[[selected[field] for field in selected]].rename(columns={v: k for k, v in selected.items()}).copy()
    for proxy_field, source in proxy_sources.items():
        data[proxy_field] = _binary(raw[source], proxy_field)
    data["country"] = data["country"].map(_country_name)
    data = data[data["country"].isin(COUNTRIES)].copy()
    if data.empty:
        raise DataSetupError("Findex loaded, but no rows matched Nigeria, Kenya, Ghana, or South Africa. Check country/economy coding.")
    absent_countries = sorted(set(COUNTRIES) - set(data["country"].dropna()))
    if absent_countries:
        raise DataSetupError("Findex file has no records for required country/countries: " + ", ".join(absent_countries) + ". Confirm country labels/codes and that South Africa is included.")
    data["account"] = _binary(data["account"], "account")
    data["female"] = _binary(data["female"], "female")
    data["mobile_phone"] = _binary(data["mobile_phone"], "mobile_phone")
    data["internet"] = _binary(data["internet"], "internet")
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["survey_weight"] = pd.to_numeric(data["survey_weight"], errors="coerce")
    source_location = selected.get("urban_rural", "urban_rural")
    data["urban_rural"] = _location(data["urban_rural"], source_location)
    for field in ("education", "income_quintile", "employment"):
        data[field] = data[field].astype("string").str.strip()
        data[field] = data[field].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    for field in ("account", "female", "mobile_phone", "internet"):
        data[field] = data[field].astype("Float64")
    data = data[data["account"].isin([0, 1]) & data["survey_weight"].gt(0)].copy()
    if data.empty:
        raise DataSetupError("No valid rows remain after requiring a binary account target and positive survey weights.")
    return data.reset_index(drop=True)


def load_country_indicators():
    path = RAW_DIR / "country_indicators.csv"
    if not path.is_file():
        raise DataSetupError(
            "Missing country-indicator file: data/raw/country_indicators.csv. Required columns: "
            + ", ".join(INDICATOR_COLUMNS) + ". Include one row per country for Nigeria, Kenya, Ghana, and South Africa; use sourced, dated values."
        )
    frame = pd.read_csv(path, low_memory=False)
    missing = [column for column in INDICATOR_COLUMNS if column not in frame.columns]
    if missing:
        raise DataSetupError(f"data/raw/country_indicators.csv is missing required columns: {', '.join(missing)}. Required: {', '.join(INDICATOR_COLUMNS)}.")
    frame = frame[INDICATOR_COLUMNS].copy()
    frame["country"] = frame["country"].map(_country_name)
    frame = frame[frame["country"].isin(COUNTRIES)].copy()
    for column in INDICATOR_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    missing_countries = sorted(set(COUNTRIES) - set(frame["country"].dropna()))
    if missing_countries:
        raise DataSetupError("country_indicators.csv has no indicator row for: " + ", ".join(missing_countries))
    duplicates = sorted(frame.loc[frame["country"].duplicated(keep=False), "country"].unique())
    if duplicates:
        raise DataSetupError("country_indicators.csv must have exactly one row per country; duplicate rows for: " + ", ".join(duplicates))
    if frame[INDICATOR_COLUMNS[1:]].isna().any().any():
        raise DataSetupError("country_indicators.csv contains missing/non-numeric indicator values. Populate all four indicator columns for each included country.")
    return frame


def missing_input_files():
    missing = []
    if not (RAW_DIR / "findex.csv").is_file() and not (RAW_DIR / "findex.dta").is_file():
        missing.append("data/raw/findex.csv or data/raw/findex.dta")
    if not (RAW_DIR / "country_indicators.csv").is_file():
        missing.append("data/raw/country_indicators.csv")
    return missing


def prepare_data():
    missing = missing_input_files()
    if missing:
        raise DataSetupError("Missing required data file(s): " + "; ".join(missing) + ". " + expected_schema_text())
    data = None
    errors = []
    try:
        data = load_findex()
    except DataSetupError as error:
        errors.append(str(error))
    try:
        load_country_indicators()
    except DataSetupError as error:
        errors.append(str(error))
    if errors:
        raise DataSetupError("Input validation failed:\n- " + "\n- ".join(errors))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    destination = PROCESSED_DIR / "model_table.parquet"
    data.to_parquet(destination, index=False)
    summary = {
        "rows": len(data),
        "countries": data["country"].value_counts().to_dict(),
        "account_missing": int(data["account"].isna().sum()),
        "feature_missing": data[["age", "female", "education", "income_quintile", "employment", "urban_rural", "mobile_phone", "internet"]].isna().sum().to_dict(),
        "positive_weight_rows": int(data["survey_weight"].gt(0).sum()),
        "predictors": ["age", "female", "education", "income_quintile", "employment", "urban_rural", "mobile_phone", "internet", "country"],
        "excluded_target_leakage_fields": sorted(TARGET_LEAKAGE_FIELDS),
        "imputation": "Median for age and most-frequent category/value for categorical/binary predictors inside the training pipeline; rows with missing account or nonpositive weight are excluded.",
    }
    print("Data quality summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"Saved: {destination.relative_to(PROCESSED_DIR.parents[1])}")
    return data

if __name__ == "__main__":
    prepare_data()
