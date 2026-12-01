from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
COUNTRIES = ["NIGERIA", "KENYA", "GHANA", "SOUTH AFRICA"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
DEFAULT_THRESHOLD = 0.6

PRIORITY_WEIGHTS = {
    "unbanked_adults": 0.30,
    "ready_share": 0.25,
    "environmental_pressure": 0.25,
    "infrastructure_gap": 0.20,
}

# Names used across common Global Findex releases and codebook exports.
COLUMN_ALIASES = {
    "account": ["account", "has_account", "owns_account", "formal_account", "account_ownership"],
    "age": ["age", "age_years", "respondent_age"],
    "female": ["female", "gender_female", "sex_female", "is_female"],
    "education": ["education", "educ", "education_level", "educational_attainment"],
    "income_quintile": ["income_quintile", "inc_q", "income_q", "income_group", "quintile"],
    "employment": ["employment", "emp_in", "employment_status", "employed", "work_status"],
    "urban_rural": ["urban_rural", "urbanicity", "residence", "location_type", "rural_urban", "rural", "urban"],
    "mobile_phone": ["mobile_phone", "mobile", "phone", "mobile_ownership", "own_mobile_phone"],
    "internet": ["internet", "internet_access", "used_internet", "internet_use"],
    "country": ["country", "country_name", "economy", "economy_name", "country_code", "economy_code"],
    "survey_weight": ["survey_weight", "weight", "wgt", "wgt_pop", "weight_pop", "individual_weight"],
}

INDICATOR_COLUMNS = [
    "country", "bank_branches_per_100k", "atms_per_100k",
    "emissions_intensity", "renewable_energy_share",
]

TARGET_LEAKAGE_FIELDS = {
    "account_fin", "account_mob", "debit_card", "debit_card_ownership",
    "wage_into_account", "wage_account", "account_wage",
}
