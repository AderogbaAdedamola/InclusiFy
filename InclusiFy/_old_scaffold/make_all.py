from InclusiFy.old_scalfold.config import DEFAULT_THRESHOLD
from src.data_prep import DataSetupError, prepare_data, load_country_indicators
from src.train import train_model
from src.segments import build_segments
from src.fairness import audit_fairness
from src.priority import score_countries
from src.responsible_proxy import build_responsible_proxy


def main():
    print("InclusiFy reproducible pipeline")
    print("Step 1/6: validating inputs and preparing data")
    data = prepare_data()
    print("Step 2/6: training and evaluating models")
    pipeline, metrics = train_model(data, DEFAULT_THRESHOLD)
    print("Step 3/6: building weighted opportunity segments")
    segments, _profiles = build_segments(data, pipeline, DEFAULT_THRESHOLD)
    print("Step 4/6: auditing group fairness metrics")
    audit_fairness(data, pipeline, DEFAULT_THRESHOLD)
    print("Step 5/6: calculating country priorities")
    score_countries(segments, load_country_indicators())
    print("Step 6/6: checking responsible-finance proxies")
    build_responsible_proxy(data)
    print("Pipeline complete. Outputs are in outputs/ and models/.")

if __name__ == "__main__":
    try:
        main()
    except DataSetupError as error:
        print(f"SETUP REQUIRED: pipeline stopped: {error}")
        raise SystemExit(1)
