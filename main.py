import os

from data_loader import load_dataset
from experiments import (
    run_library_experiment,
    run_performance_experiment,
    run_quality_experiment,
    run_theta_experiment,
)

DATASETS_CONFIG = [
    {"id": 105, "name": "Congressional Voting", "k": 2, "theta": 0.73},
    {"id": 19, "name": "Car Evaluation", "k": 4, "theta": 0.5},
    {"id": 73, "name": "Mushroom", "k": 20, "theta": 0.8},
]


def main():
    os.makedirs("results", exist_ok=True)

    for config in DATASETS_CONFIG:
        print("\n=============================================")
        print(f"Loading dataset: {config['name']} (ID: {config['id']})")
        print("=============================================")
        try:
            X, y, item_names = load_dataset(config["id"])
            print(f"Loaded {len(X)} records and {len(item_names)} unique items.")

            run_quality_experiment(
                X,
                y,
                k=config["k"],
                theta=config["theta"],
                dataset_name=config["name"],
            )

            run_library_experiment(
                X,
                y,
                k=config["k"],
                theta=config["theta"],
                dataset_name=config["name"],
            )

            if config["id"] == 105:
                run_theta_experiment(
                    X,
                    y,
                    k=config["k"],
                    dataset_name=config["name"],
                    out_path=f"results/theta_impact_{config['name'].replace(' ', '_')}.png",
                )

            if config["id"] == 105:
                run_performance_experiment(
                    X,
                    y,
                    k=config["k"],
                    theta=config["theta"],
                    dataset_name=config["name"],
                    out_path=f"results/performance_{config['name'].replace(' ', '_')}.png",
                )

        except Exception:
            print(f"Error processing {config['name']}:")


if __name__ == "__main__":
    main()
