import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_dataset(dataset_id):
    dataset = fetch_ucirepo(id=dataset_id)
    X = dataset.data.features
    y = dataset.data.targets
    y = y.iloc[:, 0]

    X_data = []
    item_to_id = {}
    item_names = []

    for _, row in X.iterrows():
        X_row = set()
        for attr, value in row.items():
            if pd.isna(value) or value == "?" or value == "":
                continue
            item = f"{attr}={value}"
            if item not in item_to_id:
                item_to_id[item] = len(item_to_id)
                item_names.append(item)
            X_row.add(item_to_id[item])
        X_data.append(X_row)

    return X_data, y, item_names
