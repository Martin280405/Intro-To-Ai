"""Shared data preparation for IN3062 (Airbnb London price prediction).
Usage:  from prep import load_data
        d = load_data()      # dictionary with the train/validation/test sets
Everyone uses this, so we all get the identical host-grouped split.
"""
import json
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED = 42


def _encode(df):
    # true/false text -> 1/0
    for c in ["host_is_superhost", "host_has_profile_pic",
              "host_identity_verified", "has_availability"]:
        df[c] = df[c].map({"t": 1, "f": 0})

    # bathrooms_text such as "1.5 baths" -> number, plus a shared flag
    df["bathrooms_num"] = df["bathrooms_text"].str.extract(r"(\d+\.?\d*)")[0].astype(float)
    half = df["bathrooms_text"].str.contains("half", case=False, na=False)
    df.loc[half & df["bathrooms_num"].isna(), "bathrooms_num"] = 0.5
    df["bath_shared"] = df["bathrooms_text"].str.contains("shared", case=False, na=False).astype(int)
    df = df.drop(columns=["bathrooms_text"])

    # property_type: keep the 10 most common, group the rest as "Other"
    top_props = df["property_type"].value_counts().head(10).index
    df["property_type"] = df["property_type"].where(df["property_type"].isin(top_props), "Other")

    # amenities: text list -> 0/1 columns for the 20 most common, plus a count
    df["amenities"] = df["amenities"].apply(json.loads)
    counts = Counter(a for lst in df["amenities"] for a in lst)
    for a in [a for a, _ in counts.most_common(20)]:
        df["amen_" + a.lower().replace(" ", "_").replace("/", "_")] = \
            df["amenities"].apply(lambda lst, a=a: int(a in lst))
    df["amenity_count"] = df["amenities"].apply(len)
    df = df.drop(columns=["amenities"])

    # one-hot encode the categorical columns
    return pd.get_dummies(df, columns=["room_type", "neighbourhood_cleansed", "property_type"], dtype=int)


def load_data(path="listings_clean.csv", seed=SEED):
    df = _encode(pd.read_csv(path))
    groups = df["host_group"]                       # used ONLY to keep hosts together
    y = df["price"]
    X = df.drop(columns=["price", "host_group"])    # host_group is never a feature

    # 70% train / 30% rest, then rest split 50/50 into validation and test, by host
    tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
                    .split(X, y, groups))
    va, te = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
                  .split(X.iloc[rest], y.iloc[rest], groups.iloc[rest]))
    va, te = rest[va], rest[te]

    # check: no host appears in more than one set
    g_tr, g_va, g_te = (set(groups.iloc[i]) for i in (tr, va, te))
    assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), "host overlap!"

    # fill gaps with the TRAINING medians only
    imputer = SimpleImputer(strategy="median").fit(X.iloc[tr])

    def fill(idx):
        return pd.DataFrame(imputer.transform(X.iloc[idx]), columns=X.columns, index=X.index[idx])

    X_train, X_val, X_test = fill(tr), fill(va), fill(te)

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y.iloc[tr], "y_val": y.iloc[va], "y_test": y.iloc[te],
        "groups_train": groups.iloc[tr],            # for grouped cross-validation
        "scaler": StandardScaler().fit(X_train),    # fit on training data only
    }
