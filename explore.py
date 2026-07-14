"""Quick EDA for the Ticketon recsys dataset."""
import pandas as pd

df = pd.read_csv("data/train_test.csv", parse_dates=["reservation_time"])
ev = pd.read_csv("data/events_description.csv")

print("=== train_test ===")
print(df.shape)
print(df.dtypes)
print("\npart_dataset:", df["part_dataset"].value_counts().to_dict())
print("sale_status:", df["sale_status"].value_counts().to_dict())
print("event_category:", df["event_category"].value_counts().to_dict())
print("\ndate range:", df["reservation_time"].min(), "->", df["reservation_time"].max())
print("\nby month:")
print(df.set_index("reservation_time").resample("ME").size())
print("\nby month x part_dataset:")
print(df.groupby([df["reservation_time"].dt.to_period("M"), "part_dataset"]).size().unstack(fill_value=0))
print("\nusers:", df["user_id"].nunique(), "items:", df["item_id"].nunique())
print("interactions per user:", df.groupby("user_id").size().describe())
print("\ncities:", df["city"].value_counts().head(10).to_dict())
print("\nage:", df["age"].describe())
print("gender:", df["gender_main"].value_counts(dropna=False).to_dict())

# overlap of users between train and test parts
tr_u = set(df.loc[df.part_dataset == "train", "user_id"])
te_u = set(df.loc[df.part_dataset == "test", "user_id"])
print("\ntrain users:", len(tr_u), "test users:", len(te_u), "overlap:", len(tr_u & te_u))

tr_i = set(df.loc[df.part_dataset == "train", "item_id"])
te_i = set(df.loc[df.part_dataset == "test", "item_id"])
print("train items:", len(tr_i), "test items:", len(te_i), "overlap:", len(tr_i & te_i))

print("\n=== events_description ===")
print(ev.shape)
print(ev["part_dataset"].value_counts().to_dict())
print("film_type:", ev["film_type"].value_counts().head(10).to_dict())
print("unique item_id:", ev["item_id"].nunique())
print("genres:", ev["film_genre"].value_counts().head(15).to_dict())
print("has description:", ev["film_description"].notna().mean())
print("items in interactions missing from events:", len(set(df.item_id) - set(ev.item_id)))
