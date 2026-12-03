import argparse

import pandas as pd


def main(input_path: str, output_path: str) -> None:
    train = pd.read_parquet(input_path)

    counts = train.groupby("item_id")["user_id"].count()
    top_items = counts.sort_values(ascending=False).head(10).index.to_list()
    users = train["user_id"].unique()
    recommendations = pd.DataFrame({"user_id": users, "recs": [top_items] * len(users)})

    print(f"Сохраняю рекомендации в {output_path}.", flush=True)
    recommendations.explode("recs").to_csv(output_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Десять самых популярных клипов для каждого пользователя.")
    parser.add_argument("--input_path", required=True, help="Путь к Parquet с историей просмотров.")
    parser.add_argument("--output_path", required=True, help="Путь к CSV с рекомендациями.")
    args = parser.parse_args()
    main(args.input_path, args.output_path)
