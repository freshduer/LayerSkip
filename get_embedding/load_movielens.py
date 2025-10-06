import pandas as pd

data_dir = "datasets/ml-100k"

# 读取评分数据
ratings = pd.read_csv(
    f"{data_dir}/u.data",
    sep="\t",
    names=["userId", "movieId", "rating", "timestamp"]
)

# 读取电影信息
movies = pd.read_csv(
    f"{data_dir}/u.item",
    sep="|",
    encoding="ISO-8859-1",
    names=[
        "movieId", "title", "release_date", "video_release_date", "imdb_url"
    ] + [f"genre_{i}" for i in range(19)]
)

print("📊 Ratings shape:", ratings.shape)
print("🎬 Movies shape:", movies.shape)
print(ratings.head(3))
print(movies.head(3))

df = ratings.merge(movies[["movieId", "title"]], on="movieId")
df["label"] = (df["rating"] >= 4).astype(int)
df = df[["userId", "title", "label"]]

# 采样一小部分数据以加快实验
df = df.sample(5000, random_state=42).reset_index(drop=True)

print(df.head())
print(df["label"].value_counts())

user_texts = [f"This is the profile of user {uid}" for uid in df["userId"]]
item_texts = [f"The movie is titled '{t}'" for t in df["title"]]

print("Example user:", user_texts[0])
print("Example movie:", item_texts[0])
