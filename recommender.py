import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

credits_df = pd.read_csv("tmdb_5000_credits.csv")
movies_df = pd.read_csv("tmdb_5000_movies.csv")
print(movies_df.head())
print(movies_df.info())
print(credits_df.head())
print(credits_df.info())
movies = movies_df.merge(credits_df, on="title")
movies = movies[["movie_id", "title", "overview", "genres", "keywords"]]
movies.dropna(inplace=True)


def clean_brackets(text_block):
    words_list = []
    real_list = ast.literal_eval(text_block)
    for i in real_list:
        words_list.append(i["name"])
    return words_list


movies["genres"] = movies["genres"].apply(clean_brackets)
movies["keywords"] = movies["keywords"].apply(clean_brackets)
movies["overview"] = movies["overview"].apply(lambda x: x.split())
movies["tags"] = movies["genres"] + movies["overview"] + movies["keywords"]
movies["tags"] = movies["tags"].apply(lambda x: " ".join(x))
movies["tags"] = movies["tags"].apply(lambda x: x.lower())
cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(movies["tags"]).toarray()
similarity = cosine_similarity(vectors)


def recommend(movies_titles):
    movies_index = movies[movies["title"] == movies_titles].index[0]
    distances = similarity[movies_index]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[
        1:6
    ]
    print(f"\nTop 5 recommendations for '{movies_titles}':")
    for i in movie_list:
        print(movies.iloc[i[0]].title)


recommend("Avatar")
