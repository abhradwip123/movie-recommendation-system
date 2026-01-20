import numpy as np
import pandas as pd
import ast

movies = pd.read_csv(r'C:\Users\lalaa\OneDrive\Desktop\coding\MACHINE LEARNING\movie_recommendation\tmdb_5000_movies.csv')
credits = pd.read_csv(r'C:\Users\lalaa\OneDrive\Desktop\coding\MACHINE LEARNING\movie_recommendation\tmdb_5000_credits.csv')

# print(movies.head(1))
# print(credits.head(1)['cast'].values)

movies = movies.merge(credits,on = "title")
print(movies.shape)
print(movies.head())
print(movies.info())

# genres, id, keywords, title, overview, cast, crew
movies = movies[['movie_id', 'title', 'overview','genres', 'keywords','cast', 'crew']]
print(movies.head())

movies.dropna(inplace = True)
print(movies.isnull().sum())
print(movies.duplicated().sum())

print(movies.iloc[0].genres) # list of dictionary

# [{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 878, "name": "Science Fiction"}] = ["Action", "Adventure", "Fantasy", "Science Fiction(SciFi)"]
def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

def convert3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter !=3:
            L.append(i['name'])
            counter +=1
        else:
            break
    return L
movies['cast'] = movies['cast'].apply(convert3)
print(movies['cast'])

def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == "Director":
            L.append(i['name'])
            break
    return L

print(movies['crew'].apply(fetch_director))
movies['crew'] = movies['crew'].apply(fetch_director)

movies['overview'] = movies['overview'].apply(lambda x:x.split())

# 'sam worthington = samworthington'
movies['genres'] = movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast'] = movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew'] = movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])

print(movies.head())

movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

new_df = movies[['movie_id','title','tags']]
print(new_df)

new_df['tags'] = new_df['tags'].apply(lambda x:" ".join(x))
print(new_df.head())

import nltk
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
# steming: ['loved','loving','love'] -> ['love','love','love']
print(ps.stem('loving')) # love

def stem(text):
    y = []

    for i in text.split():
       y.append(ps.stem(i))
    return " ".join(y)
new_df['tags'] = new_df['tags'].apply(stem)

print(new_df['tags'][0])

new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

# tags -> vectorization
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000,stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
print(cv.get_feature_names_out())

# similarity
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vectors)
print(similarity)
print(similarity.shape)

sorted(list(enumerate(similarity[0])),reverse=True,key=lambda x:x[1])[1:6]

def recommend(movie):
    movies_index = new_df[new_df['title'] ==movie].index[0]
    distances = similarity[movies_index]
    movies_list = sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]

    for i in movies_list:
        print(new_df.iloc[i[0]].title)
       
print(recommend('Avatar'))

import pickle
pickle.dump(new_df.to_dict(),open('movie_dict.pkl','wb'))
pickle.dump(similarity,open('similarity.pkl','wb'))
