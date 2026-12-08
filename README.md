# Netflix Movies & TV Shows Clustering

A machine-learning project that explores the Netflix catalogue, groups titles by textual content, and provides a content-based discovery application.

## Project overview

The project uses the Netflix Movies and TV Shows dataset (7,787 records and 12 original columns) to explore catalogue patterns and discover groups of similar titles.

### Workflow
1. Exploratory data analysis of content type, countries, ratings, genres, release years, additions, and duration.
2. Data cleaning and text preparation.
3. Feature engineering by combining content type, genre information, and descriptions.
4. TF-IDF vectorization with unigrams and bigrams.
5. Clustering with K-Means and Agglomerative Clustering.
6. Cluster interpretation using representative terms and title profiles.
7. Content-based recommendations using cosine similarity.
8. Streamlit application for exploring titles and recommendations.

## Methods and tools

- Python, Pandas, NumPy
- Matplotlib / Seaborn
- scikit-learn
- TF-IDF, TruncatedSVD
- K-Means, Agglomerative Clustering
- Cosine similarity
- Streamlit
- OMDb API (optional, for posters)

## Running the Streamlit application

The app expects model/data files in an `artifacts/` directory:

- `tfidf_vectorizer.pkl`
- `tfidf_matrix.pkl`
- `netflix_clustered.csv`

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional poster configuration: create `.streamlit/secrets.toml` locally:

```toml
OMDB_API_KEY = "your_omdb_api_key"
```

Then run:

```bash
streamlit run app.py
```

The OMDb key is optional. Never commit your real API key or `.streamlit/secrets.toml`.

## Repository contents

The completed notebook, Streamlit app, dataset, and exported model artifacts should be included in this repository. Large generated artifacts may be provided separately if repository size limits require it.

## Notes and limitations

- The clustering is exploratory: the text-based feature space contains overlapping content, so cluster labels should be interpreted as broad content themes rather than definitive genres.
- Recommendations are based on metadata similarity, not individual viewing history or user preferences.
- Poster retrieval requires an optional OMDb API key and may not find a poster for every title.

## Author

Sujan Ram
