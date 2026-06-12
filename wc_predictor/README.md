# World Cup Match Predictor

## Setup
pip install -r requirements.txt

## Run
streamlit run app.py

## How it works
- ELO ratings (1990-present matches) -> win/draw/loss probabilities
- Attack/defense strength ratings -> Poisson goal model -> predicted scorelines
- To refresh data: run `python3 build_ratings.py` (downloads latest results.csv)
