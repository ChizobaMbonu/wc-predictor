"""
Build ELO ratings and attack/defense strength ratings for all teams
based on historical international match results.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("data/results.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# Keep matches from 1990 onward for relevance (football has changed a lot)
df = df[df['date'] >= '1990-01-01'].reset_index(drop=True)

print(f"Matches used: {len(df)}")
print(f"Teams: {df['home_team'].nunique()}")

# ---------- ELO RATINGS ----------
K = 20
HOME_ADV = 100  # elo points boost for home team if not neutral
DEFAULT_ELO = 1500

elo = {}

def get_elo(team):
    return elo.get(team, DEFAULT_ELO)

def expected_score(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))

# Importance multiplier by tournament
def importance(tournament):
    t = tournament.lower()
    if 'world cup' in t and 'qualif' not in t:
        return 1.5
    if 'world cup qualif' in t:
        return 1.2
    if 'cup' in t or 'championship' in t or 'euro' in t or 'copa' in t or 'nations' in t:
        return 1.3
    if 'friendly' in t:
        return 0.8
    return 1.0

elo_history = []

for _, row in df.iterrows():
    home, away = row['home_team'], row['away_team']
    hs, as_ = row['home_score'], row['away_score']
    neutral = row['neutral']

    ra, rb = get_elo(home), get_elo(away)
    ra_adj = ra + (0 if neutral else HOME_ADV)

    exp_home = expected_score(ra_adj, rb)

    if hs > as_:
        actual_home = 1
    elif hs == as_:
        actual_home = 0.5
    else:
        actual_home = 0

    # goal diff multiplier (margin of victory)
    gd = abs(hs - as_)
    mov_mult = np.log(gd + 1) * 1.5 + 1 if gd > 0 else 1

    imp = importance(row['tournament'])
    k_eff = K * imp * mov_mult

    new_ra = ra + k_eff * (actual_home - exp_home)
    new_rb = rb + k_eff * ((1 - actual_home) - (1 - exp_home))

    elo[home] = new_ra
    elo[away] = new_rb

    elo_history.append({
        'date': row['date'], 'home_team': home, 'away_team': away,
        'home_elo_pre': ra, 'away_elo_pre': rb,
        'home_score': hs, 'away_score': as_,
        'tournament': row['tournament'], 'neutral': neutral
    })

elo_df = pd.DataFrame(elo_history)
elo_df.to_csv("data/elo_history.csv", index=False)

# Final ratings
final_elo = pd.Series(elo).sort_values(ascending=False)
final_elo.to_csv("data/final_elo.csv", header=['elo'])
print("\nTop 15 teams by ELO:")
print(final_elo.head(15))

# ---------- ATTACK / DEFENSE STRENGTH (for Poisson model) ----------
# Use last 5 years of matches to compute average goals scored/conceded
# relative to league average -> attack/defense strength multipliers

recent = df[df['date'] >= (df['date'].max() - pd.Timedelta(days=365*5))].copy()

avg_home_goals = recent['home_score'].mean()
avg_away_goals = recent['away_score'].mean()

print(f"\nAvg home goals: {avg_home_goals:.3f}, Avg away goals: {avg_away_goals:.3f}")

teams = pd.unique(recent[['home_team', 'away_team']].values.ravel())

strengths = {}
for team in teams:
    home_games = recent[recent['home_team'] == team]
    away_games = recent[recent['away_team'] == team]

    goals_scored = pd.concat([home_games['home_score'], away_games['away_score']])
    goals_conceded = pd.concat([home_games['away_score'], away_games['home_score']])

    n = len(goals_scored)
    if n < 5:
        continue

    # attack strength = avg goals scored / overall avg goals
    overall_avg_goals = (avg_home_goals + avg_away_goals) / 2
    attack = goals_scored.mean() / overall_avg_goals
    defense = goals_conceded.mean() / overall_avg_goals  # >1 means leaky defense

    strengths[team] = {'attack': attack, 'defense': defense, 'n_games': n}

strength_df = pd.DataFrame(strengths).T
strength_df.to_csv("data/team_strengths.csv")
print(f"\nComputed strengths for {len(strength_df)} teams")
print(strength_df.sort_values('attack', ascending=False).head(10))

# Save constants needed by the app
constants = pd.Series({
    'avg_home_goals': avg_home_goals,
    'avg_away_goals': avg_away_goals,
})
constants.to_csv("data/constants.csv")

print("\nDone. Saved: final_elo.csv, team_strengths.csv, constants.csv, elo_history.csv")
