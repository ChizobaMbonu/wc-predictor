"""
Prediction engine: combines ELO ratings (for win/draw/loss probability)
with a Poisson goal model (for scoreline probabilities).
"""
import pandas as pd
import numpy as np
from scipy.stats import poisson

# ---------- Load data ----------
final_elo = pd.read_csv("data/final_elo.csv", index_col=0)['elo'].to_dict()
strengths = pd.read_csv("data/team_strengths.csv", index_col=0)
constants = pd.read_csv("data/constants.csv", index_col=0).squeeze()

AVG_HOME_GOALS = float(constants['avg_home_goals'])
AVG_AWAY_GOALS = float(constants['avg_away_goals'])
DEFAULT_ELO = 1500
HOME_ADV = 100

MAX_GOALS = 8  # cap for scoreline grid


def get_elo(team):
    return final_elo.get(team, DEFAULT_ELO)


def get_strength(team):
    if team in strengths.index:
        row = strengths.loc[team]
        return float(row['attack']), float(row['defense'])
    return 1.0, 1.0  # neutral if unknown


def elo_win_draw_loss(team_a, team_b, neutral=True):
    """Return P(A win), P(draw), P(B win) using ELO-based logistic model."""
    ra, rb = get_elo(team_a), get_elo(team_b)
    if not neutral:
        ra += HOME_ADV

    diff = ra - rb
    # Probability A wins (no draw) via logistic
    p_a_raw = 1 / (1 + 10 ** (-diff / 400))

    # Empirically, draw probability is highest when teams are close,
    # decreasing as the gap widens. Model draw prob with a simple curve.
    p_draw = 0.28 * np.exp(-((diff / 400) ** 2))

    p_a = p_a_raw * (1 - p_draw)
    p_b = (1 - p_a_raw) * (1 - p_draw)

    return p_a, p_draw, p_b


def expected_goals(team_a, team_b, neutral=True):
    """Expected goals for each team using attack/defense strengths."""
    att_a, def_a = get_strength(team_a)
    att_b, def_b = get_strength(team_b)

    base_a = AVG_HOME_GOALS if not neutral else (AVG_HOME_GOALS + AVG_AWAY_GOALS) / 2
    base_b = AVG_AWAY_GOALS if not neutral else (AVG_HOME_GOALS + AVG_AWAY_GOALS) / 2

    lam_a = base_a * att_a * def_b
    lam_b = base_b * att_b * def_a

    # Blend in ELO difference as a small adjustment (stronger team scores a bit more)
    elo_diff = (get_elo(team_a) - get_elo(team_b)) / 400
    lam_a *= (1 + 0.15 * elo_diff)
    lam_b *= (1 - 0.15 * elo_diff)

    lam_a = max(lam_a, 0.1)
    lam_b = max(lam_b, 0.1)

    return lam_a, lam_b


def scoreline_matrix(team_a, team_b, neutral=True):
    """Return a (MAX_GOALS+1) x (MAX_GOALS+1) probability matrix
    for [team_a goals, team_b goals]."""
    lam_a, lam_b = expected_goals(team_a, team_b, neutral)

    goals_range = np.arange(0, MAX_GOALS + 1)
    pa = poisson.pmf(goals_range, lam_a)
    pb = poisson.pmf(goals_range, lam_b)

    matrix = np.outer(pa, pb)
    matrix /= matrix.sum()  # normalize
    return matrix, lam_a, lam_b


def predict_match(team_a, team_b, neutral=True, top_n=5):
    """Full prediction: win/draw/loss probs, top scorelines, expected goals."""
    p_a, p_draw, p_b = elo_win_draw_loss(team_a, team_b, neutral)
    matrix, lam_a, lam_b = scoreline_matrix(team_a, team_b, neutral)

    # Top N most likely exact scorelines
    flat_idx = np.argsort(matrix.ravel())[::-1][:top_n]
    top_scores = []
    for idx in flat_idx:
        i, j = np.unravel_index(idx, matrix.shape)
        top_scores.append({'score': f"{i}-{j}", 'prob': float(matrix[i, j])})

    return {
        'team_a': team_a,
        'team_b': team_b,
        'p_a_win': p_a,
        'p_draw': p_draw,
        'p_b_win': p_b,
        'elo_a': get_elo(team_a),
        'elo_b': get_elo(team_b),
        'expected_goals_a': lam_a,
        'expected_goals_b': lam_b,
        'top_scores': top_scores,
        'matrix': matrix,
    }


if __name__ == "__main__":
    result = predict_match("Argentina", "France", neutral=True)
    print(f"{result['team_a']} vs {result['team_b']}")
    print(f"Win/Draw/Loss: {result['p_a_win']:.2%} / {result['p_draw']:.2%} / {result['p_b_win']:.2%}")
    print(f"Expected goals: {result['expected_goals_a']:.2f} - {result['expected_goals_b']:.2f}")
    print("Top scorelines:")
    for s in result['top_scores']:
        print(f"  {s['score']}: {s['prob']:.2%}")
