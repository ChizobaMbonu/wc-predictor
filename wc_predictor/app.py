import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from predictor import predict_match, get_elo, strengths, MAX_GOALS

st.set_page_config(page_title="World Cup Match Predictor", page_icon="⚽", layout="centered")

st.title("⚽ World Cup Match Predictor")
st.caption("Predictions based on historical ELO ratings and team scoring strength (1990–present data)")

# Build team list: teams with at least some games in strengths, sorted alphabetically
final_elo_df = pd.read_csv("data/final_elo.csv", index_col=0)
valid_teams = sorted(set(final_elo_df.index) & set(strengths[strengths['n_games'] >= 10].index))

col1, col2 = st.columns(2)
with col1:
    team_a = st.selectbox("Team A", valid_teams, index=valid_teams.index("Argentina") if "Argentina" in valid_teams else 0)
with col2:
    default_b = "France" if "France" in valid_teams else 1
    team_b = st.selectbox("Team B", valid_teams, index=valid_teams.index(default_b) if default_b in valid_teams else 1)

neutral = st.checkbox("Neutral venue (e.g. World Cup match)", value=True)

if team_a == team_b:
    st.warning("Pick two different teams!")
else:
    result = predict_match(team_a, team_b, neutral=neutral)

    st.subheader("Match Outcome Probability")

    fig = go.Figure(go.Bar(
        x=[result['p_a_win'], result['p_draw'], result['p_b_win']],
        y=[f"{team_a} Win", "Draw", f"{team_b} Win"],
        orientation='h',
        marker_color=['#1f77b4', '#999999', '#d62728'],
        text=[f"{result['p_a_win']:.1%}", f"{result['p_draw']:.1%}", f"{result['p_b_win']:.1%}"],
        textposition='inside',
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        height=250,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Headline prediction
    probs = {team_a: result['p_a_win'], 'Draw': result['p_draw'], team_b: result['p_b_win']}
    winner = max(probs, key=probs.get)
    if winner == 'Draw':
        st.info(f"**Most likely outcome: Draw** ({result['p_draw']:.1%})")
    else:
        st.success(f"**Predicted winner: {winner}** ({probs[winner]:.1%} chance)")

    st.divider()

    # Predicted score
    st.subheader("Most Likely Scoreline")
    top = result['top_scores'][0]
    st.markdown(f"### {team_a} {top['score'].split('-')[0]} – {top['score'].split('-')[1]} {team_b}")
    st.caption(f"Probability of this exact score: {top['prob']:.1%} | Expected goals: {result['expected_goals_a']:.2f} – {result['expected_goals_b']:.2f}")

    st.markdown("**Top 5 most likely scorelines:**")
    score_df = pd.DataFrame(result['top_scores'])
    score_df['prob'] = score_df['prob'].apply(lambda x: f"{x:.1%}")
    score_df.columns = ['Score', 'Probability']
    st.dataframe(score_df, hide_index=True, use_container_width=True)

    # Full scoreline heatmap
    with st.expander("See full scoreline probability grid"):
        matrix = result['matrix']
        fig2 = go.Figure(data=go.Heatmap(
            z=matrix,
            x=[f"{team_b}: {i}" for i in range(MAX_GOALS + 1)],
            y=[f"{team_a}: {i}" for i in range(MAX_GOALS + 1)],
            colorscale='Blues',
            text=np.round(matrix * 100, 1),
            texttemplate="%{text}%",
            hoverinfo='skip',
        ))
        fig2.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Team Strength Ratings")
    c1, c2 = st.columns(2)
    with c1:
        st.metric(f"{team_a} ELO", f"{result['elo_a']:.0f}")
    with c2:
        st.metric(f"{team_b} ELO", f"{result['elo_b']:.0f}")

st.divider()
st.caption("Model: ELO ratings derived from match history (1990–present) determine win/draw/loss odds. "
           "A Poisson goal model using each team's recent attack/defense strength generates scoreline probabilities. "
           "For entertainment/educational purposes — not betting advice.")
