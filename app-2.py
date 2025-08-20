import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanAbsoluteError

# 🔹 Load the trained model (Avoid caching to prevent large delays)
def load_trained_model():
    return load_model("nba_model.keras", custom_objects={"mae": MeanAbsoluteError()})

model = load_trained_model()

# 🔹 Load Scaler (Also avoid caching for scalability)
scaler = joblib.load("scaler.pkl")

# 🔹 Load Dataset with Reduced Data
def load_data():
    df = pd.read_csv("regular_season_box_scores_2010_2024_part_1.csv", usecols=['personName', 'teamName', 'points', 'reboundsTotal', 'assists', 'minutes'])
    df = df.rename(columns={'personName': 'Player', 'teamName': 'Team', 
                            'points': 'PPG', 'reboundsTotal': 'RPG', 'assists': 'APG'})
    
    # Convert minutes to float
    def convert_minutes_to_float(time_str):
        if isinstance(time_str, str) and ":" in time_str:
            minutes, seconds = map(int, time_str.split(":"))
            return minutes + seconds / 60
        return float(time_str)

    df['minutes'] = df['minutes'].apply(convert_minutes_to_float)
    df.dropna(subset=['minutes'], inplace=True)
    return df

# Load the data only when the user interacts with the app
df = load_data()

# Define Sequence Length
sequence_length = 10

# 🎨 Streamlit UI
st.title("🏀 NBA Player Performance Predictor")

# **1️⃣ Select Team**
selected_team = st.selectbox("Select Team", df['Team'].unique())

# Automatically select 12 top and 8 low performers
team_df = df[df['Team'] == selected_team]
player_avg_stats = team_df.groupby('Player')[['PPG', 'RPG', 'APG', 'minutes']].mean()
player_avg_stats['TotalScore'] = player_avg_stats.sum(axis=1)

sorted_players = player_avg_stats.sort_values(by='TotalScore', ascending=False)
top_12_players = sorted_players.head(12).index.tolist()
bottom_8_players = sorted_players.tail(8).index.tolist()

final_player_list = top_12_players + bottom_8_players
selected_player = st.selectbox("Select Player for Prediction", final_player_list)

# 🔹 Function: Predict Individual Player Performance
def predict_performance(player):
    player_data = df[df['Player'] == player][['PPG', 'RPG', 'APG', 'minutes']].values
    if len(player_data) < sequence_length:
        # If not enough data, we still show "Low Performance" with average values
        player_avg = df[df['Player'] == player][['PPG', 'RPG', 'APG', 'minutes']].mean().values
        performance = "⚠️ Low Performance (Not Enough Data)"
        return player_avg, performance
    
    last_games = player_data[-sequence_length:].reshape(1, sequence_length, 4)
    scaled_input = scaler.transform(np.pad(last_games[0], ((0,0),(0,4)), constant_values=0))[:, :4]  # Scale only features
    last_games_scaled = scaled_input.reshape(1, sequence_length, 4)

    prediction = model.predict(last_games_scaled, verbose=0)

    dummy_input = np.zeros((1, 8))
    dummy_input[:, 4:] = prediction
    prediction = scaler.inverse_transform(dummy_input)[0, 4:]

    player_avg = df[df['Player'] == player][['PPG', 'RPG', 'APG', 'minutes']].mean().values
    diff = np.mean(prediction - player_avg)
    threshold = np.percentile(diff, 50)
    performance = "🔥 Good Performance" if diff >= threshold else "⚠️ Below Average Performance"

    return prediction, performance

# **2️⃣ Predict Player Performance**
if st.button("Predict Player Performance"):
    with st.spinner("🔍 Analyzing Player Performance..."):
        time.sleep(2)
        pred, perf = predict_performance(selected_player)
        if pred is not None:
            st.subheader(f"📊 Predicted Performance for {selected_player}:")
            st.success(perf)
            st.write(f"🔹 **PPG:** {pred[0]:.2f}")
            st.write(f"🔹 **RPG:** {pred[1]:.2f}")
            st.write(f"🔹 **APG:** {pred[2]:.2f}")
            st.write(f"🔹 **Minutes:** {pred[3]:.2f}")
        else:
            st.error(perf)

# 🔹 Predict Best Team
def predict_best_team(team):
    team_players = df[df['Team'] == team]['Player'].unique()
    player_predictions = []

    for player in team_players:
        player_data = df[df['Player'] == player][['PPG', 'RPG', 'APG', 'minutes']].values
        if len(player_data) < sequence_length:
            continue
        
        last_games = player_data[-sequence_length:].reshape(1, sequence_length, 4)
        scaled_input = scaler.transform(np.pad(last_games[0], ((0,0),(0,4)), constant_values=0))[:, :4]
        last_games_scaled = scaled_input.reshape(1, sequence_length, 4)

        prediction = model.predict(last_games_scaled, verbose=0)
        dummy_input = np.zeros((1, 8))
        dummy_input[:, 4:] = prediction
        prediction = scaler.inverse_transform(dummy_input)[0, 4:]
        total_score = sum(prediction)

        player_predictions.append((player, total_score))

    if len(player_predictions) < 5:
        return None, "Not enough data for team prediction!"

    player_predictions.sort(key=lambda x: x[1], reverse=True)
    starters = [p[0] for p in player_predictions[:5]]
    substitutes = [p[0] for p in player_predictions[5:12]]

    return starters, substitutes

# **3️⃣ Predict Best Team**
if st.button("Predict Best Team for Match"):
    with st.spinner("🔄 Selecting Best Players..."):
        time.sleep(2)
        result = predict_best_team(selected_team)
        if result[0] is not None:
            starters, substitutes = result
            st.subheader(f"🏆 Best Players for {selected_team}:")
            st.success("✅ **Best Starting 5:**")
            st.write(f"⭐ {', '.join(starters)}")
            st.info("🔄 **Substitutes (7):**")
            st.write(f"🔹 {', '.join(substitutes)}")
        else:
            st.error(result[1])

st.markdown("---")
st.info("Built with ❤️ using Streamlit By Suhas Bhat | **M.Tech AI & DS Project**")
