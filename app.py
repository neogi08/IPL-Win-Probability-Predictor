# Import required libraries
import streamlit as st
import pandas as pd
import joblib

# Load trained machine learning pipeline
model = joblib.load("D:\\InternPe\\Assignment week 3\\ipl_win_probability_project\\win_probability_model.pkl")

# Define IPL teams
teams = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Punjab Kings",
    "Kolkata Knight Riders",
    "Mumbai Indians",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
    "Lucknow Super Giants",
    "Gujarat Titans"
]

# Define cities
cities = [
    "Mumbai",
    "Delhi",
    "Chennai",
    "Kolkata",
    "Hyderabad",
    "Bangalore",
    "Jaipur",
    "Ahmedabad",
    "Lucknow",
    "Pune",
    "Dubai",
    "Abu Dhabi",
    "Sharjah"
]

# Application title
st.title("IPL Win Probability Predictor")

# Team selection
batting_team = st.selectbox("Select Batting Team", teams)
bowling_team = st.selectbox("Select Bowling Team", teams)

# Venue selection
city = st.selectbox("Select Match City", cities)

# Match inputs
target = st.number_input("Target Score", min_value=1)

score = st.number_input("Current Score", min_value=0)

overs = st.number_input(
    "Overs Completed (format: overs.balls, example 17.3)",
    min_value=0.0,
    max_value=20.0,
    step=0.1
)

wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10)

# Prediction button
if st.button("Predict Win Probability"):

    # Feature engineering calculations

    runs_left = target - score + 1

    # Correct overs to balls conversion
    overs_completed = int(overs)
    balls_in_over = int((overs - overs_completed) * 10)

    # Validate over format
    if balls_in_over > 5:
        st.error("Invalid over format. Ball value must be between 0 and 5.")
        st.stop()

    balls_bowled = overs_completed * 6 + balls_in_over

    balls_left = 120 - balls_bowled

    wickets_left = 10 - wickets

    # Run rate calculations
    crr = score / overs if overs > 0 else 0

    rrr = runs_left / (balls_left / 6) if balls_left > 0 else 0

    # Prepare model input
    input_df = pd.DataFrame({
        "batting_team": [batting_team],
        "bowling_team": [bowling_team],
        "city": [city],
        "runs_left": [runs_left],
        "balls_left": [balls_left],
        "wickets_left": [wickets_left],
        "crr": [crr],
        "rrr": [rrr]
    })

    # Predict probabilities
    result = model.predict_proba(input_df)

    loss_probability = result[0][0]
    win_probability = result[0][1]

    # Display results
    st.subheader("Prediction Result")

    st.write("Winning Probability of Batting Team:", round(win_probability * 100, 2), "%")

    st.write("Winning Probability of Bowling Team:", round(loss_probability * 100, 2), "%")