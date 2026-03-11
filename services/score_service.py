from flask import request, jsonify
import pickle
import pandas as pd

with open("models/score_predictor_pipe.pkl", "rb") as f:
    pipe = pickle.load(f)

matches_raw = pd.read_csv("data/ball_by_ball_it20.csv")

if "Unnamed: 0" in matches_raw.columns:
    matches_raw = matches_raw.drop(columns=["Unnamed: 0"])

match_df = matches_raw[matches_raw["Innings"] == 1][
    ["Match ID", "Date", "Venue", "Bat First", "Bat Second"]
].drop_duplicates().copy()

match_df = match_df.rename(columns={
    "Match ID": "match_id",
    "Date": "date",
    "Venue": "venue",
    "Bat First": "batting_team",
    "Bat Second": "bowling_team"
})

match_df["date"] = pd.to_datetime(match_df["date"], errors="coerce")
match_df["year"] = match_df["date"].dt.year


def get_venues_for_team_pair(match_data, team1, team2, start_year=None, end_year=None):
    temp_df = match_data.copy()

    if start_year is not None:
        temp_df = temp_df[temp_df["year"] >= start_year]

    if end_year is not None:
        temp_df = temp_df[temp_df["year"] <= end_year]

    pair_df = temp_df[
        (
            (temp_df["batting_team"] == team1) & (temp_df["bowling_team"] == team2)
        ) |
        (
            (temp_df["batting_team"] == team2) & (temp_df["bowling_team"] == team1)
        )
    ].copy()

    venues = sorted(
        pair_df["venue"].dropna().astype(str).str.strip().unique().tolist()
    )

    return venues, pair_df


def register_score_routes(app):
    @app.route("/api/score/teams", methods=["GET"])
    def get_score_teams():
        teams = sorted(
            set(match_df["batting_team"].dropna().astype(str).str.strip().unique()).union(
                set(match_df["bowling_team"].dropna().astype(str).str.strip().unique())
            )
        )

        return jsonify({
            "teams": teams,
            "count": len(teams)
        })

    @app.route("/api/score/venues", methods=["POST"])
    def get_score_venues():
        try:
            data = request.get_json(force=True)

            team1 = data["team1"]
            team2 = data["team2"]
            start_year = data.get("start_year")
            end_year = data.get("end_year")

            if team1 == team2:
                return jsonify({"error": "Please select two different teams"}), 400

            venues, pair_df = get_venues_for_team_pair(
                match_df, team1, team2, start_year, end_year
            )

            return jsonify({
                "team1": team1,
                "team2": team2,
                "start_year": start_year,
                "end_year": end_year,
                "venues": venues,
                "venue_count": len(venues),
                "match_count": int(pair_df["match_id"].nunique()) if not pair_df.empty else 0
            })

        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/score/predict", methods=["POST"])
    def predict_score():
        try:
            data = request.get_json(force=True)

            batting_team = data["batting_team"]
            bowling_team = data["bowling_team"]
            venue = data["venue"]
            current_score = int(data["current_score"])
            wickets_lost = int(data["wickets_lost"])
            balls_remaining = int(data["balls_remaining"])
            last_five = int(data["last_five"])

            if batting_team == bowling_team:
                return jsonify({"error": "Batting team and bowling team must be different"}), 400

            if wickets_lost < 0 or wickets_lost > 10:
                return jsonify({"error": "wickets_lost must be between 0 and 10"}), 400

            if balls_remaining < 0 or balls_remaining > 120:
                return jsonify({"error": "balls_remaining must be between 0 and 120"}), 400

            if current_score < 0:
                return jsonify({"error": "current_score cannot be negative"}), 400

            if last_five < 0:
                return jsonify({"error": "last_five cannot be negative"}), 400

            balls_bowled = 120 - balls_remaining

            if balls_bowled <= 0:
                return jsonify({"error": "balls_bowled must be greater than 0"}), 400

            if balls_bowled < 30:
                return jsonify({"error": "Prediction supported only after 5 overs"}), 400

            current_run_rate = (current_score * 6) / balls_bowled

            input_df = pd.DataFrame([{
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "current_score": current_score,
                "wickets_lost": wickets_lost,
                "balls_remaining": balls_remaining,
                "current_run_rate": current_run_rate,
                "last_five": last_five
            }])

            prediction = pipe.predict(input_df)[0]
            prediction = round(float(prediction))
            prediction = max(prediction, current_score)

            return jsonify({
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "current_score": current_score,
                "wickets_lost": wickets_lost,
                "balls_remaining": balls_remaining,
                "last_five": last_five,
                "current_run_rate": round(current_run_rate, 2),
                "predicted_final_score": prediction
            })

        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500