from flask import request, jsonify
import pickle
import pandas as pd

T20_TOTAL_BALLS = 120

with open("models/win_predictor_pipe.pkl", "rb") as f:
    pipe = pickle.load(f)

matches_raw = pd.read_csv("data/ball_by_ball_it20.csv")

if "Unnamed: 0" in matches_raw.columns:
    matches_raw = matches_raw.drop(columns=["Unnamed: 0"])

match_df = matches_raw[matches_raw["Innings"] == 2][
    ["Match ID", "Date", "Venue", "Bat First", "Bat Second"]
].drop_duplicates().copy()

match_df = match_df.rename(columns={
    "Match ID": "match_id",
    "Date": "date",
    "Venue": "venue",
    "Bat First": "bowling_team",
    "Bat Second": "batting_team"
})

match_df["date"] = pd.to_datetime(match_df["date"], errors="coerce")
match_df["year"] = match_df["date"].dt.year


def overs_to_balls(overs: float) -> int:
    whole_overs = int(overs)
    balls_part = int(round((overs - whole_overs) * 10))

    if balls_part < 0:
        balls_part = 0
    if balls_part > 5:
        balls_part = 5

    return whole_overs * 6 + balls_part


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


def register_win_routes(app):
    @app.route("/api/win/teams", methods=["GET"])
    def get_win_teams():
        teams = sorted(
            set(match_df["batting_team"].dropna().astype(str).str.strip().unique()).union(
                set(match_df["bowling_team"].dropna().astype(str).str.strip().unique())
            )
        )

        return jsonify({
            "teams": teams,
            "count": len(teams)
        })

    @app.route("/api/win/venues", methods=["POST"])
    def get_win_venues():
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

    @app.route("/api/win/predict", methods=["POST"])
    def predict_win():
        try:
            data = request.get_json(force=True)

            batting_team = data["batting_team"]
            bowling_team = data["bowling_team"]
            venue = data["venue"]

            target = float(data["target"])
            score = float(data["score"])
            overs_completed = float(data["overs_completed"])
            wickets_out = int(data["wickets_out"])

            balls_used = overs_to_balls(overs_completed)
            balls_used = max(0, min(balls_used, T20_TOTAL_BALLS))

            balls_remaining = T20_TOTAL_BALLS - balls_used
            runs_left = target - score
            wickets_left = 10 - wickets_out
            wickets_left = max(0, min(wickets_left, 10))

            if runs_left <= 0:
                return jsonify({
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "batting_win_probability": 100.0,
                    "bowling_win_probability": 0.0
                })

            if balls_remaining <= 0:
                return jsonify({
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "batting_win_probability": 0.0,
                    "bowling_win_probability": 100.0
                })

            current_run_rate = (score * 6 / balls_used) if balls_used > 0 else 0.0
            required_run_rate = (runs_left * 6 / balls_remaining) if balls_remaining > 0 else 0.0

            X_input = pd.DataFrame([{
                "Venue": venue,
                "Batting_Team": batting_team,
                "Bowling_Team": bowling_team,
                "Target Score": target,
                "Runs_Left": runs_left,
                "Balls Remaining": balls_remaining,
                "wickets_left": wickets_left,
                "current_run_rate": current_run_rate,
                "required_run_rate": required_run_rate,
            }])

            proba = pipe.predict_proba(X_input)[0]
            chase_success = float(proba[1])

            batting_prob = round(chase_success * 100, 2)
            bowling_prob = round((1 - chase_success) * 100, 2)

            return jsonify({
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "batting_win_probability": batting_prob,
                "bowling_win_probability": bowling_prob
            })

        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500