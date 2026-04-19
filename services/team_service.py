from flask import request, jsonify
import pandas as pd
from utils.team_recommender import recommend_team, preprocess_data, get_venues_for_team_pair

raw_data = pd.read_csv("data/filtered_matches.csv")
data = preprocess_data(raw_data)


def register_team_routes(app):
    @app.route("/api/team/recommend", methods=["POST"])
    def recommend_team_route():
        try:
            content = request.get_json(force=True)

            my_team = content["my_team"]
            opponent_team = content["opponent_team"]
            venue = content["venue"]

            num_batters = int(content.get("batters", 5))
            num_bowlers = int(content.get("bowlers", 3))
            num_allrounders = int(content.get("allrounders", 3))
            start_year = int(content.get("start_year", 2023))
            end_year = int(content.get("end_year", 2026))

            result = recommend_team(
                data=data,
                selected_team=my_team,
                opponent_team=opponent_team,
                selected_venue=venue,
                num_batters=num_batters,
                num_bowlers=num_bowlers,
                num_allrounders=num_allrounders,
                start_year=start_year,
                end_year=end_year
            )

            return jsonify(result)

        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/team/venues", methods=["POST"])
    def venues_route():
        try:
            content = request.get_json(force=True)

            team1 = content["team1"]
            team2 = content["team2"]
            start_year = int(content.get("start_year", 2023))
            end_year = int(content.get("end_year", 2026))

            venues = get_venues_for_team_pair(
                data=data,
                team1=team1,
                team2=team2,
                start_year=start_year,
                end_year=end_year
            )

            return jsonify({
                "team1": team1,
                "team2": team2,
                "start_year": start_year,
                "end_year": end_year,
                "venues": venues
            })

        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        
    @app.route("/api/team/teams", methods=["GET"])
    def get_team_teams():
        teams = sorted(
            set(data["batting_team"].dropna().astype(str).str.strip().unique()).union(
                set(data["bowling_team"].dropna().astype(str).str.strip().unique())
            )
        )

        return jsonify({
            "teams": teams,
            "count": len(teams)
        })
    