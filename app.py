from flask import Flask, jsonify
from flask_cors import CORS

from services.win_service import register_win_routes
from services.score_service import register_score_routes
from services.team_service import register_team_routes

app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Cricket ML API is running"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

register_win_routes(app)
register_score_routes(app)
register_team_routes(app)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)