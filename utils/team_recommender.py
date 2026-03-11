import pandas as pd
import numpy as np
import random
from collections import defaultdict

NON_BOWLER_WICKETS = {
    "run out",
    "retired hurt",
    "obstructing the field",
    "retired out",
}


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()

    d["start_date"] = pd.to_datetime(d["start_date"], errors="coerce")

    for col in ["venue", "batting_team", "bowling_team", "striker", "bowler", "wicket_type", "player_dismissed"]:
        if col in d.columns:
            d[col] = d[col].astype(str).str.strip()

    numeric_cols = ["runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]
    for col in numeric_cols:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0)

    d["is_legal_ball"] = ((d["wides"] == 0) & (d["noballs"] == 0)).astype(int)

    d["wicket_type_clean"] = d["wicket_type"].astype(str).str.lower().str.strip()

    d["is_bowler_wicket"] = (
        d["player_dismissed"].notna() &
        (d["player_dismissed"].astype(str).str.lower() != "nan") &
        (~d["wicket_type_clean"].isin(NON_BOWLER_WICKETS)) &
        (d["wicket_type_clean"] != "nan")
    ).astype(int)

    d["bowler_runs_conceded"] = (
        d["runs_off_bat"] + d["wides"] + d["noballs"] + d["penalty"]
    )

    d["venue_clean"] = d["venue"].astype(str).str.strip().str.lower()
    d["batting_team_clean"] = d["batting_team"].astype(str).str.strip().str.lower()
    d["bowling_team_clean"] = d["bowling_team"].astype(str).str.strip().str.lower()

    return d


def build_player_stats_for_context(context_df: pd.DataFrame, selected_team: str) -> pd.DataFrame:
    selected_team_clean = selected_team.strip().lower()

    batting_data = context_df[
        context_df["batting_team"].astype(str).str.strip().str.lower() == selected_team_clean
    ].copy()

    bowling_data = context_df[
        context_df["bowling_team"].astype(str).str.strip().str.lower() == selected_team_clean
    ].copy()

    batting_stats = batting_data.groupby("striker").agg(
        batting_matches=("match_id", "nunique"),
        total_runs=("runs_off_bat", "sum"),
        balls_faced=("is_legal_ball", "sum")
    ).reset_index().rename(columns={"striker": "player"})

    batting_stats["strike_rate"] = np.where(
        batting_stats["balls_faced"] > 0,
        batting_stats["total_runs"] * 100 / batting_stats["balls_faced"],
        0
    )

    bowling_stats = bowling_data.groupby("bowler").agg(
        bowling_matches=("match_id", "nunique"),
        wickets=("is_bowler_wicket", "sum"),
        legal_balls=("is_legal_ball", "sum"),
        runs_conceded=("bowler_runs_conceded", "sum")
    ).reset_index().rename(columns={"bowler": "player"})

    bowling_stats["overs"] = bowling_stats["legal_balls"] / 6
    bowling_stats["economy_rate"] = np.where(
        bowling_stats["overs"] > 0,
        bowling_stats["runs_conceded"] / bowling_stats["overs"],
        0
    )

    player_stats = pd.merge(
        batting_stats,
        bowling_stats,
        on="player",
        how="outer"
    ).fillna(0)

    player_stats["team"] = selected_team

    def assign_role(row):
        runs = row["total_runs"]
        wickets = row["wickets"]
        balls_bowled = row["legal_balls"]

        if runs >= 40 and wickets >= 2:
            return "allrounder"
        elif wickets >= 3 or balls_bowled >= 24:
            return "bowler"
        else:
            return "batter"

    player_stats["role"] = player_stats.apply(assign_role, axis=1)

    player_stats["batting_reward"] = (
        player_stats["total_runs"] +
        player_stats["strike_rate"] * 0.2
    )

    player_stats["bowling_reward"] = (
        player_stats["wickets"] * 20.0 -
        player_stats["economy_rate"] * 2.0
    )

    def compute_reward(row):
        if row["role"] == "batter":
            return row["batting_reward"]
        elif row["role"] == "bowler":
            return row["bowling_reward"]
        else:
            return row["batting_reward"] + row["bowling_reward"]

    player_stats["base_reward"] = player_stats.apply(compute_reward, axis=1)
    player_stats["context_matches"] = player_stats[["batting_matches", "bowling_matches"]].max(axis=1)

    return player_stats


def build_master_role_table(data: pd.DataFrame) -> pd.DataFrame:
    batting_stats = data.groupby(["batting_team", "striker"]).agg(
        batting_matches=("match_id", "nunique"),
        total_runs=("runs_off_bat", "sum"),
        balls_faced=("is_legal_ball", "sum")
    ).reset_index().rename(columns={
        "batting_team": "team",
        "striker": "player"
    })

    batting_stats["strike_rate"] = np.where(
        batting_stats["balls_faced"] > 0,
        batting_stats["total_runs"] * 100 / batting_stats["balls_faced"],
        0
    )

    bowling_stats = data.groupby(["bowling_team", "bowler"]).agg(
        bowling_matches=("match_id", "nunique"),
        wickets=("is_bowler_wicket", "sum"),
        legal_balls=("is_legal_ball", "sum"),
        runs_conceded=("bowler_runs_conceded", "sum")
    ).reset_index().rename(columns={
        "bowling_team": "team",
        "bowler": "player"
    })

    bowling_stats["overs"] = bowling_stats["legal_balls"] / 6
    bowling_stats["economy_rate"] = np.where(
        bowling_stats["overs"] > 0,
        bowling_stats["runs_conceded"] / bowling_stats["overs"],
        0
    )

    merged = pd.merge(
        batting_stats,
        bowling_stats,
        on=["team", "player"],
        how="outer"
    ).fillna(0)

    def assign_display_role(row):
        runs = row["total_runs"]
        wickets = row["wickets"]
        balls_bowled = row["legal_balls"]

        if runs >= 150 and wickets >= 8:
            return "allrounder"
        elif wickets >= 8 or balls_bowled >= 60:
            return "bowler"
        else:
            return "batter"

    def assign_selection_role(row):
        runs = row["total_runs"]
        wickets = row["wickets"]
        balls_bowled = row["legal_balls"]

        if (runs >= 80 and wickets >= 4) or (runs >= 60 and balls_bowled >= 24):
            return "allrounder"
        elif wickets >= 6 or balls_bowled >= 48:
            return "bowler"
        else:
            return "batter"

    merged["display_role"] = merged.apply(assign_display_role, axis=1)
    merged["selection_role"] = merged.apply(assign_selection_role, axis=1)

    return merged[[
        "team", "player", "display_role", "selection_role",
        "total_runs", "wickets", "legal_balls", "strike_rate", "economy_rate"
    ]]


def build_weighted_context_player_pool(
    data: pd.DataFrame,
    master_role_table: pd.DataFrame,
    selected_team: str,
    opponent_team: str,
    selected_venue: str,
    start_year: int = 2023,
    end_year: int = 2026,
    w_overall: float = 0.25,
    w_opponent: float = 0.40,
    w_venue: float = 0.20,
    w_exact: float = 0.15
):
    d = data.copy()

    d = d[
        (d["start_date"].dt.year >= start_year) &
        (d["start_date"].dt.year <= end_year)
    ].copy()

    team = selected_team.strip().lower()
    opponent = opponent_team.strip().lower()
    venue = selected_venue.strip().lower()

    overall_df = d[
        (d["batting_team_clean"] == team) |
        (d["bowling_team_clean"] == team)
    ].copy()

    opponent_df = d[
        (
            ((d["batting_team_clean"] == team) & (d["bowling_team_clean"] == opponent)) |
            ((d["batting_team_clean"] == opponent) & (d["bowling_team_clean"] == team))
        )
    ].copy()

    venue_df = d[
        (
            (d["batting_team_clean"] == team) |
            (d["bowling_team_clean"] == team)
        ) &
        (d["venue_clean"] == venue)
    ].copy()

    exact_df = d[
        (
            ((d["batting_team_clean"] == team) & (d["bowling_team_clean"] == opponent)) |
            ((d["batting_team_clean"] == opponent) & (d["bowling_team_clean"] == team))
        ) &
        (d["venue_clean"] == venue)
    ].copy()

    overall_stats = build_player_stats_for_context(overall_df, selected_team)
    opponent_stats = build_player_stats_for_context(opponent_df, selected_team)
    venue_stats = build_player_stats_for_context(venue_df, selected_team)
    exact_stats = build_player_stats_for_context(exact_df, selected_team)

    overall_stats = overall_stats[["player", "base_reward", "context_matches"]].rename(columns={
        "base_reward": "reward_overall",
        "context_matches": "matches_overall"
    })

    opponent_stats = opponent_stats[["player", "base_reward", "context_matches"]].rename(columns={
        "base_reward": "reward_opponent",
        "context_matches": "matches_opponent"
    })

    venue_stats = venue_stats[["player", "base_reward", "context_matches"]].rename(columns={
        "base_reward": "reward_venue",
        "context_matches": "matches_venue"
    })

    exact_stats = exact_stats[["player", "base_reward", "context_matches"]].rename(columns={
        "base_reward": "reward_exact",
        "context_matches": "matches_exact"
    })

    merged = overall_stats.merge(opponent_stats, on="player", how="outer")
    merged = merged.merge(venue_stats, on="player", how="outer")
    merged = merged.merge(exact_stats, on="player", how="outer")

    reward_cols = ["reward_overall", "reward_opponent", "reward_venue", "reward_exact"]
    match_cols = ["matches_overall", "matches_opponent", "matches_venue", "matches_exact"]

    for col in reward_cols + match_cols:
        merged[col] = merged[col].fillna(0)

    team_role_table = master_role_table[
        master_role_table["team"].astype(str).str.strip().str.lower() == team
    ].copy()

    merged = merged.merge(
        team_role_table[[
            "player", "display_role", "selection_role",
            "total_runs", "wickets", "legal_balls", "strike_rate", "economy_rate"
        ]],
        on="player",
        how="left"
    )

    merged["display_role"] = merged["display_role"].fillna("batter")
    merged["role"] = merged["selection_role"].fillna("batter")

    merged["conf_overall"] = np.minimum(merged["matches_overall"] / 5.0, 1.0)
    merged["conf_opponent"] = np.minimum(merged["matches_opponent"] / 5.0, 1.0)
    merged["conf_venue"] = np.minimum(merged["matches_venue"] / 5.0, 1.0)
    merged["conf_exact"] = np.minimum(merged["matches_exact"] / 5.0, 1.0)

    merged["adj_overall"] = merged["reward_overall"] * merged["conf_overall"]
    merged["adj_opponent"] = merged["reward_opponent"] * merged["conf_opponent"]
    merged["adj_venue"] = merged["reward_venue"] * merged["conf_venue"]
    merged["adj_exact"] = merged["reward_exact"] * merged["conf_exact"]

    def compute_final_reward(row):
        components = []
        weights = []

        if row["adj_overall"] > 0:
            components.append(row["adj_overall"])
            weights.append(w_overall)

        if row["adj_opponent"] > 0:
            components.append(row["adj_opponent"])
            weights.append(w_opponent)

        if row["adj_venue"] > 0:
            components.append(row["adj_venue"])
            weights.append(w_venue)

        if row["adj_exact"] > 0:
            components.append(row["adj_exact"])
            weights.append(w_exact)

        if not components:
            return 0.0

        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        return sum(c * w for c, w in zip(components, normalized_weights))

    merged["final_reward"] = merged.apply(compute_final_reward, axis=1)
    merged = merged[merged["final_reward"] > 0].copy()

    merged["context_bonus"] = (
        0.15 * merged["adj_opponent"] +
        0.10 * merged["adj_venue"] +
        0.10 * merged["adj_exact"]
    )

    merged["allrounder_bonus"] = np.where(
        merged["role"] == "allrounder",
        40 + 0.03 * merged["total_runs"] + 3 * merged["wickets"],
        0
    )

    merged["reward"] = merged["final_reward"] + merged["context_bonus"] + merged["allrounder_bonus"]
    merged = merged.sort_values("reward", ascending=False).reset_index(drop=True)

    context_info = {
        "overall_rows": int(overall_df.shape[0]),
        "opponent_rows": int(opponent_df.shape[0]),
        "venue_rows": int(venue_df.shape[0]),
        "exact_rows": int(exact_df.shape[0]),
    }

    return merged, context_info


class TeamSelectionEnv:
    def __init__(self, players_df, req_batters=5, req_bowlers=3, req_allrounders=3):
        self.players_df = players_df.reset_index(drop=True)
        self.req_batters = req_batters
        self.req_bowlers = req_bowlers
        self.req_allrounders = req_allrounders
        self.total_required = req_batters + req_bowlers + req_allrounders
        self.reset()

    def reset(self):
        self.selected_indices = []
        self.selected_players = []
        self.batters_count = 0
        self.bowlers_count = 0
        self.allrounders_count = 0
        return self._get_state()

    def _get_state(self):
        return (
            self.batters_count,
            self.bowlers_count,
            self.allrounders_count,
            len(self.selected_players)
        )

    def get_valid_actions(self):
        valid_actions = []

        for idx, row in self.players_df.iterrows():
            if idx in self.selected_indices:
                continue

            role = row["role"]

            if role == "batter" and self.batters_count < self.req_batters:
                valid_actions.append(idx)
            elif role == "bowler" and self.bowlers_count < self.req_bowlers:
                valid_actions.append(idx)
            elif role == "allrounder" and self.allrounders_count < self.req_allrounders:
                valid_actions.append(idx)

        return valid_actions

    def step(self, action):
        row = self.players_df.iloc[action]
        role = row["role"]
        reward = float(row["reward"])

        if role == "batter":
            self.batters_count += 1
        elif role == "bowler":
            self.bowlers_count += 1
        elif role == "allrounder":
            self.allrounders_count += 1

        self.selected_indices.append(action)
        self.selected_players.append(row["player"])

        done = len(self.selected_players) == self.total_required

        if done:
            reward += 50.0

        return self._get_state(), reward, done, {
            "player": row["player"],
            "role": role,
            "reward": reward
        }


def rl_recommend_team(player_pool: pd.DataFrame, req_batters=5, req_bowlers=3, req_allrounders=3, episodes=1500):
    if player_pool.empty:
        return pd.DataFrame()

    player_pool = player_pool.copy()

    role_counts = player_pool["role"].value_counts().to_dict()

    if role_counts.get("allrounder", 0) < req_allrounders:
        shortage = req_allrounders - role_counts.get("allrounder", 0)

        candidates = player_pool[player_pool["role"].isin(["batter", "bowler"])].copy()

        if "total_runs" in candidates.columns and "wickets" in candidates.columns:
            candidates["balance_score"] = (
                0.02 * candidates["total_runs"] +
                4.0 * candidates["wickets"] +
                0.01 * candidates["reward"]
            )
            candidates = candidates.sort_values("balance_score", ascending=False)

            convert_indices = candidates.head(shortage).index.tolist()
            player_pool.loc[convert_indices, "role"] = "allrounder"

    role_counts = player_pool["role"].value_counts().to_dict()

    if role_counts.get("batter", 0) < req_batters or \
       role_counts.get("bowler", 0) < req_bowlers or \
       role_counts.get("allrounder", 0) < req_allrounders:
        return pd.DataFrame()

    env = TeamSelectionEnv(
        players_df=player_pool,
        req_batters=req_batters,
        req_bowlers=req_bowlers,
        req_allrounders=req_allrounders
    )

    q_table = defaultdict(float)

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.992

    def choose_action(state, valid_actions, eps):
        if random.uniform(0, 1) < eps:
            return random.choice(valid_actions)

        q_values = [q_table[(state, a)] for a in valid_actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
        return random.choice(best_actions)

    for _ in range(episodes):
        state = env.reset()
        done = False

        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break

            action = choose_action(state, valid_actions, epsilon)
            next_state, reward, done, _ = env.step(action)

            next_valid_actions = env.get_valid_actions()
            max_future_q = max([q_table[(next_state, a)] for a in next_valid_actions], default=0)

            old_q = q_table[(state, action)]
            q_table[(state, action)] = old_q + alpha * (reward + gamma * max_future_q - old_q)

            state = next_state

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    state = env.reset()
    done = False
    final_selection = []

    while not done:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break

        q_values = [q_table[(state, a)] for a in valid_actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
        action = random.choice(best_actions)

        next_state, reward, done, info = env.step(action)

        final_selection.append({
            "player": info["player"],
            "role": info["role"],
            "reward": round(info["reward"], 2)
        })

        state = next_state

    return pd.DataFrame(final_selection)


def get_venues_for_team_pair(data: pd.DataFrame, team1: str, team2: str, start_year=2023, end_year=2026):
    d = data.copy()

    d = d[
        (d["start_date"].dt.year >= start_year) &
        (d["start_date"].dt.year <= end_year)
    ].copy()

    team1_clean = team1.strip().lower()
    team2_clean = team2.strip().lower()

    pair_df = d[
        (
            ((d["batting_team_clean"] == team1_clean) & (d["bowling_team_clean"] == team2_clean)) |
            ((d["batting_team_clean"] == team2_clean) & (d["bowling_team_clean"] == team1_clean))
        )
    ].copy()

    venues = sorted(pair_df["venue"].dropna().astype(str).str.strip().unique().tolist())
    return venues


def recommend_team(
    data: pd.DataFrame,
    selected_team: str,
    opponent_team: str,
    selected_venue: str,
    num_batters: int = 5,
    num_bowlers: int = 3,
    num_allrounders: int = 3,
    start_year: int = 2023,
    end_year: int = 2026
):
    processed_data = preprocess_data(data)
    master_role_table = build_master_role_table(processed_data)

    player_pool, context_info = build_weighted_context_player_pool(
        data=processed_data,
        master_role_table=master_role_table,
        selected_team=selected_team,
        opponent_team=opponent_team,
        selected_venue=selected_venue,
        start_year=start_year,
        end_year=end_year
    )

    recommended_team_df = rl_recommend_team(
        player_pool=player_pool,
        req_batters=num_batters,
        req_bowlers=num_bowlers,
        req_allrounders=num_allrounders,
        episodes=1500
    )

    if recommended_team_df.empty:
        return {
            "error": "Unable to form a valid team recommendation for the given inputs.",
            "filters_used": {
                "team": selected_team,
                "opponent_team": opponent_team,
                "venue": selected_venue,
                "start_year": start_year,
                "end_year": end_year
            },
            "context_info": context_info
        }

    return {
        "filters_used": {
            "team": selected_team,
            "opponent_team": opponent_team,
            "venue": selected_venue,
            "start_year": start_year,
            "end_year": end_year
        },
        "context_info": context_info,
        "available_players": int(len(player_pool)),
        "role_counts_in_pool": player_pool["role"].value_counts().to_dict(),
        "recommended_team": recommended_team_df.to_dict(orient="records")
    }