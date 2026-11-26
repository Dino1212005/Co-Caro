import math


def create_standings(agent_names):
    return {
        name: {
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "points": 0.0,
        }
        for name in agent_names
    }


def record_result(standings, winner_name, first_name, second_name):
    standings[first_name]["played"] += 1
    standings[second_name]["played"] += 1

    if winner_name is None:
        standings[first_name]["draws"] += 1
        standings[second_name]["draws"] += 1
        standings[first_name]["points"] += 0.5
        standings[second_name]["points"] += 0.5
    else:
        loser_name = second_name if winner_name == first_name else first_name
        standings[winner_name]["wins"] += 1
        standings[winner_name]["points"] += 1.0
        standings[loser_name]["losses"] += 1


def rank_standings(standings):
    return sorted(
        standings.items(),
        key=lambda item: (
            item[1]["points"],
            item[1]["wins"],
            item[1]["draws"],
            item[0],
        ),
        reverse=True,
    )


def wilson_interval(successes, trials, z=1.96):
    if trials <= 0:
        return [0.0, 0.0]
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)
    ) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def elo_ratings(agent_names, matches, k_factor=24):
    ratings = {name: 1500.0 for name in agent_names}
    for match in matches:
        first, second = match["agent_a"], match["agent_b"]
        winner = match.get("winner")
        score_first = 0.5 if winner is None else float(winner == first)
        expected_first = 1 / (1 + 10 ** ((ratings[second] - ratings[first]) / 400))
        adjustment = k_factor * (score_first - expected_first)
        ratings[first] += adjustment
        ratings[second] -= adjustment
    return {name: round(rating, 1) for name, rating in ratings.items()}


def latency_summary(samples):
    def percentile(values, percentile_value):
        if not values:
            return None
        ordered = sorted(values)
        index = (len(ordered) - 1) * percentile_value
        lower = math.floor(index)
        upper = math.ceil(index)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)

    return {
        "moves": len(samples),
        "mean_ms": round(sum(samples) / len(samples), 3) if samples else None,
        "p50_ms": round(percentile(samples, 0.50), 3) if samples else None,
        "p95_ms": round(percentile(samples, 0.95), 3) if samples else None,
        "cost_per_move_ms": round(sum(samples) / len(samples), 3) if samples else None,
    }
