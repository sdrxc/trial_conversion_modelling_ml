import pandas as pd


def add_support_features(df: pd.DataFrame) -> pd.DataFrame:
    sent = df["sentiment_score"].fillna(0.0)
    rt = df["avg_response_time_hours"].fillna(df["avg_response_time_hours"].median())
    rr = df["resolved_rate"].fillna(df["resolved_rate"].median())
    nt = df["num_tickets"].fillna(0)
    esc = df["escalated_ticket"].fillna(0)

    df["has_support_contact"] = (nt > 0).astype(int)
    df["low_sentiment"] = (sent < -0.3).astype(int)
    df["negative_sentiment"] = (sent < 0).astype(int)
    df["very_low_sentiment"] = (sent < -0.6).astype(int)
    df["slow_response"] = (rt > 24).astype(int)
    df["very_slow_response"] = (rt > 48).astype(int)
    df["has_escalation"] = esc.astype(int)
    df["low_resolution_rate"] = (rr < 0.5).astype(int)

    df["tickets_per_session"] = nt / df["sessions"].clip(lower=1)
    df["unresolved_count"] = nt * (1 - rr)
    df["resolved_count"] = nt * rr
    df["support_burden"] = nt * (1 - rr) * (1 + (sent < 0).astype(int))

    df["response_time_bin"] = pd.cut(
        rt,
        bins=[-1, 4, 12, 24, 48, 1e9],
        labels=["<4h", "4-12h", "12-24h", "24-48h", ">48h"],
    ).astype(str)
    df["sentiment_bin"] = pd.cut(
        sent,
        bins=[-1.01, -0.5, -0.1, 0.1, 0.5, 1.01],
        labels=["very_neg", "neg", "neutral", "pos", "very_pos"],
    ).astype(str)
    df["resolution_bin"] = pd.cut(
        rr,
        bins=[-0.01, 0.3, 0.6, 0.85, 1.01],
        labels=["low", "mid", "high", "very_high"],
    ).astype(str)

    df["sent_x_tickets"] = sent * nt
    df["esc_x_tickets"] = esc * nt
    df["sent_x_escalation"] = sent * esc
    df["neg_sent_tickets"] = (sent < 0).astype(int) * nt

    return df
