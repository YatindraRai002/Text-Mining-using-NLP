import re
import time
import pandas as pd
from urllib.parse import urlparse, parse_qs
from google_play_scraper import Sort, reviews

def extract_app_id(url: str) -> str:
    parsed = urlparse(url)
    app_id = parse_qs(parsed.query).get("id", [None])[0]
    if not app_id:
        raise ValueError("Could not find an app id in the URL. Expected a Google Play URL containing ?id=com.example.app")
    return app_id

def scrape_google_play(url: str, target: int = 2500, country: str = "in", language: str = "en") -> pd.DataFrame:
    app_id = extract_app_id(url)
    rows = []
    token = None
    seen_tokens = set()

    while len(rows) < target:
        batch, next_token = reviews(
            app_id,
            lang=language,
            country=country,
            sort=Sort.NEWEST,
            count=min(200, target-len(rows)),
            continuation_token=token
        )
        if not batch:
            break
        rows.extend(batch)
        if next_token is None or next_token == token:
            break
        token_key = repr(next_token)
        if token_key in seen_tokens:
            break
        seen_tokens.add(token_key)
        token = next_token
        time.sleep(0.35)

    if not rows:
        raise RuntimeError("No reviews were returned. Check the URL, country/language, network connection or try again later.")

    df = pd.DataFrame(rows)
    wanted = {
        "reviewId":"review_id", "userName":"customer", "content":"review",
        "score":"rating", "at":"review_date", "thumbsUpCount":"helpful_votes",
        "reviewCreatedVersion":"app_version", "replyContent":"developer_reply",
        "repliedAt":"developer_reply_date"
    }
    df = df[[c for c in wanted if c in df.columns]].rename(columns=wanted)
    if "review_id" in df:
        df = df.drop_duplicates("review_id")
    if "review" in df:
        df = df.dropna(subset=["review"])
        df["review"] = df["review"].astype(str).str.strip()
        df = df[df["review"].ne("")]
    return df.reset_index(drop=True)
