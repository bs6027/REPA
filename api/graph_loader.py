"""
graph_loader.py — Import cleaned_social_media_dataset1.csv into Neo4j
with proper social media engagement relationships.

Run once:
    python graph_loader.py

Node labels & properties:
    (:Brand   {name, total_followers, total_engagement, avg_engagement_rate, post_count})
    (:Account {name, followers, following, joined_date, total_likes, total_views,
               total_comments, total_reposts, total_engagement, post_count, avg_engagement_rate})
    (:Mention {handle})
    (:Post    {post_id, caption, date, views, likes, comments, reposts,
               engagement, engagement_rate, has_image, caption_len, year, month})

Relationships:
    (:Brand)-[:OWNS_ACCOUNT]->(:Account)           — brand's official account
    (:Account)-[:REPOSTS_FOR {post_count, total_engagement}]->(:Brand) — account reposts brand content
    (:Post)-[:PUBLISHED_BY]->(:Account)             — post authored by account
    (:Post)-[:PROMOTES]->(:Brand)                   — post is about this brand
    (:Post)-[:MENTIONS_USER]->(:Mention)            — post @mentions someone
    (:Account)-[:ENGAGES_WITH {strength}]->(:Account) — two accounts mention same entities
    (:Brand)-[:COMPETES_WITH {shared_accounts}]->(:Brand) — brands sharing reposters
"""

import csv
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "Nandan@78")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "cleaned_social_media_dataset1.csv"

BATCH_SIZE = 500

# ---------------------------------------------------------------------------
# Cypher statements
# ---------------------------------------------------------------------------

CONSTRAINTS = [
    "CREATE CONSTRAINT brand_name IF NOT EXISTS FOR (b:Brand) REQUIRE b.name IS UNIQUE",
    "CREATE CONSTRAINT account_name IF NOT EXISTS FOR (a:Account) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT mention_handle IF NOT EXISTS FOR (m:Mention) REQUIRE m.handle IS UNIQUE",
    "CREATE CONSTRAINT post_id IF NOT EXISTS FOR (p:Post) REQUIRE p.post_id IS UNIQUE",
]

INDEXES = [
    "CREATE INDEX brand_engagement IF NOT EXISTS FOR (b:Brand) ON (b.total_engagement)",
    "CREATE INDEX account_engagement IF NOT EXISTS FOR (a:Account) ON (a.total_engagement)",
    "CREATE INDEX post_engagement IF NOT EXISTS FOR (p:Post) ON (p.engagement)",
]


def _batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def load(driver):
    # ── 1. Read & aggregate CSV ────────────────────────────────────────────
    log.info("Reading CSV: %s", CSV_PATH)
    posts = []
    brand_stats = defaultdict(lambda: {"followers": 0, "engagement": 0, "eng_rate_sum": 0.0, "count": 0})
    account_stats = defaultdict(lambda: {
        "followers": 0, "following": 0, "joined_date": "",
        "likes": 0, "views": 0, "comments": 0, "reposts": 0,
        "engagement": 0, "eng_rate_sum": 0.0, "count": 0,
        "brands": set()
    })
    mention_set = set()
    # For brand competition: brand -> set of accounts
    brand_accounts = defaultdict(set)

    with open(CSV_PATH, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            brand   = (row.get("brand") or "").strip()
            account = (row.get("repost_account_name") or "").strip()
            if not brand or not account:
                continue

            post_id     = (row.get("web_scraper_order") or "").strip()
            caption     = (row.get("caption") or "").strip()[:500]
            date        = (row.get("date") or "").strip()

            def safe_int(val, default=0):
                try:
                    return int(float(val))
                except (ValueError, TypeError):
                    return default

            views       = safe_int(row.get("views", 0))
            reposts     = safe_int(row.get("repost", 0))
            likes       = safe_int(row.get("likes", 0))
            comments    = safe_int(row.get("comments", 0))
            followers   = safe_int(row.get("followers", 0))
            following   = safe_int(row.get("following", 0))
            engagement  = safe_int(row.get("engagement", 0))
            has_image   = safe_int(row.get("has_image", 0))
            caption_len = safe_int(row.get("caption_len", 0))
            year        = safe_int(row.get("year", 0))
            month       = safe_int(row.get("month", 0))
            joined_date = (row.get("joined_date") or "").strip()
            try:
                eng_rate = float(row.get("engagement_rate", 0) or 0)
            except ValueError:
                eng_rate = 0.0

            mentions_raw = (row.get("mentions") or "").strip()
            mention_list = []
            if mentions_raw:
                mention_list = [m.strip() for m in mentions_raw.split(",") if m.strip()]
                mention_set.update(mention_list)

            posts.append({
                "post_id": post_id, "brand": brand, "account": account,
                "caption": caption, "date": date,
                "views": views, "reposts": reposts, "likes": likes, "comments": comments,
                "followers": followers, "following": following,
                "engagement": engagement, "engagement_rate": eng_rate,
                "has_image": has_image, "caption_len": caption_len,
                "year": year, "month": month, "joined_date": joined_date,
                "mentions": mention_list,
            })

            # Aggregate brand stats
            bs = brand_stats[brand]
            bs["followers"] = max(bs["followers"], followers)
            bs["engagement"] += engagement
            bs["eng_rate_sum"] += eng_rate
            bs["count"] += 1

            # Aggregate account stats
            ac = account_stats[account]
            ac["followers"]  = max(ac["followers"], followers)
            ac["following"]  = max(ac["following"], following)
            ac["joined_date"] = joined_date or ac["joined_date"]
            ac["likes"]      += likes
            ac["views"]      += views
            ac["comments"]   += comments
            ac["reposts"]    += reposts
            ac["engagement"] += engagement
            ac["eng_rate_sum"] += eng_rate
            ac["count"]      += 1
            ac["brands"].add(brand)

            brand_accounts[brand].add(account)

    log.info("Parsed %d posts, %d brands, %d accounts, %d mentions",
             len(posts), len(brand_stats), len(account_stats), len(mention_set))

    # ── 2. Setup DB ────────────────────────────────────────────────────────
    with driver.session() as s:
        log.info("Creating constraints & indexes …")
        for stmt in CONSTRAINTS + INDEXES:
            try:
                s.run(stmt)
            except Exception as e:
                log.debug("Constraint/index skip: %s", e)

        log.info("Clearing existing data …")
        s.run("MATCH (n) DETACH DELETE n")

    # ── 3. Create Brand nodes ──────────────────────────────────────────────
    log.info("Creating %d Brand nodes …", len(brand_stats))
    brand_rows = []
    for name, st in brand_stats.items():
        brand_rows.append({
            "name": name,
            "total_followers": st["followers"],
            "total_engagement": st["engagement"],
            "avg_engagement_rate": round(st["eng_rate_sum"] / max(st["count"], 1), 8),
            "post_count": st["count"],
        })
    with driver.session() as s:
        for batch in _batched(brand_rows, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                CREATE (b:Brand {
                    name: r.name,
                    total_followers: r.total_followers,
                    total_engagement: r.total_engagement,
                    avg_engagement_rate: r.avg_engagement_rate,
                    post_count: r.post_count
                })
            """, rows=batch)

    # ── 4. Create Account nodes ────────────────────────────────────────────
    log.info("Creating %d Account nodes …", len(account_stats))
    acct_rows = []
    for name, st in account_stats.items():
        acct_rows.append({
            "name": name,
            "followers": st["followers"],
            "following": st["following"],
            "joined_date": st["joined_date"],
            "total_likes": st["likes"],
            "total_views": st["views"],
            "total_comments": st["comments"],
            "total_reposts": st["reposts"],
            "total_engagement": st["engagement"],
            "post_count": st["count"],
            "avg_engagement_rate": round(st["eng_rate_sum"] / max(st["count"], 1), 8),
        })
    with driver.session() as s:
        for batch in _batched(acct_rows, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                CREATE (a:Account {
                    name: r.name,
                    followers: r.followers,
                    following: r.following,
                    joined_date: r.joined_date,
                    total_likes: r.total_likes,
                    total_views: r.total_views,
                    total_comments: r.total_comments,
                    total_reposts: r.total_reposts,
                    total_engagement: r.total_engagement,
                    post_count: r.post_count,
                    avg_engagement_rate: r.avg_engagement_rate
                })
            """, rows=batch)

    # ── 5. Create Mention nodes ────────────────────────────────────────────
    log.info("Creating %d Mention nodes …", len(mention_set))
    mention_rows = [{"handle": h} for h in mention_set]
    with driver.session() as s:
        for batch in _batched(mention_rows, BATCH_SIZE):
            s.run("UNWIND $rows AS r CREATE (m:Mention {handle: r.handle})", rows=batch)

    # ── 6. Create Post nodes (sample: top engagement posts) ────────────────
    # Keep top 500 posts by engagement to avoid overloading the graph
    sorted_posts = sorted(posts, key=lambda p: p["engagement"], reverse=True)
    top_posts = sorted_posts[:500]
    log.info("Creating %d Post nodes (top by engagement) …", len(top_posts))
    with driver.session() as s:
        for batch in _batched(top_posts, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                CREATE (p:Post {
                    post_id: r.post_id,
                    caption: r.caption,
                    date: r.date,
                    views: r.views,
                    likes: r.likes,
                    comments: r.comments,
                    reposts: r.reposts,
                    engagement: r.engagement,
                    engagement_rate: r.engagement_rate,
                    has_image: r.has_image,
                    caption_len: r.caption_len,
                    year: r.year,
                    month: r.month
                })
            """, rows=batch)

    # ── 7. OWNS_ACCOUNT — brand's official account ─────────────────────────
    log.info("Creating OWNS_ACCOUNT relationships …")
    # The brand's own account typically shares the brand name
    owns_pairs = []
    for brand in brand_stats:
        for acct in account_stats:
            if acct.lower() == brand.lower():
                owns_pairs.append({"brand": brand, "account": acct})
    with driver.session() as s:
        s.run("""
            UNWIND $rows AS r
            MATCH (b:Brand {name: r.brand})
            MATCH (a:Account {name: r.account})
            CREATE (b)-[:OWNS_ACCOUNT]->(a)
        """, rows=owns_pairs)
    log.info("  → %d OWNS_ACCOUNT edges", len(owns_pairs))

    # ── 8. REPOSTS_FOR — account reposts brand content ─────────────────────
    log.info("Creating REPOSTS_FOR relationships …")
    repost_agg = defaultdict(lambda: {"count": 0, "engagement": 0})
    for p in posts:
        key = (p["account"], p["brand"])
        repost_agg[key]["count"] += 1
        repost_agg[key]["engagement"] += p["engagement"]

    repost_rows = [
        {"account": k[0], "brand": k[1],
         "post_count": v["count"], "total_engagement": v["engagement"]}
        for k, v in repost_agg.items()
        if k[0].lower() != k[1].lower()  # skip self (handled by OWNS_ACCOUNT)
    ]
    with driver.session() as s:
        for batch in _batched(repost_rows, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                MATCH (a:Account {name: r.account})
                MATCH (b:Brand {name: r.brand})
                CREATE (a)-[:REPOSTS_FOR {
                    post_count: r.post_count,
                    total_engagement: r.total_engagement
                }]->(b)
            """, rows=batch)
    log.info("  → %d REPOSTS_FOR edges", len(repost_rows))

    # ── 9. Post relationships: PUBLISHED_BY, PROMOTES, MENTIONS_USER ───────
    log.info("Creating Post relationships (PUBLISHED_BY, PROMOTES, MENTIONS_USER) …")
    with driver.session() as s:
        # PUBLISHED_BY + PROMOTES
        pub_rows = [{"post_id": p["post_id"], "account": p["account"], "brand": p["brand"]}
                    for p in top_posts]
        for batch in _batched(pub_rows, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                MATCH (p:Post {post_id: r.post_id})
                MATCH (a:Account {name: r.account})
                CREATE (p)-[:PUBLISHED_BY]->(a)
            """, rows=batch)
            s.run("""
                UNWIND $rows AS r
                MATCH (p:Post {post_id: r.post_id})
                MATCH (b:Brand {name: r.brand})
                CREATE (p)-[:PROMOTES]->(b)
            """, rows=batch)

        # MENTIONS_USER
        mention_edges = []
        for p in top_posts:
            for m in p["mentions"]:
                mention_edges.append({"post_id": p["post_id"], "handle": m})
        for batch in _batched(mention_edges, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                MATCH (p:Post {post_id: r.post_id})
                MATCH (m:Mention {handle: r.handle})
                CREATE (p)-[:MENTIONS_USER]->(m)
            """, rows=batch)

    log.info("  → %d PUBLISHED_BY, %d PROMOTES, %d MENTIONS_USER edges",
             len(pub_rows), len(pub_rows), len(mention_edges))

    # ── 10. COMPETES_WITH — brands that share reposting accounts ───────────
    log.info("Creating COMPETES_WITH relationships …")
    brand_list = list(brand_accounts.keys())
    compete_rows = []
    for i in range(len(brand_list)):
        for j in range(i + 1, len(brand_list)):
            b1, b2 = brand_list[i], brand_list[j]
            shared = brand_accounts[b1] & brand_accounts[b2]
            if len(shared) >= 2:
                compete_rows.append({
                    "brand1": b1, "brand2": b2,
                    "shared_accounts": len(shared),
                    "shared_names": ", ".join(sorted(shared)[:10])
                })
    with driver.session() as s:
        s.run("""
            UNWIND $rows AS r
            MATCH (b1:Brand {name: r.brand1})
            MATCH (b2:Brand {name: r.brand2})
            CREATE (b1)-[:COMPETES_WITH {
                shared_accounts: r.shared_accounts,
                shared_names: r.shared_names
            }]->(b2)
        """, rows=compete_rows)
    log.info("  → %d COMPETES_WITH edges", len(compete_rows))

    # ── 11. CROSS_PROMOTES — accounts posting for multiple brands ──────────
    log.info("Creating CROSS_PROMOTES relationships …")
    cross_rows = []
    for acct, st in account_stats.items():
        if len(st["brands"]) > 1:
            brands_sorted = sorted(st["brands"])
            for i in range(len(brands_sorted)):
                for j in range(i + 1, len(brands_sorted)):
                    cross_rows.append({
                        "account": acct,
                        "brand1": brands_sorted[i],
                        "brand2": brands_sorted[j],
                    })
    with driver.session() as s:
        for batch in _batched(cross_rows, BATCH_SIZE):
            s.run("""
                UNWIND $rows AS r
                MATCH (a:Account {name: r.account})
                MATCH (b1:Brand {name: r.brand1})
                MATCH (b2:Brand {name: r.brand2})
                CREATE (a)-[:CROSS_PROMOTES {from_brand: r.brand1, to_brand: r.brand2}]->(a)
            """, rows=batch)
    log.info("  → %d CROSS_PROMOTES (multi-brand accounts)", len(cross_rows))

    # ── Summary ────────────────────────────────────────────────────────────
    with driver.session() as s:
        counts = s.run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS cnt").data()
        edges = s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS cnt ORDER BY cnt DESC").data()

    log.info("=== Import complete ===")
    for c in counts:
        log.info("  %-10s nodes: %d", c["label"], c["cnt"])
    for e in edges:
        log.info("  [%-20s] edges: %d", e["t"], e["cnt"])


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    log.info("Connecting to Neo4j at %s …", NEO4J_URI)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        log.info("Connected.")
        load(driver)
    except Exception as exc:
        log.error("Failed: %s", exc)
        sys.exit(1)
    finally:
        driver.close()
    log.info("Done. Open Neo4j Browser at http://localhost:7474")
