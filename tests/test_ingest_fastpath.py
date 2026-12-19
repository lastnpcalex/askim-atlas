"""Offline tests for the getAuthorFeed fast path in ``ingest.py``.

Covered:
  * replies / quotes / mentions / reposts are extracted directly from each
    visible actor's feed records (no Constellation round-trips), preserving the
    causal direction ``W_int[i, j]`` (i responding to j);
  * zero-like posts are skipped, small total like counts skip the 25-DID
    chunked filter (client-side ``rec.did in v_set``), and large totals keep
    the chunked did filter.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from askim_atlas.ingest import (_assemble_dataset, CONSTELLATION_SOURCES,
                                INTERACTION_WEIGHTS, ConstellationClient,
                                get_author_feed)

ALICE = "did:plc:alice"
BOB = "did:plc:bob"
STRANGER = "did:plc:stranger"

NOW = 1_800_000_000.0
ISO = datetime.fromtimestamp(NOW - 3600, tz=timezone.utc).isoformat().replace("+00:00", "Z")


class FakeHttp:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get_json(self, url, params=None):
        params = dict(params or {})
        self.calls.append((url, params))
        for needle, fn in self.routes.items():
            if needle in url:
                return fn(url, params)
        raise AssertionError(f"unhandled URL: {url} {params}")


def _profiles(url, p):
    actors = p.get("actors")
    if isinstance(actors, str):
        actors = [actors]
    return {"profiles": [{"did": d, "handle": d.split(":")[-1] + ".test"} for d in actors]}


def _rec(**kw):
    rec = {"$type": "app.bsky.feed.post", "text": "hello", "createdAt": ISO}
    rec.update(kw)
    return rec


def _post(uri, author_did, record, **extra):
    p = {"uri": uri, "author": {"did": author_did}, "record": record, "likeCount": 0}
    p.update(extra)
    return p


def _alice_posts():
    return [
        # reply to a bob post
        _post("at://did:plc:alice/app.bsky.feed.post/r1", ALICE,
              _rec(reply={"parent": {"uri": "at://did:plc:bob/app.bsky.feed.post/b1"}})),
        # quote of a bob post
        _post("at://did:plc:alice/app.bsky.feed.post/r2", ALICE,
              _rec(embed={"$type": "app.bsky.embed.record",
                          "record": {"uri": "at://did:plc:bob/app.bsky.feed.post/b2"}})),
        # mention of bob via facet
        _post("at://did:plc:alice/app.bsky.feed.post/r3", ALICE,
              _rec(facets=[{"index": {"byteStart": 0, "byteEnd": 4},
                            "features": [{"$type": "app.bsky.richtext.facet#mention",
                                          "did": BOB}]}])),
        # repost (feed item whose reasonRepost belongs to alice; original is bob's)
        _post("at://did:plc:bob/app.bsky.feed.post/b3", BOB, _rec(text="original"),
              _feed_reason={"$type": "app.bsky.feed.defs#reasonRepost",
                            "by": {"did": ALICE}}),
    ]


def _run(posts_by_author, backlinks_fn):
    http = FakeHttp({
        "app.bsky.actor.getProfiles": _profiles,
        "blue.microcosm.links.getBacklinks": backlinks_fn,
    })
    ds = _assemble_dataset(
        [ALICE, BOB], [], np.zeros(0, dtype=bool), http, ConstellationClient(http),
        hours=24, follows_map={ALICE: [], BOB: []},
        posts_map=posts_by_author, now=NOW)
    return ds, http


def test_feed_interactions_keep_causal_direction():
    def _unexpected(url, p):
        raise AssertionError("Constellation must not be called when no post has likes")

    ds, http = _run({ALICE: _alice_posts(), BOB: []}, _unexpected)
    W = ds["W_int"]

    # alice (row 0) responded to bob (column 1) in four ways.
    expected = (INTERACTION_WEIGHTS["reply"] + INTERACTION_WEIGHTS["quote"]
                + INTERACTION_WEIGHTS["mention"] + INTERACTION_WEIGHTS["repost"])
    assert abs(W[0, 1] - expected) < 1e-12
    assert W[1, 0] == 0.0                      # never transposed
    assert np.all(np.diag(W) == 0.0)
    assert not any("getBacklinks" in c[0] for c in http.calls)


def test_like_zero_skipped_and_small_total_unfiltered():
    seen = []

    def _backlinks(url, p):
        seen.append(dict(p))
        return {"records": [{"did": ALICE, "rkey": "2abcde"},
                            {"did": STRANGER, "rkey": "2fghij"}],
                "cursor": None}

    bob_posts = [
        _post("at://did:plc:bob/app.bsky.feed.post/l0", BOB, _rec(), likeCount=0),
        _post("at://did:plc:bob/app.bsky.feed.post/l1", BOB, _rec(), likeCount=3),
    ]
    ds, http = _run({ALICE: [], BOB: bob_posts}, _backlinks)
    W = ds["W_int"]

    # only the post with likeCount > 0 was queried
    assert len(seen) == 1
    # total likes (3) <= 100 -> no did filter param; stranger filtered client-side
    assert "did" not in seen[0]
    assert abs(W[0, 1] - INTERACTION_WEIGHTS["like"]) < 1e-12
    assert W[1, 0] == 0.0


def test_like_large_total_uses_did_chunking():
    seen = []

    def _backlinks(url, p):
        seen.append(dict(p))
        return {"records": [{"did": ALICE, "rkey": "2abcde"}], "cursor": None}

    bob_posts = [_post("at://did:plc:bob/app.bsky.feed.post/l2", BOB, _rec(), likeCount=500)]
    ds, http = _run({ALICE: [], BOB: bob_posts}, _backlinks)

    assert len(seen) == 1
    assert seen[0].get("did") == [ALICE, BOB]      # 25-DID chunked did filter
    assert abs(ds["W_int"][0, 1] - INTERACTION_WEIGHTS["like"]) < 1e-12


def test_get_author_feed_preserves_repost_reason():
    feed_item = {
        "post": {"uri": "at://did:plc:bob/app.bsky.feed.post/b3",
                 "record": {"createdAt": ISO, "text": "hi"}},
        "reason": {"$type": "app.bsky.feed.defs#reasonRepost", "by": {"did": ALICE}},
    }
    http = FakeHttp({"app.bsky.feed.getAuthorFeed": lambda url, p: {"feed": [feed_item]}})
    posts = get_author_feed(ALICE, http, limit_posts=5, t_start=NOW - 7200, t_end=NOW)
    assert len(posts) == 1
    assert posts[0]["_feed_reason"]["$type"].endswith("reasonRepost")


def test_constellation_like_source_constant():
    assert CONSTELLATION_SOURCES["like"] == "app.bsky.feed.like:subject.uri"
