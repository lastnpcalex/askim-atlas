"""ATProto + Microcosm Constellation ingestion for ``askim-atlas``.

Two entrypoints:
  * ``ingest_labeler`` -- labeler community PoC (e.g. @mods.ver.ooo simcluster/simfriends).
  * ``ingest_ego``     -- personal handle microscope (focal user + top neighborhood).

Row-Receiver / Column-Driver convention throughout: ``A_VV[i, j] = 1`` means
account ``i`` follows account ``j`` (i reads j's timeline).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

USER_AGENT = "askim-atlas/0.2"
DEFAULT_DELAY = 0.04
RETRY_STATUS = {429, 500, 502, 503, 504}
BACKOFF = (0.6, 1.2, 2.4, 4.8)

PUBLIC_API = "https://public.api.bsky.app"
CONSTELLATION_BASE = "https://constellation.microcosm.blue"
CONSTELLATION_PATH = "/xrpc/blue.microcosm.links.getBacklinks"

CONSTELLATION_SOURCES = {
    "follow": "app.bsky.graph.follow:subject",
    "reply": "app.bsky.feed.post:reply.parent.uri",
    "quote": "app.bsky.feed.post:embed.record.uri",
    "repost": "app.bsky.feed.repost:subject.uri",
    "like": "app.bsky.feed.like:subject.uri",
    "mention": "app.bsky.feed.post:facets[app.bsky.richtext.facet#mention].did",
}

INTERACTION_WEIGHTS = {
    "reply": 1.0,
    "quote": 1.0,
    "repost": 0.5,
    "like": 0.2,
    "mention": 0.75,
}

_TID_ALPHABET = "234567abcdefghijklmnopqrstuvwxyz"
_TID_INDEX = {c: i for i, c in enumerate(_TID_ALPHABET)}
TID_LENGTH = 13


class HttpError(RuntimeError):
    def __init__(self, status, url, body=""):
        self.status = int(status)
        self.url = url
        self.body = body
        super().__init__(f"HTTP {status} for {url}: {str(body)[:200]}")


def _parse_iso_ts(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _did_from_at_uri(uri):
    if not isinstance(uri, str):
        return None
    if uri.startswith("at://"):
        rest = uri[5:]
        return rest.split("/", 1)[0] or None
    return None


def _post_ts(post):
    rec = post.get("record") or {}
    ts = _parse_iso_ts(rec.get("createdAt"))
    if ts is None:
        ts = _parse_iso_ts(post.get("indexedAt"))
    return ts


def _quoted_uri_from_embed(embed):
    """Quoted record URI from a post embed (``record`` / ``recordWithMedia``)."""
    if not isinstance(embed, dict):
        return None
    rec = embed.get("record")
    if not isinstance(rec, dict):
        return None
    uri = rec.get("uri")
    if isinstance(uri, str):
        return uri
    inner = rec.get("record")
    if isinstance(inner, dict):
        uri = inner.get("uri")
        if isinstance(uri, str):
            return uri
    return None


def _mention_dids_from_record(record):
    """DIDs mentioned through ``app.bsky.richtext.facet#mention`` facets."""
    out = []
    facets = record.get("facets") if isinstance(record, dict) else None
    if not isinstance(facets, list):
        return out
    for facet in facets:
        if not isinstance(facet, dict):
            continue
        feats = facet.get("features")
        if not isinstance(feats, list):
            continue
        for feat in feats:
            if not isinstance(feat, dict):
                continue
            if str(feat.get("$type", "")).endswith("#mention"):
                did = feat.get("did")
                if isinstance(did, str) and did:
                    out.append(did)
    return out


def _extract_feed_interactions(visible_dids, idx_v, posts_by_author, W_int):
    """Intra-V replies / quotes / mentions / reposts straight from getAuthorFeed.

    Each visible actor's own feed already contains their record, so these four
    interaction types need no Constellation backlink round-trips.

    Row-receiver / column-driver: ``W_int[i, j]`` counts interactions of
    visible actor ``i`` with content authored by ``j`` (i responding to j).
    """
    for i, did in enumerate(visible_dids):
        for post in posts_by_author.get(did) or []:
            if not isinstance(post, dict):
                continue
            rec = post.get("record") or {}

            # Feed items carrying a reasonRepost are the *original* post object
            # plus a repost reason: the reposting actor is i, the target is the
            # original author (do not attribute the original's text to i).
            reason = post.get("_feed_reason")
            if isinstance(reason, dict) and str(reason.get("$type", "")).endswith("reasonRepost"):
                author = post.get("author") or {}
                target_did = author.get("did") if isinstance(author, dict) else None
                j = idx_v.get(target_did) if isinstance(target_did, str) else None
                if j is not None and j != i:
                    W_int[i, j] += INTERACTION_WEIGHTS["repost"]
                continue

            # replies: record.reply.parent.uri -> parent author DID
            reply = rec.get("reply")
            parent = reply.get("parent") if isinstance(reply, dict) else None
            parent_uri = parent.get("uri") if isinstance(parent, dict) else None
            pdid = _did_from_at_uri(parent_uri)
            j = idx_v.get(pdid) if pdid else None
            if j is not None and j != i:
                W_int[i, j] += INTERACTION_WEIGHTS["reply"]

            # quotes: record.embed -> quoted record URI -> author DID
            qdid = _did_from_at_uri(_quoted_uri_from_embed(rec.get("embed")))
            j = idx_v.get(qdid) if qdid else None
            if j is not None and j != i:
                W_int[i, j] += INTERACTION_WEIGHTS["quote"]

            # mentions: record.facets #mention did
            for mdid in _mention_dids_from_record(rec):
                j = idx_v.get(mdid)
                if j is not None and j != i:
                    W_int[i, j] += INTERACTION_WEIGHTS["mention"]


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------
class HttpJsonClient:
    """Tiny urllib JSON client with politeness delay, retry and exponential backoff."""

    def __init__(self, delay=DEFAULT_DELAY, timeout=30.0, user_agent=USER_AGENT, max_attempts=5):
        self.delay = float(delay)
        self.timeout = float(timeout)
        self.user_agent = user_agent
        self.max_attempts = int(max_attempts)
        self._last = 0.0

    def _politeness_sleep(self):
        if self.delay <= 0:
            return
        now = time.monotonic()
        wait = self.delay - (now - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def get_json(self, url, params=None):
        if params:
            pairs = []
            for key, value in params.items():
                if value is None:
                    continue
                if isinstance(value, (list, tuple)):
                    for item in value:
                        pairs.append((str(key), str(item)))
                else:
                    pairs.append((str(key), str(value)))
            qs = urllib.parse.urlencode(pairs)
            if qs:
                url = url + ("&" if "?" in url else "?") + qs

        last_err = None
        for attempt in range(self.max_attempts):
            self._politeness_sleep()
            req = urllib.request.Request(
                url, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                return json.loads(raw)
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")
                except Exception:  # pragma: no cover - defensive
                    pass
                err = HttpError(exc.code, url, body)
                last_err = err
                if exc.code in RETRY_STATUS and attempt < self.max_attempts - 1:
                    wait = BACKOFF[min(attempt, len(BACKOFF) - 1)]
                    if exc.code == 429:
                        try:
                            reset = float(exc.headers.get("RateLimit-Reset")) if exc.headers else 0.0
                            wait = max(wait, min(reset, 30.0))
                        except Exception:  # pragma: no cover - defensive
                            pass
                    time.sleep(wait)
                    continue
                raise err
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
                last_err = HttpError(0, url, str(exc))
                if attempt < self.max_attempts - 1:
                    time.sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
                    continue
                raise last_err
        raise last_err


# ---------------------------------------------------------------------------
# Protocol primitives
# ---------------------------------------------------------------------------
def decode_tid_timestamp(rkey):
    """Decode an ATProto TID rkey to UTC Unix seconds (float), or None if invalid."""
    if not isinstance(rkey, str) or len(rkey) != TID_LENGTH:
        return None
    val = 0
    for ch in rkey:
        idx = _TID_INDEX.get(ch)
        if idx is None:
            return None
        val = (val << 5) | idx
    if (val >> 63) != 0:
        return None
    return (val >> 10) / 1_000_000.0


def encode_tid_timestamp(ts_sec):
    """Inverse of ``decode_tid_timestamp`` for testing (clock-id bits zero)."""
    val = int(round(float(ts_sec) * 1_000_000)) << 10
    chars = []
    for _ in range(TID_LENGTH):
        chars.append(_TID_ALPHABET[val & 31])
        val >>= 5
    return "".join(reversed(chars))


def resolve_handle(handle, client):
    """Resolve a handle to a DID (passes through did:* strings)."""
    if isinstance(handle, str) and handle.startswith("did:"):
        return handle
    data = client.get_json(
        f"{PUBLIC_API}/xrpc/com.atproto.identity.resolveHandle", {"handle": handle})
    return data["did"]


def resolve_labeler_endpoint(did, client):
    """Resolve an ATProto labeler DID to its serviceEndpoint URL."""
    if did.startswith("did:plc:"):
        doc = client.get_json(f"https://plc.directory/{did}")
    elif did.startswith("did:web:"):
        rest = did[len("did:web:"):]
        parts = rest.split(":")
        host = parts[0]
        path = "/".join(parts[1:])
        if path:
            url = f"https://{host}/{path}/did.json"
        else:
            url = f"https://{host}/.well-known/did.json"
        doc = client.get_json(url)
    else:
        raise ValueError(f"unsupported DID method for labeler resolution: {did}")

    for svc in doc.get("service", []) or []:
        sid = str(svc.get("id", ""))
        typ = str(svc.get("type", ""))
        if sid.endswith("#atproto_labeler") or typ == "AtprotoLabeler":
            ep = svc.get("serviceEndpoint", "")
            if isinstance(ep, dict):
                ep = ep.get("url", "")
            return str(ep).rstrip("/")
    raise ValueError(f"no #atproto_labeler service entry in DID document for {did}")


# ---------------------------------------------------------------------------
# Microcosm Constellation client
# ---------------------------------------------------------------------------
class ConstellationClient:
    """blue.microcosm.links.getBacklinks client with 25-DID chunking and TID early stop."""

    def __init__(self, client=None, chunk_size=25, default_limit=100):
        self.client = client or HttpJsonClient()
        self.chunk_size = int(chunk_size)
        self.default_limit = int(default_limit)
        self.request_log = []  # (url, params) of every HTTP request actually issued

    def _one_chunk(self, subject, source, did_chunk, since_ts, limit, max_pages):
        records = []
        cursor = None
        pages = 0
        while True:
            params = {"subject": subject, "source": source, "limit": int(limit)}
            if since_ts is not None:
                params["reverse"] = "true"
            if cursor:
                params["cursor"] = cursor
            if did_chunk is not None:
                params["did"] = list(did_chunk)
            self.request_log.append(("constellation", params))
            data = self.client.get_json(CONSTELLATION_BASE + CONSTELLATION_PATH, params)
            recs = data.get("records") or []
            stop = False
            for rec in recs:
                ts = decode_tid_timestamp(rec.get("rkey", ""))
                if since_ts is not None and ts is not None and ts < since_ts:
                    stop = True
                    break
                records.append(rec)
            cursor = data.get("cursor")
            pages += 1
            if stop or not cursor or len(recs) < int(limit):
                break
            if max_pages is not None and pages >= int(max_pages):
                break
        return records

    def get_backlinks(self, subject, source, dids=None, since_ts=None,
                      limit=None, max_pages=None):
        limit = self.default_limit if limit is None else int(limit)
        if dids is None:
            chunks = [None]
        else:
            dl = list(dids)
            if not dl:
                return []
            chunks = [dl[i:i + self.chunk_size] for i in range(0, len(dl), self.chunk_size)]
        out = []
        for chunk in chunks:
            out.extend(self._one_chunk(subject, source, chunk, since_ts, limit, max_pages))
        return out


# ---------------------------------------------------------------------------
# Public API pagination helpers
# ---------------------------------------------------------------------------
def _paginated(client, url, params, key, max_items=2000, page_limit=100):
    out = []
    cursor = None
    while True:
        p = dict(params)
        p["limit"] = int(page_limit)
        if cursor:
            p["cursor"] = cursor
        data = client.get_json(url, p)
        items = data.get(key) or []
        out.extend(items)
        cursor = data.get("cursor")
        if not cursor or not items or len(out) >= max_items:
            break
    return out[:max_items]


def get_follows(did, client, max_items=2000):
    return _paginated(client, f"{PUBLIC_API}/xrpc/app.bsky.graph.getFollows",
                      {"actor": did}, "follows", max_items=max_items)


def get_followers(did, client, max_items=2000):
    return _paginated(client, f"{PUBLIC_API}/xrpc/app.bsky.graph.getFollowers",
                      {"actor": did}, "followers", max_items=max_items)


def get_profiles(dids, client, chunk_size=25):
    profiles = {}
    dl = list(dids)
    for i in range(0, len(dl), chunk_size):
        chunk = dl[i:i + chunk_size]
        data = client.get_json(f"{PUBLIC_API}/xrpc/app.bsky.actor.getProfiles",
                               {"actors": chunk})
        for prof in data.get("profiles", []) or []:
            profiles[prof.get("did")] = prof
    return profiles


def get_author_feed(did, client, limit_posts=30, t_start=None, t_end=None):
    """Fetch up to ``limit_posts`` posts by ``did`` inside [t_start, t_end]."""
    out = []
    cursor = None
    while True:
        params = {"actor": did, "limit": 50}
        if cursor:
            params["cursor"] = cursor
        data = client.get_json(f"{PUBLIC_API}/xrpc/app.bsky.feed.getAuthorFeed", params)
        items = data.get("feed") or []
        stop = False
        for item in items:
            if isinstance(item, dict) and "post" in item:
                post = item["post"]
                reason = item.get("reason")
                if isinstance(reason, dict):
                    # remember repost reasons so feed records can be read directly
                    post["_feed_reason"] = reason
            else:
                post = item
            ts = _post_ts(post)
            if ts is not None and t_start is not None and ts < t_start:
                stop = True
                break
            if ts is not None and t_end is not None and ts > t_end:
                continue
            out.append(post)
            if len(out) >= limit_posts:
                break
        cursor = data.get("cursor")
        if stop or not cursor or len(out) >= limit_posts:
            break
    return out[:limit_posts]


# ---------------------------------------------------------------------------
# Labeler label replay
# ---------------------------------------------------------------------------
def replay_account_labels(raw_labels, visible_labels, shell_labels=None, as_of_ts=None):
    """Chronological replay of account labels with negations and expirations.

    Returns (visible_dids, bath_dids, bath_is_shell).
    """
    visible_set = set(visible_labels or [])
    shell_set = set(shell_labels or [])

    events = []
    for lab in raw_labels:
        uri = lab.get("uri", "")
        if not isinstance(uri, str) or not uri.startswith("did:"):
            continue
        cts = _parse_iso_ts(lab.get("cts"))
        if cts is None:
            continue
        if as_of_ts is not None and cts > as_of_ts:
            continue
        exp = _parse_iso_ts(lab.get("exp"))
        if exp is not None:
            ref = as_of_ts if as_of_ts is not None else time.time()
            if exp <= ref:
                continue
        val = lab.get("val")
        neg = bool(lab.get("neg", False))
        events.append((cts, 1 if neg else 0, uri, val))

    events.sort(key=lambda e: (e[0], e[1]))

    active = {}
    for _cts, neg, did, val in events:
        s = active.setdefault(did, set())
        if neg:
            s.discard(val)
        else:
            s.add(val)
    active = {d: s for d, s in active.items() if s}

    visible_dids = sorted(d for d, s in active.items() if s & visible_set)
    vis_set = set(visible_dids)
    bath_dids = sorted(d for d in active if d not in vis_set)
    bath_is_shell = np.array([bool(active[d] & shell_set) for d in bath_dids], dtype=bool)
    return visible_dids, bath_dids, bath_is_shell


def fetch_labeler_labels(endpoint, labeler_did, client):
    """Paginate com.atproto.label.queryLabels for account labels from a labeler."""
    url = f"{endpoint}/xrpc/com.atproto.label.queryLabels"
    labels = []
    cursor = None
    uri_pattern = "*"
    used_fallback = False
    while True:
        params = {"sources": labeler_did, "uriPatterns": uri_pattern, "limit": 250}
        if cursor:
            params["cursor"] = cursor
        try:
            data = client.get_json(url, params)
        except HttpError as exc:
            if exc.status == 400 and not used_fallback:
                uri_pattern = "did:*"
                used_fallback = True
                cursor = None
                continue
            raise
        labels.extend(data.get("labels") or [])
        cursor = data.get("cursor")
        if not cursor:
            break
    return labels


# ---------------------------------------------------------------------------
# Shared dataset assembly
# ---------------------------------------------------------------------------
def _assemble_dataset(visible_dids, bath_dids, bath_is_shell, client, constellation, *,
                      hours=0, focal_index=-1, meta=None, follows_map=None,
                      posts_map=None, now=None, include_likes=True):
    n_v = len(visible_dids)
    n_h = len(bath_dids)
    idx_v = {d: i for i, d in enumerate(visible_dids)}
    idx_h = {d: k for k, d in enumerate(bath_dids)}

    A_VV = np.zeros((n_v, n_v), dtype=np.float64)
    A_VH = np.zeros((n_v, n_h), dtype=np.float64)
    W_int = np.zeros((n_v, n_v), dtype=np.float64)

    # ---- follows -> A_VV, A_VH ---------------------------------------------
    for i, did in enumerate(visible_dids):
        fs = None
        if follows_map is not None:
            fs = follows_map.get(did)
        if fs is None:
            fs = get_follows(did, client)
        for f in fs:
            fd = f.get("did") if isinstance(f, dict) else str(f)
            if not fd or fd == did:
                continue
            j = idx_v.get(fd)
            if j is not None:
                A_VV[i, j] = 1.0
            else:
                k = idx_h.get(fd)
                if k is not None:
                    A_VH[i, k] = 1.0

    # ---- profiles -> handles (visible + top 50 bath by A_VH column sum) -----
    top_bath = list(np.argsort(-A_VH.sum(axis=0))[:50]) if n_h else []
    profile_dids = list(visible_dids) + [bath_dids[k] for k in top_bath if A_VH[:, k].sum() > 0]
    prof = get_profiles(profile_dids, client) if profile_dids else {}

    visible_handles = [str((prof.get(d, {}) or {}).get("handle") or d.split(":")[-1][:16])
                       for d in visible_dids]
    bath_handles = [str((prof.get(d, {}) or {}).get("handle") or d.split(":")[-1][:16])
                    for d in bath_dids]
    visible_avatars = [str((prof.get(d, {}) or {}).get("avatar") or "")
                       for d in visible_dids]

    # ---- interactions + activity bins when hours > 0 -------------------------
    S_v = None
    actor_texts = [""] * n_v
    if hours and float(hours) > 0:
        now_ts = float(now) if now is not None else time.time()
        t_start = now_ts - float(hours) * 3600.0
        t_end = now_ts
        T_bins = max(1, int(hours))
        S_v = -np.ones((T_bins, n_v), dtype=np.float64)

        posts_by_author = {}
        for j, did in enumerate(visible_dids):
            posts = None
            if posts_map is not None:
                posts = posts_map.get(did)
            if posts is None:
                posts = get_author_feed(did, client, 30, t_start, t_end)
            posts_by_author[did] = posts
            texts = []
            for post in posts:
                ts = _post_ts(post)
                if ts is not None:
                    b = int((ts - t_start) // 3600.0)
                    if 0 <= b < T_bins:
                        S_v[b, j] = 1.0
                rec = post.get("record") or {}
                text = rec.get("text")
                if text:
                    texts.append(str(text))
            bio = str((prof.get(did, {}) or {}).get("description") or "")
            actor_texts[j] = (bio + " " + " ".join(texts))[:2000]

        # Fast path: replies / quotes / mentions / reposts are all visible in
        # each actor's own getAuthorFeed records -> no Constellation round-trips.
        _extract_feed_interactions(visible_dids, idx_v, posts_by_author, W_int)

        # Remaining Constellation query: likes only (opt-out via include_likes).
        # getAuthorFeed posts carry likeCount: skip posts with 0 likes, and omit
        # the 25-DID chunked did filter whenever the post interaction count fits
        # one unfiltered page (<= 100, or total like count across posts <= 100),
        # filtering rec.did in v_set client-side instead.
        if include_likes:
            like_source = CONSTELLATION_SOURCES["like"]
            total_likes = 0
            for did in visible_dids:
                for post in posts_by_author.get(did) or []:
                    total_likes += int(post.get("likeCount") or 0)
            v_set = set(visible_dids)
            for j, did in enumerate(visible_dids):
                for post in posts_by_author.get(did) or []:
                    uri = post.get("uri")
                    like_count = int(post.get("likeCount") or 0)
                    if not uri or like_count == 0:
                        continue
                    if like_count <= 100 or total_likes <= 100:
                        recs = constellation.get_backlinks(
                            subject=uri, source=like_source, dids=None, since_ts=t_start)
                        recs = [r for r in recs if r.get("did") in v_set]
                    else:
                        recs = constellation.get_backlinks(
                            subject=uri, source=like_source, dids=visible_dids, since_ts=t_start)
                    for r in recs:
                        i = idx_v.get(r.get("did"))
                        if i is not None and i != j:
                            W_int[i, j] += INTERACTION_WEIGHTS["like"]

        np.fill_diagonal(W_int, 0.0)

    meta = dict(meta or {})
    meta.update({
        "n_visible": n_v,
        "n_bath": n_h,
        "hours": float(hours),
    })

    return {
        "A_VV": A_VV,
        "A_VH": A_VH,
        "bath_is_shell": np.asarray(bath_is_shell, dtype=bool),
        "W_int": W_int,
        "S_v": S_v,
        "visible_dids": list(visible_dids),
        "bath_dids": list(bath_dids),
        "visible_handles": visible_handles,
        "bath_handles": bath_handles,
        "visible_avatars": visible_avatars,
        "actor_texts": actor_texts,
        "focal_index": int(focal_index),
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Mode 1: labeler ingestion
# ---------------------------------------------------------------------------
def ingest_labeler(labeler, visible_labels, shell_labels=None, hours=168,
                   as_of=None, max_bath=2000, client=None, constellation=None,
                   now=None):
    client = client or HttpJsonClient()
    constellation = constellation or ConstellationClient(client)
    if isinstance(visible_labels, str):
        visible_labels = [visible_labels]
    if isinstance(shell_labels, str):
        shell_labels = [shell_labels]
    visible_labels = list(visible_labels or [])
    shell_labels = list(shell_labels or [])

    labeler_did = resolve_handle(labeler, client)
    endpoint = resolve_labeler_endpoint(labeler_did, client)
    raw_labels = fetch_labeler_labels(endpoint, labeler_did, client)

    as_of_ts = _parse_iso_ts(as_of) if isinstance(as_of, str) else as_of
    if as_of_ts is None:
        as_of_ts = float(now) if now is not None else time.time()

    visible_dids, bath_dids, bath_is_shell = replay_account_labels(
        raw_labels, visible_labels, shell_labels, as_of_ts)
    if len(bath_dids) > max_bath:
        bath_dids = bath_dids[:max_bath]
        bath_is_shell = bath_is_shell[:max_bath]

    meta = {
        "mode": "labeler",
        "labeler": labeler,
        "labeler_did": labeler_did,
        "visible_labels": visible_labels,
        "shell_labels": shell_labels,
        "hours": float(hours),
        "as_of": as_of_ts,
    }
    return _assemble_dataset(visible_dids, bath_dids, bath_is_shell, client, constellation,
                             hours=hours, focal_index=-1, meta=meta, now=now)


# ---------------------------------------------------------------------------
# Mode 2: personal ego ingestion
# ---------------------------------------------------------------------------
def ingest_ego(handle, max_visible=240, hours=168, min_bath_shared=3,
               max_bath=2000, client=None, constellation=None, now=None):
    client = client or HttpJsonClient()
    constellation = constellation or ConstellationClient(client)
    now_ts = float(now) if now is not None else time.time()

    focal_did = resolve_handle(handle, client)
    F_out = {f.get("did") for f in get_follows(focal_did, client, 2000)
             if isinstance(f, dict) and f.get("did")}
    F_in = {f.get("did") for f in get_followers(focal_did, client, 2000)
            if isinstance(f, dict) and f.get("did")}

    n_int = defaultdict(float)
    focal_posts = []
    if hours and float(hours) > 0:
        t_start = now_ts - float(hours) * 3600.0
        focal_posts = get_author_feed(focal_did, client, 80, t_start, now_ts)
        for post in focal_posts:
            rec = post.get("record") or {}
            reply = rec.get("reply") or {}
            parent = reply.get("parent") if isinstance(reply, dict) else None
            pdid = _did_from_at_uri(parent.get("uri")) if isinstance(parent, dict) else None
            if pdid and pdid != focal_did:
                n_int[pdid] += 1.0
            emb = rec.get("embed") or {}
            if isinstance(emb, dict):
                rec_obj = emb.get("record")
                if isinstance(rec_obj, dict):
                    qdid = _did_from_at_uri(rec_obj.get("uri"))
                    if qdid and qdid != focal_did:
                        n_int[qdid] += 1.0
        for post in focal_posts:
            uri = post.get("uri")
            if not uri:
                continue
            for src_name, count_key in (("reply", "replyCount"), ("quote", "quoteCount"),
                                        ("repost", "repostCount"), ("mention", None)):
                if count_key is not None:
                    cnt = post.get(count_key)
                    if cnt is not None and int(cnt) == 0:
                        continue
                recs = constellation.get_backlinks(
                    subject=uri, source=CONSTELLATION_SOURCES[src_name],
                    dids=None, since_ts=t_start)
                for r in recs:
                    d = r.get("did")
                    if d and d != focal_did:
                        n_int[d] += 1.0

    def score(c):
        return (3.0 * (c in F_out and c in F_in)
                + 1.5 * (c in F_out)
                + 0.75 * (c in F_in)
                + 2.0 * float(np.log1p(n_int.get(c, 0.0))))

    candidates = set(F_out) | set(F_in) | set(n_int)
    candidates.discard(focal_did)
    ranked = sorted(candidates, key=lambda c: (-score(c), c))
    visible_dids = [focal_did] + ranked[:max(0, int(max_visible) - 1)]

    # ---- 2-hop shared bath induction ---------------------------------------
    vis_set = set(visible_dids)
    follows_map = {}
    ext_counts = Counter()
    for did in visible_dids:
        fs = get_follows(did, client, 2000)
        follows_map[did] = fs
        for f in fs:
            fd = f.get("did") if isinstance(f, dict) else str(f)
            if fd and fd not in vis_set:
                ext_counts[fd] += 1

    bath_candidates = [(d, c) for d, c in ext_counts.items() if c >= int(min_bath_shared)]
    bath_candidates.sort(key=lambda x: (-x[1], x[0]))
    bath_candidates = bath_candidates[:int(max_bath)]
    bath_dids = [d for d, _ in bath_candidates]
    counts = np.array([c for _, c in bath_candidates], dtype=np.float64)

    bath_is_shell = np.zeros(len(bath_dids), dtype=bool)
    if len(bath_dids):
        n_shell = max(1, int(round(0.15 * len(bath_dids))))
        top = np.argsort(-counts)[:n_shell]
        bath_is_shell[top] = True

    meta = {
        "mode": "ego",
        "handle": handle,
        "focal_did": focal_did,
        "max_visible": int(max_visible),
        "hours": float(hours),
        "min_bath_shared": int(min_bath_shared),
    }
    posts_map = {focal_did: focal_posts} if focal_posts else None
    return _assemble_dataset(visible_dids, bath_dids, bath_is_shell, client, constellation,
                             hours=hours, focal_index=0, meta=meta,
                             follows_map=follows_map, posts_map=posts_map, now=now_ts)


# ---------------------------------------------------------------------------
# Dataset .npz persistence
# ---------------------------------------------------------------------------
def save_dataset(path, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    A_VV = np.asarray(dataset["A_VV"], dtype=np.float64)
    n_v = A_VV.shape[0]
    A_VH = dataset.get("A_VH")
    if A_VH is None:
        A_VH = np.zeros((n_v, 0), dtype=np.float64)
    payload = {
        "A_VV": A_VV,
        "A_VH": np.asarray(A_VH, dtype=np.float64),
        "bath_is_shell": np.asarray(dataset.get("bath_is_shell", []), dtype=bool),
        "W_int": np.asarray(dataset.get("W_int", np.zeros((n_v, n_v))), dtype=np.float64),
        "visible_dids": np.asarray([str(x) for x in dataset.get("visible_dids", [])], dtype=str),
        "bath_dids": np.asarray([str(x) for x in dataset.get("bath_dids", [])], dtype=str),
        "focal_index": np.int64(dataset.get("focal_index", -1)),
        "meta_json": np.array(json.dumps(dataset.get("meta", {}))),
        "visible_handles": np.asarray([str(x) for x in dataset.get("visible_handles", [])], dtype=str),
        "bath_handles": np.asarray([str(x) for x in dataset.get("bath_handles", [])], dtype=str),
        "visible_avatars": np.asarray([str(x) for x in dataset.get("visible_avatars", [])], dtype=str),
        "actor_texts": np.asarray([str(x) for x in dataset.get("actor_texts", [])], dtype=str),
    }
    if dataset.get("S_v") is not None:
        payload["S_v"] = np.asarray(dataset["S_v"], dtype=np.float64)
    np.savez_compressed(path, **payload)
    return path


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        out = {
            "A_VV": np.asarray(data["A_VV"], dtype=np.float64),
            "A_VH": np.asarray(data["A_VH"], dtype=np.float64) if "A_VH" in keys else None,
            "bath_is_shell": np.asarray(data["bath_is_shell"], dtype=bool) if "bath_is_shell" in keys else None,
            "W_int": np.asarray(data["W_int"], dtype=np.float64) if "W_int" in keys else None,
            "visible_dids": [str(x) for x in data["visible_dids"]] if "visible_dids" in keys else [],
            "bath_dids": [str(x) for x in data["bath_dids"]] if "bath_dids" in keys else [],
            "focal_index": int(data["focal_index"]) if "focal_index" in keys else -1,
            "visible_handles": [str(x) for x in data["visible_handles"]] if "visible_handles" in keys else [],
            "bath_handles": [str(x) for x in data["bath_handles"]] if "bath_handles" in keys else [],
            "visible_avatars": [str(x) for x in data["visible_avatars"]] if "visible_avatars" in keys else [],
            "actor_texts": [str(x) for x in data["actor_texts"]] if "actor_texts" in keys else None,
        }
        if "S_v" in keys:
            out["S_v"] = np.asarray(data["S_v"], dtype=np.float64)
        else:
            out["S_v"] = None
        if "meta_json" in keys:
            out["meta"] = json.loads(str(data["meta_json"].item()))
        else:
            out["meta"] = {}
    return out
