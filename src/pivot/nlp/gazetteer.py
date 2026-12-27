"""Gazetteer: turn place text into ranked candidate entities with probabilities.

Built from the world itself (zone names, road names, and derived shelter /
hospital names). Matching is weighted-token with fuzzy tokens, so typos and
partial names work, and ambiguous text ("Kedar") matches several places with
similar probability instead of picking one.

`probability` is the belief share; whatever is left over is "unknown place".
"""

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from pivot.schemas.claims import LocationCandidate
from pivot.schemas.common import EntityKind
from pivot.schemas.world import WorldState

TYPE_WORDS = {"road", "rd", "village", "colony", "camp", "ridge", "market", "bazaar", "nagar", "heights", "valley", "chowk", "shelter", "hospital", "route", "highway", "street", "st", "lane"}
STOP = {"the", "a", "an", "near", "at", "in", "on", "of", "to", "by", "around", "behind", "beside", "close", "towards", "toward", "along", "from", "and", "is", "are", "side", "area"}
MIN_SCORE = 0.55
SHARPEN = 12.0
UNKNOWN_SCORE = 0.7  # an 'unknown place' competes as if it matched at this score
UNKNOWN_WEIGHT = UNKNOWN_SCORE**SHARPEN


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def _w(tok: str) -> float:
    return 0.4 if tok in TYPE_WORDS else 1.0


def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if a.isdigit() or b.isdigit():
        return 0.0
    r = fuzz.ratio(a, b) / 100.0
    return r if r >= 0.78 else 0.0


def match_score(query: list[str], place: list[str]) -> float:
    if not query or not place:
        return 0.0
    qw = sum(_w(q) for q in query)
    pw = sum(_w(p) for p in place)
    hit_q = sum(_w(q) * max((_sim(q, p) for p in place), default=0.0) for q in query)
    hit_p = sum(_w(p) * max((_sim(p, q) for q in query), default=0.0) for p in place)
    prec, rec = hit_q / qw, hit_p / pw
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


@dataclass(frozen=True)
class Place:
    kind: EntityKind
    entity_id: str
    name: str
    tokens: tuple[str, ...]


class Gazetteer:
    def __init__(self, places: list[Place]):
        self.places = places

    @classmethod
    def from_world(cls, world: WorldState) -> "Gazetteer":
        places: list[Place] = []
        zone_name = {z.zone_id: z.name for z in world.zones}

        def add(kind: EntityKind, eid: str, name: str) -> None:
            places.append(Place(kind, eid, name, tuple(tokenize(name))))

        for z in world.zones:
            add(EntityKind.ZONE, z.zone_id, z.name)
        for r in world.roads:
            if r.name:
                add(EntityKind.ROAD, r.road_id, r.name)
        for s in world.shelters:
            add(EntityKind.SHELTER, s.shelter_id, f"{zone_name[s.zone_id]} Shelter")
        for h in world.hospitals:
            add(EntityKind.HOSPITAL, h.hospital_id, f"{zone_name[h.zone_id]} Hospital")
        return cls(places)

    def resolve(self, text: str, kinds: tuple[EntityKind, ...] | None = None, top: int = 4) -> list[LocationCandidate]:
        q = tokenize(text)
        scored = [(match_score(q, list(p.tokens)), p) for p in self.places if kinds is None or p.kind in kinds]
        scored = sorted([(s, p) for s, p in scored if s >= MIN_SCORE], key=lambda t: -t[0])[:top]
        if not scored:
            return []
        weights = [s**SHARPEN for s, _ in scored]
        total = sum(weights) + UNKNOWN_WEIGHT
        return [
            LocationCandidate(entity_kind=p.kind, entity_id=p.entity_id, name=p.name, score=round(s, 4), probability=round(w / total, 4))
            for (s, p), w in zip(scored, weights)
        ]

    def best_in_text(self, text: str, kinds: tuple[EntityKind, ...] | None = None, max_window: int = 4) -> tuple[str | None, list[LocationCandidate]]:
        """Scan n-gram windows of the message and return the window that resolves best."""
        words = re.findall(r"[A-Za-z0-9'\-]+", text)
        best: tuple[float, str, list[LocationCandidate]] | None = None
        for n in range(max_window, 0, -1):
            for i in range(0, len(words) - n + 1):
                window = " ".join(words[i : i + n])
                cands = self.resolve(window, kinds)
                if not cands:
                    continue
                # prefer strong matches, then longer windows (more specific)
                key = cands[0].score + 0.01 * n
                if best is None or key > best[0]:
                    best = (key, window, cands)
        return (best[1], best[2]) if best else (None, [])
