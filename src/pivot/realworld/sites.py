"""Catalogue of real wildland-urban-interface towns used to build real-geometry worlds.

Each site is a small town (a few km across) in fire-prone terrain, spread over several regions so the
dataset is not US-only. Coordinates are approximate town centres; the bounding box is what gets fetched
from OpenStreetMap. `event_date` is set only where a major documented wildfire hit the town and I am
confident of the date; weather for that day is real (Open-Meteo historical archive). No fire perimeter
is used: ignition is synthetic (see builder).

Splits are by SITE: a town is either entirely in training or entirely held out, so evaluation on
`test` sites measures generalisation to towns never seen in training.

`persons_per_dwelling` is an ASSUMPTION used to turn OSM building counts into population (typical
household size by region). It is randomised +/-25% per scenario, and it is documented as an assumption
in the datasheet, not presented as measured.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    country: str
    lat: float
    lon: float
    half_lat: float  # bbox half-extent in degrees
    half_lon: float
    split: str  # train | dev | test
    fire_months: tuple[int, ...]  # local fire season
    persons_per_dwelling: float
    event_date: str | None = None  # documented fire day, if any
    note: str = ""


SITES: dict[str, Site] = {s.key: s for s in [
    Site("paradise_us", "Paradise, California", "US", 39.7596, -121.6219, 0.040, 0.050, "train", (9, 10, 11), 2.5, "2018-11-08", "Camp Fire"),
    Site("lahaina_us", "Lahaina, Hawaii", "US", 20.8783, -156.6825, 0.030, 0.035, "train", (6, 7, 8, 9), 3.0, "2023-08-08", "Lahaina fire"),
    Site("mati_gr", "Mati, Attica", "GR", 38.0520, 24.0050, 0.030, 0.035, "train", (6, 7, 8, 9), 2.6, "2018-07-23", "Attica fires"),
    Site("gatlinburg_us", "Gatlinburg, Tennessee", "US", 35.7143, -83.5102, 0.035, 0.040, "train", (10, 11, 12), 2.4, "2016-11-28", "Chimney Tops 2 fire"),
    Site("pedrogao_pt", "Pedrogao Grande", "PT", 39.9167, -8.1833, 0.035, 0.040, "train", (6, 7, 8, 9), 2.4, "2017-06-17", "Central Portugal fires"),
    Site("big_bear_us", "Big Bear Lake, California", "US", 34.2439, -116.9114, 0.030, 0.045, "train", (9, 10, 11), 2.3, None, ""),
    Site("mussoorie_in", "Mussoorie, Uttarakhand", "IN", 30.4598, 78.0644, 0.030, 0.035, "train", (4, 5, 6), 4.3, None, ""),
    Site("shimla_in", "Shimla, Himachal Pradesh", "IN", 31.1048, 77.1734, 0.030, 0.035, "train", (4, 5, 6), 4.0, None, ""),
    Site("kullu_in", "Kullu, Himachal Pradesh", "IN", 31.9576, 77.1095, 0.030, 0.035, "dev", (3, 4, 5, 6), 4.5, None, ""),
    Site("nainital_in", "Nainital, Uttarakhand", "IN", 29.3919, 79.4542, 0.030, 0.035, "test", (4, 5, 6), 4.2, None, ""),
    Site("almora_in", "Almora, Uttarakhand", "IN", 29.5971, 79.6591, 0.030, 0.035, "test", (4, 5, 6), 4.4, None, ""),
    Site("estes_park_us", "Estes Park, Colorado", "US", 40.3772, -105.5217, 0.030, 0.040, "test", (9, 10, 11), 2.3, None, ""),
]}


def sites_for(split: str) -> list[Site]:
    return [s for s in SITES.values() if s.split == split]
