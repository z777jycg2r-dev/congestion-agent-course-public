"""Refresh the offline city index with geonamescache==3.0.0 (build only)."""

from pathlib import Path
from geonamescache import GeonamesCache

cities = {
    row["name"].casefold()
    for row in GeonamesCache().get_cities().values()
    if row["population"] >= 150_000
}
dest = Path(__file__).resolve().parents[1] / "resources" / "cities.txt"
dest.write_text(
    "# GeoNames (https://www.geonames.org/) CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n"
    "# Primary names, population >= 150000, lowercased, deduplicated. geonamescache 3.0.0\n"
    + "\n".join(sorted(cities)) + "\n",
    encoding="utf-8",
)
