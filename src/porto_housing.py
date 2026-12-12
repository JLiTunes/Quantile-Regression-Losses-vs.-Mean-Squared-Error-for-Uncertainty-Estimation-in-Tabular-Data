"""Dated asking prices for houses and apartments in the municipality of Porto."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd


# Real Estate Listings in Portugal, Thomas Gaehtgens, Kaggle (MIT).
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "luvathoms/portugal-real-estate-2024?datasetVersionNumber=165"
)
ARCHIVE_SHA256 = "fc68eb1b60f1893d3203300203f933606f6d3dde0c3ed89da25758179f6e0c2a"
PARISHES = {
    "Paranhos": "Paranhos",
    "Aldoar, Foz do Douro e Nevogilde": "Aldoar_Foz_Nevogilde",
    "Bonfim": "Bonfim",
    "Campanhã": "Campanha",
    "Cedofeita, Santo Ildefonso, Sé, Miragaia, São Nicolau e Vitória": "Cedofeita_e_outras",
    "Lordelo do Ouro e Massarelos": "Lordelo_Massarelos",
    "Ramalde": "Ramalde",
}
ENERGY_RATINGS = ("NC", "A+", "A", "B", "B-", "C", "D", "E", "F", "G")


def _cached_archive():
    archive = (
        Path.home() / ".cache" / "porto-quantile-regression" / "porto-housing-v165.zip"
    )
    if archive.is_file() and sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256:
        return archive

    with urlopen(DOWNLOAD_URL, timeout=60) as response:
        content = response.read()
    if sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"O download não corresponde ao arquivo de habitação v165: {DOWNLOAD_URL}")

    archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=archive.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(content)
    temporary_path.replace(archive)
    return archive


def load_porto_housing(path=None):
    """Return X, asking price (EUR) and None, with publication timestamps as index.

    Keep the first of listings with identical published fields apart from date.
    No property ID is available, so relistings and identical units are ambiguous.
    Require a publication date, a positive price, essential property fields
    and a reported living area in the 10–1,500 m² range.
    """
    listings = pd.read_csv(path if path is not None else _cached_archive(), low_memory=False)
    listings = listings.loc[
        listings["District"].eq("Porto")
        & listings["City"].eq("Porto")
        & listings["Type"].isin(["Apartment", "House"])
        & listings["Town"].isin(PARISHES)
    ].copy()
    listings["PublishDate"] = pd.to_datetime(listings["PublishDate"], format="mixed", errors="coerce")
    listings = listings.loc[
        listings["PublishDate"].notna()
        & listings["Price"].gt(0)
        & np.isfinite(listings["Price"])
        & listings["LivingArea"].between(10, 1500)
    ].dropna(subset=["NumberOfBedrooms", "NumberOfBathrooms", "Parking", "Elevator"])
    duplicate_columns = listings.columns.drop("PublishDate").tolist()
    listings = (
        listings.sort_values("PublishDate", kind="stable")
        .drop_duplicates(subset=duplicate_columns, keep="first")
        .set_index("PublishDate")
    )

    features = listings[["NumberOfBedrooms", "NumberOfBathrooms", "Parking", "Elevator"]].astype(float)
    features["log_living_area"] = np.log(listings["LivingArea"])
    features["is_house"] = listings["Type"].eq("House").astype(float)
    # Fixed, documented categories avoid learning an encoding on future data.
    # The first category is the linear model's reference level.
    for column, labels, categories in (
        ("parish", listings["Town"].map(PARISHES), list(PARISHES.values())),
        ("energy", listings["EnergyCertificate"], ENERGY_RATINGS),
    ):
        labels = labels.where(labels.isin(categories), categories[0])
        labels = labels.astype(pd.CategoricalDtype(categories=categories))
        indicators = pd.get_dummies(labels, prefix=column, drop_first=True, dtype=float)
        features = pd.concat([features, indicators], axis=1)

    return features, listings["Price"].rename("asking_price_eur"), None
