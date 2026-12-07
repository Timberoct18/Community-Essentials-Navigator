from __future__ import annotations

from pathlib import Path
from typing import Iterable

import re

import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "resources.csv"

FOOD_FINDER_URLS = {
    "The Food Group": "https://www.thefoodgroupmn.org/find-food/",
    "Second Harvest Heartland": "https://www.2harvest.org/get-help/",
}

REQUIRED_COLUMNS = [
    "id",
    "name",
    "resource_type",
    "description",
    "address",
    "city",
    "state",
    "zip_code",
    "hours",
    "phone",
    "website_url",
    "notes",
    "source_url",
    "verification_status",
    "last_checked",
]

STATUS_LABELS = {
    "provider_website": "Information from organization website",
    "provider_website_and_state_directory": "Organization website + state directory",
    "state_directory_updated_2026_02": "Minnesota state directory",
    "food_group_directory_only": "Directory listing; not independently provider-confirmed",
}

TYPE_LABELS = {
    "food_shelf": "Food shelf",
    "free_meal": "Free meal",
    "mobile_distribution": "Mobile food distribution",
    "other_food_assistance": "Other food assistance",
}

STOP_WORDS = {
    "a", "an", "and", "are", "at", "before", "can", "do", "for", "from",
    "get", "help", "i", "im", "in", "is", "it", "me", "my", "near",
    "of", "on", "or", "some", "the", "there", "to", "want", "where",
    "with", "would", "you",
}

SEARCH_COLUMNS = [
    "name",
    "resource_type",
    "description",
    "address",
    "city",
    "state",
    "zip_code",
    "hours",
    "notes",
]


st.set_page_config(
    page_title="Community Essentials Navigator",
    page_icon="🥕",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_resources(csv_path: str, modified_time: float) -> pd.DataFrame:
    """Load the local CSV. The modification time helps refresh cached data after edits."""
    del modified_time  # Used as part of Streamlit's cache key.
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "The resource CSV is missing required columns: " + ", ".join(missing)
        )

    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    frame = frame.drop_duplicates(subset=["id"], keep="first")
    frame = frame[frame["name"].ne("")].copy()
    frame["search_text"] = frame[SEARCH_COLUMNS].agg(" ".join, axis=1).str.casefold()
    frame["city_display"] = frame["city"].replace("", "Location not listed")
    frame["type_display"] = frame["resource_type"].map(TYPE_LABELS).fillna(
        frame["resource_type"].str.replace("_", " ").str.title()
    )
    return frame


def clean_value(value: str, fallback: str = "Not listed") -> str:
    value = str(value).strip()
    return value if value else fallback


def format_status(value: str) -> str:
    return STATUS_LABELS.get(value, "Source information; confirmation recommended")


def render_resource(resource: pd.Series) -> None:
    with st.container(border=True):
        heading_col, type_col = st.columns([4, 1])
        with heading_col:
            st.subheader(resource["name"])
            address_parts = [
                resource["address"],
                ", ".join(
                    part for part in [resource["city"], resource["state"]] if part
                ),
                resource["zip_code"],
            ]
            address = ", ".join(part for part in address_parts if part)
            if address:
                st.caption(address)
        with type_col:
            st.markdown(f"**{resource['type_display']}**")

        if resource["description"]:
            st.write(resource["description"])

        detail_cols = st.columns(2)
        with detail_cols[0]:
            st.markdown("**Published hours**")
            st.write(resource["hours"] or "Not listed — contact the organization.")
        with detail_cols[1]:
            st.markdown("**Phone**")
            if resource["phone"]:
                st.markdown(f"[{resource['phone']}](tel:{resource['phone']})")
            else:
                st.write("Not listed")

        if resource["notes"]:
            st.info(resource["notes"])

        link_cols = st.columns(2)
        with link_cols[0]:
            if resource["website_url"]:
                st.markdown(f"[Organization website ↗]({resource['website_url']})")
        with link_cols[1]:
            if resource["source_url"]:
                st.markdown(f"[Listing source ↗]({resource['source_url']})")

        st.caption(f"Source status: {format_status(resource['verification_status'])}")


def filter_resources(
    resources: pd.DataFrame,
    query: str,
    selected_city: str,
    selected_type: str,
) -> pd.DataFrame:
    results = resources

    if selected_city != "All cities":
        results = results[results["city"].str.casefold() == selected_city.casefold()]

    if selected_type != "All food resources":
        results = results[results["type_display"] == selected_type]

    query = query.strip().casefold()
    if query:
        # Version 0.1 uses simple keyword matching, not semantic search.
        # Match any meaningful query term and rank records by the number of terms matched.
        terms = [
            term for term in re.findall(r"[a-z0-9]+", query)
            if len(term) > 1 and term not in STOP_WORDS
        ]
        if not terms:
            terms = re.findall(r"[a-z0-9]+", query)

        results = results.copy()
        results["_match_score"] = results["search_text"].apply(
            lambda text: sum(term in text for term in terms)
        )
        results = results[results["_match_score"] > 0]
        results = results.sort_values(
            ["_match_score", "city", "name"],
            ascending=[False, True, True],
            kind="stable",
        )
        return results.drop(columns=["_match_score"])

    return results.sort_values(["city", "name"], kind="stable")


st.title("🥕 Community Essentials Navigator")
st.markdown(
    "Find food shelves and other food assistance resources in the Twin Cities. "
    "Search by organization, city, ZIP code, service, or a word describing what you need."
)

st.warning(
    "This is a small pilot directory, not a complete or real-time listing. "
    "Hours, appointment rules, eligibility, and food availability can change. "
    "Please contact an organization or check its website before visiting."
)

try:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find the dataset at {DATA_PATH}")
    resources = load_resources(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"The resource database could not be loaded: {exc}")
    st.stop()

with st.sidebar:
    st.header("Search filters")
    search_query = st.text_input(
        "What are you looking for?",
        placeholder="e.g. groceries, food shelf, Saturday...",
        help="This first version uses keyword search. Semantic language understanding is a later milestone.",
    )

    cities = sorted(city for city in resources["city"].unique() if city)
    selected_city = st.selectbox("City", ["All cities", *cities])

    resource_types = sorted(resources["type_display"].unique())
    selected_type = st.selectbox("Type of food assistance", ["All food resources", *resource_types])

    st.divider()
    st.subheader("Search more broadly")
    st.write("Our pilot database contains only a small selection of local listings.")
    for directory_name, directory_url in FOOD_FINDER_URLS.items():
        st.markdown(f"[{directory_name} ↗]({directory_url})")

filtered = filter_resources(resources, search_query, selected_city, selected_type)

metric_cols = st.columns(3)
metric_cols[0].metric("Resources in pilot", len(resources))
metric_cols[1].metric("Matching resources", len(filtered))
metric_cols[2].metric("Cities represented", resources["city"].replace("", pd.NA).nunique())

st.divider()
if filtered.empty:
    st.info(
        "No resources in this small directory matched those filters. "
        "Try a different city or search term, or use one of the larger food-finder directories in the sidebar."
    )
else:
    st.subheader(f"Food resources ({len(filtered)})")
    for _, resource in filtered.iterrows():
        render_resource(resource)

st.divider()
with st.expander("About this directory and its information"):
    st.write(
        "Community Essentials Navigator is an independent pilot project. "
        "It is not affiliated with the organizations listed. Source links are provided "
        "so visitors can check details directly. A source status describes where the "
        "listing information came from; it does not mean the provider has confirmed "
        "the information or that food is currently available."
    )
    st.write(
        "The date in the dataset records when this starter file was assembled or reviewed, "
        "not necessarily when each provider last confirmed its details."
    )
    st.caption("Version 0.1 · Local keyword search · No personal information is requested or stored.")
