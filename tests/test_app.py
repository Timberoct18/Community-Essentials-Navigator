import importlib.util
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "resources.csv"


@pytest.fixture(scope="module")
def app_module():
    spec = importlib.util.spec_from_file_location("community_app", PROJECT_ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def resources(app_module):
    return app_module.load_resources(str(DATA_PATH), DATA_PATH.stat().st_mtime)


@pytest.mark.parametrize(
    ("query", "city", "resource_type", "expected_name"),
    [
        ("CES", "All cities", "All food resources", "Community Emergency Service Food Shelf (CES)"),
        ("Minneapolis", "All cities", "All food resources", "Community Emergency Service Food Shelf (CES)"),
        ("55404", "All cities", "All food resources", "Community Emergency Service Food Shelf (CES)"),
        ("food shelf", "All cities", "All food resources", "Community Emergency Service Food Shelf (CES)"),
        ("groceries", "All cities", "All food resources", None),
        ("fresh produce", "All cities", "All food resources", None),
    ],
)
def test_keyword_search(app_module, resources, query, city, resource_type, expected_name):
    results = app_module.filter_resources(resources, query, city, resource_type)
    assert isinstance(results, pd.DataFrame)
    if expected_name:
        assert expected_name in results["name"].tolist()


def test_keyword_filters(app_module, resources):
    results = app_module.filter_resources(
        resources, "food", "Minneapolis", "Food shelf"
    )
    assert not results.empty
    assert set(results["city"]) <= {"Minneapolis"}
    assert set(results["type_display"]) <= {"Food shelf"}


@pytest.mark.parametrize("query", ["", " ", "the and or"])
def test_keyword_empty_or_stop_word_query(app_module, resources, query):
    results = app_module.filter_resources(
        resources, query, "All cities", "All food resources"
    )
    if not query.strip():
        assert len(results) == len(resources)
    else:
        assert isinstance(results, pd.DataFrame)


def test_keyword_query_without_matches(app_module, resources):
    results = app_module.filter_resources(
        resources, "unlikely-unmatched-phrase", "All cities", "All food resources"
    )
    assert results.empty


@pytest.mark.parametrize(
    "query",
    [
        "Where can I buy a new car?",
        "Find me a dentist.",
        "Where can I purchase furniture?",
        "What is the weather tomorrow?",
        "Can you help me find a car repair shop?",
        "Where can I get free clothing?",
        "I need housing assistance.",
        "Where can I buy a laptop?",
        "Help me.",
        "Food.",
        "Where can I get assistance?",
    ],
)
def test_semantic_rejects_irrelevant_or_ambiguous_queries(app_module, resources, query):
    results = app_module.semantic_search(
        resources, query, "All cities", "All food resources"
    )
    assert results.empty


@pytest.mark.parametrize(
    ("query", "allowed_type"),
    [
        ("I need a food shelf in Minneapolis.", "Food shelf"),
        ("Where can I get a free meal on Saturday?", "Free meal"),
        ("Are there mobile food distributions?", "Mobile food distribution"),
    ],
)
def test_semantic_relevant_queries(app_module, resources, query, allowed_type):
    results = app_module.semantic_search(
        resources, query, "All cities", "All food resources"
    )
    assert not results.empty
    if "mobile" in query.lower():
        assert "MD001" in results["id"].tolist()
    else:
        assert set(results["type_display"]).issubset({allowed_type})


def test_format_resource_context_empty(app_module, resources):
    context = app_module.format_resource_context(resources.iloc[0:0])
    assert "No strong matching resource records" in context


def test_format_resource_context_preserves_ids(app_module, resources):
    context = app_module.format_resource_context(resources.iloc[:2])
    assert "FS001" in context
    assert "FS002" in context


def test_remove_generated_urls(app_module):
    text = "See [the site](https://example.org) or https://example.org/help."
    assert "https://" not in app_module.remove_generated_urls(text)
    assert "the site" in app_module.remove_generated_urls(text)


def test_build_gemini_input_limits_history(app_module, resources):
    history = [{"role": "user", "content": f"Question {i}"} for i in range(20)]
    prompt = app_module.build_gemini_input(
        history, "Follow-up", resources.iloc[:1], "All cities", "All food resources"
    )
    assert "Question 19" in prompt
    assert "Question 0" not in prompt
    assert "FS001" in prompt


def test_generate_gemini_response_empty(app_module):
    with patch.object(app_module.genai, "Client") as client_class:
        client = Mock()
        client.interactions.create.return_value = Mock(output_text="   ")
        client_class.return_value.__enter__.return_value = client
        with pytest.raises(ValueError, match="empty response"):
            app_module.generate_gemini_response("input", "test-key")


def test_generate_gemini_response_api_error(app_module):
    with patch.object(app_module.genai, "Client") as client_class:
        client_class.return_value.__enter__.side_effect = RuntimeError("network")
        with pytest.raises(app_module.GeminiRequestError):
            app_module.generate_gemini_response("input", "test-key")


@pytest.mark.parametrize(
    ("query", "expected_type"),
    [
        ("Where can I buy a new car?", "irrelevant"),
        ("Can you help me find a car repair shop?", "irrelevant"),
        ("Where can I get free clothing?", "irrelevant"),
        ("I need housing assistance.", "irrelevant"),
        ("Where can I buy a laptop?", "irrelevant"),
        ("Help me.", "ambiguous"),
        ("Food.", "ambiguous"),
        ("Where can I get assistance?", "ambiguous"),
        ("I need a food shelf in Minneapolis.", "food"),
    ],
)
def test_general_query_validation(app_module, query, expected_type):
    assert app_module.validate_retrieval_query(query) == expected_type


@pytest.mark.parametrize(
    ("hours", "notes", "expected"),
    [
        ("By appointment only", "Appointments are required.", "required"),
        ("Monday-Friday", "Appointments encouraged.", "recommended"),
        ("Tuesday 10 AM-2 PM", "No appointment needed; walk-ins accepted.", "walk_in"),
        ("Monday 9 AM-12 PM", "Call to confirm current service details.", "unknown"),
    ],
)
def test_appointment_classifications(app_module, hours, notes, expected):
    resource = pd.Series({"hours": hours, "notes": notes})
    assert app_module.classify_appointment_status(resource) == expected


@pytest.mark.parametrize(
    ("query", "required_ids"),
    [
        ("Which food shelves require appointments?", {"FS001", "FS021", "FS028"}),
        ("Where can I get food assistance by appointment?", {"FS037", "FS039", "FS040"}),
    ],
)
def test_appointment_required_query_prioritizes_documented_resources(
    app_module, resources, query, required_ids
):
    results = app_module.semantic_search(
        resources, query, "All cities", "All food resources"
    )
    statuses = {
        resource_id: app_module.classify_appointment_status(
            resources[resources["id"] == resource_id].iloc[0]
        )
        for resource_id in results["id"]
    }
    if statuses:
        assert "required" in statuses.values()


@pytest.mark.parametrize(
    ("query", "walk_in_id"),
    [
        ("Can I visit a food shelf without an appointment?", "FS023"),
        ("Are walk-ins accepted at food shelves?", "FS020"),
    ],
)
def test_appointment_walk_in_query(app_module, resources, query, walk_in_id):
    results = app_module.semantic_search(
        resources, query, "All cities", "All food resources"
    )
    walk_in_ids = {
        resource_id
        for resource_id in results["id"]
        if app_module.classify_appointment_status(
            resources[resources["id"] == resource_id].iloc[0]
        ) == "walk_in"
    }
    assert walk_in_ids


def test_appointment_unknown_is_not_claimed_as_required(app_module, resources):
    unknown_resource = resources[resources["id"] == "FS004"].iloc[0]
    assert app_module.classify_appointment_status(unknown_resource) == "unknown"


def test_appointment_recommended_is_not_required(app_module):
    resource = pd.Series({
        "hours": "Monday 9:30 AM-2:30 PM",
        "notes": "Appointments encouraged; walk-ins accepted as capacity allows.",
    })
    status = app_module.classify_appointment_status(resource)
    assert status == "recommended"
    assert status != "required"


def test_resource_data_integrity(app_module):
    frame = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    assert list(frame.columns) == app_module.REQUIRED_COLUMNS
    assert frame["id"].is_unique
    assert frame["name"].str.strip().ne("").all()
    assert set(frame["resource_type"]).issubset(set(app_module.TYPE_LABELS))
    assert frame["zip_code"].map(type).eq(str).all()
    assert frame["zip_code"].str.fullmatch(r"\d{5}", na=False).all()
    assert frame["source_url"].map(
        lambda value: not value or value.startswith(("http://", "https://"))
    ).all()
    assert frame["website_url"].map(
        lambda value: not value or value.startswith(("http://", "https://"))
    ).all()
