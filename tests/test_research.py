import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from brand_agent import main, research
from brand_agent.models import BrandProfile, FinancialFigure
from brand_agent.research import (
    BrandNotFound,
    ResearchError,
    Settings,
    Wikipedia,
    WikipediaError,
    validate_sources,
)

URL = "https://en.wikipedia.org/wiki/Example"
TEXT = "Total income US$10 million (2024) Net income US$2 million (2023)"


def profile(**changes):
    return BrandProfile(
        **{
            "name": "Example",
            "overview": "An example brand.",
            "founding_date": None,
            "founders": [],
            "headquarters": None,
            "products": [],
            "parent_company": None,
            "total_income": None,
            "net_profit": None,
            "source_urls": [URL],
            "warnings": ["Financials unavailable"],
            **changes,
        }
    )


def figure(**changes):
    return FinancialFigure(
        **{
            "value": "US$10 million",
            "fiscal_year": "2024",
            "source_url": URL,
            "evidence": "Total income US$10 million (2024)",
            **changes,
        }
    )


def test_financial_evidence_and_independent_fiscal_years():
    result = profile(
        total_income=figure(),
        net_profit=figure(
            value="US$2 million",
            fiscal_year="2023",
            evidence="Net income US$2 million (2023)",
        ),
    )
    validate_sources(result, {URL: TEXT})
    validate_sources(profile(), {URL: TEXT})


@pytest.mark.parametrize(
    "changes",
    [
        {"fiscal_year": "2025"},
        {"value": "US$99 million"},
        {"evidence": "Revenue US$10 million (2024)"},
        {"evidence": "Invented total income US$10 million (2024)"},
        {"source_url": "https://example.com"},
        {"value": ""},
        {"fiscal_year": ""},
    ],
)
def test_rejects_unverified_financials(changes):
    with pytest.raises(ResearchError):
        validate_sources(profile(total_income=figure(**changes)), {URL: TEXT})


def test_revenue_cannot_substitute_for_total_income():
    text = "Revenue US$10 million (2024)"
    with pytest.raises(ResearchError):
        validate_sources(
            profile(total_income=figure(evidence=text)), {URL: text}
        )


def test_rejects_unread_source():
    with pytest.raises(ResearchError):
        validate_sources(profile(), {})


def test_wikipedia_search_and_read_include_infobox():
    def respond(request):
        assert request.headers["User-Agent"] == "TestAgent/1.0"
        if request.url.params["action"] == "query":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "Example", "snippet": "<b>Example</b> brand"}
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "parse": {
                    "title": "Example",
                    "text": (
                        "<style>ignore me</style><table><tr>"
                        "<th>Total income</th><td>US$10 million (2024)<sup>[1]</sup>"
                        "</td></tr></table><p>A brand.</p>"
                    ),
                }
            },
        )

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
            headers={"User-Agent": "TestAgent/1.0"},
        ) as client:
            wiki = Wikipedia(client)
            results = await wiki.search("Example")
            assert results == [{"title": "Example", "description": "Example brand"}]
            article = await wiki.read("Example")
            assert article["text"] == "Total income US$10 million (2024) A brand."
            assert article["source_url"] == URL
            assert wiki.articles[URL] == article["text"]
            with pytest.raises(ResearchError):
                await wiki.read("Not a search result")

    asyncio.run(run())


def test_wikipedia_api_error_is_not_no_results():
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"error": {"code": "maxlag"}})
            )
        ) as client:
            with pytest.raises(WikipediaError):
                await Wikipedia(client).search("Example")

    asyncio.run(run())


def test_agent_executes_wikipedia_tool_and_returns_validated_profile(monkeypatch):
    class ToolCallingModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = ToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_wikipedia",
                        "args": {"title": "Example"},
                        "id": "read-1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "BrandProfile",
                        "args": profile(total_income=figure()).model_dump(),
                        "id": "profile-1",
                    }
                ],
            ),
        ]
    )
    actions = []

    def respond(request):
        action = request.url.params["action"]
        actions.append(action)
        if action == "query":
            return httpx.Response(
                200,
                json={
                    "query": {"search": [{"title": "Example", "snippet": "A brand"}]}
                },
            )
        return httpx.Response(
            200, json={"parse": {"title": "Example", "text": f"<p>{TEXT}</p>"}}
        )

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        research.httpx,
        "AsyncClient",
        lambda **kwargs: client_type(
            transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    monkeypatch.setattr(research, "ChatOpenAI", lambda **kwargs: model)
    result = asyncio.run(
        research.research_brand(
            "Example", Settings(api_key="test-key-not-real", user_agent="TestAgent", model="fake")
        )
    )
    assert result == profile(total_income=figure())
    assert actions == ["query", "parse"]


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("WIKIPEDIA_USER_AGENT", "TestAgent/1.0")
    with TestClient(main.app) as client:
        yield client


def test_api_returns_structured_profile(api, monkeypatch):
    async def fake_research(brand, settings):
        assert brand == "Example"
        return profile()

    monkeypatch.setattr(main, "research_brand", fake_research)
    response = api.post("/brands/research", json={"brand": " Example "})
    assert response.status_code == 200
    assert response.json() == profile().model_dump()


@pytest.mark.parametrize("brand", ["", "  ", "x" * 201, 123, None])
def test_api_rejects_invalid_brand(api, brand):
    assert api.post("/brands/research", json={"brand": brand}).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (BrandNotFound("No Wikipedia search results for this brand"), 404),
        (WikipediaError("API error"), 502),
        (ResearchError("Unverified evidence"), 502),
        (TimeoutError(), 504),
        (httpx.ReadTimeout("timeout"), 504),
    ],
)
def test_api_surfaces_failures(api, monkeypatch, error, status):
    async def fake_research(brand, settings):
        raise error

    monkeypatch.setattr(main, "research_brand", fake_research)
    response = api.post("/brands/research", json={"brand": "Example"})
    assert response.status_code == status
    assert "detail" in response.json()


def test_missing_configuration(api, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert api.post(
        "/brands/research", json={"brand": "Example"}
    ).status_code == 503
    assert api.get("/health").json() == {"status": "ok"}
