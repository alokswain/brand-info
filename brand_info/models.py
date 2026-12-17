from pydantic import BaseModel, ConfigDict, Field, field_validator


class BrandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brand: str = Field(min_length=1, max_length=200)

    @field_validator("brand")
    @classmethod
    def strip_brand(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Brand must not be blank")
        return value


class FinancialFigure(BaseModel):
    value: str = Field(description="Exact reported amount, including scale and currency")
    fiscal_year: str = Field(description="Explicit reporting year or fiscal period")
    source_url: str
    evidence: str = Field(
        description="Exact contiguous quote including the metric label, value, and year"
    )


class BrandProfile(BaseModel):
    name: str
    overview: str | None
    founding_date: str | None
    founders: list[str]
    headquarters: str | None
    products: list[str]
    parent_company: str | None
    total_income: FinancialFigure | None = Field(
        description="Only explicitly labeled total income; never substitute revenue"
    )
    net_profit: FinancialFigure | None = Field(
        description="Explicit net profit or net income, including losses"
    )
    source_urls: list[str] = Field(min_length=1)
    warnings: list[str] = Field(
        description="Missing fields, ambiguity, stale financials, or parent-only figures"
    )
