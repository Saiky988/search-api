"""Pydantic request and response schemas for VPS Search API (v2 primary, v1 compatible)."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

try:
    from pydantic import model_validator  # type: ignore[attr-defined]
    _PYDANTIC_V2 = True
except ImportError:
    from pydantic import root_validator  # type: ignore[attr-defined]
    _PYDANTIC_V2 = False


def dump_model(model: BaseModel, *, exclude: set[str] | None = None) -> dict[str, Any]:
    """Serialize a Pydantic model cleanly on both Pydantic v2 and v1."""
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude=exclude)  # type: ignore[no-any-return]
    return model.dict(exclude=exclude)  # type: ignore[no-any-return]


SafeSearchMode = Literal["on", "moderate", "off"]
TimeLimitMode = Optional[Literal["d", "w", "m", "y"]]
VisionMode = Literal["general", "anime"]


class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Search query string")
    max_results: int = Field(default=5, ge=1, le=20, description="Maximum number of results")
    region: Optional[str] = Field(default=None, max_length=16, description="Region code, e.g. vn-vi or wt-wt")
    safesearch: SafeSearchMode = Field(default="moderate")
    timelimit: TimeLimitMode = Field(default=None, description="d=day, w=week, m=month, y=year")
    backend: str = Field(default="auto", max_length=64, description="auto or specific ddgs backend(s)")
    site: Optional[str] = Field(default=None, max_length=128, description="Optional domain restriction, e.g. tinhte.vn")
    filetype: Optional[str] = Field(default=None, max_length=16, description="Optional filetype filter, e.g. pdf")
    use_cache: bool = Field(default=True)


class TextResultItem(BaseModel):
    title: str
    snippet: str
    url: str


class TextSearchResponse(BaseModel):
    ok: bool
    query: str
    region_used: str
    cached: bool = False
    count: int
    results: list[TextResultItem]
    error: Optional[str] = None


class NewsSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)
    region: Optional[str] = Field(default=None, max_length=16)
    safesearch: SafeSearchMode = Field(default="moderate")
    timelimit: TimeLimitMode = Field(default="w")
    backend: str = Field(default="auto", max_length=64)
    use_cache: bool = Field(default=True)


class NewsResultItem(BaseModel):
    title: str
    snippet: str
    url: str
    source: str = ""
    date: str = ""
    image: str = ""


class NewsSearchResponse(BaseModel):
    ok: bool
    query: str
    region_used: str
    cached: bool = False
    count: int
    results: list[NewsResultItem]
    error: Optional[str] = None


class ImageSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=8, ge=1, le=20)
    region: Optional[str] = Field(default=None, max_length=16)
    safesearch: SafeSearchMode = Field(default="moderate")
    size: Optional[str] = Field(default=None, description="Small, Medium, Large, Wallpaper")
    color: Optional[str] = Field(default=None)
    type_image: Optional[str] = Field(default=None, description="photo, clipart, gif, transparent, line")
    layout: Optional[str] = Field(default=None, description="Square, Tall, Wide")
    license_image: Optional[str] = Field(default=None)
    use_cache: bool = Field(default=True)


class ImageResultItem(BaseModel):
    title: str
    image_url: str
    thumbnail_url: str = ""
    source_url: str = ""
    source: str = ""
    width: Optional[int] = None
    height: Optional[int] = None


class ImageSearchResponse(BaseModel):
    ok: bool
    query: str
    region_used: str
    cached: bool = False
    count: int
    results: list[ImageResultItem]
    error: Optional[str] = None


class VideoSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)
    region: Optional[str] = Field(default=None, max_length=16)
    safesearch: SafeSearchMode = Field(default="moderate")
    timelimit: TimeLimitMode = Field(default=None)
    resolution: Optional[str] = Field(default=None, description="high, standard")
    duration: Optional[str] = Field(default=None, description="short, medium, long")
    use_cache: bool = Field(default=True)


class VideoResultItem(BaseModel):
    title: str
    url: str
    description: str = ""
    duration: str = ""
    publisher: str = ""
    published: str = ""
    thumbnail: str = ""


class VideoSearchResponse(BaseModel):
    ok: bool
    query: str
    region_used: str
    cached: bool = False
    count: int
    results: list[VideoResultItem]
    error: Optional[str] = None


class BookSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)
    use_cache: bool = Field(default=True)


class BookResultItem(BaseModel):
    title: str
    author: str = ""
    publisher: str = ""
    info: str = ""
    url: str = ""
    thumbnail: str = ""


class BookSearchResponse(BaseModel):
    ok: bool
    query: str
    cached: bool = False
    count: int
    results: list[BookResultItem]
    error: Optional[str] = None


class WikiSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    lang: str = Field(default="vi", min_length=2, max_length=8)
    fallback_lang: str = Field(default="en", min_length=2, max_length=8)
    use_cache: bool = Field(default=True)


class WikiSearchResponse(BaseModel):
    ok: bool
    query: str
    lang_used: str = ""
    cached: bool = False
    title: str = ""
    description: str = ""
    summary: str = ""
    url: str = ""
    thumbnail: str = ""
    error: Optional[str] = None


class ExtractRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    max_chars: int = Field(default=8000, ge=500, le=50000)
    include_links: bool = Field(default=False)
    use_cache: bool = Field(default=True)


class ExtractResponse(BaseModel):
    ok: bool
    url: str
    final_url: str = ""
    title: str = ""
    description: str = ""
    og_image: str = ""
    content: str = ""
    char_count: int = 0
    truncated: bool = False
    cached: bool = False
    links: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class MultiSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    region: Optional[str] = Field(default=None, max_length=16)
    include: list[Literal["text", "news", "images", "videos", "wiki"]] = Field(
        default_factory=lambda: ["text", "news", "wiki"]
    )
    max_results: int = Field(default=5, ge=1, le=10)
    timelimit: TimeLimitMode = Field(default=None)
    use_cache: bool = Field(default=True)


class MultiSearchResponse(BaseModel):
    ok: bool
    query: str
    results: dict[str, Any]


class DeepSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=10)
    scrape_top: int = Field(default=3, ge=1, le=5, description="Number of top URLs to fetch and extract")
    max_chars_per_page: int = Field(default=4000, ge=500, le=12000)
    region: Optional[str] = Field(default=None, max_length=16)
    timelimit: TimeLimitMode = Field(default=None)
    use_cache: bool = Field(default=True)


class DeepSearchItem(BaseModel):
    title: str
    url: str
    snippet: str
    extracted_text: str = ""
    extract_ok: bool = False


class DeepSearchResponse(BaseModel):
    ok: bool
    query: str
    region_used: str
    count: int
    results: list[DeepSearchItem]
    error: Optional[str] = None


class VisionSearchRequest(BaseModel):
    image_base64: Optional[str] = Field(default=None, description="Raw base64 or data URI of the image")
    mime_type: str = Field(default="image/jpeg", max_length=64)
    image_url: Optional[str] = Field(default=None, max_length=2048, description="Publicly reachable image URL")
    max_matches: int = Field(default=5, ge=1, le=15)
    mode: VisionMode = Field(default="general", description="general (Bing/Lens/Yandex) or anime (Trace.moe + fallback)")

    if _PYDANTIC_V2:
        @model_validator(mode="after")
        def validate_source(self) -> "VisionSearchRequest":
            if not self.image_base64 and not self.image_url:
                raise ValueError("Either image_base64 or image_url must be provided.")
            return self
    else:
        @root_validator
        def validate_source_v1(cls, values: dict[str, Any]) -> dict[str, Any]:
            if not values.get("image_base64") and not values.get("image_url"):
                raise ValueError("Either image_base64 or image_url must be provided.")
            return values


class VisionMatchItem(BaseModel):
    title: str
    url: str = ""
    domain: str = ""
    thumbnail: str = ""
    snippet: str = ""


class VisionSearchResponse(BaseModel):
    ok: bool
    engine: Optional[str] = None
    best_guess: list[str] = Field(default_factory=list)
    matches: list[VisionMatchItem] = Field(default_factory=list)
    similar_images: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
