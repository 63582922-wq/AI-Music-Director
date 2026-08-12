from __future__ import annotations

import hashlib
import os
import re
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

from .models import CreativeSourceAsset, CreativeSourceFidelity, CreativeSourceUse


MAX_SOURCE_BYTES = 15 * 1024 * 1024
MAX_SOURCE_ASSETS = 12
MAX_EXTRACTED_TEXT_CHARS = 50_000
MAX_AGENT_SOURCE_TEXT_CHARS = 12_000
MAX_AGENT_SOURCE_TOTAL_CHARS = 30_000
MAX_IMAGE_PIXELS = 40_000_000
MAX_PDF_PAGES = 200
MAX_DOCX_ENTRIES = 1_000
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
REPRESENTATIVE_EXCERPT_SEPARATOR = "\n[…]\n"


class SourceAssetError(ValueError):
    pass


class DuplicateSourceAssetError(SourceAssetError):
    pass


class SourceAssetUnavailableError(SourceAssetError):
    pass


class _VisibleHTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._hidden_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._hidden_depth += 1
        elif tag.lower() in {"p", "br", "li", "h1", "h2", "h3", "h4", "blockquote"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._hidden_depth:
            self._hidden_depth -= 1
        elif tag.lower() in {"p", "li", "h1", "h2", "h3", "h4", "blockquote"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden_depth:
            self.parts.append(data)


def _representative_text_excerpt(
    value: str | None,
    limit: int,
) -> tuple[str | None, dict[str, object]]:
    """Return a bounded head/middle/tail sample plus auditable coverage.

    The caller owns the budget.  This helper never claims that a sample is the
    complete source, and it records offsets against the supplied text using
    half-open character ranges.
    """

    source_characters = len(value or "")
    empty_coverage: dict[str, object] = {
        "strategy": "none",
        "source_characters": source_characters,
        "excerpt_characters": 0,
        "represented_characters": 0,
        "coverage_ratio": 0.0,
        "segments": [],
    }
    if not value or limit <= 0:
        return None, empty_coverage
    if source_characters <= limit:
        return value, {
            "strategy": "full",
            "source_characters": source_characters,
            "excerpt_characters": source_characters,
            "represented_characters": source_characters,
            "coverage_ratio": 1.0,
            "segments": [
                {
                    "position": "full",
                    "start_char": 0,
                    "end_char": source_characters,
                }
            ],
        }

    separator = REPRESENTATIVE_EXCERPT_SEPARATOR
    content_budget = limit - (2 * len(separator))
    if content_budget < 3:
        # This branch is only for defensive tiny budgets.  Even here we sample
        # across the document instead of silently returning a prefix.
        positions = [0, source_characters // 2, source_characters - 1][:limit]
        excerpt = "".join(value[position] for position in positions)
        segments = [
            {
                "position": label,
                "start_char": position,
                "end_char": position + 1,
            }
            for label, position in zip(
                ("head", "middle", "tail")[: len(positions)],
                positions,
                strict=True,
            )
        ]
        represented = len(positions)
        return excerpt, {
            "strategy": "head_middle_tail",
            "source_characters": source_characters,
            "excerpt_characters": len(excerpt),
            "represented_characters": represented,
            "coverage_ratio": round(represented / source_characters, 6),
            "segments": segments,
        }

    head_length = (content_budget + 2) // 3
    middle_length = (content_budget - head_length + 1) // 2
    tail_length = content_budget - head_length - middle_length
    head_start = 0
    middle_start = (source_characters - middle_length) // 2
    tail_start = source_characters - tail_length
    ranges = (
        ("head", head_start, head_start + head_length),
        ("middle", middle_start, middle_start + middle_length),
        ("tail", tail_start, source_characters),
    )
    excerpt = separator.join(value[start:end] for _label, start, end in ranges)
    represented = sum(end - start for _label, start, end in ranges)
    return excerpt, {
        "strategy": "head_middle_tail",
        "source_characters": source_characters,
        "excerpt_characters": len(excerpt),
        "represented_characters": represented,
        "coverage_ratio": round(represented / source_characters, 6),
        "segments": [
            {"position": label, "start_char": start, "end_char": end}
            for label, start, end in ranges
        ],
    }


def _fair_text_allocations(
    lengths: list[int],
    *,
    total_limit: int,
    per_item_limit: int,
) -> list[int]:
    """Water-fill a shared budget so later sources cannot be starved."""

    allocations = [0 for _ in lengths]
    remaining = min(
        total_limit,
        sum(min(max(0, length), per_item_limit) for length in lengths),
    )
    while remaining > 0:
        active = [
            index
            for index, length in enumerate(lengths)
            if allocations[index] < min(max(0, length), per_item_limit)
        ]
        if not active:
            break
        share = max(1, remaining // len(active))
        granted = 0
        for index in active:
            capacity = min(lengths[index], per_item_limit) - allocations[index]
            grant = min(capacity, share, remaining - granted)
            if grant <= 0:
                continue
            allocations[index] += grant
            granted += grant
            if granted == remaining:
                break
        if granted <= 0:
            break
        remaining -= granted
    return allocations


class SourceAssetStore:
    """Persist user-supplied creative sources and extract only observed content.

    Image files are validated and measured but never assigned a semantic caption
    here. That boundary remains explicit until a real multimodal analyzer runs.
    """

    ID_PATTERN = re.compile(r"^[0-9a-f-]{36}$")

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def store(
        self,
        *,
        project_id: str,
        revision_added: int,
        filename: str,
        content: bytes,
        declared_media_type: str | None,
        creative_use: CreativeSourceUse,
        fidelity: CreativeSourceFidelity,
        user_note: str | None,
    ) -> CreativeSourceAsset:
        self._validate_id(project_id)
        if creative_use == "sonic_reference":
            raise SourceAssetError("use the dedicated reference audio upload for sonic_reference")
        if not content:
            raise SourceAssetError("creative source is empty")
        if len(content) > MAX_SOURCE_BYTES:
            raise SourceAssetError("creative source exceeds the 15 MB local limit")

        safe_filename = self._safe_filename(filename)
        inspected = self._inspect(
            safe_filename,
            content,
            declared_media_type=(declared_media_type or "").strip().lower(),
        )
        asset_id = str(uuid4())
        extension = inspected["extension"]
        relative_path = f"{project_id}/{asset_id}/original{extension}"
        destination = self._safe_path(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=False)
        temporary = destination.parent / f".{destination.name}.{uuid4().hex}.tmp"
        try:
            temporary.write_bytes(content)
            os.replace(temporary, destination)
        except Exception:
            if temporary.exists():
                temporary.unlink()
            self.remove(relative_path)
            raise

        extracted_text = inspected.get("extracted_text")
        return CreativeSourceAsset(
            id=asset_id,
            project_id=project_id,
            revision_added=revision_added,
            filename=safe_filename,
            relative_path=relative_path,
            sha256=self.sha256(content),
            media_type=str(inspected["media_type"]),
            kind=inspected["kind"],
            creative_use=creative_use,
            fidelity=fidelity,
            user_note=user_note,
            size_bytes=len(content),
            analysis_status=inspected["analysis_status"],
            analysis_boundary=str(inspected["analysis_boundary"]),
            extraction_method=inspected.get("extraction_method"),
            extracted_text=extracted_text,
            extracted_text_sha256=(
                hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
                if extracted_text
                else None
            ),
            extraction_truncated=bool(inspected.get("extraction_truncated", False)),
            extracted_text_source_chars=inspected.get("extracted_text_source_chars"),
            extracted_text_selection=inspected.get("extracted_text_selection"),
            image_width=inspected.get("image_width"),
            image_height=inspected.get("image_height"),
            created_at=datetime.now(timezone.utc),
        )

    def read_verified(self, asset: CreativeSourceAsset) -> bytes:
        path = self._safe_path(asset.relative_path)
        if not path.is_file():
            raise SourceAssetUnavailableError("creative source file is missing")
        content = path.read_bytes()
        if len(content) != asset.size_bytes or self.sha256(content) != asset.sha256:
            raise SourceAssetUnavailableError("creative source file no longer matches its record")
        return content

    def remove(self, relative_path: str) -> None:
        try:
            path = self._safe_path(relative_path)
        except SourceAssetError:
            return
        if path.exists():
            path.unlink()
        parent = path.parent
        if parent.exists() and parent != self.root:
            try:
                parent.rmdir()
            except OSError:
                pass
        project_dir = parent.parent
        if project_dir.exists() and project_dir != self.root:
            try:
                project_dir.rmdir()
            except OSError:
                pass

    def _inspect(
        self,
        filename: str,
        content: bytes,
        *,
        declared_media_type: str,
    ) -> dict[str, object]:
        suffix = Path(filename).suffix.lower()
        if content.startswith(b"%PDF-"):
            return self._inspect_pdf(content)
        if content.startswith(b"PK\x03\x04"):
            return self._inspect_docx(content)
        image_type = self._detect_image_type(content)
        if image_type is not None:
            return self._inspect_image(content, image_type)
        if suffix in {".txt", ".md", ".markdown", ".html", ".htm"} or declared_media_type in {
            "text/plain",
            "text/markdown",
            "text/html",
        }:
            return self._inspect_text(content, html=suffix in {".html", ".htm"} or declared_media_type == "text/html")
        if suffix == ".doc":
            raise SourceAssetError("legacy .doc is not accepted; export it as .docx or PDF first")
        raise SourceAssetError(
            "unsupported creative source; use PNG/JPEG/WebP/GIF, PDF, DOCX, TXT, Markdown, or HTML"
        )

    def _inspect_text(self, content: bytes, *, html: bool) -> dict[str, object]:
        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SourceAssetError("text source must be UTF-8 encoded") from exc
        if html:
            parser = _VisibleHTMLText()
            parser.feed(decoded)
            decoded = "".join(parser.parts)
        normalized = self._normalize_text(decoded)
        return self._text_result(
            normalized,
            kind="article" if html else "text",
            media_type="text/html" if html else "text/plain",
            extension=".html" if html else ".txt",
            method="html_visible_text_v1" if html else "utf8_text_v1",
        )

    def _inspect_pdf(self, content: bytes) -> dict[str, object]:
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(content), strict=True)
            if reader.is_encrypted:
                raise SourceAssetError("encrypted PDF sources are not supported")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise SourceAssetError("PDF source exceeds the 200 page extraction limit")
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except SourceAssetError:
            raise
        except Exception as exc:
            raise SourceAssetError("PDF source could not be validated or extracted") from exc
        return self._text_result(
            self._normalize_text(text),
            kind="document",
            media_type="application/pdf",
            extension=".pdf",
            method="pypdf_text_v1",
            empty_needs_multimodal=True,
        )

    def _inspect_docx(self, content: bytes) -> dict[str, object]:
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                infos = archive.infolist()
                if len(infos) > MAX_DOCX_ENTRIES or sum(item.file_size for item in infos) > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise SourceAssetError("DOCX source exceeds the safe extraction limit")
                if "word/document.xml" not in archive.namelist():
                    raise SourceAssetError("ZIP source is not a valid DOCX document")
                root = ElementTree.fromstring(archive.read("word/document.xml"))
        except SourceAssetError:
            raise
        except Exception as exc:
            raise SourceAssetError("DOCX source could not be validated or extracted") from exc
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs: list[str] = []
        for paragraph in root.iter(f"{namespace}p"):
            parts = [node.text or "" for node in paragraph.iter(f"{namespace}t")]
            if parts:
                paragraphs.append("".join(parts))
        return self._text_result(
            self._normalize_text("\n".join(paragraphs)),
            kind="document",
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            extension=".docx",
            method="docx_xml_text_v1",
            empty_needs_multimodal=True,
        )

    def _inspect_image(self, content: bytes, image_type: str) -> dict[str, object]:
        try:
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
            with Image.open(BytesIO(content)) as image:
                image.verify()
            with Image.open(BytesIO(content)) as image:
                width, height = image.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise SourceAssetError("image source exceeds the 40 megapixel safety limit")
        except SourceAssetError:
            raise
        except Exception as exc:
            raise SourceAssetError("image source could not be validated") from exc
        media_type, extension = {
            "png": ("image/png", ".png"),
            "jpeg": ("image/jpeg", ".jpg"),
            "gif": ("image/gif", ".gif"),
            "webp": ("image/webp", ".webp"),
        }[image_type]
        return {
            "kind": "image",
            "media_type": media_type,
            "extension": extension,
            "analysis_status": "NEEDS_MULTIMODAL_ANALYSIS",
            "analysis_boundary": (
                "The image file and dimensions were physically verified. No visual-semantic model has analyzed "
                "its subject, mood, composition, color meaning, or creative relevance yet."
            ),
            "extraction_method": "physical_image_validation_v1",
            "image_width": width,
            "image_height": height,
        }

    def _text_result(
        self,
        text: str,
        *,
        kind: str,
        media_type: str,
        extension: str,
        method: str,
        empty_needs_multimodal: bool = False,
    ) -> dict[str, object]:
        if not text:
            status = "NEEDS_MULTIMODAL_ANALYSIS" if empty_needs_multimodal else "FAILED"
            return {
                "kind": kind,
                "media_type": media_type,
                "extension": extension,
                "analysis_status": status,
                "analysis_boundary": (
                    "The source file was validated, but no machine-readable text was extracted. "
                    "Its semantic content has not been used as creative evidence."
                ),
                "extraction_method": method,
            }
        truncated = len(text) > MAX_EXTRACTED_TEXT_CHARS
        extraction_coverage: dict[str, object] | None = None
        if truncated:
            extracted, extraction_coverage = _representative_text_excerpt(
                text,
                MAX_EXTRACTED_TEXT_CHARS,
            )
            assert extracted is not None
            method = f"{method}+head_middle_tail_v1"
        else:
            extracted = text
        boundary = (
            "Machine-readable text was extracted locally. This proves text access only; it does not prove "
            "visual layout, embedded-image, authorship, truth, or rights analysis."
        )
        if extraction_coverage is not None:
            boundary += (
                f" The normalized text contained {len(text)} characters; the stored "
                f"{len(extracted)}-character extract represents head, middle, and tail. "
                "The complete original file remains preserved under its file SHA-256."
            )
        return {
            "kind": kind,
            "media_type": media_type,
            "extension": extension,
            "analysis_status": "READY_TEXT",
            "analysis_boundary": boundary,
            "extraction_method": method,
            "extracted_text": extracted,
            "extraction_truncated": truncated,
            "extracted_text_source_chars": len(text),
            "extracted_text_selection": (
                {
                    "strategy": "head_middle_tail",
                    "segments": extraction_coverage["segments"],
                }
                if extraction_coverage is not None
                else {
                    "strategy": "full",
                    "segments": [
                        {
                            "position": "full",
                            "start_char": 0,
                            "end_char": len(text),
                        }
                    ],
                }
            ),
        }

    @staticmethod
    def _normalize_text(value: str) -> str:
        lines = [re.sub(r"[\t ]+", " ", line).strip() for line in value.replace("\r", "\n").split("\n")]
        output: list[str] = []
        previous_blank = False
        for line in lines:
            blank = not line
            if blank and previous_blank:
                continue
            output.append(line)
            previous_blank = blank
        return "\n".join(output).strip()

    @staticmethod
    def _detect_image_type(content: bytes) -> str | None:
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            return "png"
        if content.startswith(b"\xff\xd8\xff"):
            return "jpeg"
        if content.startswith((b"GIF87a", b"GIF89a")):
            return "gif"
        if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP":
            return "webp"
        return None

    def _safe_path(self, relative_path: str) -> Path:
        if Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
            raise SourceAssetError("creative source path is invalid")
        resolved = (self.root / relative_path).resolve()
        if self.root not in resolved.parents:
            raise SourceAssetError("creative source path escaped the storage root")
        return resolved

    @classmethod
    def _validate_id(cls, value: str) -> None:
        if not cls.ID_PATTERN.fullmatch(value):
            raise SourceAssetError("creative source lineage id is invalid")

    @staticmethod
    def _safe_filename(filename: str) -> str:
        normalized = Path(filename or "source.bin").name.replace("\r", "").replace("\n", "").strip()
        if not normalized:
            normalized = "source.bin"
        return normalized[:240]


def creative_source_context(assets: list[CreativeSourceAsset]) -> list[dict[str, object]]:
    """Build bounded evidence without inventing image or audio semantics."""

    active_assets = [asset for asset in assets if asset.active]
    available_lengths = [
        len(asset.extracted_text or "")
        + len(asset.semantic_analysis.content if asset.semantic_analysis else "")
        for asset in active_assets
    ]
    asset_allocations = _fair_text_allocations(
        available_lengths,
        total_limit=MAX_AGENT_SOURCE_TOTAL_CHARS,
        per_item_limit=MAX_AGENT_SOURCE_TEXT_CHARS,
    )
    context: list[dict[str, object]] = []
    for asset, asset_budget, available_length in zip(
        active_assets,
        asset_allocations,
        available_lengths,
        strict=True,
    ):
        extracted_text = asset.extracted_text or ""
        semantic_text = asset.semantic_analysis.content if asset.semantic_analysis else ""
        stream_allocations = _fair_text_allocations(
            [len(extracted_text), len(semantic_text)],
            total_limit=asset_budget,
            per_item_limit=max(0, asset_budget),
        )
        excerpt, extracted_coverage = _representative_text_excerpt(
            extracted_text or None,
            stream_allocations[0],
        )
        semantic_excerpt, semantic_coverage = _representative_text_excerpt(
            semantic_text or None,
            stream_allocations[1],
        )
        excerpt_is_truncated = bool(
            asset.extraction_truncated
            or extracted_coverage["represented_characters"]
            < extracted_coverage["source_characters"]
            or semantic_coverage["represented_characters"]
            < semantic_coverage["source_characters"]
        )
        context.append(
            {
                "source_asset_id": asset.id,
                "filename": asset.filename,
                "source_sha256": asset.sha256,
                "source_size_bytes": asset.size_bytes,
                "kind": asset.kind,
                "creative_use": asset.creative_use,
                "fidelity": asset.fidelity,
                "user_note": asset.user_note,
                "analysis_status": asset.analysis_status,
                "analysis_boundary": asset.analysis_boundary,
                "extracted_text_excerpt": excerpt,
                "semantic_analysis_excerpt": semantic_excerpt,
                "semantic_analysis_provenance": (
                    {
                        "provider": asset.semantic_analysis.provider,
                        "capability_id": asset.semantic_analysis.capability_id,
                        "adapter_version": asset.semantic_analysis.adapter_version,
                        "source_sha256": asset.semantic_analysis.source_sha256,
                        "content_sha256": asset.semantic_analysis.content_sha256,
                        "analyzed_at": asset.semantic_analysis.analyzed_at.isoformat(),
                        "evidence_boundary": asset.semantic_analysis.evidence_boundary,
                    }
                    if asset.semantic_analysis
                    else None
                ),
                "excerpt_is_truncated": excerpt_is_truncated,
                "excerpt_coverage": {
                    "version": "creative-source-coverage-v1",
                    "allocation_strategy": "fair_share_waterfill_v1",
                    "available_agent_text_characters": available_length,
                    "allocated_agent_text_characters": asset_budget,
                    "emitted_excerpt_characters": len(excerpt or "")
                    + len(semantic_excerpt or ""),
                    "normalized_source_text_characters": asset.extracted_text_source_chars,
                    "stored_extract_characters": len(extracted_text),
                    "stored_extract_represents_full_text": bool(
                        asset.extracted_text_selection is not None
                        and asset.extracted_text_selection.strategy == "full"
                    ),
                    "stored_extract_strategy": (
                        asset.extracted_text_selection.strategy
                        if asset.extracted_text_selection is not None
                        else "not_applicable"
                    ),
                    "stored_extract_selection": (
                        asset.extracted_text_selection.model_dump(mode="json")
                        if asset.extracted_text_selection is not None
                        else None
                    ),
                    "streams": {
                        "extracted_text": extracted_coverage,
                        "semantic_analysis": semantic_coverage,
                    },
                },
                "image_dimensions": (
                    {"width": asset.image_width, "height": asset.image_height}
                    if asset.kind == "image"
                    else None
                ),
                "audio_reference": (
                    {
                        "rights_basis": asset.audio_rights_basis,
                        "borrow_intent": asset.audio_borrow_intent,
                        "avoid_intent": asset.audio_avoid_intent,
                        "duration_seconds": asset.duration_seconds,
                        "codec": asset.codec,
                        "sample_rate_hz": asset.sample_rate_hz,
                        "channels": asset.channels,
                        "bitrate_bps": asset.bitrate_bps,
                        "physical_analysis": (
                            {
                                "analyzer": asset.deterministic_audio_analysis.analyzer,
                                "analyzer_version": asset.deterministic_audio_analysis.analyzer_version,
                                "peak_dbfs": asset.deterministic_audio_analysis.peak_dbfs,
                                "rms_dbfs": asset.deterministic_audio_analysis.rms_dbfs,
                                "silence_fraction": asset.deterministic_audio_analysis.silence_fraction,
                                "clipping_fraction": asset.deterministic_audio_analysis.clipping_fraction,
                                "crest_factor_db": asset.deterministic_audio_analysis.crest_factor_db,
                                "section_boundary_candidates": [
                                    candidate.model_dump(mode="json")
                                    for candidate in asset.deterministic_audio_analysis.section_boundary_candidates
                                ],
                                "evidence_boundary": asset.deterministic_audio_analysis.evidence_boundary,
                            }
                            if asset.deterministic_audio_analysis
                            else None
                        ),
                    }
                    if asset.kind == "audio"
                    else None
                ),
            }
        )
    return context


__all__ = [
    "DuplicateSourceAssetError",
    "MAX_SOURCE_ASSETS",
    "MAX_SOURCE_BYTES",
    "SourceAssetError",
    "SourceAssetStore",
    "SourceAssetUnavailableError",
    "creative_source_context",
]
