"""Versioned, read-only capability evidence for supported music model routes.

The registry deliberately separates provider documentation, current product
support, and evidence grade.  It is static: reading it never checks a credential
or contacts a provider.  A future documentation or adapter change must create a
new registry/passport version rather than rewriting historical generation facts.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .generation import GENERATION_COMPILER_VERSION
from .minimax_generation import MINIMAX_COMPILER_VERSION
from .models import (
    MusicModelAcceptedInput,
    MusicModelCapabilityEvidence,
    MusicModelCurrentEvidence,
    MusicModelFieldProjection,
    MusicModelHardLimit,
    MusicModelInputGuidance,
    MusicModelPassport,
    MusicModelPassportRegistry,
)


REGISTRY_VERSION = "2026-08-02.1"
OBSERVED_AT = datetime(2026, 8, 2, tzinfo=timezone.utc)

MINIMAX_SOURCES = [
    "https://platform.minimax.io/docs/api-reference/music-generation",
    "https://platform.minimax.io/docs/guides/music-generation",
    "https://solutions.minimaxi.com/debug/music",
]
ELEVEN_SOURCES = [
    "https://elevenlabs.io/docs/api-reference/music/compose",
    "https://elevenlabs.io/docs/eleven-api/guides/how-to/music/composition-plans",
    "https://elevenlabs.io/docs/overview/capabilities/music/best-practices",
    "https://elevenlabs.io/docs/overview/capabilities/music",
    "https://elevenlabs.io/docs/eleven-api/guides/how-to/music/inpainting",
    "https://elevenlabs.io/docs/api-reference/music/upload",
    "https://elevenlabs.io/docs/api-reference/music/video-to-music",
]


def _minimax_passport() -> MusicModelPassport:
    return MusicModelPassport(
        passport_version=REGISTRY_VERSION,
        provider="minimax",
        model_id="music-3.0",
        route_id="minimax.music-3.0.text-lyrics",
        route_summary=(
            "MiniMax Music 3.0 synchronous text/lyrics-to-music route using the "
            "Token Plan adapter; reference audio belongs to a different cover route."
        ),
        provider_capability_status="DOCUMENTED_AVAILABLE",
        product_support_status="AVAILABLE",
        route_pipeline_evidence_grade="G3_LIVE_PIPELINE",
        route_pipeline_evidence_boundary=(
            "G3 applies only to one completed request-to-physical-file route. "
            "Every creative or control capability keeps its own grade below."
        ),
        accepted_inputs=[
            MusicModelAcceptedInput(
                input_key="creative_prompt",
                provider_field="prompt",
                modality="text",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary=(
                    "The product compiles reviewed creative direction into prompt; "
                    "the provider does not receive the original image, document, or article."
                ),
            ),
            MusicModelAcceptedInput(
                input_key="complete_lyrics",
                provider_field="lyrics",
                modality="lyrics",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary=(
                    "The compiler sends versioned section tags and reviewed lyrics with "
                    "lyrics_optimizer disabled; this route has no live lyric-accuracy benchmark."
                ),
            ),
            MusicModelAcceptedInput(
                input_key="instrumental_decision",
                provider_field="is_instrumental",
                modality="control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The value is compiled from the reviewed vocal decision; the adapter never guesses it.",
            ),
        ],
        hard_limits=[
            MusicModelHardLimit(
                limit_key="prompt_characters",
                minimum=1,
                maximum=2000,
                unit="characters",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="The local compiler and adapter reject an empty or over-limit prompt before submission.",
            ),
            MusicModelHardLimit(
                limit_key="lyrics_characters",
                minimum=1,
                maximum=3500,
                unit="characters",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="Required only for the vocal route; instrumental generation omits lyrics.",
            ),
            MusicModelHardLimit(
                limit_key="local_authorization_target_duration",
                minimum=3,
                maximum=600,
                unit="seconds",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary=(
                    "This bounds local project intent and authorization only. The provider request "
                    "has no exact duration field and may return a substantially different length."
                ),
            ),
            MusicModelHardLimit(
                limit_key="output_url_lifetime",
                exact_value=24,
                unit="hours",
                scope="provider",
                enforcement="provider_documented",
                evidence_grade="G1_DOCUMENTED",
                boundary="The product downloads the expiring URL immediately and stores a verified local file.",
            ),
            MusicModelHardLimit(
                limit_key="local_audio_response_size",
                maximum=100,
                unit="megabytes",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="This is a local safety ceiling, not a provider generation promise.",
            ),
        ],
        fields=MusicModelFieldProjection(
            direct=["complete_lyrics", "instrumental_decision"],
            compiled=[
                "creative_direction",
                "music_dna",
                "vocal_design",
                "negative_guidance",
            ],
            approximate=[
                "target_duration_seconds",
                "bpm",
                "key_mode",
                "meter",
                "section_structure",
            ],
            unsupported=[
                "exact_duration_seconds",
                "chunk_duration_seconds",
                "seed",
                "direct_image",
                "direct_document",
                "direct_pdf",
                "reference_audio",
                "video_sync",
            ],
        ),
        capabilities=[
            MusicModelCapabilityEvidence(
                capability_key="text_to_music",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="A real request, response URL, download, checksum, and physical MP3 have completed.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="lyrics_to_song",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="Lyrics transport is contract-tested; audible lyric fidelity is not live-benchmarked.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="instrumental_generation",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="A live instrumental take exists; that does not prove creative quality or prompt adherence.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="provider_lyrics_optimizer",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="PROVIDER_ONLY",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="The current product always sends lyrics_optimizer=false to preserve reviewed lyrics.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="exact_duration_control",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The live 30-second target produced 466.26 seconds, confirming duration is provider inferred.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="seed_control",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G1_DOCUMENTED",
                boundary="Music 3.0 does not expose seed control in the documented ordinary generation route.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="direct_multimodal_input",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="Images, documents, articles, and PDFs must be distilled before this provider route.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="reference_audio_regular_route",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G1_DOCUMENTED",
                boundary="The music-3.0 ordinary request does not accept reference audio.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="music_cover",
                provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
                product_support_status="GATED",
                evidence_grade="G1_DOCUMENTED",
                boundary=(
                    "MiniMax cover uses a separate model/route and remains locked until source, upload, "
                    "adaptation, voice, retention, and publication rights are explicitly handled."
                ),
            ),
            MusicModelCapabilityEvidence(
                capability_key="semantic_audio_review",
                provider_capability_status="UNKNOWN",
                product_support_status="UNAVAILABLE",
                evidence_grade="G0_UNKNOWN",
                boundary="Generation success is not evidence that this model can independently hear or judge a take.",
            ),
        ],
        input_guidance=MusicModelInputGuidance(
            prompt_strategy=[
                "Lead with original work identity and vocal/instrumental mode.",
                "Describe one emotional movement, then rhythm language and two to five sound roles.",
                "Add vocal/production direction only when it changes the heard result.",
                "End with three to five high-risk avoid items; do not fill the 2000-character limit by default.",
            ],
            high_value_materials=[
                "Reviewed lyrics with explicit section labels and the required fidelity mode.",
                "A concise emotional arc, rhythmic feel, timbre roles, and vocal delivery target.",
                "Image/article/document observations after provenance-preserving musical distillation.",
            ],
            preserve_creative_space=[
                "Leave melody contour, voicing, fills, micro-rhythm, and ornamental detail open unless essential.",
                "Prefer a few causal sound decisions over a complete prose dump of every Agent output.",
            ],
            avoid=[
                "Named-artist imitation, named-song copying, voice identity, or identifiable hook requests.",
                "Repeating full lyrics inside prompt, contradictory adjective lists, or claiming exact duration control.",
                "Passing raw image, document, PDF, article, or reference-audio bytes to this route.",
            ],
        ),
        prompt_compiler="compile_minimax_generation_preflight",
        prompt_compiler_version=MINIMAX_COMPILER_VERSION,
        rights_and_billing_gate=[
            "One frozen request hash and at most one explicitly authorized generation request.",
            "Token Plan allowance or points fallback may be consumed; actual deduction is console evidence.",
            "Named works and performer identity must be distilled before provider submission.",
        ],
        recommended_for=[
            "Fast full-song or instrumental exploration from a compact distilled direction.",
            "Projects that can tolerate provider interpretation of form and final duration.",
            "Reviewed lyrics when exact section timing is not the primary control problem.",
        ],
        avoid_for=[
            "Exact 30/60/180-second delivery or mandatory per-section timing.",
            "Direct image, document, PDF, video, or reference-audio conditioning.",
            "Reproducible seed-based iteration or local repair of one existing section.",
        ],
        not_guaranteed=[
            "Exact duration, BPM, key, meter, structure, lyric intelligibility, or pronunciation.",
            "Creative quality, originality, commercial rights, or safe distance from a named reference.",
            "Semantic listening, requirement-fit judgment, same-Brief superiority, or user acceptance.",
        ],
        current_evidence=[
            MusicModelCurrentEvidence(
                evidence_id="minimax.music-3.0.offline-contract.2026-08-02",
                capability_keys=[
                    "text_to_music",
                    "lyrics_to_song",
                    "instrumental_generation",
                    "provider_lyrics_optimizer",
                    "direct_multimodal_input",
                ],
                grade="G2_OFFLINE_CONTRACT",
                observed_at=OBSERVED_AT,
                evidence_ref="tests/test_minimax_music.py",
                summary="Compiler, payload, authorization, response, download, and failure boundaries pass offline tests.",
                boundary="Mock transport and local contracts make no provider-quality claim.",
            ),
            MusicModelCurrentEvidence(
                evidence_id="minimax.music-3.0.live-instrumental.2026-07-31",
                capability_keys=[
                    "text_to_music",
                    "instrumental_generation",
                    "exact_duration_control",
                ],
                grade="G3_LIVE_PIPELINE",
                observed_at=datetime(2026, 7, 31, 16, 29, 43, tzinfo=timezone.utc),
                evidence_ref=(
                    "project:338deef5-0614-4a37-98f6-7ebb0e783414/"
                    "job:1feda1c6-c953-4447-88d3-dd35b1ce3bef/"
                    "take:2a7eda0e-f34d-42ec-8180-96faacc76bb7"
                ),
                summary=(
                    "One music-3.0 instrumental request completed through provider response, URL download, "
                    "checksum, and verified 44.1 kHz MP3; a 30-second intent yielded 466.26 seconds."
                ),
                boundary="This proves one pipeline and the absence of exact duration control, not musical quality.",
            ),
        ],
        observed_at=OBSERVED_AT,
        source_urls=MINIMAX_SOURCES,
    )


def _eleven_simple_prompt_passport() -> MusicModelPassport:
    return MusicModelPassport(
        passport_version=REGISTRY_VERSION,
        provider="elevenlabs",
        model_id="music_v2",
        route_id="eleven.music_v2.simple-prompt",
        route_summary=(
            "Eleven Music v2 simple prompt route currently compiled for instrumental generation "
            "with an explicit requested total duration."
        ),
        provider_capability_status="DOCUMENTED_AVAILABLE",
        product_support_status="AVAILABLE",
        route_pipeline_evidence_grade="G3_LIVE_PIPELINE",
        route_pipeline_evidence_boundary=(
            "G3 applies only to the simple-prompt request-to-physical-file route. "
            "It is not a model-wide quality, multimodal, or user-acceptance grade."
        ),
        accepted_inputs=[
            MusicModelAcceptedInput(
                input_key="creative_prompt",
                provider_field="prompt",
                modality="text",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The compiler emits one bounded prompt; source image/document bytes are not sent.",
            ),
            MusicModelAcceptedInput(
                input_key="requested_total_duration",
                provider_field="music_length_ms",
                modality="control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The requested value is explicit; the downloaded file remains the physical duration fact.",
            ),
            MusicModelAcceptedInput(
                input_key="instrumental_decision",
                provider_field="force_instrumental",
                modality="control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The current simple-prompt compiler uses this route for reviewed instrumental work.",
            ),
        ],
        hard_limits=[
            MusicModelHardLimit(
                limit_key="requested_total_duration",
                minimum=3,
                maximum=600,
                unit="seconds",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The API request carries total duration; final physical duration is still measured.",
            ),
            MusicModelHardLimit(
                limit_key="local_prompt_characters",
                maximum=4100,
                unit="characters",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="This is the current compiler ceiling and must not be presented as a universal model limit.",
            ),
            MusicModelHardLimit(
                limit_key="local_audio_response_size",
                maximum=100,
                unit="megabytes",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="This is a local safety ceiling, not a provider generation promise.",
            ),
        ],
        fields=MusicModelFieldProjection(
            direct=["target_duration_seconds", "instrumental_decision"],
            compiled=["creative_direction", "music_dna", "negative_guidance"],
            approximate=["bpm", "key_mode", "meter", "instrumentation", "emotional_arc"],
            unsupported=[
                "complete_lyrics",
                "chunk_duration_seconds",
                "direct_image",
                "direct_document",
                "direct_pdf",
                "reference_audio_current_route",
                "inpainting_current_route",
                "video_current_route",
            ],
        ),
        capabilities=[
            MusicModelCapabilityEvidence(
                capability_key="simple_prompt_generation",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="A live simple-prompt request produced a downloaded and verified MP3.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="requested_total_duration",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="One 30-second request produced a physically measured 30.024-second file.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="instrumental_generation",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="Current product support is exercised through force_instrumental=true.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="simple_prompt_vocal_generation",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="PROVIDER_ONLY",
                evidence_grade="G1_DOCUMENTED",
                boundary="The current product routes reviewed vocal songs through composition_plan instead.",
            ),
            *_eleven_provider_only_capabilities(),
            MusicModelCapabilityEvidence(
                capability_key="direct_image_or_document_input",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G1_DOCUMENTED",
                boundary="The compose prompt route does not ingest images, articles, DOCX, or PDF bytes.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="semantic_audio_review",
                provider_capability_status="UNKNOWN",
                product_support_status="UNAVAILABLE",
                evidence_grade="G0_UNKNOWN",
                boundary="A generation or conditioning route is not an independent semantic review adapter.",
            ),
        ],
        input_guidance=MusicModelInputGuidance(
            prompt_strategy=[
                "Use one short evocative scene or outcome, then genre relationship and two to four core sounds.",
                "State overall duration and instrumental intent directly; keep BPM/key as musical guidance, not quality proof.",
                "Use only the negative instruction most likely to prevent a costly wrong direction.",
            ],
            high_value_materials=[
                "A clear use scene, emotional motion, requested total duration, and primary sound palette.",
                "Reference DNA distilled from authorized text, image, document, or audio evidence.",
                "One explicit priority when atmosphere, rhythm, and orchestration conflict.",
            ],
            preserve_creative_space=[
                "Leave melody, harmony, transitions, and fine arrangement open when exploration is the goal.",
                "Prefer vivid causal language over dense parameter lists for the first probe.",
            ],
            avoid=[
                "Packing complete lyrics or per-section timing into the simple-prompt route.",
                "Assuming Audio Reference, inpainting, upload, or video is active in the current product.",
                "Using artist/song names as a substitute for transferable musical mechanisms.",
            ],
        ),
        prompt_compiler="compile_generation_preflight.simple_prompt",
        prompt_compiler_version=GENERATION_COMPILER_VERSION,
        rights_and_billing_gate=_eleven_rights_and_billing_gate(),
        recommended_for=[
            "Instrumental exploration with an explicit overall duration.",
            "Short, evocative prompts where model interpretation is desirable.",
            "Screen or functional music that does not require per-section lyric control.",
        ],
        avoid_for=[
            "Reviewed full lyrics or mandatory per-section duration and style control.",
            "Direct reference audio, inpainting, upload, or video conditioning in the current product.",
            "Claims that a precise duration contract guarantees musical naturalness or quality.",
        ],
        not_guaranteed=_eleven_not_guaranteed(),
        current_evidence=[
            MusicModelCurrentEvidence(
                evidence_id="eleven.music_v2.simple-prompt.offline-contract.2026-08-02",
                capability_keys=[
                    "simple_prompt_generation",
                    "requested_total_duration",
                    "instrumental_generation",
                ],
                grade="G2_OFFLINE_CONTRACT",
                observed_at=OBSERVED_AT,
                evidence_ref="tests/test_eleven_music.py",
                summary="Simple prompt compilation, authorization, response, media, and failure contracts pass offline.",
                boundary="Mock transport does not prove provider access or musical quality.",
            ),
            MusicModelCurrentEvidence(
                evidence_id="eleven.music_v2.simple-prompt.live.2026-07-27",
                capability_keys=[
                    "simple_prompt_generation",
                    "requested_total_duration",
                    "instrumental_generation",
                ],
                grade="G3_LIVE_PIPELINE",
                observed_at=datetime(2026, 7, 27, 15, 50, 56, tzinfo=timezone.utc),
                evidence_ref=(
                    "project:1608f4b4-3bc4-4b96-9a97-cf0c042362db/"
                    "job:0e00ffe9-aeb1-45d6-98a3-1dee021959c6/"
                    "take:58d29bf9-12cb-4dc0-8835-6e4034ae42e5"
                ),
                summary="One 30-second simple-prompt job produced a verified 48 kHz MP3 measuring 30.024 seconds.",
                boundary="This proves the route pipeline and physical file only, not prompt quality or user acceptance.",
            ),
        ],
        observed_at=OBSERVED_AT,
        source_urls=ELEVEN_SOURCES,
    )


def _eleven_composition_plan_passport() -> MusicModelPassport:
    return MusicModelPassport(
        passport_version=REGISTRY_VERSION,
        provider="elevenlabs",
        model_id="music_v2",
        route_id="eleven.music_v2.composition-plan",
        route_summary=(
            "Eleven Music v2 structured composition-plan route for reviewed lyrics, "
            "chunk timing, local styles, and continuity controls."
        ),
        provider_capability_status="DOCUMENTED_AVAILABLE",
        product_support_status="AVAILABLE",
        route_pipeline_evidence_grade="G3_LIVE_PIPELINE",
        route_pipeline_evidence_boundary=(
            "G3 applies only to the composition-plan request-to-physical-file route. "
            "Lyric accuracy, naturalness, and creative quality keep separate grades."
        ),
        accepted_inputs=[
            MusicModelAcceptedInput(
                input_key="composition_plan",
                provider_field="composition_plan.chunks",
                modality="structured_plan",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The product compiles SongPlan and Arrangement into bounded contiguous chunks.",
            ),
            MusicModelAcceptedInput(
                input_key="complete_lyrics",
                provider_field="composition_plan.chunks[].text",
                modality="lyrics",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The request preserves reviewed lyric order; audible word accuracy still needs listening evidence.",
            ),
            MusicModelAcceptedInput(
                input_key="chunk_duration",
                provider_field="composition_plan.chunks[].duration_ms",
                modality="control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="Chunk durations are explicit provider controls and must sum to the requested total.",
            ),
            MusicModelAcceptedInput(
                input_key="chunk_styles",
                provider_field="composition_plan.chunks[].positive_styles/negative_styles",
                modality="structured_plan",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="The compiler selects bounded global and local style controls instead of dumping every Agent output.",
            ),
            MusicModelAcceptedInput(
                input_key="context_adherence",
                provider_field="composition_plan.chunks[].context_adherence",
                modality="control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="The current compiler uses high continuity; that may trade away variation and is not a quality guarantee.",
            ),
        ],
        hard_limits=[
            MusicModelHardLimit(
                limit_key="requested_total_duration",
                minimum=3,
                maximum=600,
                unit="seconds",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="All chunk durations must sum to this explicit total; physical output is still measured.",
            ),
            MusicModelHardLimit(
                limit_key="composition_chunks",
                maximum=30,
                unit="chunks",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="The product rejects a larger plan before provider submission.",
            ),
            MusicModelHardLimit(
                limit_key="chunk_duration",
                minimum=3,
                maximum=120,
                unit="seconds",
                scope="provider",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="Every compiled chunk is checked independently and against the total.",
            ),
            MusicModelHardLimit(
                limit_key="positive_styles_per_chunk",
                maximum=10,
                unit="styles",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="The current compiler uses this ceiling to keep controls legible and non-conflicting.",
            ),
            MusicModelHardLimit(
                limit_key="local_audio_response_size",
                maximum=100,
                unit="megabytes",
                scope="product",
                enforcement="local_adapter",
                evidence_grade="G2_OFFLINE_CONTRACT",
                boundary="This is a local safety ceiling, not a provider generation promise.",
            ),
        ],
        fields=MusicModelFieldProjection(
            direct=[
                "complete_lyrics",
                "chunk_duration_ms",
                "positive_styles",
                "negative_styles",
                "context_adherence",
            ],
            compiled=[
                "song_plan",
                "arrangement",
                "creative_direction",
                "music_dna",
                "vocal_design",
                "source_vocal_direction",
            ],
            approximate=[
                "vocal_naturalness",
                "lyric_intelligibility",
                "melodic_identity",
                "mix_balance",
                "emotional_impact",
            ],
            unsupported=[
                "direct_image",
                "direct_document",
                "direct_pdf",
                "reference_audio_current_route",
                "inpainting_current_route",
                "video_current_route",
                "voice_identity_guarantee",
            ],
        ),
        capabilities=[
            MusicModelCapabilityEvidence(
                capability_key="composition_plan_generation",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="A live job has produced a downloaded and verified MP3 take on this route.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="chunk_duration_control",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="Chunk duration is an explicit request field; physical file duration remains separately measured.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="lyric_transport",
                provider_capability_status="DOCUMENTED_AVAILABLE",
                product_support_status="AVAILABLE",
                evidence_grade="G3_LIVE_PIPELINE",
                boundary="Reviewed lyrics are present in the frozen provider request and tied to a verified take.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="audible_lyric_accuracy",
                provider_capability_status="UNKNOWN",
                product_support_status="UNAVAILABLE",
                evidence_grade="G0_UNKNOWN",
                boundary="Request transport and audio existence do not prove pronunciation, omission, or intelligibility.",
            ),
            *_eleven_provider_only_capabilities(),
            MusicModelCapabilityEvidence(
                capability_key="direct_image_or_document_input",
                provider_capability_status="DOCUMENTED_UNAVAILABLE",
                product_support_status="UNAVAILABLE",
                evidence_grade="G1_DOCUMENTED",
                boundary="Images and documents must be distilled into plan fields before compose.",
            ),
            MusicModelCapabilityEvidence(
                capability_key="semantic_audio_review",
                provider_capability_status="UNKNOWN",
                product_support_status="UNAVAILABLE",
                evidence_grade="G0_UNKNOWN",
                boundary="Generation and conditioning capabilities do not constitute independent take review.",
            ),
        ],
        input_guidance=MusicModelInputGuidance(
            prompt_strategy=[
                "Make each chunk carry only its lyric/event text, duration, local styles, and continuity need.",
                "Establish the whole-song identity with a small prioritized global style set before local variations.",
                "Use negative styles for concrete failure modes, not long overlapping lists.",
                "Treat high context adherence as a continuity choice with a variation trade-off.",
            ],
            high_value_materials=[
                "Complete reviewed lyrics, section order, explicit chunk durations, and transition intent.",
                "Vocal range/delivery, pronunciation priorities, dynamic arc, and the few sound roles that define identity.",
                "A marked distinction between hard constraints, preferences, and variables the model may invent.",
            ],
            preserve_creative_space=[
                "Leave melodic detail, backing figures, fills, voicings, and micro-articulation open unless contract-critical.",
                "Allow selected sections lower specificity when contrast matters more than strict sameness.",
            ],
            avoid=[
                "Too many styles per chunk, identical controls on every section, or lyric density that cannot fit the duration.",
                "Treating a valid plan as proof of natural singing, intelligibility, or emotional impact.",
                "Assuming Audio Reference, inpainting, upload, or video routes are part of this current compose path.",
            ],
        ),
        prompt_compiler="compile_generation_preflight.composition_plan",
        prompt_compiler_version=GENERATION_COMPILER_VERSION,
        rights_and_billing_gate=_eleven_rights_and_billing_gate(),
        recommended_for=[
            "Reviewed complete lyrics and explicit multi-section structure.",
            "Exact requested total and per-chunk durations within provider bounds.",
            "Section-specific positive/negative styles and continuity control.",
        ],
        avoid_for=[
            "Open-ended exploration where an over-specified plan would suppress useful surprise.",
            "Direct reference audio, inpainting, upload, or video conditioning in the current product.",
            "Any workflow that treats structural control as proof of natural vocals or a good song.",
        ],
        not_guaranteed=_eleven_not_guaranteed(),
        current_evidence=[
            MusicModelCurrentEvidence(
                evidence_id="eleven.music_v2.composition-plan.offline-contract.2026-08-02",
                capability_keys=[
                    "composition_plan_generation",
                    "chunk_duration_control",
                    "lyric_transport",
                ],
                grade="G2_OFFLINE_CONTRACT",
                observed_at=OBSERVED_AT,
                evidence_ref="tests/test_eleven_music.py",
                summary="Plan chunking, full lyric transport, duration, style, authorization, and failure contracts pass offline.",
                boundary="Offline tests do not prove provider output, intelligibility, or musical quality.",
            ),
            MusicModelCurrentEvidence(
                evidence_id="eleven.music_v2.composition-plan.live.2026-07-28",
                capability_keys=[
                    "composition_plan_generation",
                    "chunk_duration_control",
                    "lyric_transport",
                ],
                grade="G3_LIVE_PIPELINE",
                observed_at=datetime(2026, 7, 28, 4, 49, 40, tzinfo=timezone.utc),
                evidence_ref=(
                    "project:168ea87d-1a21-49f1-81db-53e53409faeb/"
                    "job:7daa73e4-63f7-47af-8efc-59c7d926c1f6/"
                    "take:e5801295-bb88-4d71-8856-8b4185330d21"
                ),
                summary=(
                    "One 200-second composition-plan job with frozen lyric chunks produced a verified "
                    "48 kHz MP3 measuring 200.04 seconds."
                ),
                boundary="This proves request-to-file completion, not audible lyric accuracy or user acceptance.",
            ),
        ],
        observed_at=OBSERVED_AT,
        source_urls=ELEVEN_SOURCES,
    )


def _eleven_provider_only_capabilities() -> list[MusicModelCapabilityEvidence]:
    return [
        MusicModelCapabilityEvidence(
            capability_key="audio_reference",
            provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
            product_support_status="PROVIDER_ONLY",
            evidence_grade="G1_DOCUMENTED",
            boundary="Provider documentation exists, but the product has no request compiler, upload, rights, or evidence path.",
        ),
        MusicModelCapabilityEvidence(
            capability_key="audio_conditioning",
            provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
            product_support_status="PROVIDER_ONLY",
            evidence_grade="G1_DOCUMENTED",
            boundary="Provider-side stored-song conditioning is not exposed by the current product.",
        ),
        MusicModelCapabilityEvidence(
            capability_key="inpainting",
            provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
            product_support_status="PROVIDER_ONLY",
            evidence_grade="G1_DOCUMENTED",
            boundary="Current compose requests explicitly set store_for_inpainting=false.",
        ),
        MusicModelCapabilityEvidence(
            capability_key="music_upload_plan_extraction",
            provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
            product_support_status="GATED",
            evidence_grade="G1_DOCUMENTED",
            boundary="Upload may incur cost and copyright checks; product upload, retention, and rights gates are absent.",
        ),
        MusicModelCapabilityEvidence(
            capability_key="video_to_music",
            provider_capability_status="DOCUMENTED_AVAILABLE_OTHER_ROUTE",
            product_support_status="PROVIDER_ONLY",
            evidence_grade="G1_DOCUMENTED",
            boundary="The provider route exists, but no video compiler or execution path is implemented here.",
        ),
    ]


def _eleven_rights_and_billing_gate() -> list[str]:
    return [
        "One frozen request hash, one explicit authorization, and a user-confirmed USD ceiling.",
        "Provider-only upload/reference routes require separate source rights, storage, and possible upload-fee disclosure.",
        "Named works and performer identity must be distilled before provider submission.",
    ]


def _eleven_not_guaranteed() -> list[str]:
    return [
        "Natural vocals, lyric pronunciation, melodic quality, mix quality, or emotional impact.",
        "Creative originality, commercial rights, or safe distance from a named reference.",
        "Semantic listening, same-Brief model superiority, byte-identical reproducibility, or user acceptance.",
    ]


_REGISTRY = MusicModelPassportRegistry(
    registry_version=REGISTRY_VERSION,
    observed_at=OBSERVED_AT,
    evidence_scale={
        "G0_UNKNOWN": "No reliable evidence; do not use for automatic recommendation.",
        "G1_DOCUMENTED": "Provider documentation observed at a frozen date and source URL.",
        "G2_OFFLINE_CONTRACT": "Local compiler, adapter, mock, and failure contracts pass without a provider call.",
        "G3_LIVE_PIPELINE": "A bounded real request completed through receipt, download, and physical audio verification.",
        "G4_TASK_BENCHMARKED": "The route passed a frozen same-Brief requirement benchmark.",
        "G5_USER_ACCEPTED": "A concrete work was heard and explicitly accepted by the user.",
    },
    passports=[
        _minimax_passport(),
        _eleven_simple_prompt_passport(),
        _eleven_composition_plan_passport(),
    ],
)


def music_model_passport_registry() -> MusicModelPassportRegistry:
    """Return an isolated snapshot; callers cannot mutate the static registry."""

    return _REGISTRY.model_copy(deep=True)


__all__ = [
    "OBSERVED_AT",
    "REGISTRY_VERSION",
    "music_model_passport_registry",
]
