"""Deterministic source lineage for text-only plan revisions.

A DirectionRun freezes the source it was created from. Most revisions reuse
that snapshot verbatim. A user may explicitly replace lyrics, ask the Agent to
rewrite the current lyrics, or provide a local lyric edit template. Those are
valid, auditable derivatives of a parent snapshot; they must not be mistaken
for stale project input when music generation is prepared later.
"""

from __future__ import annotations

from .models import CreateProjectRequest, CreativeProject, DirectionRun, UserRevisionBasis


def source_for_user_revision(
    source: CreateProjectRequest,
    basis: UserRevisionBasis,
) -> CreateProjectRequest:
    """Return the one permitted source derivative for a user plan revision."""

    if basis.replacement_lyrics is not None:
        return source.model_copy(
            update={
                "lyrics_seed": basis.replacement_lyrics,
                "lyrics_fidelity": "preserve_exact",
                "creation_mode": "vocal_song",
                "vocals": "vocal",
            }
        )
    if basis.lyrics_edit_template is not None:
        # The template is an Agent instruction surface, not provider lyric
        # material. Let the revised SongPlan become the later generation source
        # after the Agent resolves its quoted edit slots.
        return source.model_copy(
            update={
                "lyrics_seed": None,
                "lyrics_fidelity": "preserve_meaning",
                "creation_mode": "vocal_song",
                "vocals": "vocal",
            }
        )
    if basis.scope == "lyrics":
        # Selecting "歌词改写" is explicit permission for the Agent to write
        # new lyrics from the reviewed parent plan. A prior exact-lyrics seed
        # must therefore not silently overrule the new request.
        return source.model_copy(
            update={"lyrics_seed": None, "lyrics_fidelity": "preserve_meaning"}
        )
    return source.model_copy(deep=True)


def has_authorized_source_lineage(project: CreativeProject, run: DirectionRun) -> bool:
    """Validate a run snapshot against its project or deterministic parent rule."""

    source = run.source_snapshot
    if source is None:
        return False
    if source == project.source:
        return True
    if run.parent_run_id is None:
        return False
    parent = next((item for item in project.runs if item.id == run.parent_run_id), None)
    if parent is None or parent.source_snapshot is None:
        return False
    if run.run_purpose == "user_refinement":
        if not isinstance(run.revision_basis, UserRevisionBasis):
            return False
        return source == source_for_user_revision(parent.source_snapshot, run.revision_basis)
    # Critic and listening revisions do not alter the frozen source.
    return source == parent.source_snapshot
