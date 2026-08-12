from app.backend.music_director.models import CreateProjectRequest
from app.backend.music_director.style_cues import describe_style_cue, resolve_style_cue
from app.backend.music_director.work_order import build_task_graph, build_work_order


def test_current_and_legacy_style_labels_become_music_mechanisms() -> None:
    assert resolve_style_cue("R&B").label == "都市 R&B"
    assert resolve_style_cue("都市 R&B").label == "都市 R&B"
    assert "切分鼓组" in describe_style_cue("都市 R&B")
    assert "不得把标签本身当作完成的音乐设计" in describe_style_cue("用户自定义线索")


def test_style_cues_reach_the_frozen_work_order_as_soft_preferences() -> None:
    request = CreateProjectRequest(
        title="测试",
        inspiration="写一首关于下班回家的歌",
        creation_mode="vocal_song",
        target_duration_seconds=180,
        style_tags=["华语叙事流行", "都市 R&B"],
    )

    order = build_work_order(
        request,
        [],
        source_revision=1,
        engine="deepseek",
        model="deepseek-v4-flash",
        task_graph=build_task_graph(request),
    )
    statements = "\n".join(item.statement for item in order.soft_preferences)

    assert "短句 Hook" in statements
    assert "切分鼓组" in statements
    assert "软偏好" in statements
