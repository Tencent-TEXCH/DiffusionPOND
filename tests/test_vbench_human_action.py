"""Official human-action filename labels must survive numeric sample IDs."""

import pytest

from visual_rl.evaluation.vbench_score import human_action_aliases


def test_human_action_uses_prompt_aliases_and_preserves_media(tmp_path):
    source = tmp_path / "000157-0.mp4"
    source.write_bytes(b"existing MP4")
    rows = [{"prompt_en": "A person is riding a bike", "video_list": [str(source)]}]
    mapped, originals = human_action_aliases(tmp_path, rows, {"riding a bike"})
    alias = mapped[0]["video_list"][0]
    # This is the official scorer's filename parser, independent of our adapter.
    label = alias.split("/")[-1].lower().split("-")[0].split("person is ")[-1].split("_")[0]
    assert label == "riding a bike"
    assert originals[alias] == str(source)
    assert source.read_bytes() == b"existing MP4"
    assert human_action_aliases(tmp_path, rows, {"riding a bike"}) == (mapped, originals)


@pytest.mark.parametrize("prompt", ["A person is unknown", "bad/A person is riding a bike"])
def test_human_action_rejects_unsupported_labels(tmp_path, prompt):
    with pytest.raises(ValueError, match="unsupported"):
        human_action_aliases(tmp_path, [{"prompt_en": prompt, "video_list": []}], {"riding a bike"})
