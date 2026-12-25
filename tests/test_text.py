from app import languages
from app.textutil import (end_sentences, group_words, lost, pick_best, schedule, split_cues, split_sentences,
                          to_srt, to_vtt)


def words(text, step=0.4):
    return [{"start": i * step, "end": i * step + step * 0.9, "word": " " + w}
            for i, w in enumerate(text.split())]


def test_groups_into_sentences():
    out = group_words(words("This is one. And here is two. Done now ok"))
    assert [l["text"] for l in out] == ["This is one.", "And here is two.", "Done now ok"]


def test_long_pause_splits():
    w = words("hello there friend")
    w[2]["start"] += 5
    w[2]["end"] += 5
    assert len(group_words(w)) == 2


def test_schedule_keeps_natural_speed_when_it_fits():
    plan, ok = schedule([0, 5], [2, 2], 10)
    assert ok and [p["speed"] for p in plan] == [1.0, 1.0] and plan[1]["start"] == 5


def test_schedule_speeds_up_and_never_overlaps():
    starts, lengths = [0, 2, 4, 6], [3, 3, 3, 1.5]
    plan, ok = schedule(starts, lengths, 8)
    assert ok
    for i in range(3):
        assert plan[i]["start"] + lengths[i] / plan[i]["speed"] <= plan[i + 1]["start"] + 1e-6
    assert plan[-1]["start"] + lengths[-1] / plan[-1]["speed"] <= 8 + 1e-6


def test_schedule_reports_when_it_cannot_fit():
    assert schedule([0], [100], 2)[1] is False


def test_srt_format_and_no_overlap():
    lines = [{"start": 0, "end": 6, "text": "word " * 40},
             {"start": 5.5, "end": 3661.5, "text": "A & <b>"}]
    cues = split_cues(lines)
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(cues, cues[1:]))
    assert "01:01:01,500" in to_srt(lines) and to_srt(lines).startswith("1\n00:00:00,000 --> ")
    assert "A &amp; &lt;b&gt;" in to_vtt(lines)


def test_long_line_is_cut_at_its_longest_pause():
    w = words(" ".join(f"w{i}" for i in range(40)))      # 16 s, no punctuation
    for x in w[22:]:
        x["start"] += 0.6
        x["end"] += 0.6
    out = group_words(w)
    assert len(out) == 2 and out[1]["text"].startswith("w22")
    assert " ".join(l["text"] for l in out).split() == [f"w{i}" for i in range(40)]


def test_split_sentences():
    assert split_sentences("1 Lakh Rupees? That's unfair! It costs 3.5 dollars.") == \
        ["1 Lakh Rupees?", "That's unfair!", "It costs 3.5 dollars."]
    assert split_sentences("你好。谢谢！") == ["你好。", "谢谢！"]
    assert split_sentences("...") == []


def test_end_sentences_adds_missing_full_stops():
    out = end_sentences([words("You can use this"), words("and that"), [], words("It works?"), words("Yes")])
    assert "".join(w["word"] for w in out) == " You can use this and that. It works? Yes"


def test_pick_best_keeps_the_version_that_survives_translation_back():
    src = "Sajid created a lamp for it."
    assert pick_best(src, ["a", "b"], [["He built a temple."], ["Sajid made a lamp for it."]])[0] == 1
    assert pick_best(src, ["a", "b"], [[src], [src]]) == (0, 1.0)
    # Words stuck together lose when both versions kept the meaning.
    assert pick_best(src, ["aaaabbbbccccdddd eeee", "aaaa bbbb cccc dddd eeee"], [[src], [src]])[0] == 1
    # But not to a version that means something else.
    assert pick_best(src, ["aaaabbbbccccdddd eeee", "aaaa bbbb cccc dddd eeee"], [[src], ["No."]])[0] == 0


def test_pick_best_rejects_invented_text():
    line = "Taiwan is a very clean and good country"
    assert lost(line, pick_best(line, ["x"], [["In English: zzz"]])[1])
    assert not lost("Hello!", pick_best("Hello!", ["x"], [["Hi"]])[1])     # too short to judge


def test_translators():
    assert languages.translators_for("en", "hi") == ["madlad", "m2m"]
    assert languages.translators_for("en", "ta") == ["madlad"]     # the other invents text
    assert languages.translators_for("en", "ka") == ["m2m"]        # the other writes garbage
    assert languages.translators_for("te", "ast") == []            # must go through English
    assert languages.hear_english("ta") and not languages.hear_english("fr")


def test_indic_text_handling():
    from app.engines import Indic
    assert Indic._spaced("Wait, it costs 3.5 at 6:45.") == "Wait , it costs 3.5 at 6:45 ."
    assert Indic._native("नमस्ते , राम ।", "gu") == "નમસ્તે, રામ।"
    assert Indic._native("नमस्ते .", "hi") == "नमस्ते."
