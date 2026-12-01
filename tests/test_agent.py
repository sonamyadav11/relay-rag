from agent import looks_multipart, merge_round_robin, parse_plan
from retrieval import Chunk


def chunk(i):
    return Chunk(f"p#{i}", "p", "T", i, "text", [])


def test_gate_only_flags_multipart_questions():
    assert looks_multipart("What text language model is Moshi built on, how large is it, and how many tokens?")
    assert looks_multipart("On what hardware and for how many steps was the base Transformer trained?")
    assert not looks_multipart("How many identical layers does the encoder of the Transformer have?")
    assert not looks_multipart("and")


def test_parse_plan_strips_numbering_and_caps_parts():
    out = parse_plan("1. What is the theoretical latency?\n- What is the practical latency?\n* a third part here\n4) a fourth part here",
                     "orig question", max_parts=3)
    assert out == ["What is the theoretical latency?", "What is the practical latency?", "a third part here"]


def test_parse_plan_falls_back_to_original_on_junk_or_single_part():
    assert parse_plan("", "orig question text") == ["orig question text"]
    assert parse_plan("only one sub question here", "orig question text") == ["orig question text"]
    assert parse_plan("a\nb", "orig question text") == ["orig question text"]     # lines too short to be questions


def test_parse_plan_drops_duplicates():
    assert parse_plan("same part of it\nSame part of it", "orig question text") == ["orig question text"]


def test_round_robin_represents_every_part_and_has_no_repeats():
    a = [(9, chunk(1)), (8, chunk(2)), (7, chunk(3))]
    b = [(9, chunk(1)), (6, chunk(4))]                      # chunk 1 is the best for BOTH parts
    merged = merge_round_robin([a, b], limit=4)
    ids = [c.chunk_id for _, c in merged]
    assert ids == ["p#1", "p#2", "p#4", "p#3"] and len(set(ids)) == 4


def test_round_robin_respects_limit():
    a = [(1, chunk(i)) for i in range(10)]
    assert len(merge_round_robin([a, a], limit=3)) == 3


# ---- regression: verification must tokenize the answer the same way the retriever tokenized the chunks ----
def _verify_with(stem):
    from types import SimpleNamespace
    from pipeline import Pipeline
    from retrieval import tokenize
    text = ("Moshi is the first real-time full-duplex spoken large language model, with a theoret- ical latency of "
            "160ms, 200ms in practice, and is available at github.com/kyutai-labs/moshi.")
    c = Chunk("2410.00037v1#1", "2410.00037v1", "Moshi", 1, text, tokenize(text, stem_words=stem))
    pipe = Pipeline(SimpleNamespace(setting=SimpleNamespace(stem=stem)), None)
    draft = ("1. Moshi reports a theoretical latency of 160ms [2410.00037v1#1|p1].\n"
             "2. Moshi reports a practical latency of 200ms [2410.00037v1#1|p1].")
    return pipe._verify(draft, [(1.0, c)])


def test_correct_numeric_answer_passes_verification_without_stemming():
    assert _verify_with(False)[0] is True


def test_correct_numeric_answer_passes_verification_with_stemming():
    ok, why, _ = _verify_with(True)       # was refused before the fix: "160ms" became "160m" on one side only
    assert ok, why