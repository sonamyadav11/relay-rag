from retrieval import RetrievalSetting, Retriever, make_chunks
from sections import heading_of, split_sections

BODY = "word " * 60
PAPER = {"paper_id": "p1v1", "title": "Attention Is All You Need", "pages": [
    "Front title line\nAbstract\n" + BODY + "\n1 Introduction\n" + BODY,
    "3.2 Scaled Dot-Product Attention\nWe compute the dot products of the query with all keys. " + BODY +
    "\nReferences\n" + BODY]}


def test_heading_detection():
    assert heading_of("3.2 Scaled Dot-Product Attention") == "3.2 Scaled Dot-Product Attention"
    assert heading_of("5 Experiments") == "5 Experiments"
    assert heading_of("Introduction") == "Introduction"
    assert heading_of("The model has 8 heads and uses them in parallel across the sequence.") is None
    assert heading_of("Table 1: Maximum path lengths") is None
    assert heading_of("2 3 4 5 6") is None
    assert heading_of("3.2 This is a sentence that ends with a period.") is None


def test_sections_keep_pages_and_order():
    secs = split_sections(PAPER)
    # the 3-word front matter is too short to stand alone, so it joins the Abstract
    assert [s["label"] for s in secs] == ["Abstract", "1 Introduction", "3.2 Scaled Dot-Product Attention", "References"]
    assert secs[2]["pages"][0] == 2 and secs[0]["pages"][0] == 1


def test_background_noise_is_not_a_heading_and_labels_are_repaired():
    assert heading_of("Background noise") is None
    assert heading_of("Acknowledgments and Disclosure of Funding") == "Acknowledgments and Disclosure of Funding"
    assert heading_of("3.2 The Helium T ext Language Model") == "3.2 The Helium Text Language Model"
    assert heading_of("3.3.2 Learning tokens with a split R VQ") == "3.3.2 Learning tokens with a split RVQ"
    assert heading_of("3.1 A Model of Attention") == "3.1 A Model of Attention"      # a real "A" is left alone


def test_bare_parent_heading_joins_its_first_subsection():
    paper = {"paper_id": "p", "title": "T", "pages": ["3 Model\n3.1 Overview\n" + BODY + "\n3.2 Details\n" + BODY]}
    labels = [s["label"] for s in split_sections(paper)]
    assert labels == ["3 Model > 3.1 Overview", "3.2 Details"]


def test_default_chunking_is_unchanged():
    ch = make_chunks([PAPER], RetrievalSetting(50, 10, 5))
    assert all(c.header == "" and c.section == "" and c.search_tokens == [] for c in ch)


def test_section_chunks_never_cross_a_heading():
    ch = make_chunks([PAPER], RetrievalSetting(50, 10, 5, sections=True))
    assert any(c.section == "3.2 Scaled Dot-Product Attention" for c in ch)
    for c in ch:
        assert "Introduction" not in c.text.replace("1 Introduction", "") or c.section == "1 Introduction"
        if c.section != "References":
            assert "References" not in c.text.split()[1:]
    intro = [c for c in ch if c.section == "1 Introduction"]
    assert intro and all("Scaled" not in c.text for c in intro)


def test_header_helps_search_but_not_the_verification_tokens():
    plain = Retriever([PAPER], RetrievalSetting(50, 10, 5, sections=True))
    hdr = Retriever([PAPER], RetrievalSetting(50, 10, 5, sections=True, header=True))
    # the question names the paper and the section, words that are only in the header
    hits, _ = hdr.search("attention need scaled dot-product", 1)
    assert hits and hits[0][1].section == "3.2 Scaled Dot-Product Attention"
    c = hdr.chunks[0]
    assert c.header.startswith("Attention Is All You Need") and set(c.search_tokens) > set(c.tokens)
    # what verification and the refuse gate read is the same with or without the header
    assert [x.tokens for x in plain.chunks] == [x.tokens for x in hdr.chunks]


def test_setting_names_stay_backward_compatible():
    assert RetrievalSetting(180, 30, 5, False, False).name == "c180_k5_nr"
    assert RetrievalSetting(180, 30, 5, False, False, True, True).name == "c180_k5_nr_sec_hdr"


# ---- paper-aware boost and the junk filter ----
from retrieval import is_junk

TWO = [
    {"paper_id": "2410.00037v1", "title": "Moshi", "pages": ["compression of the model weights lowers the quality of speech output over time " * 30]},
    {"paper_id": "2507.07955v2", "title": "H-Net", "pages": ["chunking raises the compression rate of sequences " * 30]},
]


def test_named_paper_wins_over_a_stronger_topic_match():
    plain = Retriever(TWO, RetrievalSetting(30, 5, 3))
    boosted = Retriever(TWO, RetrievalSetting(30, 5, 3, paper_boost=0.5))
    q = "How does Moshi use compression?"
    assert plain.search(q)[0][0][1].paper_id == "2507.07955v2"            # the topic word pulls toward the other paper
    # (a boost of 1.5 only flips CLOSE scores; it cannot overcome a large lead, by design)
    assert boosted.search(q)[0][0][1].paper_id == "2410.00037v1"          # naming the paper wins
    assert boosted._named_papers("How does the RQ-Transformer work?") == set()     # whole words only


def test_boost_does_nothing_when_no_paper_is_named():
    q = "What is compression?"
    a = Retriever(TWO, RetrievalSetting(30, 5, 3)).search(q)[0]
    b = Retriever(TWO, RetrievalSetting(30, 5, 3, paper_boost=0.5)).search(q)[0]
    assert [c.chunk_id for _, c in a] == [c.chunk_id for _, c in b]


def test_junk_filter_drops_number_chunks_only():
    assert is_junk("2 3 4 5 6 7 8 9 10 0.5 1.2 text".split()) and not is_junk("the model uses 8 heads".split())
    paper = [{"paper_id": "p", "title": "T", "pages": ["real words about attention " * 20 + "\n" + "1 2 3 4 5 6 7 8 9 " * 20]}]
    n_all = len(make_chunks(paper, RetrievalSetting(30, 5, 3)))
    n_clean = len(make_chunks(paper, RetrievalSetting(30, 5, 3, drop_junk=True)))
    assert n_clean < n_all and n_clean > 0


def test_names_stay_compatible_with_new_flags():
    assert RetrievalSetting(180, 30, 5).name == "c180_k5_nr"
    assert RetrievalSetting(180, 30, 5, paper_boost=0.5, drop_junk=True).name == "c180_k5_nr_pb_dj"