import pytest as _pytest

from shiori import safety as _safety


@_pytest.mark.parametrize(
    "text",
    [
        "lolicon art",
        "two lolis",
        "schoolgirls",
        "teenagers",
        "toddlers",
        "underaged",
        "a high schooler",
        "kindergartener",
        "mesugaki",
        "age regression",
        "she is 16",
        "I just turned 17",
        "aged twelve",
        "a 16-year-old",
        "she's fifteen",
        "you're 16",
    ],
)
def test_minor_floor_catches_plurals_suffixes_and_bare_ages(text):
    assert _safety.prose_blocked(text) and _safety.description_blocked(text) and _safety.request_blocked(text)
    assert _safety.filter_tags([text]) == []


@_pytest.mark.parametrize(
    "text",
    [
        "babydoll lingerie",
        "eighteen candles",
        "for you baby",
        "his master's student",
        "she is 5 minutes away",
        "she is 2 hours late",
        "i'm 10/10 on that",
        "she is 24",
        "childhood home",
        "it's 2 am",
        "he is 6 feet tall",
        "you are 5'9",
    ],
)
def test_adult_prose_and_requests_still_pass(text):
    assert not _safety.prose_blocked(text) and not _safety.request_blocked(text)


def test_pet_names_pass_requests_but_tags_are_still_filtered():
    assert not _safety.request_blocked("mirror selfie in my hoodie for you, baby")
    assert _safety.filter_tags(["baby", "student", "mirror selfie"]) == ["mirror selfie"]
