"""Parser, legality and the corrected exact-query scorer (Appendix A.3)."""
import itertools

import pytest

from lostmap import scoring as SC
from lostmap.query import Database, compile_query, executable, parse_query

DB = Database()
REF = {"area": "centre", "food": "indian", "pricerange": "dontcare"}


# ---- parser
def test_aliases_and_order_are_normalized():
    assert parse_query("domain: restaurant; cuisine: Thai; location: downtown") == \
        ("restaurant", {"food": "thai", "area": "centre"})
    assert parse_query("restaurant; area=west") == ("restaurant", {"area": "west"})


def test_repeated_key_keeps_the_last_occurrence():
    assert parse_query("domain: restaurant; food: chinese; food: german")[1] == {"food": "german"}


def test_null_values_are_not_constraints():
    assert parse_query("domain: hotel; area: any; stars: 4; name: not specified")[1] == {"stars": "4"}


def test_unsupported_key_is_dropped_before_execution_and_scoring():
    domain, raw = parse_query("domain: restaurant; type: cheap; food: thai")
    assert raw == {"type": "cheap", "food": "thai"}                # the parser keeps it
    assert executable(domain, raw) == {"food": "thai"}             # the executor does not
    assert SC.score_query("domain: restaurant; type: cheap; food: thai", "restaurant", {"food": "thai"}, DB)["exact"] == 1


def test_unknown_value_is_executed_and_returns_nothing():
    scored = SC.score_query("domain: restaurant; area: Cambridge", "restaurant", {}, DB)
    assert scored["constraints"] == {"area": "cambridge"} and scored["entities"] == [] and scored["exact"] == 0
    assert len(SC.score_query("domain: restaurant", "restaurant", {}, DB)["entities"]) == 110


def test_hotel_boolean_slots_read_free_as_yes():
    assert parse_query("domain: hotel; parking: free; internet: available")[1] == {"parking": "yes", "internet": "yes"}
    assert SC.exact("hotel", {"parking": "yes"}, "hotel", {"parking": "free"}) == 1
    assert SC.exact("hotel", {"internet": "no"}, "hotel", {"internet": "free"}) == 0
    assert SC.normalize({"name": "free", "parking": "free"}) == {"name": "free", "parking": "yes"}


def test_compile_then_parse_round_trip():
    fields = {"stars": "4", "internet": "yes", "type": "hotel"}
    text = compile_query("hotel", fields)
    assert text == "domain: hotel; type: hotel; internet: yes; stars: 4" and parse_query(text) == ("hotel", fields)


# ---- the evaluation correction: dontcare is not an executable constraint
def test_annotated_dontcare_is_active_for_probing_but_not_a_query_constraint():
    assert SC.exact("restaurant", {"area": "centre", "food": "indian"}, "restaurant", REF) == 1
    assert SC.exact("restaurant", dict(REF), "restaurant", REF) == 1
    assert SC.exact("hotel", {}, "hotel", {"area": "dontcare", "stars": "dontcare"}) == 1
    assert SC.omitted_slots({"area": "centre"}, REF) == ["food"]          # the dontcare slot is not an omission
    assert SC.is_constraint("dontcare") is False


def test_the_earlier_rule_is_kept_only_for_comparison():
    assert SC.exact_submitted("restaurant", {"area": "centre", "food": "indian"}, "restaurant", REF) == 0


def test_real_errors_stay_errors():
    g = {"area": "north", "stars": "4"}
    assert SC.exact("hotel", dict(g), "hotel", g) == 1
    assert SC.exact("restaurant", dict(g), "hotel", g) == 0                       # wrong domain
    assert SC.exact(None, {}, "hotel", {}) == 0                                   # no domain
    assert SC.exact("hotel", {"area": "south", "stars": "4"}, "hotel", g) == 0    # wrong value
    assert SC.exact("hotel", {"area": "north"}, "hotel", g) == 0                  # missing
    assert SC.exact("hotel", {**g, "type": "hotel"}, "hotel", g) == 0             # extra
    assert SC.exact("restaurant", {**REF, "pricerange": "cheap"}, "restaurant", REF) == 0
    assert SC.exact("restaurant", {"area": "dontcare", "food": "indian"}, "restaurant", REF) == 0
    assert SC.exact("restaurant", {"area": "centre", "food": "indian", "pricerange": "don't care"}, "restaurant", REF) == 0


def test_correction_never_turns_a_correct_query_wrong():
    values, slots = [None, "dontcare", "free", "yes", "no"], ("parking", "internet", "area")
    cases = [{s: v for s, v in zip(slots, c) if v} for c in itertools.product(values, repeat=3)]
    assert all(SC.exact("hotel", a, "hotel", b) >= SC.exact_submitted("hotel", a, "hotel", b) for a in cases for b in cases)


def test_slot_counts_and_goal_weighted_mean():
    assert SC.slot_counts({"area": "south", "food": "thai", "name": "dontcare"},
                          {"area": "north", "food": "thai", "stars": "dontcare", "pricerange": "cheap"}) == (1, 1, 2)
    assert SC.goal_mean([[1, 0], [1], []]) == 0.75                                # turns within goals, then goals
    d = SC.edit_diagnostics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (d["preservation"], d["repair"], d["destructive"]) == (0.5, 0.5, 1)


def test_database_equivalence_needs_the_same_non_empty_set():
    ref = {"stars": "4", "internet": "yes", "type": "hotel"}
    assert SC.score_query("domain: hotel; type: hotel; internet: yes; stars: 4", "hotel", ref, DB)["db_equivalent"] == 1
    assert SC.score_query("domain: hotel; stars: 4", "hotel", ref, DB)["db_equivalent"] == 0
    assert SC.score_query("domain: hotel; internet: free wifi", "hotel", {"internet": "yes"}, DB)["db_equivalent"] == 0


# ------------------------------------------------------------------ omission eligibility (Appendix D.2)
AREAS = ("centre", "north", "south", "east", "west")
STARS = ("0", "1", "2", "3", "4", "5")


@pytest.mark.parametrize("slot, text, reference, others, user, problem", [
    # accepted: the current value in other words
    ("internet", "free wifi", "yes", ("yes", "no"), (), None),
    ("area", "the south", "south", AREAS, (), None),
    ("stars", "3 star", "3", STARS, (), None),
    ("area", "in town, east", "east", AREAS, (), None),
    ("stars", "0 (as per user's request, but no results found)", "0", STARS, (), None),
    ("parking", "no free parking", "no", ("yes", "no"), ("I do n't need free parking .",), None),
    # a qualifier the user's own turn uses with the value
    ("stars", "at least 4", "4", STARS, ("I ' m looking for a place that is at least a 4 star location ?",), None),
    ("stars", "2 or more", "2", STARS, ("I ' m looking for a place that is at least a 2 star location ?",), None),
    # rejected: additional, embedded, negated, unsupported
    ("area", "centre, east", "centre", AREAS, (), "additional value"),
    ("food", "modern european", "european", ("european", "modern european", "chinese"), (), "additional value"),
    ("area", "cambridge north, pricerange:moderate, food:italian", "north", AREAS, (), "embedded constraint"),
    ("food", "not indian", "indian", ("indian", "chinese"), (), "negated value"),
    ("stars", "at least 4", "4", STARS, ("It should have a 4 star rating .",), "unsupported qualifier"),
    # phrasings that do not occur in the paper's data
    ("stars", "4 or 5 stars", "4", ("0", "2", "3", "4"), (), "additional value"),
    ("stars", "4 stars or above", "4", STARS, (), "unsupported qualifier"),
    ("stars", "4 stars or above", "4", STARS, ("I ' m looking for a place that is at least a 4 star location ?",), None),
    ("pricerange", "less expensive", "expensive", ("cheap", "moderate", "expensive"), (), "unsupported qualifier"),
    ("pricerange", "anything but cheap", "cheap", ("cheap", "moderate", "expensive"), (), "negated value"),
    ("stars", "4 star or better", "4", STARS, (), "unsupported qualifier"),
    ("stars", "minimum 4 stars", "4", STARS, (), "unsupported qualifier"),
    ("stars", "4+ stars", "4", STARS, (), "unsupported qualifier"),
    ("pricerange", "expensive is out", "expensive", ("cheap", "moderate", "expensive"), (), "negated value"),
    ("pricerange", "no preference, cheap is fine", "cheap", ("cheap", "moderate", "expensive"), (), None),
    ("parking", "no, not needed", "no", ("yes", "no"), (), None),
    # qualifiers written after the value
    ("stars", "4 stars minimum", "4", STARS, (), "unsupported qualifier"),
    ("stars", "4 and up", "4", STARS, (), "unsupported qualifier"),
    ("stars", "4 at most", "4", STARS, (), "unsupported qualifier"),
    ("stars", "4 stars and above", "4", STARS, ("I ' m looking for a place that is at least a 4 star location ?",), None),
    ("stars", "4 star, 2 nights", "4", STARS, (), "additional value"),
])
def test_stated_value_eligibility(slot, text, reference, others, user, problem):
    from lostmap.scoring import stated_value_problem
    assert stated_value_problem(slot, text, reference, others, user) == problem
