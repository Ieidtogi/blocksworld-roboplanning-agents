from blocksworld.actions import Action
from blocksworld.parser import parse_plan

SUSSMAN = [Action("pickup", "C"), Action("place", "C", "table"),
           Action("pickup", "B"), Action("place", "B", "C"),
           Action("pickup", "A"), Action("place", "A", "B")]
CLEAN = """PLAN
pickup(C)
place(C, table)
pickup(B)
place(B, C)
pickup(A)
place(A, B)
END"""


def test_clean_block():
    assert parse_plan(CLEAN) == (SUSSMAN, None)


def test_numbering_bullets_spaces_and_case():
    messy = """plan
1. PICKUP( c )
2) place(c,TABLE)
- Pickup(B)
* place( B , c )
5: pickup(a)

   6.   place(A,   b)
End"""
    assert parse_plan(messy) == (SUSSMAN, None)


def test_extra_text_and_markdown_around_the_block():
    answer = "First move C off A, then build the tower.\n\n**PLAN**\n```\n" + \
             CLEAN.split("\n", 1)[1].rsplit("\n", 1)[0] + "\n```\n**END**\n\nThat is 6 steps."
    assert parse_plan(answer) == (SUSSMAN, None)


def test_last_block_wins():
    draft = "PLAN\npickup(A)\nEND\nWait, A is not clear. Corrected:\n"
    assert parse_plan(draft + CLEAN) == (SUSSMAN, None)


def test_missing_plan_or_end():
    assert parse_plan("pickup(C)\nplace(C, table)") == (None, "no PLAN line")
    assert parse_plan("PLAN\npickup(C)\nplace(C, table)") == (None, "no END line after PLAN")


def test_empty_answer_and_empty_block():
    assert parse_plan("") == (None, "no PLAN line")
    assert parse_plan("PLAN\nEND") == ([], None)


def test_bad_lines():
    actions, error = parse_plan("PLAN\nmove(A, B)\nEND")
    assert actions is None and error.startswith("unparseable line")
    actions, error = parse_plan("PLAN\npickup(A, B)\nEND")
    assert actions is None and error.startswith("wrong number of arguments")
    actions, error = parse_plan("PLAN\nplace(A)\nEND")
    assert actions is None and error.startswith("wrong number of arguments")
