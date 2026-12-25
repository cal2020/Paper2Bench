"""From a model's reply to a problem tree and one public question per branch.

The model is a scripted reply; nothing here says how well a real model reads a paper.
"""
import pytest

from paper2bench import tree_parser
from paper2bench.llm import ChatResponse
from paper2bench.tree_parser import detect_rq_quality, extract_json_from_response, extract_rqs_from_tree, polish_research_question

LEAF = {"type": "leaf", "task": "Train", "dataset": ["QM9"], "conclusion": "12% better"}
SPOILER = "RQ1: Do larger models score 12% lower?"
NEUTRAL = "RQ1: How does the score change with model size?"


@pytest.fixture
def model(monkeypatch):
    """Answer each call with the next scripted reply; the last one repeats."""
    def script(*replies):
        left, prompts = list(replies), []

        def chat(**kwargs):
            prompts.append(kwargs["messages"][1]["content"])
            return ChatResponse(left.pop(0) if len(left) > 1 else left[0])
        monkeypatch.setattr(tree_parser, "chat", chat)
        return prompts
    return script


def tree(*children):
    return {"paper": {"title": "Fixture"}, "problem_tree": {"node": "Root", "type": "root", "children": list(children)}}


# -- a question that gives away the result --------------------------------------------

@pytest.mark.parametrize("verdict", [
    '{"valid": "false", "issues": ["reveals the finding"]}', '{"valid": false, "issues": "reveals the finding"}',
    '{"issues": ["reveals the finding"]}', 'My verdict:\n\n```json\n{"valid": false, "issues": ["reveals the finding"]}\n```\nDone.',
    'My verdict: {"valid": false, "issues": ["reveals the finding"]}'])
def test_a_rejected_question_is_rewritten_however_the_verdict_is_written(model, verdict):
    prompts = model(verdict, NEUTRAL, '{"valid": true, "issues": []}')
    [task] = extract_rqs_from_tree(tree({"node": SPOILER, "type": "research_question", "children": [LEAF]}))
    assert task["rq_text"] == NEUTRAL
    assert task["subtree"]["problem_tree"]["children"][0]["node"] == NEUTRAL
    assert "- reveals the finding" in prompts[1]


@pytest.mark.parametrize("reply", [
    NEUTRAL + "\n\nNote: I removed the finding that larger models score 12% lower.",
    NEUTRAL + " (Note: larger models score 12% lower.)", NEUTRAL + " I removed the finding that larger models score 12% lower.",
    "Here is the rewritten question:\n\n" + NEUTRAL, "Sure! Here is the question:\n" + NEUTRAL + "\nNote: larger models score 12% lower.",
    "<think>\nDo larger models score 12% lower? Yes.\n</think>\n\n" + NEUTRAL,
    "Rewritten question: " + NEUTRAL, "```\n" + NEUTRAL + "\n```", '"' + NEUTRAL + '"', "**" + NEUTRAL + "**",
    NEUTRAL.replace(" change", "\nchange")])
def test_only_the_question_is_taken_from_a_rewrite(model, reply):
    model(reply)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == NEUTRAL


@pytest.mark.parametrize("reply", ["", "I cannot help with that.", "Larger models score 12% lower.", "x" * 700 + "?"])
def test_a_reply_that_is_no_question_leaves_the_original(model, reply):
    model(reply)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == SPOILER


def test_a_second_sentence_of_the_question_is_kept(model):
    question = NEUTRAL + " Consider models from 1B to 70B parameters."
    model(question)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == question


@pytest.mark.parametrize("question", [
    "Improved sampling: does it raise recall?", "The revised rules for bidding: do they raise revenue?",
    "Polished steel under load: when does it crack?", "Hereditary traits: how often do they skip a generation?"])
def test_the_subject_before_a_colon_is_kept(model, question):
    model(question)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == question


@pytest.mark.parametrize("preamble", ["Improved version: ", "The revised research question: ", "Polished RQ1: ", "Rewritten: ", "Certainly! Here's a neutral version: ",
                                      "Here you go: ", "Sure, the rewritten question is: "])
def test_the_words_a_model_puts_before_a_question_are_dropped(model, preamble):
    model(preamble + NEUTRAL)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == NEUTRAL


def test_quotation_marks_that_belong_to_the_question_are_kept(model):
    question = '"Sycophancy" means agreeing with the user: how often does it happen across tasks?'
    model(question)
    assert polish_research_question({"node": SPOILER, "children": [LEAF]}) == question


# -- trees that are not quite the shape that was asked for ----------------------------

@pytest.mark.parametrize("polish", [True, False])
@pytest.mark.parametrize("child, question", [
    ("RQ1: Does it scale?", "RQ1: Does it scale?"), ({"node": None, "description": "Whether it scales"}, "Whether it scales"),
    ({"node": "  ", "description": "Whether it scales", "children": [LEAF]}, "Whether it scales"), ({"node": None, "children": [LEAF]}, "RQ1"),
    ({"node": 3, "description": None}, "3")])
def test_every_branch_gets_a_question_as_text(model, polish, child, question):
    model('{"valid": true, "issues": []}')
    [task] = extract_rqs_from_tree(tree(child), polish=polish)
    assert task["rq_text"] == question
    assert task["subtree"]["problem_tree"]["children"][0]["node"] == question


@pytest.mark.parametrize("broken", [{}, {"problem_tree": None}, {"problem_tree": {"children": None}}, {"problem_tree": []}, [1], None])
def test_a_tree_without_branches_has_no_questions(broken):
    assert extract_rqs_from_tree(broken, polish=False) == []


def test_empty_branches_are_skipped_and_numbers_do_not_shift():
    tasks = extract_rqs_from_tree(tree(None, {"node": "RQ2: Why?"}), polish=False)
    assert [(task["index"], task["rq_text"]) for task in tasks] == [(1, "RQ2: Why?")]


# -- replies ----------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    '{"problem_tree": {"node": "a"}}', 'The set {a, b} is used.\n\n{"problem_tree": {"node": "a"}}\n\nI hope {this} helps.',
    '```json\n{"example": 1}\n```\nNow the tree:\n```json\n{"problem_tree": {"node": "a"}}\n```',
    '```JSON\r\n{"problem_tree": {"node": "a"}}\r\n```'])
def test_the_tree_is_found_among_other_words(reply):
    assert extract_json_from_response(reply) == {"problem_tree": {"node": "a"}}


def test_formulas_with_single_backslashes_keep_their_letters():
    reply = r'{"problem_tree": {"node": "Is $\mathcal{O}(\beta n)$ reached for $\theta$, $\nu$ and \"$\rho$\"?\nYes"}}'
    assert extract_json_from_response(reply)["problem_tree"]["node"] == 'Is $\\mathcal{O}(\\beta n)$ reached for $\\theta$, $\\nu$ and "$\\rho$"?\nYes'


@pytest.mark.parametrize("written, meant", [
    (r"Solve for\nu = f(x)", "Solve for\nu = f(x)"), (r"a\tan example\neg, this", "a\tan example\neg, this"), (r"3\times3 and \\theta", "3\\times3 and \\theta"),
    (r"C:\\new \u00e9 \/ \"x\"", 'C:\\new \u00e9 / "x"'), (r"\nabla f \tilde{x}", "\\nabla f \\tilde{x}")])
def test_real_escapes_in_a_reply_keep_their_meaning(written, meant):
    assert extract_json_from_response('{"problem_tree": {"node": "' + written + '"}}')["problem_tree"]["node"] == meant


@pytest.mark.parametrize("reply", ["", "I cannot read this paper.", '{"problem_tree": {"node": "a"', "[1, 2]", "```json\n[1, 2]\n```", "null"])
def test_a_reply_without_a_whole_tree_is_refused(reply):
    with pytest.raises(ValueError):
        extract_json_from_response(reply)


def test_a_question_the_reviewer_still_rejects_is_reported(model, capsys):
    model('{"valid": false, "issues": ["reveals the finding"]}')
    [task] = extract_rqs_from_tree(tree({"node": SPOILER, "children": [LEAF]}), max_polish_iters=0)
    assert task["open_issues"] == ["reveals the finding"]
    assert "reveals the finding" in capsys.readouterr().out


@pytest.mark.parametrize("kind", [{}, {"type": "Leaf"}, {"type": "experiment"}])
def test_experiments_count_as_context_however_they_are_typed(model, kind):
    leaf = {key: value for key, value in LEAF.items() if key != "type"} | kind
    prompts = model(NEUTRAL)
    assert polish_research_question({"node": SPOILER, "children": [leaf]}) == NEUTRAL
    assert "Train" in prompts[0] and "12% better" not in prompts[0]


@pytest.mark.parametrize("reply", ["I think it is fine.", "{}", "[true]"])
def test_a_question_nobody_reviewed_is_not_reported_as_clean(model, capsys, reply):
    model(reply)
    [task] = extract_rqs_from_tree(tree({"node": SPOILER, "children": [LEAF]}))
    assert task["rq_text"] == SPOILER and task["open_issues"] == ["it was not reviewed"]
    assert "not reviewed" in capsys.readouterr().out
    assert detect_rq_quality(SPOILER)["valid"] is True  # Documented: callers go on.


def test_a_question_rejected_without_a_reason_is_still_reported(model, capsys):
    model('{"valid": false, "issues": []}')
    [task] = extract_rqs_from_tree(tree(SPOILER))  # No experiments below it, so it cannot be rewritten.
    assert task["rq_text"] == SPOILER and task["open_issues"] == ["it was rejected without a reason"]
    assert "rejected" in capsys.readouterr().out
