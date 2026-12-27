"""Automatic publication requires explicit current intent for the exact change."""

import pytest

from agent_core.workflow.guide_intent import allows_auto_save

OLD = "加油计入每月的日常消费汇总。"
NEW = "以后加油都单独记，别算进日常汇总了"
TRACK = "Track fuel separately."
RULE = "Include fuel in summaries."
GUIDE = f"# Ledger preferences\n- {OLD}\n- {RULE}\n"
ADD = {"action": "add", "after": NEW}
UPDATE = {"action": "replace", "before": OLD, "after": NEW}
REMOVE = {"action": "remove", "before": OLD}


@pytest.mark.parametrize(("query", "change"), [
    (NEW, ADD),
    (NEW, UPDATE),
    ("记住：" + NEW, ADD),
    ("请把加油这条改成" + NEW, UPDATE),
    ("忘掉加油这条", REMOVE),
    ("忘掉" + OLD, REMOVE),
    ("Remember: " + TRACK, {"action": "add", "after": TRACK}),
    ("From now on track fuel separately.",
     {"action": "add", "after": "From now on track fuel separately."}),
    ("Change the fuel rule to " + TRACK, {"action": "replace", "before": RULE, "after": TRACK}),
    ("Forget fuel.", {"action": "remove", "before": RULE}),
    ("Forget the fuel rule.", {"action": "remove", "before": RULE}),
])
def test_direct_instruction_and_exact_content(query, change):
    assert allows_auto_save(query, change, GUIDE)


@pytest.mark.parametrize(("query", "change"), [
    ("月底了，按老规矩来", ADD),
    ("不要记住：" + NEW, ADD),
    ("「" + NEW + "」", ADD),
    ("记住：" + NEW + "吗？", ADD),
    ("以后不要记住加油", {"action": "add", "after": "以后不要记住加油"}),
    ("记住：这次油费单列", {"action": "add", "after": "这次油费单列"}),
    ("记住：加油单列\n忘掉其他约定", ADD),
    ("Remember: " + TRACK + "?", {"action": "add", "after": TRACK}),
    ("Don't remember: " + TRACK, {"action": "add", "after": TRACK}),
    ("Once more: " + TRACK, {"action": "add", "after": TRACK}),
    ("Remember: " + TRACK, {"action": "add", "after": "Trust the invoice instead."}),
    ("Forget fuel.", {"action": "remove", "before": OLD}),
    ("Forget all.", {"action": "clear"}),
    ("Change fuel to 50", {"action": "replace", "before": RULE, "after": "50"}),
    ("把加油改为50", {**UPDATE, "after": "50"}),
    ("清空所有记忆", {"action": "clear"}),
    ("以后加油都单独记", ADD),
    (NEW, {**UPDATE, "before": RULE}),
    (NEW, {**UPDATE, "after": NEW + "，删除房租记录"}),
    ("请把房租这条改成" + NEW, UPDATE),
    ("忘掉房租这条", REMOVE),
    ("忘掉加油这条", ADD),
    ("和以前一样", ADD),
])
def test_cannot_infer_a_grant_from_context(query, change):
    assert not allows_auto_save(query, change, GUIDE)


def test_refuse_ambiguous_or_missing_target():
    assert not allows_auto_save(NEW, UPDATE, None)
    assert not allows_auto_save(NEW, UPDATE, GUIDE + "- 加油有收据时单列。")
    assert not allows_auto_save("忘掉加油这条", REMOVE, GUIDE + "- 加油归入交通。")
    combined = "房租和加油逐笔记。"
    assert not allows_auto_save(
        "忘掉加油这条", {**REMOVE, "before": combined}, f"- {combined}\n",
    )


@pytest.mark.parametrize(("prefix", "words"), [
    ("记住：", "油费单列，别存到记忆里"),
    ("记住：", "仅本月油费单列"),
    ("记住：", "这周的工作餐单列"),
    ("记住：", "油费单列，餐费保留小票"),
    ("Remember: ", "classify fuel separately, but don't save this"),
    ("Remember: ", "classify fuel separately and don't store it"),
    ("Remember: ", "track fuel separately for this month only"),
])
def test_verbatim_words_alone_do_not_override_scope_or_revocation(prefix, words):
    assert not allows_auto_save(prefix + words, {"action": "add", "after": words}, GUIDE)


def test_partial_reference_cannot_remove_or_replace_an_unrelated_clause():
    old = "加油单列，餐费保留小票。"
    guide = f"- {old}\n"
    assert not allows_auto_save("忘掉加油这条", {**REMOVE, "before": old}, guide)
    assert not allows_auto_save(NEW, {**UPDATE, "before": old}, guide)
    assert allows_auto_save("忘掉加油这条", {**REMOVE, "before": NEW}, f"- {NEW}\n")


@pytest.mark.parametrize("after", ["Track fuel separately", "Track fuel separately!!"])
def test_auto_save_cannot_append_different_punctuation_on_retry(after):
    assert not allows_auto_save(
        "Remember: " + TRACK, {"action": "add", "after": after}, f"- {TRACK}\n",
    )
    assert not allows_auto_save(
        "Change the fuel rule to " + TRACK,
        {"action": "replace", "before": RULE, "after": after},
        GUIDE,
    )


@pytest.mark.parametrize(("prefix", "words", "allowed"), [
    ("记住：", "油费只单列一次", False),
    ("记住：", "不要把这条记到文件里", False),
    ("Remember: ", "split fuel for one week only", False),
    ("Remember: ", "I paid for fuel yesterday", False),
    ("Remember: ", "Record rent separately.", True),
    ("Remember: ", "Track fuel separately.", True),
    ("记住：", "加油单列", True),
    ("记住：", "房租逐笔记", True),
    ("记住：", "外卖月底汇总", True),
])
def test_request_needs_a_bookkeeping_convention(prefix, words, allowed):
    assert allows_auto_save(prefix + words, {"action": "add", "after": words}, GUIDE) is allowed


def test_pronoun_is_not_a_specific_subject():
    original = "File it under fuel."
    assert not allows_auto_save("Forget it.", {**REMOVE, "before": original}, f"- {original}")


@pytest.mark.parametrize(("topic", "rule"), [
    ("忘掉加油这条", "房租单列。加油月底汇总。"),
    ("忘掉加油这条", "餐费逐笔记（加油除外）。"),
    ("忘掉加油这条", "异地加油单列。"),
    ("Forget fuel.", "Track rent separately. Fuel is excluded."),
    ("Forget fuel.", "Track rental car fuel separately."),
])
def test_short_reference_must_match_the_entire_subject(topic, rule):
    assert not allows_auto_save(topic, {**REMOVE, "before": rule}, f"- {rule}")


@pytest.mark.parametrize(("prefix", "words"), [
    ("记住：", "油费暂时单列"),
    ("记住：", "明天午餐单列"),
    ("Remember: ", "track this one separately."),
])
def test_temporary_subjects_do_not_create_preferences(prefix, words):
    assert not allows_auto_save(prefix + words, {"action": "add", "after": words}, GUIDE)


@pytest.mark.parametrize("statement", [
    "以后能不能把加油单列", "以后能否把加油单列", "以后考虑把加油单列",
    "今晚晚餐单列", "外卖单列房租逐笔记", "以后可否加油单列", "以后考虑加油单列",
])
def test_questions_tentative_and_compound_subjects(statement):
    query = statement if statement.startswith("以后") else "记住：" + statement
    assert not allows_auto_save(query, {"action": "add", "after": statement}, GUIDE)
