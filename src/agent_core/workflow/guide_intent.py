"""Recognize narrow, explicit owner instructions for a single memory edit."""

import re

# Only a direct instruction can authorize a write. The model's own summary,
# the guide itself, files and previous messages cannot supply authorization.
_PREFIX = re.compile(
    r"^(?:请(?:帮我)?|帮我|please\s+)?(?:记住|记下这条约定|remember\b(?: that)?)"
    r"\s*[:：,，]?\s*", re.I,
)
_FUTURE = re.compile(r"^(?:以后|今后|从现在起|from now on\b|always\b)\s*[,，]?\s*", re.I)
_REMOVE = re.compile(
    r"^(?:请(?:帮我)?|帮我|please\s+)?(?:忘掉|忘记|删除约定|forget\b)\s*[:：]?\s*", re.I,
)
_REPLACE = re.compile(
    r"^(?:请(?:帮我)?|帮我|please\s+)?(?:把(?:约定)?|将(?:约定)?|(?:change|replace)\s+)"
    r"(.+?)(?:改成|改为|\s+(?:to|with)\s+)(.+)$", re.I,
)
_UNCERTAIN = re.compile(
    r"[?？\r\n;；]|[。！!]\s*\S|\.\s+\S|这次|本次|仅|临时|只限|今天|刚才|可能|如果|是否|要不要|"
    r"(?:本|这|下|上)个?(?:月|周|星期|季度|账期)|(?:别|勿|不[要必用]?)(?:存|保[存留]|记住|改|写入)|"
    r"取消|算了|吗|呢|示例|假设|转述|原文|这笔|记一笔|这一笔|这回|附件|以下内容|导入|清空|删除全部|"
    r"\b(?:just once|today|if|whether|maybe|example|never mind|cancel|instead of saving|"
    r"(?:this|next|last) (?:time|week|month|quarter|year|transaction)|"
    r"(?:do not|don['’]t|never) (?:remember|save|store|keep|write|update)|"
    r"attachment|clear all|forget all|just this once)\b", re.I,
)


def _phrase(value: str) -> str:
    return value.strip().rstrip(".。!！").strip()


def _single_convention(value: str) -> bool:
    # A second clause can revoke consent or introduce a different topic.
    # Allow the common dependent exclusion on a separately booked expense.
    parts = re.split(r"[,，、;；]|以及|和|与|\b(?:and|but)\b", value, flags=re.I)
    if len(parts) == 1:
        return True
    return len(parts) == 2 and bool(re.fullmatch(
        r"(?:别|不要|不)(?:再)?(?:算进|算入|计入|纳入)(?:日常|月末|每月)?(?:消费)?汇总了?"
        r"|exclude it from (?:the )?(?:monthly )?summary", parts[1].strip(), re.I,
    ))


def _rule_subject(value: str) -> str | None:
    """Return the whole subject of one supported recurring convention."""
    rule = _FUTURE.sub("", _phrase(value))
    if not _single_convention(rule) or _UNCERTAIN.search(rule):
        return None
    main = re.split(r"[,，]|\band\b", rule, flags=re.I)[0].strip()
    match = re.fullmatch(
        r"([\u4e00-\u9fff]{2,20}?)(?:都|要)?(?:单列|单独(?:记账?|记录)|逐笔(?:记账?|记录)|"
        r"(?:(?:月底|月末|按月|每月|按账期)|计入(?:每月的?)?(?:日常)?(?:消费)?)?汇总(?:记账?)?|"
        r"合并(?:记账?|记录)|按(?:月|周|账期)记账?|冲应收|按转账处理|"
        r"记(?:入|到)[A-Za-z][\w:-]*)(?:吧|了)?"
        r"|(?:record|track|book|log|summarize|group|split|classify|include) "
        r"([a-z][a-z -]{1,48}) (?:separately|individually|monthly|weekly|"
        r"by (?:month|statement)|in summaries|as [a-z][\w:-]*)", main, re.I,
    )
    if not match:
        return None
    subject = match[1] or match[2]
    if re.search(
        r"能否|能不能|可否|可以|是否|要不|考虑|打算|建议|想|试试|也许|大概|不如|希望|"
        r"单列|单独|逐笔|汇总|合并|记入|记到|冲应收|转账处理|把|将|再|然后|"
        r"今晚|今早|今晨|昨晚|昨夜|今夜|今午|暂|一次|先|明天|明晚|明早|昨日|昨天|刚刚|最近|短期|本期|当月|那笔|这|那条|"
        r"\b(?:it|this|that|one|once|temporary|temporarily|tomorrow|yesterday|now|"
        r"recent|current|next|last|only|just|except|until|for|tonight|perhaps|consider)\b",
        subject, re.I,
    ):
        return None
    return subject.casefold()


def _target_matches(target: str, original: str, rules: list[str]) -> bool:
    """Short references are allowed only for a unique named topic."""
    topic = re.sub(r"(?:的)?这条(?:规则|约定|记忆)?$", "", _phrase(target))
    topic = re.sub(r"^(?:the )?(.+) (?:rule|preference)$", r"\1", topic, flags=re.I)
    if topic.lower() in {
        "", "全部", "所有", "这条", "它", "all", "everything", "it", "this", "that",
    }:
        return False
    if original not in rules:
        return False
    if topic == _phrase(original):
        return True
    if len(topic) < 2:
        return False
    if _rule_subject(original) != topic.casefold():
        return False
    if topic.isascii():
        name = re.compile(rf"\b{re.escape(topic)}\b", re.I)
        return [r for r in rules if name.search(r)] == [original]
    return [r for r in rules if topic in r] == [original]


def allows_auto_save(query: str, change: dict[str, str], guide: str | None) -> bool:
    """Only approve verbatim owner text. Anything ambiguous stays unsaved."""
    if len(query) > 1100 or _UNCERTAIN.search(query):
        return False
    request = query.strip()
    rules = [s[2:] for s in (guide or "").splitlines() if s.startswith("- ")]
    action = change["action"]
    if action == "clear":
        return False
    if action == "remove":
        return bool(_REMOVE.match(request)) and _target_matches(
            _REMOVE.sub("", request), change["before"], rules,
        )
    after = _phrase(change["after"])
    subject = _rule_subject(after)
    if not subject or _REMOVE.match(request):
        return False
    if action == "replace" and (match := _REPLACE.fullmatch(request)):
        # "Change fuel to 50" could refer to a transaction. Require either
        # the full original statement or an explicit reference to a rule.
        named = re.search(r"这条|规则|约定|记忆|\b(?:rule|preference)\b", request, re.I)
        return (
            (bool(named) or _phrase(match[1]) == _phrase(change["before"]))
            and match[2].strip() == change["after"]
            and _target_matches(match[1], change["before"], rules)
        )

    statement, explicit = _PREFIX.subn("", request)
    body, ongoing = _FUTURE.subn("", statement)
    # Keep punctuation and scope words byte-for-byte, so replaying the
    # same request cannot append a second, slightly reworded convention.
    if not (explicit or ongoing) or not body or change["after"] != statement:
        return False
    if action == "add":
        return True

    # "以后加油都单独记" can update an existing fuel convention when just
    # one bullet names the subject. Otherwise require an explicit replacement.
    return _target_matches(subject, change["before"], rules)
