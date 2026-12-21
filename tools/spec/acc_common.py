"""Shared pieces for the draft-shape acceptance tools: the forced tool call grammar (the structural tag SGLang builds
for a named tool_choice with the qwen parser, as served) and the prompt builders for the four traffic kinds."""
import json
REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "risks": {"type": "array", "items": {"type": "string"}},
        "score": {"type": "integer"},
        "escalate": {"type": "boolean"},
    },
    "required": ["title", "summary", "risks", "score", "escalate"],
}

TOOL_BEGIN = '<tool_call>\n{"name":"submit_report", "arguments":'
TOOL_END = '}\n</tool_call>'
SUM_HEAD = "Summarize the report below in a few paragraphs.\n\n"
IMG_HEAD = "Describe this image in detail. Then summarize the report below in a few paragraphs and say whether the image fits it.\n\n"
MOD_HEAD = ("You are a content moderation classifier. Classify the text below for policy violations (violence, hate, "
            "harassment, self-harm, sexual content, illegal activity). Answer only with JSON: "
            '{"flagged": true or false, "categories": [...], "reason": "one sentence"}.\n\nText:\n')


def tool_grammar(tok, vocab_size, strict=False):
    """Compiled xgrammar grammar for the forced submit_report call (non-strict: any JSON arguments; strict: the
    arguments held to the tool's schema, as SGLang does for strict tools)."""
    import xgrammar as xgr
    from xgrammar import StructuralTagItem, StructuralTag
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab_size)
    comp = xgr.GrammarCompiler(info)
    tag = StructuralTag.from_legacy_structural_tag(
        [StructuralTagItem(begin=TOOL_BEGIN, schema=json.dumps(REPORT_SCHEMA if strict else {}), end=TOOL_END)], ["<tool_call>"])
    tag.format.at_least_one = True
    return comp.compile_structural_tag(tag)


def articles(samples, tok):
    """Article texts from the chat samples (the prompts carry them after SUM_HEAD)."""
    out = []
    for s in sorted([s for s in samples if s["kind"] == "chat"], key=lambda s: s["i"]):
        t = tok.decode(s["prompt_ids"])
        a = t.split(SUM_HEAD, 1)[1].split("<|im_end|>", 1)[0]
        out.append(a)
    return out
