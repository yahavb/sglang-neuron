"""build_prompts.py <raw dir> <out jsonl> [n_tool n_chat n_held]: the self-distillation prompt set for the EAGLE-3 head.

Sources (public, never the bench's FILLER report): CNN/DailyMail validation articles, glaive-function-calling-v2 tool
definitions + user queries, UltraChat test_sft first user turns.
- tool (forced: tool_choice names the function): 60% an article (200-1100 tokens of it) with one of ~20 document tools
  whose arguments are mostly free-form text (offered alone or beside 1-2 others), 40% a glaive tool + query.
- chat: 60% an article with one of ~16 instructions, 40% an UltraChat question.
- 75% greedy, 25% sampled (temperature 0.7, top_p 0.95). Each row: id, kind, split (train | held), body fields.
Held-out rows (n_held of each kind) come from articles / queries that no training row uses."""
import json
import random
import sys

import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
N_TOOL, N_CHAT, N_HELD = (int(x) for x in (sys.argv[3:6] if len(sys.argv) > 5 else (2000, 2000, 150)))
rng = random.Random(1234)

S, A, I, N, B = ({"type": "string"}, lambda it: {"type": "array", "items": it}, {"type": "integer"},
                 {"type": "number"}, {"type": "boolean"})


def obj(props, req=None):
    return {"type": "object", "properties": props, "required": req if req is not None else list(props)}


def enum(*v):
    return {"type": "string", "enum": list(v)}


def tool(name, desc, params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


DOC_TOOLS = [
    (tool("submit_report", "Submit the structured review of the report.",
          obj({"title": S, "summary": S, "risks": A(S), "score": I, "escalate": B})),
     ["Call submit_report. Write a detailed summary of several paragraphs, list the main risks, score it from 1 to 10 "
      "and say whether it needs escalation.", "Review this with submit_report: a title, a thorough summary, every "
      "risk you see, a 1-10 score, and an escalation flag."]),
    (tool("create_incident_ticket", "Open an incident ticket for the operations team.",
          obj({"title": S, "description": S, "severity": enum("low", "medium", "high", "critical"),
               "affected_parties": A(S), "recommended_actions": A(S)})),
     ["Open an incident ticket about the events described, with a full description and recommended actions.",
      "Use create_incident_ticket to log this story as an incident; describe it in detail."]),
    (tool("extract_entities", "Store the named entities found in a document.",
          obj({"people": A(obj({"name": S, "role": S})), "organizations": A(S), "locations": A(S), "dates": A(S),
               "notes": S})),
     ["Extract every person (with their role), organization, place and date mentioned.",
      "Pull out the entities in this article with extract_entities and add a short note on how they relate."]),
    (tool("classify_article", "Record the classification of a news article.",
          obj({"category": enum("politics", "business", "sports", "crime", "health", "science", "entertainment",
                                "world", "technology", "other"), "subtopics": A(S),
               "sentiment": enum("positive", "neutral", "negative", "mixed"), "confidence": N, "rationale": S})),
     ["Classify this article and explain your reasoning in a paragraph.", "Call classify_article for the text "
      "below. Give a careful rationale."]),
    (tool("draft_email", "Draft an email for the user to review before sending.",
          obj({"to": S, "subject": S, "body": S})),
     ["Draft an email to my team summarizing this story and what it means for us.", "Write an email to a colleague "
      "named Dana explaining the article below in plain words."]),
    (tool("save_summary", "Save a summary of a document to the knowledge base.",
          obj({"headline": S, "tl_dr": S, "bullet_points": A(S), "full_summary": S})),
     ["Save a summary of this article: headline, one-line tl;dr, key bullet points, and a longer summary.",
      "Summarize the document below into the knowledge base with save_summary."]),
    (tool("record_timeline", "Record the timeline of events in a story.",
          obj({"events": A(obj({"when": S, "what": S})), "overview": S})),
     ["Build the timeline of events in this story, in order, with an overview.",
      "List what happened and when, using record_timeline."]),
    (tool("generate_quiz", "Create a reading comprehension quiz.",
          obj({"title": S, "questions": A(obj({"question": S, "options": A(S), "answer": S, "explanation": S}))})),
     ["Write a five question multiple choice quiz on this article.", "Make a short quiz about the text below with "
      "explanations for each answer."]),
    (tool("log_fact_check", "Log fact-check results for claims in a text.",
          obj({"claims": A(obj({"claim": S, "verdict": enum("supported", "unsupported", "unclear"),
                                "explanation": S})), "overall_assessment": S})),
     ["Fact-check the main claims in this article against what the article itself supports.",
      "Use log_fact_check on the key claims below and explain each verdict."]),
    (tool("create_social_posts", "Prepare social media posts about an article.",
          obj({"short_post": S, "long_post": S, "hashtags": A(S)})),
     ["Write a short and a long social media post about this story, with hashtags.",
      "Prepare posts for our social channels about the article below."]),
    (tool("translate_summary", "Store a summary translated into another language.",
          obj({"language": S, "summary_english": S, "summary_translated": S})),
     ["Summarize this in English, then translate the summary into Spanish.", "Give a summary in English and in "
      "French with translate_summary.", "Summarize the article and translate the summary into German."]),
    (tool("update_crm_record", "Update a customer account record with notes.",
          obj({"account_name": S, "contact_person": S, "notes": S, "next_steps": A(S),
               "stage": enum("lead", "qualified", "proposal", "negotiation", "closed")})),
     ["Treat the main organization in this story as a sales account and update its CRM record with detailed notes.",
      "Update the CRM record for the company most relevant to this article."]),
    (tool("compliance_review", "File a compliance and policy review of a document.",
          obj({"issues": A(obj({"area": S, "description": S, "severity": enum("low", "medium", "high")})),
               "overall_risk": enum("low", "medium", "high"), "recommendation": S})),
     ["Review this document for legal, reputational and policy concerns.", "Run a compliance_review of the text "
      "below and recommend what to do."]),
    (tool("extract_key_quotes", "Store the key quotes from an article.",
          obj({"quotes": A(obj({"speaker": S, "quote": S, "context": S})), "summary": S})),
     ["Pull out the most important quotes, who said them and the context.",
      "Extract the key quotes in this story with extract_key_quotes."]),
    (tool("build_briefing", "Write a briefing note for decision makers.",
          obj({"audience": S, "background": S, "key_points": A(S), "implications": S, "open_questions": A(S)})),
     ["Write a briefing for an executive who has two minutes to read it.", "Prepare a briefing note on this story "
      "for a policy team."]),
    (tool("rate_content", "Rate the quality of a piece of writing.",
          obj({"clarity": I, "accuracy": I, "balance": enum("balanced", "leans one way", "one-sided"),
               "strengths": A(S), "weaknesses": A(S), "comments": S})),
     ["Rate this article's clarity and accuracy from 1 to 10 and comment in detail.",
      "Use rate_content to critique the writing below."]),
    (tool("schedule_followups", "Create follow-up tasks from a document.",
          obj({"tasks": A(obj({"owner": S, "task": S, "due": S})), "priority": enum("low", "normal", "urgent"),
               "context": S})),
     ["Suggest the follow-up tasks a newsroom should take on this story.", "Create follow-up tasks from the article "
      "below for our research team."]),
    (tool("store_keywords", "Index a document by keywords and topics.",
          obj({"keywords": A(S), "topics": A(S), "abstract": S})),
     ["Index this article: keywords, topics and a short abstract.", "Call store_keywords with the main terms of the "
      "text below and a one paragraph abstract."]),
    (tool("answer_question", "Answer a question about a document with evidence.",
          obj({"question": S, "answer": S, "supporting_evidence": A(S)})),
     ["What is the most important consequence of the events described? Answer with answer_question and cite "
      "evidence from the text.", "Who is most affected by what happened here, and why? Use answer_question."]),
    (tool("write_press_release", "Draft a press release.",
          obj({"headline": S, "subheadline": S, "body": S, "contact_line": S})),
     ["Turn this story into a press release from the main organization involved.",
      "Draft a press release based on the article below."]),
]
CHAT_ASKS = [
    "Summarize the article below in a few paragraphs.", "Summarize the report below.",
    "Explain the article below to a twelve year old.", "List the key points of this article and explain each one.",
    "What are the main arguments and evidence in the text below?", "Write a short analysis of the story below: "
    "what happened, why it matters, and what might happen next.", "Rewrite the article below as a short blog post.",
    "What questions does this article leave unanswered?", "Give me a detailed summary of the following text, then "
    "your opinion of it.", "Describe the people involved in this story and their roles.",
    "Write three possible headlines for this article and explain which is best.", "Summarize this for a busy "
    "executive, then list risks and opportunities.", "Translate the first paragraph below into Spanish, then "
    "summarize the rest in English.", "Critique the writing of the article below.", "What is the timeline of "
    "events in this story?", "Write a short opinion piece responding to the article below.",
]
SYSTEMS = [None, None, "You are a helpful assistant.", "You are an assistant for a news analysis team.",
           "You are a careful analyst. Be thorough."]

arts = pd.read_parquet(f"{raw}/cnn_val.parquet")["article"].tolist()
rng.shuffle(arts)
ultra = [p for p in pd.read_parquet(f"{raw}/ultra_test.parquet")["prompt"].tolist() if 20 < len(p) < 3000]
rng.shuffle(ultra)
glaive = []
for g in json.load(open(f"{raw}/glaive.json")):
    sysm, chat = g.get("system", ""), g.get("chat", "")
    if "<functioncall>" not in chat or "USER:" not in chat or "{" not in sysm:
        continue
    try:
        js = sysm[sysm.index("{"):]
        dec, fns, i = json.JSONDecoder(), [], 0
        while i < len(js):
            while i < len(js) and js[i] in " \n\t":
                i += 1
            if i >= len(js):
                break
            o, i = dec.raw_decode(js, i)
            fns.append(o)
        user = chat.split("USER:", 1)[1].split("ASSISTANT:", 1)[0].strip()
        called = json.loads(chat.split("<functioncall>", 1)[1].split('"arguments"', 1)[0].rstrip().rstrip(",") + "}")["name"]
    except Exception:
        continue
    if not user or not any(f.get("name") == called for f in fns) or not all("parameters" in f for f in fns):
        continue
    glaive.append((fns, user, called))
rng.shuffle(glaive)
print("sources: articles", len(arts), "ultrachat", len(ultra), "glaive", len(glaive), flush=True)

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(open("/tmp/model_dir").read().strip())


def clip(text, lo=200, hi=1100):
    ids = tok(text)["input_ids"]
    n = rng.randint(lo, hi)
    return tok.decode(ids[:n]) if len(ids) > n else text


def sampling():
    return {"temperature": 0} if rng.random() < 0.75 else {"temperature": 0.7, "top_p": 0.95}


def msgs(user):
    s = rng.choice(SYSTEMS)
    return ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": user}]


ai, ui, gi, rows = 0, 0, 0, []


def tool_row(rid, split):
    global ai, gi
    if rng.random() < 0.6:
        t, asks = DOC_TOOLS[rng.randrange(len(DOC_TOOLS))]
        art = clip(arts[ai]); ai += 1
        ask = rng.choice(asks)
        user = f"{ask}\n\n{art}" if rng.random() < 0.5 else f"{art}\n\n{ask}"
        others = [x[0] for x in rng.sample(DOC_TOOLS, 3) if x[0] is not t][: rng.choice([0, 0, 1, 2])]
        tools = others + [t]
        rng.shuffle(tools)
        name, src = t["function"]["name"], "doc"
    else:
        fns, user, name = glaive[gi]; gi += 1
        tools = [{"type": "function", "function": f} for f in fns]
        src = "glaive"
    return {"id": rid, "kind": "tool", "src": src, "split": split, "messages": msgs(user), "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": name}}, "max_tokens": 400, **sampling()}


def chat_row(rid, split):
    global ai, ui
    if rng.random() < 0.6:
        art = clip(arts[ai]); ai += 1
        ask = rng.choice(CHAT_ASKS)
        user, src = (f"{ask}\n\n{art}" if rng.random() < 0.7 else f"{art}\n\n{ask}"), "doc"
    else:
        user, src = ultra[ui], "ultra"; ui += 1
    return {"id": rid, "kind": "chat", "src": src, "split": split, "messages": msgs(user), "max_tokens": 400,
            **sampling()}


for i in range(N_HELD):
    rows.append(tool_row(f"held-tool-{i}", "held"))
    rows.append(chat_row(f"held-chat-{i}", "held"))
for i in range(N_TOOL):
    rows.append(tool_row(f"tool-{i}", "train"))
for i in range(N_CHAT):
    rows.append(chat_row(f"chat-{i}", "train"))
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
from collections import Counter  # noqa: E402

print("rows", len(rows), Counter((r["split"], r["kind"], r["src"]) for r in rows), "articles used", ai, flush=True)
