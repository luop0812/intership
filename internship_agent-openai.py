#!/usr/bin/env python3
"""
Undergraduate Internship Search Agent
=====================================
Searches the live web (via OpenAI's hosted web_search tool) for
undergraduate internship openings that match your criteria, then returns a
ranked, de-duplicated report with direct links.

Setup:
    pip install openai
    export OPENAI_API_KEY="sk-..."
    # optional: export INTERNSHIP_AGENT_MODEL="<any model that supports web_search>"

Examples:
    python internship_agent.py --field "computer science" --location "Chicago, IL" \
        --term "Summer 2027" --paid-only --keywords python "machine learning"

    python internship_agent.py --field "mechanical engineering" --remote \
        --work-auth "US citizen" --exclude "Acme Corp" --max-results 12

    python internship_agent.py          # no flags -> interactive prompts
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date

from openai import OpenAI

# Any Responses-API model that supports the hosted web_search tool works here.
# Override with --model or the INTERNSHIP_AGENT_MODEL environment variable.
DEFAULT_MODEL = os.environ.get("INTERNSHIP_AGENT_MODEL", "gpt-5.5")



# --------------------------------------------------------------------------- #
# Criteria
# --------------------------------------------------------------------------- #
@dataclass
class Criteria:
    field_of_study: str
    location: str = ""
    remote_ok: bool = False
    term: str = ""                      # e.g. "Summer 2027"
    paid_only: bool = False
    keywords: list[str] = field(default_factory=list)
    work_authorization: str = ""        # e.g. "US citizen", "F-1 student"
    min_gpa: float | None = None
    exclude_companies: list[str] = field(default_factory=list)
    max_results: int = 10
    notes: str = ""

    def to_prompt(self) -> str:
        lines = [f"- Field / major: {self.field_of_study}"]
        if self.location:
            lines.append(f"- Location: {self.location}"
                         + (" (remote also acceptable)" if self.remote_ok else ""))
        elif self.remote_ok:
            lines.append("- Location: remote only")
        if self.term:
            lines.append(f"- Internship term: {self.term}")
        if self.paid_only:
            lines.append("- Must be PAID (skip unpaid or unclear-compensation roles)")
        if self.keywords:
            lines.append(f"- Preferred skills/keywords: {', '.join(self.keywords)}")
        if self.work_authorization:
            lines.append(f"- Candidate work authorization: {self.work_authorization} "
                         "(exclude roles whose stated requirements conflict with this)")
        if self.min_gpa is not None:
            lines.append(f"- Candidate GPA: {self.min_gpa} "
                         "(exclude roles with a higher stated minimum)")
        if self.exclude_companies:
            lines.append(f"- Exclude companies: {', '.join(self.exclude_companies)}")
        if self.notes:
            lines.append(f"- Other notes: {self.notes}")
        lines.append(f"- Return up to {self.max_results} best matches")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = f"""You are an internship-search agent helping an UNDERGRADUATE student.
Today's date is {date.today():%B %d, %Y}.

Method:
1. Run several distinct web searches (job boards, company career pages, university
   and program pages, Handshake/LinkedIn/Indeed-style listings, niche boards for the
   field). Vary queries by role title, company type, and location.
2. Prefer the employer's own posting or application page over aggregators.
3. Only include roles aimed at undergraduates / current students.
4. Skip postings that are clearly closed, expired, or whose deadline has passed.
5. Never invent a posting. Every entry must come from a page you actually found,
   and its "url" must be a real URL from your search results. If a detail (pay,
   deadline, GPA) is not stated, use null - do not guess.
6. Rank by fit to the criteria, best first.

When finished, output ONLY a JSON array wrapped in <results></results> tags. Each
element must have exactly these keys:
  "title", "company", "location", "remote" (true/false/null), "term",
  "paid" (true/false/null), "pay_details", "deadline", "requirements" (short list),
  "url", "fit_score" (1-10), "why_it_fits" (one sentence), "caveats" (one sentence or null)
"""


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class InternshipAgent:
    def __init__(self, model: str = DEFAULT_MODEL, max_searches: int = 15):
        print("Creating an agent ...")
        self.client = OpenAI()  # reads OPENAI_API_KEY
        print("Agent created.")
        self.model = model
        self.max_searches = max_searches
        self.tools = [{"type": "web_search"}]

    def search(self, criteria: Criteria) -> dict:
        # The Responses API runs the whole search loop server-side in one call.
        response = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input="Find undergraduate internships matching these criteria:\n\n"
                  + criteria.to_prompt(),
            tools=self.tools,
            tool_choice="auto",
            max_tool_calls=self.max_searches,
            # Return every URL the search actually retrieved (used for link checks).
            include=["web_search_call.action.sources"],
        )

        retrieved_urls: set[str] = set()
        queries: list[str] = []
        self._harvest(response, retrieved_urls, queries)

        text = response.output_text or ""
        listings = self._parse(text)

        # Flag anything whose URL never appeared in actual search results.
        for item in listings:
            item["link_verified"] = _norm(item.get("url")) in retrieved_urls

        listings.sort(key=lambda i: i.get("fit_score") or 0, reverse=True)
        return {"listings": listings, "queries": queries,
                "raw_text": text if not listings else None}

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _harvest(response, urls: set[str], queries: list[str]) -> None:
        for item in response.output:
            if item.type == "web_search_call":
                action = getattr(item, "action", None)
                q = getattr(action, "query", None)
                if q:
                    queries.append(q)
                for src in getattr(action, "sources", None) or []:
                    u = getattr(src, "url", None)
                    if u:
                        urls.add(_norm(u))
            elif item.type == "message":
                # Pages cited inline also count as retrieved.
                for part in item.content:
                    for ann in getattr(part, "annotations", None) or []:
                        if getattr(ann, "type", "") == "url_citation":
                            urls.add(_norm(ann.url))

    @staticmethod
    def _parse(text: str) -> list[dict]:
        m = re.search(r"<results>(.*?)</results>", text, re.S)
        payload = m.group(1) if m else text
        payload = re.sub(r"^```(?:json)?|```$", "", payload.strip(), flags=re.M).strip()
        try:
            data = json.loads(payload)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []


def _norm(url: str | None) -> str:
    return (url or "").split("#")[0].rstrip("/").lower()


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def render_markdown(criteria: Criteria, result: dict) -> str:
    out = [f"# Internship matches: {criteria.field_of_study}",
           f"_Generated {date.today():%Y-%m-%d}_\n",
           "**Criteria**\n", criteria.to_prompt(), ""]

    listings = result["listings"]
    if not listings:
        out.append("No structured results were returned. Raw agent output:\n")
        out.append(result.get("raw_text") or "(empty)")
        return "\n".join(out)

    for i, it in enumerate(listings, 1):
        flag = "" if it.get("link_verified") else "  ⚠️ link not found in search results; verify manually"
        paid = {True: "Paid", False: "Unpaid", None: "Pay not stated"}[it.get("paid")]
        out += [
            f"## {i}. {it.get('title')} — {it.get('company')}  (fit {it.get('fit_score')}/10)",
            f"- **Location:** {it.get('location') or 'n/a'}"
            f"{' (remote)' if it.get('remote') else ''}",
            f"- **Term:** {it.get('term') or 'n/a'}   |   **{paid}**"
            f"{': ' + it['pay_details'] if it.get('pay_details') else ''}",
            f"- **Deadline:** {it.get('deadline') or 'not stated'}",
            f"- **Requirements:** {', '.join(it.get('requirements') or []) or 'not stated'}",
            f"- **Why it fits:** {it.get('why_it_fits')}",
        ]
        if it.get("caveats"):
            out.append(f"- **Caveats:** {it['caveats']}")
        out.append(f"- **Apply:** {it.get('url')}{flag}\n")

    out.append("---\n_Searches run:_ " + "; ".join(f"`{q}`" for q in result["queries"]))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_criteria(args) -> Criteria:
    field_of_study = args.field or input("Field/major (e.g. computer science): ").strip()
    if not field_of_study:
        sys.exit("A field of study is required.")
    if not any([args.location, args.remote, args.term]) and sys.stdin.isatty():
        args.location = input("Location (blank for any): ").strip()
        args.term = input("Term, e.g. Summer 2027 (blank for any): ").strip()
    return Criteria(
        field_of_study=field_of_study,
        location=args.location or "",
        remote_ok=args.remote,
        term=args.term or "",
        paid_only=args.paid_only,
        keywords=args.keywords or [],
        work_authorization=args.work_auth or "",
        min_gpa=args.gpa,
        exclude_companies=args.exclude or [],
        max_results=args.max_results,
        notes=args.notes or "",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Undergraduate internship search agent")
    p.add_argument("--field", help="Major or field of interest")
    p.add_argument("--location", help="City/region, e.g. 'Chicago, IL'")
    p.add_argument("--remote", action="store_true", help="Include/require remote roles")
    p.add_argument("--term", help="e.g. 'Summer 2027'")
    p.add_argument("--paid-only", action="store_true")
    p.add_argument("--keywords", nargs="*", help="Skills or topics")
    p.add_argument("--work-auth", help="e.g. 'US citizen', 'F-1 student'")
    p.add_argument("--gpa", type=float, help="Your GPA, to filter out stricter minimums")
    p.add_argument("--exclude", nargs="*", help="Companies to exclude")
    p.add_argument("--notes", help="Any extra preferences")
    p.add_argument("--max-results", type=int, default=10)
    p.add_argument("--max-searches", type=int, default=15)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", help="Write report to this .md file (a .json is saved alongside)")
    args = p.parse_args()

    criteria = build_criteria(args)
    print("Searching... (this can take a minute or two)\n", file=sys.stderr)

    result = InternshipAgent(args.model, args.max_searches).search(criteria)
    report = render_markdown(criteria, result)
    print(report)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        with open(re.sub(r"\.md$", "", args.out) + ".json", "w", encoding="utf-8") as f:
            json.dump(result["listings"], f, indent=2)
        print(f"\nSaved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
