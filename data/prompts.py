"""Single source of truth for the extraction prompt, shared by every baseline,
the SFT/DPO training-target builder, and the eval harness. If the prompt
drifts between training and eval, the whole comparison table becomes
meaningless -- so nothing downstream should hand-roll its own prompt string.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.schema import CATEGORY_TO_KEY, CUAD_CATEGORIES

# short human-readable descriptions, trimmed from the CUAD question "Details:" text
_DESCRIPTIONS = {
    "Document Name": "the name of the contract",
    "Parties": "the two or more parties who signed the contract",
    "Agreement Date": "the date the contract was signed",
    "Effective Date": "the date the contract becomes effective",
    "Expiration Date": "the date the contract's initial term expires",
    "Renewal Term": "the renewal term after the initial term, incl. automatic extensions",
    "Notice Period To Terminate Renewal": "notice period required to terminate renewal",
    "Governing Law": "which state/country's law governs the contract",
    "Most Favored Nation": "buyer entitled to better terms a third party later gets",
    "Non-Compete": "restriction on competing with the counterparty",
    "Exclusivity": "exclusive dealing commitment with the counterparty",
    "No-Solicit Of Customers": "restriction on soliciting counterparty's customers",
    "Competitive Restriction Exception": "carveouts to Non-Compete/Exclusivity/No-Solicit",
    "No-Solicit Of Employees": "restriction on hiring counterparty's employees",
    "Non-Disparagement": "requirement not to disparage the counterparty",
    "Termination For Convenience": "right to terminate without cause on notice",
    "Rofr/Rofo/Rofn": "right of first refusal/offer/negotiation",
    "Change Of Control": "termination/consent rights on merger or change of control",
    "Anti-Assignment": "consent required if the contract is assigned to a third party",
    "Revenue/Profit Sharing": "requirement to share revenue or profit",
    "Price Restrictions": "restriction on raising or reducing prices",
    "Minimum Commitment": "minimum order size/amount per period",
    "Volume Restriction": "fee increase or consent required above a usage threshold",
    "Ip Ownership Assignment": "IP created by one party becomes property of the other",
    "Joint Ip Ownership": "joint or shared IP ownership between parties",
    "License Grant": "a license granted by one party to the other",
    "Non-Transferable License": "limits transfer of the granted license to a third party",
    "Affiliate License-Licensor": "license grant by/including licensor's affiliates",
    "Affiliate License-Licensee": "license grant to licensee's affiliates",
    "Unlimited/All-You-Can-Eat-License": "unlimited/enterprise usage license",
    "Irrevocable Or Perpetual License": "license grant that is irrevocable or perpetual",
    "Source Code Escrow": "source code deposited in escrow",
    "Post-Termination Services": "obligations after termination/expiration",
    "Audit Rights": "right to audit the counterparty's books/records/premises",
    "Uncapped Liability": "a party's liability is uncapped on breach",
    "Cap On Liability": "cap on liability for breach",
    "Liquidated Damages": "liquidated damages or termination fee on breach",
    "Warranty Duration": "duration of any warranty against defects",
    "Insurance": "insurance a party must maintain for the other's benefit",
    "Covenant Not To Sue": "restriction on contesting IP ownership or suing",
    "Third Party Beneficiary": "a non-contracting party with enforceable rights",
}
assert set(_DESCRIPTIONS) == set(CUAD_CATEGORIES)

SYSTEM_PROMPT_MINIMAL = (
    "You are a contract-review assistant. Extract clauses from the CONTRACT TEXT "
    "for each of the following 41 categories: "
    + ", ".join(CATEGORY_TO_KEY.values())
    + ". Respond with ONLY a single JSON object with exactly these 41 keys. Each "
    "value is an array of verbatim substrings copied exactly from the CONTRACT TEXT "
    "(do not paraphrase, do not add text that is not in the excerpt). If a category "
    "does not appear in this excerpt, its value MUST be an empty array []. Do not "
    "guess or hallucinate a clause that is not actually present."
)


def system_prompt_rich() -> str:
    lines = [
        "You are a contract-review assistant. Extract clauses from the CONTRACT TEXT "
        "below for each of the 41 categories listed here (key: what to look for):",
    ]
    for cat, key in CATEGORY_TO_KEY.items():
        lines.append(f'- "{key}": {_DESCRIPTIONS[cat]}')
    lines.append(
        "Respond with ONLY a single JSON object with exactly these 41 keys, each "
        "mapped to an array of verbatim substrings copied exactly from the CONTRACT "
        "TEXT. Do not paraphrase. If a category is not present in this excerpt, its "
        "value MUST be an empty array []. Do not hallucinate a clause that isn't "
        "actually in the text -- an empty array is the correct answer far more often "
        "than not."
    )
    return "\n".join(lines)


def user_prompt(chunk_text: str) -> str:
    return f"CONTRACT TEXT:\n\"\"\"\n{chunk_text}\n\"\"\"\n\nJSON:"


def build_messages(chunk_text: str, rich: bool = False, few_shot: list | None = None):
    system = system_prompt_rich() if rich else SYSTEM_PROMPT_MINIMAL
    messages = [{"role": "system", "content": system}]
    for ex_text, ex_json in (few_shot or []):
        messages.append({"role": "user", "content": user_prompt(ex_text)})
        messages.append({"role": "assistant", "content": json.dumps(ex_json, ensure_ascii=False)})
    messages.append({"role": "user", "content": user_prompt(chunk_text)})
    return messages


EMPTY_TARGET = {key: [] for key in CATEGORY_TO_KEY.values()}

if __name__ == "__main__":
    msgs = build_messages("Sample contract text about termination for convenience.")
    print(msgs[0]["content"][:300], "...")
    print(msgs[1]["content"][:300])
