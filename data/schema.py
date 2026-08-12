"""Canonical 41-category clause schema shared by every stage of the pipeline
(data prep, prompts, training targets, eval harness). Order and keys here are
the single source of truth -- nothing downstream should hardcode this list again.
"""
import re

# (category name as it appears in CUAD_v1.json, canonical snake_case JSON key)
CUAD_CATEGORIES = [
    "Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date",
    "Renewal Term", "Notice Period To Terminate Renewal", "Governing Law",
    "Most Favored Nation", "Non-Compete", "Exclusivity", "No-Solicit Of Customers",
    "Competitive Restriction Exception", "No-Solicit Of Employees", "Non-Disparagement",
    "Termination For Convenience", "Rofr/Rofo/Rofn", "Change Of Control",
    "Anti-Assignment", "Revenue/Profit Sharing", "Price Restrictions",
    "Minimum Commitment", "Volume Restriction", "Ip Ownership Assignment",
    "Joint Ip Ownership", "License Grant", "Non-Transferable License",
    "Affiliate License-Licensor", "Affiliate License-Licensee",
    "Unlimited/All-You-Can-Eat-License", "Irrevocable Or Perpetual License",
    "Source Code Escrow", "Post-Termination Services", "Audit Rights",
    "Uncapped Liability", "Cap On Liability", "Liquidated Damages",
    "Warranty Duration", "Insurance", "Covenant Not To Sue", "Third Party Beneficiary",
]

assert len(CUAD_CATEGORIES) == 41


def to_key(category: str) -> str:
    key = category.lower()
    key = re.sub(r"[/\-]", "_", key)
    key = re.sub(r"[^a-z0-9_ ]", "", key)
    key = re.sub(r"\s+", "_", key.strip())
    key = re.sub(r"_+", "_", key)
    return key


CATEGORY_TO_KEY = {c: to_key(c) for c in CUAD_CATEGORIES}
KEY_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_KEY.items()}

assert len(CATEGORY_TO_KEY) == len(set(CATEGORY_TO_KEY.values())) == 41

JSON_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "ClauseCraftExtraction",
    "type": "object",
    "properties": {
        key: {
            "type": "array",
            "description": f"Verbatim spans from the contract for clause type '{cat}'. Empty array if absent.",
            "items": {"type": "string"},
        }
        for cat, key in CATEGORY_TO_KEY.items()
    },
    "required": list(CATEGORY_TO_KEY.values()),
    "additionalProperties": False,
}

if __name__ == "__main__":
    import json
    print(json.dumps(JSON_SCHEMA, indent=2)[:2000])
