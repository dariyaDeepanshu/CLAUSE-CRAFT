#!/usr/bin/env python3
"""The embarrassing baseline. Keyword/regex sentence-matching per category --
no model, no learning, just what a junior paralegal's find-in-document macro
would look like. Every other approach in this project has to beat this.

Design: split each chunk into sentences, and for each of the 41 categories
run a small set of trigger keywords/phrases; any sentence containing a
trigger is emitted as a predicted span for that category. No attempt at
disambiguation -- this is deliberately naive.
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.schema import CATEGORY_TO_KEY
from eval.predict_common import run_approach

TRIGGERS = {
    "document_name": [r"\bagreement\b"],
    "parties": [r"\bbetween\b.{0,120}\band\b", r"\bthis agreement is (?:made|entered)"],
    "agreement_date": [r"\bdated as of\b", r"\bmade (?:and entered into )?(?:as of|on)\b"],
    "effective_date": [r"\beffective date\b", r"\bshall become effective\b"],
    "expiration_date": [r"\bexpir(?:e|ation)\b"],
    "renewal_term": [r"\brenew(?:al|ed)?\b.{0,60}\bterm\b", r"\bautomatically (?:renew|extend)"],
    "notice_period_to_terminate_renewal": [r"\bnotice\b.{0,60}\bterminat.{0,20}renew"],
    "governing_law": [r"\bgoverned by\b", r"\bgoverning law\b", r"\blaws of the state of\b"],
    "most_favored_nation": [r"\bmost favored nation\b", r"\bmfn\b"],
    "non_compete": [r"\bnon-?compete\b", r"\bshall not compete\b"],
    "exclusivity": [r"\bexclusiv(?:e|ity)\b"],
    "no_solicit_of_customers": [r"\bsolicit\b.{0,40}\bcustomer"],
    "competitive_restriction_exception": [r"\bnotwithstanding\b.{0,60}\b(?:compet|exclusiv|solicit)"],
    "no_solicit_of_employees": [r"\bsolicit\b.{0,40}\bemployee"],
    "non_disparagement": [r"\bdisparag"],
    "termination_for_convenience": [r"\bterminat.{0,30}\bfor convenience\b", r"\bwithout cause\b"],
    "rofr_rofo_rofn": [r"\bright of first (?:refusal|offer|negotiation)\b"],
    "change_of_control": [r"\bchange of control\b"],
    "anti_assignment": [r"\bassign\b.{0,40}\bconsent\b", r"\bshall not assign\b"],
    "revenue_profit_sharing": [r"\brevenue share\b", r"\bprofit(?:s)? shall be shared\b", r"\brevenue sharing\b"],
    "price_restrictions": [r"\bprice\b.{0,40}\b(?:increase|decrease|restrict)"],
    "minimum_commitment": [r"\bminimum\b.{0,30}\b(?:order|purchase|commitment|quantity)"],
    "volume_restriction": [r"\bexceed\b.{0,40}\bthreshold\b", r"\bvolume\b.{0,30}\brestrict"],
    "ip_ownership_assignment": [r"\bshall (?:be|become) the (?:sole and exclusive )?property of\b", r"\bassigns? all right, title"],
    "joint_ip_ownership": [r"\bjointly own\b", r"\bjoint ownership\b"],
    "license_grant": [r"\bhereby grants?\b.{0,30}\blicense\b", r"\bgrants? .{0,20}a (?:non-)?exclusive license\b"],
    "non_transferable_license": [r"\bnon-?transferable\b.{0,20}license\b"],
    "affiliate_license_licensor": [r"\bshall not\b.{0,60}\baffiliate", r"\blicensor'?s affiliate"],
    "affiliate_license_licensee": [r"\blicensee'?s affiliate"],
    "unlimited_all_you_can_eat_license": [r"\bunlimited\b.{0,20}\blicense\b", r"\bAll[- ]You[- ]Can[- ]Eat\b"],
    "irrevocable_or_perpetual_license": [r"\b(?:irrevocable|perpetual)\b.{0,20}license\b"],
    "source_code_escrow": [r"\bsource code\b.{0,20}\bescrow\b"],
    "post_termination_services": [r"\bsurvive\b.{0,30}\btermination\b", r"\bafter (?:the )?termination\b"],
    "audit_rights": [r"\bright to audit\b", r"\baudit\b.{0,30}\bbooks and records\b"],
    "uncapped_liability": [r"\buncapped\b.{0,20}\bliability\b", r"\bno limitation of liability\b"],
    "cap_on_liability": [r"\blimitation of liability\b", r"\bshall not exceed\b.{0,40}\bliab"],
    "liquidated_damages": [r"\bliquidated damages\b"],
    "warranty_duration": [r"\bwarrant.{0,30}\bperiod of\b", r"\bwarrant.{0,10}for a period\b"],
    "insurance": [r"\bmaintain\b.{0,20}\binsurance\b", r"\binsurance coverage\b"],
    "covenant_not_to_sue": [r"\bcovenant not to sue\b"],
    "third_party_beneficiary": [r"\bthird[- ]party beneficiary\b"],
}
assert set(TRIGGERS) == set(CATEGORY_TO_KEY.values()), set(CATEGORY_TO_KEY.values()) - set(TRIGGERS)

COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in pats] for k, pats in TRIGGERS.items()}


def split_sentences(text: str):
    # good enough for a "naive baseline" -- not meant to be a real sentence segmenter
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z0-9(])", text) if s.strip()]


def predict(chunk_text: str):
    t0 = time.time()
    sentences = split_sentences(chunk_text)
    result = {k: [] for k in CATEGORY_TO_KEY.values()}
    for key, patterns in COMPILED.items():
        for sent in sentences:
            if any(p.search(sent) for p in patterns):
                if sent not in result[key]:
                    result[key].append(sent[:500])
    n_in = len(chunk_text.split())
    n_out = sum(len(v) for v in result.values())
    return result, True, None, n_in, n_out


def predict_fn(chunk_text: str):
    parsed, valid, raw, n_in, n_out = predict(chunk_text)
    return parsed, valid, raw, n_in, n_out


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "predictions" / "regex_heuristic"
    run_approach("regex_heuristic", predict_fn, out_dir)
