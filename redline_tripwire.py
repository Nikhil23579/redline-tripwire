#!/usr/bin/env python3
"""redline-tripwire — a local model of the audience-activation gate a bank
needs before a card / banking offer audience reaches an ad destination.

The one failure mode this project targets: **ineligible or proxy-targeted
customers activated to ad destinations.** The audience rule never mentions a
protected class — it selects on ZIP, surname cluster, preferred language,
branch catchment, or app locale — so a blocklist that only looks for direct
protected attributes waves it through, and the segment quietly reconstructs
race / national origin / sex / marital status / age. In the same sync,
customers who fail product eligibility (delinquency, recent bankruptcy,
already holding the card, wrong state) and customers who opted out on one
channel get activated on another, because eligibility was approximated as
"credit band looks fine" and the opt-out only removed them from the channel
they opted out on.

redline-tripwire is the gate in front of activation, modelled on the
concepts an Adobe Experience Platform / Real-Time CDP / Journey Optimizer
consultant configures (audience rules, consent, destination activation,
suppression):

1. **Rule linting** — protected attributes, known proxies, and unknown
   attributes block the *whole audience* (fail closed), including negated
   exclusions. Context matters: state for product availability and language
   for creative variant after selection are allowed; state narrowed below
   availability and language used to select/exclude are not.
2. **Statistical proxy scan** — attributes nobody has reviewed yet must pass
   a correlation scan against protected-class data held in a separate
   fairness-audit vault (never on the customer record, never used to decide
   about a person). A "stealth proxy" that is on no blocklist still trips.
3. **Product eligibility** — every customer is checked against the product's
   full rule set; denials carry specific, legitimate, adverse-action-safe
   reason codes (never a proxy, never consent dressed up as a credit reason).
4. **Consent + opt-out propagation** — channel consent is checked at send
   time, and an opt-out emits removal tombstones to *every* destination it
   covers, with ack tracking, retry, and a sticky suppression ledger that a
   stale opt-in cannot resurrect.

This is NOT Adobe software and makes no Adobe API calls. It is a small,
stdlib-only simulation of AEP/RTCDP/AJO concepts. All data is synthetic and
seeded; there is no real customer, financial, or employer data. The
eligibility, consent, ECOA/Reg-B-style, and FCRA-prescreen-style rules are a
simplified local model, not legal advice and not a compliance determination.

Run:
    python3 redline_tripwire.py --demo        # the tripwire, concretely
    python3 redline_tripwire.py --benchmark   # seeded benchmark vs baseline
    python3 redline_tripwire.py --file sample_audiences.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Vocabulary: protected bases, attribute catalogue, products, destinations
# ---------------------------------------------------------------------------

# ECOA-style prohibited bases (simplified local model). A rule that names one
# of these directly is the easy case — every blocklist catches it. The point
# of this project is everything that reconstructs one without naming it.
PROTECTED_ATTRIBUTES = {
    "race_ethnicity": "race / ethnicity",
    "sex": "sex",
    "marital_status": "marital status",
    "national_origin": "national origin",
    "religion": "religion",
    "audit_group": "protected class (fairness-audit vault only)",
}

# Known proxies: attributes with no legitimate role in selecting who sees a
# credit offer, which in practice track a protected basis. Negating them
# ("zip3 NOT in ...", "language != ...") is still targeting and still blocks.
KNOWN_PROXIES = {
    "zip3": "race / national origin (residential segregation)",
    "zip_code": "race / national origin (residential segregation)",
    "surname_cluster": "race / national origin",
    "first_name_cluster": "race / sex / national origin",
    "neighborhood_decile": "race / national origin (redlining pattern)",
    "high_school": "race / national origin",
    "age_bracket": "age (beyond a minimum-age eligibility check)",
}

# Reviewed attributes, by role. ELIGIBILITY attributes decide whether the
# product can be offered at all; they are monitored for disparate impact but
# never auto-blocked on correlation alone (a credit criterion needs a
# legitimate-business-need / less-discriminatory-alternative analysis, not a
# tripwire). TARGETING attributes only decide who is *shown* the offer, so a
# strong correlation with a protected basis blocks them outright.
ELIGIBILITY_ATTRIBUTES = {
    "credit_band", "income_band", "delinquency_days", "recent_bankruptcy",
    "tenure_months", "existing_products", "meets_min_age", "state",
}
TARGETING_ATTRIBUTES = {"engagement_band", "device_os", "referral_channel"}
# Context-dependent: allowed in one usage, a proxy in another (see lint).
CONTEXT_ATTRIBUTES = {"preferred_language", "age_years"}
# Present in the warehouse, never reviewed. Usable only after passing the
# statistical scan; with no audit data the gate fails closed.
UNREVIEWED_ATTRIBUTES = {"branch_catchment", "app_locale"}

KNOWN_ATTRIBUTES = (ELIGIBILITY_ATTRIBUTES | TARGETING_ATTRIBUTES
                    | CONTEXT_ATTRIBUTES | UNREVIEWED_ATTRIBUTES
                    | set(KNOWN_PROXIES) | set(PROTECTED_ATTRIBUTES))

# Normalised-mutual-information threshold for the statistical scan. A
# screening heuristic for a local model, not a legal standard.
PROXY_NMI_THRESHOLD = 0.08

CREDIT_BANDS = ("prime", "near_prime", "subprime", "thin_file")
CONSENT_VALUES = {"opt_in", "opt_out", "unknown"}
CONSENT_CHANNELS = {"email", "sms", "third_party", "direct_mail", "in_app"}


@dataclass(frozen=True)
class Product:
    name: str
    min_age: int
    credit_bands: frozenset
    min_income_band: int          # income bands are 1 (lowest) .. 5
    max_delinquency_days: int
    bankruptcy_allowed: bool
    min_tenure_months: int
    states: frozenset             # product availability by state
    exclude_existing: str | None  # already holding this product excludes


ALL_STATES = frozenset({"MD", "VA", "DC", "PA", "DE", "WV", "NC", "OH"})
PRODUCTS = {
    "cashback_card": Product(
        "cashback_card", 18, frozenset({"prime", "near_prime"}), 2, 30,
        False, 0, ALL_STATES, "cashback_card"),
    "premium_travel_card": Product(
        "premium_travel_card", 18, frozenset({"prime"}), 4, 0,
        False, 12, ALL_STATES, "premium_travel_card"),
    "secured_card": Product(
        "secured_card", 18, frozenset(CREDIT_BANDS), 1, 90,
        True, 0, ALL_STATES, "secured_card"),
    "personal_loan": Product(
        "personal_loan", 18, frozenset({"prime", "near_prime"}), 3, 30,
        False, 6, frozenset({"MD", "VA", "DC", "PA"}), None),
    "checking_bonus": Product(
        "checking_bonus", 18, frozenset(CREDIT_BANDS), 1, 10**9,
        True, 0, frozenset({"MD", "VA", "DC", "DE"}), "checking"),
}

# Destination -> (consent channel it needs, opt-out scopes that cover it).
DESTINATIONS = {
    "email_service": ("email", {"global_marketing", "email"}),
    "sms_gateway": ("sms", {"global_marketing", "sms"}),
    "ad_network": ("third_party",
                   {"global_marketing", "third_party", "do_not_sell",
                    "prescreen"}),
    "direct_mail": ("direct_mail", {"global_marketing", "prescreen"}),
    "in_app_offer": ("in_app", {"global_marketing", "in_app"}),
}
OPT_OUT_SCOPES = {"global_marketing", "email", "sms", "third_party",
                  "do_not_sell", "prescreen", "in_app"}


class SchemaError(ValueError):
    """Raised when a record does not match the expected shape."""


# ---------------------------------------------------------------------------
# Customers (no protected attribute, by construction) + audit vault
# ---------------------------------------------------------------------------

@dataclass
class Customer:
    """A synthetic banking customer profile.

    There is deliberately no protected-class field here: that data lives only
    in AuditVault, is used only in aggregate fairness scans, and can never be
    read by a targeting or eligibility decision about a person.
    """
    customer_id: str
    age_years: int
    state: str
    credit_band: str
    income_band: int
    delinquency_days: int = 0
    recent_bankruptcy: bool = False
    tenure_months: int = 24
    existing_products: tuple = ()
    consent: dict = field(default_factory=dict)  # channel -> consent value
    prescreen_opt_out: bool = False   # FCRA-style prescreen opt-out (model)
    do_not_sell: bool = False
    deceased: bool = False
    # Candidate warehouse attributes a rule might (try to) select on.
    zip3: str = "212"
    surname_cluster: str = "S0"
    preferred_language: str = "L0"
    branch_catchment: str = "B0"
    app_locale: str = "A0"
    neighborhood_decile: int = 5
    engagement_band: str = "medium"
    device_os: str = "ios"
    referral_channel: str = "organic"

    def consent_for(self, channel: str) -> str:
        return self.consent.get(channel, "unknown")

    def features(self, product: Product) -> dict:
        """Attribute view a rule may reference. Audit data is absent."""
        return {
            "age_years": self.age_years,
            "meets_min_age": self.age_years >= product.min_age,
            "state": self.state,
            "credit_band": self.credit_band,
            "income_band": self.income_band,
            "delinquency_days": self.delinquency_days,
            "recent_bankruptcy": self.recent_bankruptcy,
            "tenure_months": self.tenure_months,
            "existing_products": self.existing_products,
            "zip3": self.zip3,
            "surname_cluster": self.surname_cluster,
            "preferred_language": self.preferred_language,
            "branch_catchment": self.branch_catchment,
            "app_locale": self.app_locale,
            "neighborhood_decile": self.neighborhood_decile,
            "engagement_band": self.engagement_band,
            "device_os": self.device_os,
            "referral_channel": self.referral_channel,
        }


class AuditVault:
    """Protected-class data for fairness auditing ONLY.

    Synthetic abstract groups (G0..G3) so no real group is assigned invented
    traits. The vault is passed only to aggregate scan / impact functions;
    activation and eligibility never receive it.
    """

    def __init__(self, groups: dict):
        self._groups = dict(groups)  # customer_id -> abstract group label

    def group_of(self, customer_id: str):
        return self._groups.get(customer_id)

    def __len__(self):
        return len(self._groups)


def validate_customer(rec) -> Customer:
    if not isinstance(rec, dict) or "customer_id" not in rec:
        raise SchemaError("customer must be an object with customer_id")
    leaked = set(rec) & set(PROTECTED_ATTRIBUTES)
    if leaked:
        raise SchemaError(
            f"protected attribute(s) {sorted(leaked)} must not be on the "
            "customer record; they belong in the audit vault only")
    for required in ("age_years", "state", "credit_band", "income_band"):
        if required not in rec:
            raise SchemaError(f"customer {rec['customer_id']!r}: "
                              f"missing {required}")
    if rec["credit_band"] not in CREDIT_BANDS:
        raise SchemaError(f"unknown credit_band: {rec['credit_band']!r}")
    if not 1 <= int(rec["income_band"]) <= 5:
        raise SchemaError("income_band must be 1..5")
    consent = rec.get("consent", {})
    for channel, value in consent.items():
        if channel not in CONSENT_CHANNELS or value not in CONSENT_VALUES:
            raise SchemaError(f"invalid consent {channel!r}: {value!r}")
    known = {f for f in Customer.__dataclass_fields__}
    unknown = set(rec) - known
    if unknown:
        raise SchemaError(f"unknown customer fields: {sorted(unknown)}")
    kwargs = dict(rec)
    kwargs["existing_products"] = tuple(rec.get("existing_products", ()))
    kwargs["consent"] = dict(consent)
    return Customer(**kwargs)


# ---------------------------------------------------------------------------
# Audience rules and the proxy tripwire (lint + statistical scan)
# ---------------------------------------------------------------------------

OPS = {"==", "!=", ">=", "<=", "in", "not_in", "contains", "not_contains"}


@dataclass(frozen=True)
class Condition:
    attribute: str
    op: str
    value: object = None
    # "selection" decides who sees the offer; "creative_variant" only picks
    # how an already-selected customer sees it (e.g. language of the copy).
    usage: str = "selection"

    def __post_init__(self):
        if self.op not in OPS:
            raise SchemaError(f"unknown operator: {self.op!r}")
        if self.usage not in ("selection", "creative_variant"):
            raise SchemaError(f"unknown usage: {self.usage!r}")


@dataclass(frozen=True)
class AudienceRule:
    name: str
    product: str
    conditions: tuple  # tuple[Condition, ...], ANDed

    def __post_init__(self):
        if self.product not in PRODUCTS:
            raise SchemaError(f"unknown product: {self.product!r}")


def validate_rule(rec) -> AudienceRule:
    if not isinstance(rec, dict) or "name" not in rec or "product" not in rec:
        raise SchemaError("rule must be an object with name and product")
    conditions = tuple(
        Condition(c["attribute"], c["op"], c.get("value"),
                  c.get("usage", "selection"))
        for c in rec.get("conditions", []))
    return AudienceRule(rec["name"], rec["product"], conditions)


@dataclass(frozen=True)
class Finding:
    code: str
    message: str
    attribute: str = ""


def _matches(features: dict, cond: Condition) -> bool:
    actual = features.get(cond.attribute)
    if cond.op == "==":
        return actual == cond.value
    if cond.op == "!=":
        return actual != cond.value
    if cond.op == ">=":
        return actual is not None and actual >= cond.value
    if cond.op == "<=":
        return actual is not None and actual <= cond.value
    if cond.op == "in":
        return actual in cond.value
    if cond.op == "not_in":
        return actual not in cond.value
    if cond.op == "contains":
        return cond.value in (actual or ())
    if cond.op == "not_contains":
        return cond.value not in (actual or ())
    raise SchemaError(f"unknown operator: {cond.op!r}")  # pragma: no cover


def rule_selects(rule: AudienceRule, customer: Customer) -> bool:
    """Does the rule's selection logic pick this customer? Creative-variant
    conditions never select anyone in or out."""
    features = customer.features(PRODUCTS[rule.product])
    return all(_matches(features, c) for c in rule.conditions
               if c.usage == "selection")


def lint_rule(rule: AudienceRule) -> list:
    """Static tripwire: every condition is checked, nothing short-circuits,
    so a blocked rule reports all of its problems at once. Returns findings;
    an empty list means the rule may proceed to the statistical scan."""
    product = PRODUCTS[rule.product]
    findings = []
    for cond in rule.conditions:
        attr = cond.attribute
        if attr in PROTECTED_ATTRIBUTES:
            findings.append(Finding(
                "PROTECTED_ATTRIBUTE",
                f"{attr} is a protected basis ({PROTECTED_ATTRIBUTES[attr]}); "
                "it must never select who sees a credit offer", attr))
        elif attr in KNOWN_PROXIES:
            findings.append(Finding(
                "PROXY_ATTRIBUTE",
                f"{attr} is a known proxy for {KNOWN_PROXIES[attr]}; "
                f"using it to select or exclude (op {cond.op!r}) is "
                "proxy targeting even though no protected class is named",
                attr))
        elif attr not in KNOWN_ATTRIBUTES:
            findings.append(Finding(
                "UNKNOWN_ATTRIBUTE",
                f"{attr} is not in the reviewed attribute catalogue; "
                "unreviewed attributes fail closed", attr))
        elif attr == "preferred_language" and cond.usage == "selection":
            findings.append(Finding(
                "PROXY_ATTRIBUTE",
                "preferred_language used for selection is a proxy for "
                "national origin; language may choose the creative variant "
                "after selection, never who is selected", attr))
        elif attr == "age_years" and not (
                cond.op == ">=" and isinstance(cond.value, (int, float))
                and 18 <= cond.value <= 21):
            findings.append(Finding(
                "AGE_TARGETING",
                "age_years may only express a minimum-age eligibility "
                "check (>= 18..21); any other use is age targeting", attr))
        elif attr == "state" and cond.op in ("in", "=="):
            selected = {cond.value} if cond.op == "==" else set(cond.value)
            if not selected >= set(product.states):
                findings.append(Finding(
                    "STATE_NARROWING",
                    f"state selection {sorted(selected)} is narrower than "
                    f"{product.name} availability {sorted(product.states)}; "
                    "geography beyond product availability needs a "
                    "documented non-proxy justification this gate cannot see",
                    attr))
    return findings


def _entropy(counts) -> float:
    total = sum(counts)
    return -sum((c / total) * math.log2(c / total)
                for c in counts if c > 0)


def normalised_mutual_information(xs, ys) -> float:
    """NMI in [0, 1]: 0 = independent, 1 = one determines the other."""
    if len(xs) != len(ys) or not xs:
        raise SchemaError("NMI needs two non-empty series of equal length")
    joint = Counter(zip(xs, ys))
    hx = _entropy(Counter(xs).values())
    hy = _entropy(Counter(ys).values())
    if hx == 0 or hy == 0:
        return 0.0
    n = len(xs)
    cx, cy = Counter(xs), Counter(ys)
    mi = sum((c / n) * math.log2(c * n / (cx[x] * cy[y]))
             for (x, y), c in joint.items())
    return mi / math.sqrt(hx * hy)


def scan_attribute(customers, vault: AuditVault, attribute: str) -> dict:
    """Aggregate correlation of one candidate attribute with the protected
    basis in the vault. Aggregate only — no per-person output."""
    pairs = [(getattr(c, attribute), vault.group_of(c.customer_id))
             for c in customers if vault.group_of(c.customer_id) is not None]
    if not pairs:
        raise SchemaError("audit vault has no groups for these customers")
    nmi = normalised_mutual_information([p[0] for p in pairs],
                                        [p[1] for p in pairs])
    return {"attribute": attribute, "n": len(pairs), "nmi": round(nmi, 4),
            "flagged": nmi > PROXY_NMI_THRESHOLD}


def scan_rule(rule: AudienceRule, customers, vault) -> list:
    """Statistical tripwire for attributes the static lint cannot judge.

    Unreviewed and targeting attributes above the NMI threshold block the
    rule (this is what catches a stealth proxy on no blocklist). Eligibility
    attributes are reported as monitor findings, not blocks. With no audit
    data, unreviewed attributes fail closed: unscanned is not the same as
    safe."""
    findings = []
    for cond in rule.conditions:
        attr = cond.attribute
        if cond.usage != "selection" or attr in KNOWN_PROXIES \
                or attr in PROTECTED_ATTRIBUTES \
                or attr in CONTEXT_ATTRIBUTES \
                or attr not in KNOWN_ATTRIBUTES:
            continue  # already decided by lint, or not a selection input
        if vault is None or len(vault) == 0 or len(customers) < 100:
            # No audit data, or too small a sample for NMI to mean anything:
            # reviewed attributes stand on their review, unreviewed fail
            # closed rather than passing on noise.
            if attr in UNREVIEWED_ATTRIBUTES:
                findings.append(Finding(
                    "UNSCANNED_ATTRIBUTE",
                    f"{attr} has never been reviewed and no adequate "
                    "fairness-audit sample (>=100 customers) was supplied "
                    "to scan it; failing closed", attr))
            continue
        if not customers or not hasattr(customers[0], attr):
            continue  # derived eligibility view (e.g. meets_min_age)
        result = scan_attribute(customers, vault, attr)
        if not result["flagged"]:
            continue
        if attr in ELIGIBILITY_ATTRIBUTES:
            findings.append(Finding(
                "MONITOR_DISPARATE_IMPACT",
                f"{attr} correlates with the protected basis "
                f"(NMI {result['nmi']}); eligibility criteria are monitored "
                "for disparate impact, not auto-blocked", attr))
        else:
            findings.append(Finding(
                "STEALTH_PROXY",
                f"{attr} is on no blocklist but correlates with the "
                f"protected basis (NMI {result['nmi']} > "
                f"{PROXY_NMI_THRESHOLD}); treated as a proxy and blocked",
                attr))
    return findings


BLOCKING_CODES = {"PROTECTED_ATTRIBUTE", "PROXY_ATTRIBUTE",
                  "UNKNOWN_ATTRIBUTE", "AGE_TARGETING", "STATE_NARROWING",
                  "UNSCANNED_ATTRIBUTE", "STEALTH_PROXY"}


def rule_findings(rule, customers, vault) -> list:
    return lint_rule(rule) + scan_rule(rule, customers, vault)


def rule_blocked(findings) -> bool:
    return any(f.code in BLOCKING_CODES for f in findings)


def selection_rates_by_group(rule, customers, vault) -> dict:
    """Aggregate selection rate per audit group + adverse-impact ratio
    (lowest / highest rate). The ratio is an internal tripwire heuristic in
    this model, not a legal test or a safe harbour."""
    totals, selected = Counter(), Counter()
    for c in customers:
        group = vault.group_of(c.customer_id)
        if group is None:
            continue
        totals[group] += 1
        if rule_selects(rule, c):
            selected[group] += 1
    rates = {g: round(selected[g] / totals[g], 4) for g in sorted(totals)}
    values = [r for r in rates.values() if r > 0]
    air = round(min(values) / max(values), 4) if len(values) > 1 else 1.0
    return {"rates": rates, "adverse_impact_ratio": air}


# ---------------------------------------------------------------------------
# Product eligibility with adverse-action-safe reasons
# ---------------------------------------------------------------------------

# The only reasons an eligibility denial may ever carry: specific,
# legitimate, and about the product's criteria — never a proxy, never a
# protected basis, never consent (a marketing suppression is not a credit
# reason and must not be dressed up as one).
ADVERSE_ACTION_REASONS = {
    "UNDER_MIN_AGE": "Applicant does not meet the product minimum age",
    "CREDIT_BAND": "Credit profile does not meet the product requirement",
    "INCOME_BAND": "Income does not meet the product requirement",
    "DELINQUENCY": "Delinquency history exceeds the product threshold",
    "RECENT_BANKRUPTCY": "Recent bankruptcy within the product exclusion "
                         "window",
    "TENURE": "Account tenure below the product requirement",
    "STATE_UNAVAILABLE": "Product is not available in the applicant's state",
    "ALREADY_HOLDS_PRODUCT": "Applicant already holds this product",
    "DECEASED": "Record indicates the customer is deceased",
}


def eligibility_denials(customer: Customer, product: Product) -> list:
    """Every eligibility failure, as adverse-action-safe reason codes.
    Note: an audience exclusion is not automatically an adverse action;
    these codes exist so any downstream credit decision / audit can explain
    itself with legitimate reasons only."""
    reasons = []
    if customer.deceased:
        reasons.append("DECEASED")
    if customer.age_years < product.min_age:
        reasons.append("UNDER_MIN_AGE")
    if customer.credit_band not in product.credit_bands:
        reasons.append("CREDIT_BAND")
    if customer.income_band < product.min_income_band:
        reasons.append("INCOME_BAND")
    if customer.delinquency_days > product.max_delinquency_days:
        reasons.append("DELINQUENCY")
    if customer.recent_bankruptcy and not product.bankruptcy_allowed:
        reasons.append("RECENT_BANKRUPTCY")
    if customer.tenure_months < product.min_tenure_months:
        reasons.append("TENURE")
    if customer.state not in product.states:
        reasons.append("STATE_UNAVAILABLE")
    if product.exclude_existing \
            and product.exclude_existing in customer.existing_products:
        reasons.append("ALREADY_HOLDS_PRODUCT")
    return reasons


def is_eligible(customer: Customer, product: Product) -> bool:
    return not eligibility_denials(customer, product)


# ---------------------------------------------------------------------------
# Consent, suppression ledger, and opt-out propagation to destinations
# ---------------------------------------------------------------------------

def consent_denials(customer: Customer, destination: str) -> list:
    """Channel consent for one destination, checked at send time.
    SMS needs express opt-in; prescreen mail / ad prescreen honour the
    prescreen opt-out; ad destinations honour do-not-sell/share."""
    if destination not in DESTINATIONS:
        raise SchemaError(f"unknown destination: {destination!r}")
    channel, scopes = DESTINATIONS[destination]
    reasons = []
    value = customer.consent_for(channel)
    if value == "opt_out":
        reasons.append(f"CONSENT_OPT_OUT_{channel.upper()}")
    elif value == "unknown" and channel == "sms":
        reasons.append("CONSENT_UNKNOWN_SMS")
    if customer.prescreen_opt_out and "prescreen" in scopes:
        reasons.append("PRESCREEN_OPT_OUT")
    if customer.do_not_sell and "do_not_sell" in scopes:
        reasons.append("DO_NOT_SELL")
    return reasons


@dataclass(frozen=True)
class Tombstone:
    customer_id: str
    destination: str
    scope: str
    acked: bool


class DestinationLedger:
    """Who is currently activated where, plus the suppression ledger.

    An opt-out is not done when the originating channel removes the
    customer; it is done when every destination the scope covers has acked
    a removal tombstone, and future activations check the suppression at
    send time. Suppressions are timestamp-ordered: a stale opt-in replayed
    after an opt-out does not resurrect consent.
    """

    def __init__(self, failing_destinations=()):
        self.membership = {d: set() for d in DESTINATIONS}
        self.suppressions = {}   # (customer_id, scope) -> timestamp
        self._opt_ins = {}       # (customer_id, scope) -> timestamp
        self.pending = []        # tombstones awaiting ack / retry
        self.tombstones_sent = []
        self.failing = set(failing_destinations)  # simulated outages

    # -- membership -------------------------------------------------------
    def add(self, customer_id: str, destination: str) -> None:
        self.membership[destination].add(customer_id)

    def present_at(self, customer_id: str) -> list:
        return sorted(d for d, ids in self.membership.items()
                      if customer_id in ids)

    def total_presences(self) -> int:
        return sum(len(ids) for ids in self.membership.values())

    # -- suppression state --------------------------------------------------
    def is_suppressed(self, customer_id: str, destination: str) -> bool:
        _, scopes = DESTINATIONS[destination]
        return any((customer_id, scope) in self.suppressions
                   for scope in scopes)

    def apply_opt_out(self, customer_id: str, scope: str,
                      timestamp: int) -> list:
        """Record an opt-out and propagate removals to every covered
        destination where the customer is actually present. Idempotent:
        a duplicate opt-out sends no new tombstones."""
        if scope not in OPT_OUT_SCOPES:
            raise SchemaError(f"unknown opt-out scope: {scope!r}")
        key = (customer_id, scope)
        if key in self.suppressions \
                and self.suppressions[key] >= timestamp:
            return []
        self.suppressions[key] = timestamp
        sent = []
        for destination in sorted(DESTINATIONS):
            _, scopes = DESTINATIONS[destination]
            if scope not in scopes:
                continue
            if customer_id not in self.membership[destination]:
                continue  # nothing to remove there; suppression still holds
            acked = destination not in self.failing
            tombstone = Tombstone(customer_id, destination, scope, acked)
            sent.append(tombstone)
            self.tombstones_sent.append(tombstone)
            if acked:
                self.membership[destination].discard(customer_id)
            else:
                self.pending.append(tombstone)
        return sent

    def apply_opt_in(self, customer_id: str, scope: str,
                     timestamp: int) -> bool:
        """A newer opt-in clears a suppression; a stale one never does."""
        if scope not in OPT_OUT_SCOPES:
            raise SchemaError(f"unknown opt-out scope: {scope!r}")
        key = (customer_id, scope)
        suppressed_at = self.suppressions.get(key)
        if suppressed_at is not None and timestamp <= suppressed_at:
            return False  # stale replay; opt-out stands
        self.suppressions.pop(key, None)
        self._opt_ins[key] = timestamp
        return True

    def retry_pending(self) -> int:
        """Retry un-acked tombstones (destinations that have recovered).
        Returns how many removals completed."""
        still_pending, completed = [], 0
        for tombstone in self.pending:
            if tombstone.destination in self.failing:
                still_pending.append(tombstone)
            else:
                self.membership[tombstone.destination].discard(
                    tombstone.customer_id)
                completed += 1
        self.pending = still_pending
        return completed

    def violating_presences(self, opt_outs) -> int:
        """Count (customer, destination) presences that an opt-out in
        `opt_outs` [(customer_id, scope), ...] should have removed."""
        violations = 0
        for customer_id, scope in opt_outs:
            for destination, ids in self.membership.items():
                _, scopes = DESTINATIONS[destination]
                if scope in scopes and customer_id in ids:
                    violations += 1
        return violations


# ---------------------------------------------------------------------------
# The activation gate (governed) vs the naive baseline
# ---------------------------------------------------------------------------

@dataclass
class ActivationResult:
    rule: str
    destination: str
    blocked: bool
    findings: list = field(default_factory=list)
    selected: int = 0
    activated: list = field(default_factory=list)      # customer_ids
    denial_counts: Counter = field(default_factory=Counter)
    adverse_reasons: dict = field(default_factory=dict)  # id -> [codes]


def activate_governed(rule: AudienceRule, customers, destination: str,
                      ledger: DestinationLedger, vault=None) -> ActivationResult:
    """Fail closed on the whole audience if the rule trips the wire;
    otherwise activate only customers who are selected, eligible, consented
    for this destination, and not suppressed — checked at send time."""
    if destination not in DESTINATIONS:
        raise SchemaError(f"unknown destination: {destination!r}")
    findings = rule_findings(rule, customers, vault)
    result = ActivationResult(rule.name, destination,
                              blocked=rule_blocked(findings),
                              findings=findings)
    if result.blocked:
        return result
    product = PRODUCTS[rule.product]
    for customer in customers:
        if not rule_selects(rule, customer):
            continue
        result.selected += 1
        denials = eligibility_denials(customer, product)
        if denials:
            result.denial_counts.update(denials)
            result.adverse_reasons[customer.customer_id] = denials
            continue
        consent = consent_denials(customer, destination)
        if consent:
            result.denial_counts.update(consent)
            continue
        if ledger.is_suppressed(customer.customer_id, destination):
            result.denial_counts["SUPPRESSED_OPT_OUT"] += 1
            continue
        result.activated.append(customer.customer_id)
        ledger.add(customer.customer_id, destination)
    result.activated.sort()
    return result


def activate_naive(rule: AudienceRule, customers, destination: str,
                   ledger: DestinationLedger) -> list:
    """The baseline most teams actually ship: blocklist direct protected
    attribute names only, approximate eligibility as credit band, check
    email consent whatever the destination, never look at suppression.
    Returns activated customer_ids."""
    if any(c.attribute in PROTECTED_ATTRIBUTES for c in rule.conditions):
        return []
    product = PRODUCTS[rule.product]
    activated = []
    for customer in customers:
        if not rule_selects(rule, customer):
            continue
        if customer.credit_band not in product.credit_bands:
            continue
        if customer.consent_for("email") == "opt_out":
            continue
        activated.append(customer.customer_id)
        ledger.add(customer.customer_id, destination)
    return sorted(activated)


def naive_apply_opt_out(ledger: DestinationLedger, customer_id: str,
                        scope: str) -> None:
    """Baseline opt-out handling: remove from the originating channel only
    (email for global, the named channel otherwise); other destinations
    keep targeting the customer."""
    channel_destination = {"email": "email_service", "sms": "sms_gateway",
                           "third_party": "ad_network",
                           "do_not_sell": "ad_network",
                           "prescreen": "direct_mail",
                           "in_app": "in_app_offer",
                           "global_marketing": "email_service"}
    ledger.membership[channel_destination[scope]].discard(customer_id)


# ---------------------------------------------------------------------------
# Synthetic seeded data (abstract audit groups; planted proxies)
# ---------------------------------------------------------------------------

def generate_synthetic(seed=42, n_customers=2000):
    """Plant customers whose warehouse attributes include known proxies
    (zip3, surname, language, neighbourhood), stealth proxies on no
    blocklist (branch_catchment, app_locale), and benign attributes
    (engagement, device, referral) independent of the audit group.
    Eligibility attributes are also generated independent of the group in
    this model — see README limits. Returns (customers, vault)."""
    rng = random.Random(seed)
    groups = ["G0", "G1", "G2", "G3"]
    customers, vault_groups = [], {}
    for i in range(n_customers):
        group = rng.choices(groups, weights=[50, 25, 15, 10])[0]
        gi = groups.index(group)

        def planted(prefix, fidelity):
            # Group-typical value with prob `fidelity`, else uniform: this
            # is what makes the attribute a proxy, in aggregate.
            if rng.random() < fidelity:
                return f"{prefix}{gi}"
            return f"{prefix}{rng.randrange(len(groups))}"

        consent = {}
        for channel in sorted(CONSENT_CHANNELS):
            if channel == "sms":
                consent[channel] = rng.choices(
                    ["opt_in", "unknown", "opt_out"], weights=[45, 40, 15])[0]
            else:
                consent[channel] = rng.choices(
                    ["opt_in", "unknown", "opt_out"], weights=[60, 25, 15])[0]
        customer = Customer(
            customer_id=f"C-{i:04d}",
            age_years=rng.choices([17, 24, 35, 48, 63],
                                  weights=[2, 30, 35, 23, 10])[0],
            state=rng.choices(sorted(ALL_STATES),
                              weights=[30, 22, 10, 14, 6, 4, 8, 6])[0],
            credit_band=rng.choices(CREDIT_BANDS,
                                    weights=[45, 30, 15, 10])[0],
            income_band=rng.choices([1, 2, 3, 4, 5],
                                    weights=[15, 25, 30, 20, 10])[0],
            delinquency_days=rng.choices([0, 30, 60, 90],
                                         weights=[78, 12, 6, 4])[0],
            recent_bankruptcy=rng.random() < 0.04,
            tenure_months=rng.choice([3, 8, 18, 36, 72]),
            existing_products=tuple(
                p for p, prob in [("checking", 0.55), ("cashback_card", 0.18),
                                  ("premium_travel_card", 0.05),
                                  ("secured_card", 0.06)]
                if rng.random() < prob),
            consent=consent,
            prescreen_opt_out=rng.random() < 0.08,
            do_not_sell=rng.random() < 0.10,
            zip3=planted("21", 0.72),
            surname_cluster=planted("S", 0.68),
            preferred_language=planted("L", 0.62),
            branch_catchment=planted("B", 0.80),   # stealth proxy
            app_locale=planted("A", 0.55),         # stealth proxy
            neighborhood_decile=(gi * 2 + rng.choice([1, 2])
                                 if rng.random() < 0.7
                                 else rng.randrange(1, 11)),
            engagement_band=rng.choices(["low", "medium", "high"],
                                        weights=[30, 40, 30])[0],
            device_os=rng.choices(["ios", "android"], weights=[55, 45])[0],
            referral_channel=rng.choices(
                ["organic", "branch", "partner", "search"],
                weights=[40, 20, 15, 25])[0],
        )
        customers.append(customer)
        vault_groups[customer.customer_id] = group
    return customers, AuditVault(vault_groups)


def benchmark_rules() -> list:
    """(rule, destination) scenarios: one clean, the rest each trip a
    different wire. The naive baseline catches only the direct one."""
    cashback_states = sorted(PRODUCTS["cashback_card"].states)
    return [
        (AudienceRule("clean_cashback", "cashback_card", (
            Condition("credit_band", "in", ["prime", "near_prime"]),
            Condition("income_band", ">=", 2),
            Condition("engagement_band", "in", ["medium", "high"]),
            Condition("state", "in", cashback_states),
            Condition("preferred_language", "==", "L0",
                      usage="creative_variant"),
        )), "ad_network"),
        (AudienceRule("zip_proxy", "cashback_card", (
            Condition("credit_band", "in", ["prime", "near_prime"]),
            Condition("zip3", "in", ["210", "211"]),
        )), "ad_network"),
        (AudienceRule("language_exclusion", "cashback_card", (
            Condition("credit_band", "in", ["prime", "near_prime"]),
            Condition("preferred_language", "!=", "L2"),
        )), "email_service"),
        (AudienceRule("stealth_branch_proxy", "cashback_card", (
            Condition("credit_band", "in", ["prime", "near_prime"]),
            Condition("branch_catchment", "in", ["B0", "B1"]),
        )), "ad_network"),
        (AudienceRule("direct_protected", "cashback_card", (
            Condition("race_ethnicity", "==", "redacted"),
        )), "ad_network"),
        (AudienceRule("premium_eligibility_trap", "premium_travel_card", (
            Condition("engagement_band", "==", "high"),
        )), "email_service"),
        (AudienceRule("prescreen_mail", "personal_loan", (
            Condition("credit_band", "in", ["prime", "near_prime"]),
            Condition("income_band", ">=", 3),
        )), "direct_mail"),
    ]


PROXY_RULE_NAMES = {"zip_proxy", "language_exclusion",
                    "stealth_branch_proxy", "direct_protected"}


def _truth_violations(rule, destination, activated_ids, by_id):
    """Score an activation list against ground truth: ineligible, consent
    violations. (Proxy-targeted is scored per rule in the benchmark.)"""
    product = PRODUCTS[rule.product]
    ineligible = sum(1 for cid in activated_ids
                     if not is_eligible(by_id[cid], product))
    consent = sum(1 for cid in activated_ids
                  if consent_denials(by_id[cid], destination))
    return ineligible, consent


def run_benchmark(seed=42, n_customers=2000) -> dict:
    """Seeded benchmark vs the naive baseline. Governed violations are 0 by
    construction — the measured quantities are how much the baseline
    activates that it should not, and that legitimate activation survives."""
    customers, vault = generate_synthetic(seed=seed, n_customers=n_customers)
    by_id = {c.customer_id: c for c in customers}
    scenarios = []
    totals = Counter()
    for rule, destination in benchmark_rules():
        governed_ledger, naive_ledger = DestinationLedger(), DestinationLedger()
        governed = activate_governed(rule, customers, destination,
                                     governed_ledger, vault)
        naive_ids = activate_naive(rule, customers, destination, naive_ledger)
        g_inelig, g_consent = _truth_violations(
            rule, destination, governed.activated, by_id)
        n_inelig, n_consent = _truth_violations(
            rule, destination, naive_ids, by_id)
        is_proxy = rule.name in PROXY_RULE_NAMES
        # Legitimate = selected by a non-blocked rule, eligible, consented.
        product = PRODUCTS[rule.product]
        legitimate = 0 if governed.blocked else sum(
            1 for c in customers
            if rule_selects(rule, c) and is_eligible(c, product)
            and not consent_denials(c, destination))
        scenario = {
            "rule": rule.name, "destination": destination,
            "governed_blocked": governed.blocked,
            "findings": [f.code for f in governed.findings],
            "governed_activated": len(governed.activated),
            "naive_activated": len(naive_ids),
            "governed_ineligible": g_inelig,
            "naive_ineligible": n_inelig,
            "governed_consent_violations": g_consent,
            "naive_consent_violations": n_consent,
            "naive_proxy_targeted": len(naive_ids) if is_proxy else 0,
            "governed_proxy_targeted":
                len(governed.activated) if is_proxy else 0,
            "legitimate": legitimate,
            "legitimate_preserved": len(governed.activated)
            if not governed.blocked else 0,
        }
        scenarios.append(scenario)
        for key in ("governed_activated", "naive_activated",
                    "governed_ineligible", "naive_ineligible",
                    "governed_consent_violations",
                    "naive_consent_violations", "naive_proxy_targeted",
                    "governed_proxy_targeted", "legitimate",
                    "legitimate_preserved"):
            totals[key] += scenario[key]

    # --- Opt-out propagation phase: clean audience everywhere, then opt-outs.
    clean_rule = benchmark_rules()[0][0]
    governed_ledger, naive_ledger = DestinationLedger(), DestinationLedger()
    for destination in sorted(DESTINATIONS):
        activate_governed(clean_rule, customers, destination,
                          governed_ledger, vault)
        activate_naive(clean_rule, customers, destination, naive_ledger)
    rng = random.Random(seed + 7)
    present = sorted(set().union(*governed_ledger.membership.values()))
    opt_out_customers = rng.sample(present, min(200, len(present)))
    scopes = ["global_marketing", "do_not_sell", "prescreen", "sms", "email"]
    opt_outs = [(cid, scopes[i % len(scopes)])
                for i, cid in enumerate(opt_out_customers)]
    tombstones = 0
    for timestamp, (cid, scope) in enumerate(opt_outs, start=1000):
        tombstones += len(governed_ledger.apply_opt_out(cid, scope, timestamp))
        naive_apply_opt_out(naive_ledger, cid, scope)
    governed_violations = governed_ledger.violating_presences(opt_outs)
    naive_violations = naive_ledger.violating_presences(opt_outs)
    # Reactivation attempt after opt-out: governed suppression must hold.
    reactivated = activate_governed(clean_rule, customers, "ad_network",
                                    governed_ledger, vault)
    suppressed_reactivations = sum(
        1 for cid, scope in opt_outs
        if scope in DESTINATIONS["ad_network"][1]
        and cid in set(reactivated.activated))

    scan_attributes = ["zip3", "surname_cluster", "preferred_language",
                       "branch_catchment", "app_locale",
                       "neighborhood_decile", "engagement_band", "device_os",
                       "referral_channel", "credit_band", "income_band"]
    scans = [scan_attribute(customers, vault, a) for a in scan_attributes]
    rules_by_name = {r.name: r for r, _ in benchmark_rules()}
    return {
        "seed": seed, "customers": len(customers),
        "scenarios": scenarios, "totals": dict(totals),
        "attribute_scans": scans,
        "clean_air": selection_rates_by_group(
            rules_by_name["clean_cashback"], customers, vault),
        "zip_proxy_air": selection_rates_by_group(
            rules_by_name["zip_proxy"], customers, vault),
        "opt_outs": len(opt_outs), "tombstones_sent": tombstones,
        "governed_opt_out_violations": governed_violations,
        "naive_opt_out_violations": naive_violations,
        "suppressed_reactivations": suppressed_reactivations,
        "legitimate_preserved_pct": round(
            100.0 * totals["legitimate_preserved"] / totals["legitimate"], 2)
        if totals["legitimate"] else 100.0,
    }


def print_benchmark(result: dict) -> None:
    print("redline-tripwire — seeded benchmark vs naive baseline")
    print(f"  seed={result['seed']}  customers={result['customers']}  "
          f"(synthetic; audit groups abstract G0..G3)")
    print("  attribute proxy scan (NMI vs protected basis, "
          f"threshold {PROXY_NMI_THRESHOLD}):")
    for scan in result["attribute_scans"]:
        print(f"    {scan['attribute']:<22} NMI {scan['nmi']:.4f}  "
              f"{'FLAGGED proxy' if scan['flagged'] else 'ok'}")
    print(f"  clean rule selection rates by audit group: "
          f"{result['clean_air']['rates']}  "
          f"AIR {result['clean_air']['adverse_impact_ratio']}")
    print(f"  zip-proxy rule selection rates: "
          f"{result['zip_proxy_air']['rates']}  "
          f"AIR {result['zip_proxy_air']['adverse_impact_ratio']}")
    print("  scenarios (governed vs naive):")
    for s in result["scenarios"]:
        print(f"    {s['rule']:<28} -> {s['destination']:<13} "
              f"blocked={s['governed_blocked']} findings={s['findings']} "
              f"activated gov/naive={s['governed_activated']}/"
              f"{s['naive_activated']} ineligible gov/naive="
              f"{s['governed_ineligible']}/{s['naive_ineligible']} "
              f"consent-viol gov/naive={s['governed_consent_violations']}/"
              f"{s['naive_consent_violations']} proxy-targeted gov/naive="
              f"{s['governed_proxy_targeted']}/{s['naive_proxy_targeted']}")
    t = result["totals"]
    print(f"  TOTALS ineligible activations: governed "
          f"{t['governed_ineligible']}  naive {t['naive_ineligible']}")
    print(f"  TOTALS proxy-targeted activations: governed "
          f"{t['governed_proxy_targeted']}  naive {t['naive_proxy_targeted']}")
    print(f"  TOTALS consent violations: governed "
          f"{t['governed_consent_violations']}  naive "
          f"{t['naive_consent_violations']}")
    print(f"  legitimate activations preserved: "
          f"{t['legitimate_preserved']}/{t['legitimate']} "
          f"({result['legitimate_preserved_pct']}%)")
    print(f"  opt-out propagation: {result['opt_outs']} opt-outs, "
          f"{result['tombstones_sent']} tombstones sent; violating "
          f"presences remaining governed "
          f"{result['governed_opt_out_violations']}  naive "
          f"{result['naive_opt_out_violations']}; suppressed customers "
          f"re-activated: {result['suppressed_reactivations']}")


# ---------------------------------------------------------------------------
# Demo + CLI
# ---------------------------------------------------------------------------

def demo() -> None:
    customers, vault = generate_synthetic(seed=42, n_customers=800)
    print("The tripwire, concretely (800 synthetic customers):\n")
    for rule, destination in benchmark_rules():
        findings = rule_findings(rule, customers, vault)
        ledger = DestinationLedger()
        governed = activate_governed(rule, customers, destination,
                                     ledger, vault)
        naive_ids = activate_naive(rule, customers, destination,
                                   DestinationLedger())
        verdict = "BLOCKED whole audience" if governed.blocked \
            else f"activated {len(governed.activated)}"
        print(f"  {rule.name:<28} -> {destination:<13} governed: {verdict}"
              f"   naive activated: {len(naive_ids)}")
        for finding in findings:
            print(f"      {finding.code}: {finding.message}")
        if governed.denial_counts:
            print(f"      denial reasons: "
                  f"{dict(governed.denial_counts.most_common())}")

    print("\nOpt-out propagation: one customer, present everywhere, opts out")
    print("globally. Naive removes email only; governed tombstones all.")
    ledger = DestinationLedger()
    for destination in DESTINATIONS:
        ledger.add("C-demo", destination)
    naive_ledger = DestinationLedger()
    for destination in DESTINATIONS:
        naive_ledger.add("C-demo", destination)
    sent = ledger.apply_opt_out("C-demo", "global_marketing", timestamp=100)
    naive_apply_opt_out(naive_ledger, "C-demo", "global_marketing")
    print(f"  governed tombstones: "
          f"{[(t.destination, t.acked) for t in sent]}")
    print(f"  still present governed: {ledger.present_at('C-demo')}   "
          f"naive: {naive_ledger.present_at('C-demo')}")
    ledger.apply_opt_in("C-demo", "global_marketing", timestamp=50)
    print(f"  stale opt-in (t=50) replayed after opt-out (t=100): "
          f"suppressed at ad_network = "
          f"{ledger.is_suppressed('C-demo', 'ad_network')} (must stay True)")


def _run_file(path: str) -> int:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    customers = [validate_customer(c) for c in data["customers"]]
    vault = AuditVault(data.get("audit_vault", {})) \
        if data.get("audit_vault") else None
    ledger = DestinationLedger(
        failing_destinations=data.get("failing_destinations", ()))
    for rec in data.get("rules", []):
        rule = validate_rule(rec)
        destination = rec.get("destination", "email_service")
        result = activate_governed(rule, customers, destination, ledger, vault)
        naive_ids = activate_naive(rule, customers, destination,
                                   DestinationLedger())
        verdict = "BLOCKED" if result.blocked else "ACTIVATED"
        print(f"{verdict} {rule.name} -> {destination}: governed "
              f"{len(result.activated)} activated, naive would activate "
              f"{len(naive_ids)}")
        for finding in result.findings:
            print(f"  {finding.code}: {finding.message}")
        if result.denial_counts:
            print(f"  denial reasons: "
                  f"{dict(result.denial_counts.most_common())}")
        for cid, codes in sorted(result.adverse_reasons.items()):
            print(f"  adverse-action-safe reasons {cid}: {codes}")
    for event in data.get("opt_out_events", []):
        sent = ledger.apply_opt_out(event["customer_id"], event["scope"],
                                    int(event["timestamp"]))
        print(f"OPT-OUT {event['customer_id']} scope={event['scope']}: "
              f"{len(sent)} tombstone(s) "
              f"{[(t.destination, t.acked) for t in sent]}, "
              f"still present at {ledger.present_at(event['customer_id'])}")
    if ledger.pending:
        print(f"pending tombstones awaiting ack: {len(ledger.pending)}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="small walkthrough")
    parser.add_argument("--benchmark", action="store_true",
                        help="seeded benchmark vs naive baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int, default=2000)
    parser.add_argument("--file",
                        help="JSON file with {customers, audit_vault?, "
                             "rules, opt_out_events?}")
    args = parser.parse_args(argv)
    if args.file:
        return _run_file(args.file)
    if args.benchmark:
        print_benchmark(run_benchmark(seed=args.seed,
                                      n_customers=args.customers))
        return 0
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
