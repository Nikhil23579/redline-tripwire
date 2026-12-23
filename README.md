# redline-tripwire

Hunting one specific failure mode in bank audience activation:
**ineligible or proxy-targeted customers activated to ad destinations.**
The audience rule never names a protected class — it selects on ZIP,
surname cluster, preferred language, branch catchment, or app locale — so
a blocklist that only looks for direct protected attributes waves it
through, and the segment quietly reconstructs race / national origin /
sex / marital status / age. In the same sync, customers who fail product
eligibility (delinquency, recent bankruptcy, already holding the card,
wrong state) and customers who opted out on one channel get activated on
another, because eligibility was approximated as "credit band looks
fine" and the opt-out only removed them from the channel they opted out
on.

redline-tripwire is the gate in front of activation, modelling the
concepts an Adobe Experience Platform / Real-Time CDP / Journey
Optimizer consultant configures — audience rules, consent, destination
activation, suppression — with the banking controls layered on top: rule
linting against known proxies, a statistical scan that catches stealth
proxies on no blocklist, full product-eligibility checks with
adverse-action-safe reason codes, and opt-out propagation to every
destination. Stdlib-only Python, synthetic seeded data.

**This is not Adobe software.** It makes no Adobe API calls and uses no
employer, customer, or financial data. It simulates the *concepts* an
AEP/RTCDP/AJO consultant works with, so the logic can be run, tested,
and explained in an interview. The eligibility, consent, ECOA/Reg-B-
style, and FCRA-prescreen-style rules are a simplified local model, not
legal advice and not a compliance determination.

## Run it

```bash
python3 redline_tripwire.py --demo        # the tripwire, concretely
python3 redline_tripwire.py --benchmark   # seeded benchmark vs baseline
python3 redline_tripwire.py --file sample_audiences.json
python3 -m unittest test_redline_tripwire -v   # 43 tests, stdlib only
```

No dependencies, no network, no API key. Python 3.10+.

## The failure mode, concretely

From `--demo` (800 synthetic customers). The naive baseline — direct-
attribute blocklist, credit-band-only eligibility, email consent checked
whatever the destination — activates hundreds of people per rule. The
gate blocks the proxy audiences whole and filters the rest:

```
clean_cashback               -> ad_network    governed: activated 180   naive activated: 305
zip_proxy                    -> ad_network    governed: BLOCKED whole audience   naive activated: 345
language_exclusion           -> email_service governed: BLOCKED whole audience   naive activated: 405
stealth_branch_proxy         -> ad_network    governed: BLOCKED whole audience   naive activated: 352
direct_protected             -> ad_network    governed: BLOCKED whole audience   naive activated: 0
premium_eligibility_trap     -> email_service governed: activated 10   naive activated: 86
prescreen_mail               -> direct_mail   governed: activated 97   naive activated: 318
```

`stealth_branch_proxy` is the interesting one: `branch_catchment` is on
no blocklist and passes static lint, but correlates with the protected
basis in the fairness-audit vault (NMI 0.56), so the statistical scan
blocks it. And one global opt-out from a customer present at all five
destinations: governed sends 5 removal tombstones and leaves them
nowhere; naive removes email only and leaves them at the other four.

## What it does

- **Rule linting, fail closed on the whole audience** — protected
  attributes, known proxies (ZIP, surname/first-name cluster,
  neighbourhood decile, age bracket), and unknown attributes block the
  rule, *including negated exclusions* (`zip3 NOT in …` is still
  targeting). All findings are reported, no short-circuit. Context
  matters: state for product availability is allowed but narrowing
  below availability blocks; preferred language may choose the creative
  variant after selection but never select or exclude; age may only
  express a minimum-age check.
- **Statistical proxy scan** — unreviewed and targeting attributes must
  pass a normalised-mutual-information scan against protected-class
  data held in a separate **audit vault**: abstract synthetic groups,
  never a field on the customer record (the schema rejects it), never
  read by any decision about a person, aggregate output only. Above
  NMI 0.08 a targeting attribute is treated as a proxy and blocked; an
  *eligibility* attribute above threshold is a monitor finding, not an
  auto-block — credit criteria need a legitimate-business-need /
  less-discriminatory-alternative analysis, not a tripwire. No audit
  data (or <100 customers) means unreviewed attributes fail closed:
  unscanned is not safe.
- **Product eligibility with adverse-action-safe reasons** — five
  products (cashback / premium travel / secured cards, personal loan,
  checking bonus), each with minimum age, credit band, income band,
  delinquency cap, bankruptcy window, tenure, state availability, and
  already-holds exclusion. Every denial carries specific reason codes
  from a fixed legitimate catalogue — never a proxy, never consent
  dressed up as a credit reason. (An audience exclusion is not
  automatically an adverse action; the codes exist so any downstream
  credit decision or audit can explain itself legitimately.)
- **Consent per destination, checked at send time** — SMS needs express
  opt-in, prescreen mail and ad prescreen honour the prescreen opt-out,
  ad destinations honour do-not-sell/share, channel opt-outs are
  destination-specific.
- **Opt-out propagation** — an opt-out emits removal tombstones to
  *every* destination its scope covers (global → all five, do-not-sell
  → ad network, prescreen → direct mail + ad, …), with ack tracking,
  retry of un-acked tombstones after a destination outage, idempotent
  duplicates, and a timestamp-ordered suppression ledger: a stale
  opt-in replayed after an opt-out never resurrects consent, and future
  activations check suppression at send time.
- **Fairness measurement** — aggregate selection rates per audit group
  and an adverse-impact ratio per rule, as an internal tripwire
  heuristic (not a legal test or safe harbour).

## Measured against the naive baseline

Seeded synthetic benchmark (`--benchmark`, seed 42): 2,000 customers
with planted known proxies, stealth proxies, and benign attributes, and
7 audience scenarios. The baseline is what most teams actually ship:
blocklist direct protected names only, approximate eligibility as
credit band, check email consent for every destination, remove opt-outs
from the originating channel only. Counts are activation *instances*
across the 7 scenarios (a customer can appear in several). Governed
violations are 0 by construction; the measured quantities are how much
the baseline activates that it should not, and that legitimate
activation survives.

Proxy scan (NMI vs protected basis, threshold 0.08): `branch_catchment`
0.5603, `zip3` 0.4392, `surname_cluster` 0.3834,
`neighborhood_decile` 0.3493, `preferred_language` 0.3300, `app_locale`
0.2553 — all flagged. Benign controls pass: `engagement_band` 0.0010,
`device_os` 0.0004, `referral_channel` 0.0017, `credit_band` 0.0021,
`income_band` 0.0020. Selection rates by audit group: clean rule AIR
0.9374; zip-proxy rule AIR 0.1247.

| Metric (activation instances) | redline-tripwire | Naive baseline |
| --- | ---: | ---: |
| Proxy-targeted activations (zip / language / stealth-branch rules) | **0** (3 audiences blocked whole) | **2,795** |
| Ineligible activations (delinquency, bankruptcy, already-holds, state, …) | **0** | **2,110** |
| Consent violations (prescreen opt-out, do-not-sell, wrong-channel consent) | **0** | **922** |
| Legitimate activations preserved (clean scenarios) | 706/706 (100%) | — |
| Opt-outs propagated (200 opt-outs, 292 tombstones) — violating presences left | **0** | **183** |
| Suppressed customers re-activated on next sync | **0** | — (no suppression ledger) |

The one scenario the baseline gets right is `direct_protected` — both
activate 0 — which is exactly the point: naming the protected class is
the only version of this failure a name blocklist catches.

Reproduce with `python3 redline_tripwire.py --benchmark` (also try
`--seed 7 --customers 1000`: 1,363 naive proxy-targeted, 982 ineligible,
462 consent violations, 161 opt-out presences left; governed 0,
legitimate preserved 350/350).

## Architecture

```
audience rule ──▶ lint (protected / known proxy / unknown / context)
              └─▶ statistical scan vs audit vault (stealth proxies)
                        │ any blocking finding ⇒ whole audience blocked
                        ▼
customers ──▶ selected? ─▶ eligible? (adverse-action-safe reasons)
                        ─▶ consented for this destination?
                        ─▶ suppressed? (opt-out ledger, send-time check)
                        ▼
              destinations (email, SMS, ad network, direct mail, in-app)
                        ▲
opt-out events ──▶ tombstones to every covered destination (ack + retry)
```

Single file, `redline_tripwire.py`; tests in
`test_redline_tripwire.py` (43 tests: lint incl. negation and context
rules, statistical scan incl. fail-closed cases, eligibility reasons,
consent, opt-out propagation/retry/stale opt-in, vault separation,
benchmark invariants, seeded reproducibility).

## Limits — say this in an interview

This is a local simulation of AEP/RTCDP/AJO activation *concepts* plus
banking fair-lending controls, not Adobe Experience Platform itself: no
Adobe API, no real audience/destination services, no real customer or
financial data — every record is synthetic and seeded, audit groups are
abstract labels, and the ECOA/FCRA-style rules are simplified models,
not legal advice. Honest limits of the approach itself: (1) the scan
only sees attributes it is told about and only one attribute at a time —
*combinations* of individually benign attributes can jointly
reconstruct a proxy, and a model score can encode one invisibly, which
is why real programmes pair this with model risk management and
outcome testing; (2) eligibility attributes are generated independent
of the audit group here, whereas real credit/income data correlates
with protected class through structural factors — this gate monitors
that (AIR reporting) but deliberately does not auto-block credit
criteria, because that decision needs disparate-impact analysis with
legitimate-business-need and less-discriminatory-alternative review,
which no threshold in this file performs; (3) NMI > 0.08 and the
adverse-impact ratio are screening heuristics, not legal standards —
passing them is not a safe harbour and failing them is not proof of
discrimination; (4) the vault separation is architectural in this
model, but in production it is an access-control, purpose-limitation,
and retention problem, and collecting protected-class data for auditing
has its own legal constraints; (5) destination acks are simulated — a
real ad platform may only confirm receipt, not deletion. What it does
show is the logic underneath: why a name blocklist cannot catch proxy
targeting, how a statistical tripwire plus fail-closed linting can,
why eligibility and consent must be checked per customer per
destination at send time, and how an opt-out is only done when every
covered destination has acked its removal.

## Skills this shows

Adobe Experience Platform / Real-Time CDP / Journey Optimizer concepts
(audience rules, consent, destination activation, suppression),
fair-lending-aware targeting controls (proxy detection, disparate-
impact monitoring, adverse-action reason discipline), opt-out
propagation, Python, unit testing, benchmarking against a baseline.
All are on the author's resume; no employer data, systems, or
proprietary configuration are used here.
