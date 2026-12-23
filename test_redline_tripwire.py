"""Tests for redline_tripwire. Stdlib unittest only.

Run: python3 -m unittest test_redline_tripwire -v
"""
import unittest

from redline_tripwire import (
    ADVERSE_ACTION_REASONS, PRODUCTS, AudienceRule, AuditVault, Condition,
    Customer, DestinationLedger, SchemaError, activate_governed,
    activate_naive, consent_denials, eligibility_denials, generate_synthetic,
    is_eligible, lint_rule, naive_apply_opt_out,
    normalised_mutual_information, rule_blocked, rule_findings, rule_selects,
    run_benchmark, scan_attribute, selection_rates_by_group,
    validate_customer, validate_rule,
)


def customer(**overrides):
    base = dict(customer_id="C-1", age_years=35, state="MD",
                credit_band="prime", income_band=4, delinquency_days=0,
                tenure_months=36, existing_products=("checking",),
                consent={c: "opt_in" for c in
                         ("email", "sms", "third_party", "direct_mail",
                          "in_app")})
    base.update(overrides)
    return Customer(**base)


def rule(*conditions, product="cashback_card", name="test_rule"):
    return AudienceRule(name, product, tuple(conditions))


def codes(findings):
    return [f.code for f in findings]


class TestLintTripwire(unittest.TestCase):
    def test_direct_protected_attribute_blocked(self):
        findings = lint_rule(rule(Condition("race_ethnicity", "==", "x")))
        self.assertIn("PROTECTED_ATTRIBUTE", codes(findings))
        self.assertTrue(rule_blocked(findings))

    def test_audit_group_can_never_be_a_rule_attribute(self):
        findings = lint_rule(rule(Condition("audit_group", "==", "G0")))
        self.assertIn("PROTECTED_ATTRIBUTE", codes(findings))

    def test_known_proxy_blocked(self):
        for attr in ("zip3", "surname_cluster", "neighborhood_decile",
                     "age_bracket"):
            findings = lint_rule(rule(Condition(attr, "in", ["x"])))
            self.assertIn("PROXY_ATTRIBUTE", codes(findings), attr)

    def test_negated_proxy_exclusion_still_blocked(self):
        # Excluding a proxy group is targeting, not a workaround.
        findings = lint_rule(rule(Condition("zip3", "not_in", ["212"])))
        self.assertIn("PROXY_ATTRIBUTE", codes(findings))

    def test_language_selection_blocked_creative_variant_allowed(self):
        selection = lint_rule(rule(
            Condition("preferred_language", "!=", "L2")))
        self.assertIn("PROXY_ATTRIBUTE", codes(selection))
        creative = lint_rule(rule(
            Condition("preferred_language", "==", "L0",
                      usage="creative_variant")))
        self.assertEqual(creative, [])

    def test_creative_variant_condition_never_selects(self):
        r = rule(Condition("preferred_language", "==", "L9",
                           usage="creative_variant"))
        self.assertTrue(rule_selects(r, customer(preferred_language="L0")))

    def test_unknown_attribute_fails_closed(self):
        findings = lint_rule(rule(Condition("mother_maiden_name", "==", "x")))
        self.assertIn("UNKNOWN_ATTRIBUTE", codes(findings))

    def test_age_minimum_allowed_age_targeting_blocked(self):
        self.assertEqual(lint_rule(rule(Condition("age_years", ">=", 18))), [])
        self.assertIn("AGE_TARGETING",
                      codes(lint_rule(rule(Condition("age_years", "<=", 40)))))
        self.assertIn("AGE_TARGETING",
                      codes(lint_rule(rule(Condition("age_years", ">=", 25)))))

    def test_state_availability_allowed_narrowing_blocked(self):
        states = sorted(PRODUCTS["cashback_card"].states)
        self.assertEqual(
            lint_rule(rule(Condition("state", "in", states))), [])
        self.assertIn("STATE_NARROWING",
                      codes(lint_rule(rule(Condition("state", "in", ["MD"])))))

    def test_clean_rule_passes_lint(self):
        r = rule(Condition("credit_band", "in", ["prime"]),
                 Condition("engagement_band", "==", "high"))
        self.assertEqual(lint_rule(r), [])

    def test_all_findings_reported_no_short_circuit(self):
        r = rule(Condition("zip3", "in", ["210"]),
                 Condition("surname_cluster", "==", "S1"),
                 Condition("sex", "==", "x"))
        self.assertEqual(len(lint_rule(r)), 3)


class TestStatisticalScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers, cls.vault = generate_synthetic(seed=42,
                                                      n_customers=2000)

    def test_planted_proxies_flagged_benign_not(self):
        for attr in ("zip3", "surname_cluster", "branch_catchment",
                     "app_locale"):
            self.assertTrue(
                scan_attribute(self.customers, self.vault, attr)["flagged"],
                attr)
        for attr in ("engagement_band", "device_os", "referral_channel",
                     "credit_band", "income_band"):
            self.assertFalse(
                scan_attribute(self.customers, self.vault, attr)["flagged"],
                attr)

    def test_stealth_proxy_blocked_by_scan_not_lint(self):
        r = rule(Condition("branch_catchment", "in", ["B0", "B1"]))
        self.assertEqual(lint_rule(r), [])  # on no blocklist
        findings = rule_findings(r, self.customers, self.vault)
        self.assertIn("STEALTH_PROXY", codes(findings))
        self.assertTrue(rule_blocked(findings))

    def test_unreviewed_without_audit_data_fails_closed(self):
        r = rule(Condition("app_locale", "==", "A0"))
        findings = rule_findings(r, self.customers, vault=None)
        self.assertIn("UNSCANNED_ATTRIBUTE", codes(findings))

    def test_unreviewed_with_tiny_sample_fails_closed(self):
        r = rule(Condition("app_locale", "==", "A0"))
        findings = rule_findings(r, self.customers[:10], self.vault)
        self.assertIn("UNSCANNED_ATTRIBUTE", codes(findings))

    def test_nmi_bounds(self):
        self.assertAlmostEqual(
            normalised_mutual_information([0, 0, 1, 1], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(
            normalised_mutual_information([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)

    def test_proxy_rule_selection_rates_skewed_clean_not(self):
        zip_rule = rule(Condition("zip3", "in", ["210", "211"]))
        clean = rule(Condition("engagement_band", "in", ["medium", "high"]))
        self.assertLess(
            selection_rates_by_group(zip_rule, self.customers,
                                     self.vault)["adverse_impact_ratio"],
            0.5)
        self.assertGreater(
            selection_rates_by_group(clean, self.customers,
                                     self.vault)["adverse_impact_ratio"],
            0.8)


class TestEligibility(unittest.TestCase):
    def test_eligible_customer_passes(self):
        self.assertTrue(is_eligible(customer(), PRODUCTS["cashback_card"]))

    def test_each_eligibility_failure_has_safe_reason(self):
        product = PRODUCTS["premium_travel_card"]
        cases = [
            (dict(age_years=17), "UNDER_MIN_AGE"),
            (dict(credit_band="near_prime"), "CREDIT_BAND"),
            (dict(income_band=2), "INCOME_BAND"),
            (dict(delinquency_days=30), "DELINQUENCY"),
            (dict(recent_bankruptcy=True), "RECENT_BANKRUPTCY"),
            (dict(tenure_months=3), "TENURE"),
            (dict(existing_products=("premium_travel_card",)),
             "ALREADY_HOLDS_PRODUCT"),
            (dict(deceased=True), "DECEASED"),
        ]
        for overrides, expected in cases:
            reasons = eligibility_denials(customer(**overrides), product)
            self.assertIn(expected, reasons, overrides)

    def test_state_unavailable(self):
        reasons = eligibility_denials(customer(state="OH"),
                                      PRODUCTS["personal_loan"])
        self.assertIn("STATE_UNAVAILABLE", reasons)

    def test_reasons_only_from_safe_catalogue(self):
        # No proxy / protected / consent reason can ever be emitted.
        messy = customer(age_years=16, credit_band="subprime", income_band=1,
                         delinquency_days=90, recent_bankruptcy=True,
                         state="OH", zip3="210", surname_cluster="S2")
        for product in PRODUCTS.values():
            for code in eligibility_denials(messy, product):
                self.assertIn(code, ADVERSE_ACTION_REASONS)

    def test_secured_card_admits_thin_file_and_bankruptcy(self):
        c = customer(credit_band="thin_file", income_band=1,
                     recent_bankruptcy=True, delinquency_days=60)
        self.assertTrue(is_eligible(c, PRODUCTS["secured_card"]))


class TestConsent(unittest.TestCase):
    def test_sms_requires_express_opt_in(self):
        c = customer(consent={"sms": "unknown"})
        self.assertIn("CONSENT_UNKNOWN_SMS", consent_denials(c, "sms_gateway"))
        c2 = customer(consent={"sms": "opt_in"})
        self.assertEqual(consent_denials(c2, "sms_gateway"), [])

    def test_prescreen_opt_out_blocks_mail_and_ad(self):
        c = customer(prescreen_opt_out=True)
        self.assertIn("PRESCREEN_OPT_OUT", consent_denials(c, "direct_mail"))
        self.assertIn("PRESCREEN_OPT_OUT", consent_denials(c, "ad_network"))
        self.assertEqual(consent_denials(c, "email_service"), [])

    def test_do_not_sell_blocks_ad_only(self):
        c = customer(do_not_sell=True)
        self.assertIn("DO_NOT_SELL", consent_denials(c, "ad_network"))
        self.assertEqual(consent_denials(c, "in_app_offer"), [])

    def test_channel_opt_out_is_destination_specific(self):
        c = customer(consent={"email": "opt_out", "third_party": "opt_in"})
        self.assertTrue(consent_denials(c, "email_service"))
        self.assertEqual(consent_denials(c, "ad_network"), [])


class TestOptOutPropagation(unittest.TestCase):
    def ledger_with(self, cid="C-1", failing=()):
        ledger = DestinationLedger(failing_destinations=failing)
        for destination in ("email_service", "sms_gateway", "ad_network",
                            "direct_mail", "in_app_offer"):
            ledger.add(cid, destination)
        return ledger

    def test_global_opt_out_removes_everywhere(self):
        ledger = self.ledger_with()
        sent = ledger.apply_opt_out("C-1", "global_marketing", 100)
        self.assertEqual(len(sent), 5)
        self.assertEqual(ledger.present_at("C-1"), [])

    def test_scoped_opt_out_removes_only_covered_destinations(self):
        ledger = self.ledger_with()
        ledger.apply_opt_out("C-1", "do_not_sell", 100)
        self.assertEqual(ledger.present_at("C-1"),
                         ["direct_mail", "email_service", "in_app_offer",
                          "sms_gateway"])
        ledger2 = self.ledger_with()
        ledger2.apply_opt_out("C-1", "prescreen", 100)
        self.assertNotIn("ad_network", ledger2.present_at("C-1"))
        self.assertNotIn("direct_mail", ledger2.present_at("C-1"))
        self.assertIn("email_service", ledger2.present_at("C-1"))

    def test_naive_opt_out_leaves_violating_presences(self):
        ledger = self.ledger_with()
        naive_apply_opt_out(ledger, "C-1", "global_marketing")
        self.assertEqual(
            ledger.violating_presences([("C-1", "global_marketing")]), 4)

    def test_opt_out_idempotent_and_suppression_sticky(self):
        ledger = self.ledger_with()
        ledger.apply_opt_out("C-1", "global_marketing", 100)
        self.assertEqual(
            ledger.apply_opt_out("C-1", "global_marketing", 100), [])
        self.assertTrue(ledger.is_suppressed("C-1", "ad_network"))

    def test_stale_opt_in_never_resurrects_newer_one_does(self):
        ledger = self.ledger_with()
        ledger.apply_opt_out("C-1", "email", 100)
        self.assertFalse(ledger.apply_opt_in("C-1", "email", 50))
        self.assertTrue(ledger.is_suppressed("C-1", "email_service"))
        self.assertTrue(ledger.apply_opt_in("C-1", "email", 150))
        self.assertFalse(ledger.is_suppressed("C-1", "email_service"))

    def test_unacked_tombstone_retries_after_recovery(self):
        ledger = self.ledger_with(failing=("ad_network",))
        sent = ledger.apply_opt_out("C-1", "global_marketing", 100)
        self.assertEqual(len(ledger.pending), 1)
        self.assertIn("ad_network", ledger.present_at("C-1"))
        self.assertFalse([t for t in sent
                          if t.destination == "ad_network"][0].acked)
        ledger.failing.clear()
        self.assertEqual(ledger.retry_pending(), 1)
        self.assertEqual(ledger.present_at("C-1"), [])

    def test_opt_out_for_absent_customer_still_suppresses_future(self):
        ledger = DestinationLedger()
        self.assertEqual(ledger.apply_opt_out("C-9", "prescreen", 100), [])
        self.assertTrue(ledger.is_suppressed("C-9", "direct_mail"))


class TestActivationGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers, cls.vault = generate_synthetic(seed=42,
                                                      n_customers=800)

    def test_proxy_rule_activates_nobody_naive_activates_many(self):
        r = rule(Condition("zip3", "in", ["210", "211"]))
        governed = activate_governed(r, self.customers, "ad_network",
                                     DestinationLedger(), self.vault)
        naive = activate_naive(r, self.customers, "ad_network",
                               DestinationLedger())
        self.assertTrue(governed.blocked)
        self.assertEqual(governed.activated, [])
        self.assertGreater(len(naive), 100)

    def test_governed_never_activates_ineligible_or_unconsented(self):
        r = rule(Condition("engagement_band", "==", "high"),
                 product="premium_travel_card")
        result = activate_governed(r, self.customers, "email_service",
                                   DestinationLedger(), self.vault)
        by_id = {c.customer_id: c for c in self.customers}
        for cid in result.activated:
            self.assertTrue(is_eligible(by_id[cid],
                                        PRODUCTS["premium_travel_card"]))
            self.assertEqual(consent_denials(by_id[cid], "email_service"), [])

    def test_suppression_checked_at_send_time(self):
        ledger = DestinationLedger()
        ledger.apply_opt_out(self.customers[0].customer_id,
                             "global_marketing", 100)
        r = rule(Condition("engagement_band", "in",
                           ["low", "medium", "high"]))
        result = activate_governed(r, self.customers, "ad_network",
                                   ledger, self.vault)
        self.assertNotIn(self.customers[0].customer_id, result.activated)


class TestSchemaAndVaultSeparation(unittest.TestCase):
    def test_customer_record_rejects_protected_attribute(self):
        rec = {"customer_id": "C-1", "age_years": 30, "state": "MD",
               "credit_band": "prime", "income_band": 3,
               "race_ethnicity": "x"}
        with self.assertRaises(SchemaError):
            validate_customer(rec)

    def test_customer_dataclass_has_no_protected_field(self):
        self.assertNotIn("audit_group", Customer.__dataclass_fields__)
        self.assertNotIn("race_ethnicity", Customer.__dataclass_fields__)

    def test_validate_customer_and_rule_round_trip(self):
        c = validate_customer({"customer_id": "C-1", "age_years": 30,
                               "state": "MD", "credit_band": "prime",
                               "income_band": 3})
        self.assertEqual(c.customer_id, "C-1")
        r = validate_rule({"name": "r", "product": "cashback_card",
                           "conditions": [{"attribute": "zip3", "op": "in",
                                           "value": ["210"]}]})
        self.assertTrue(rule_blocked(lint_rule(r)))

    def test_invalid_records_raise(self):
        with self.assertRaises(SchemaError):
            validate_customer({"customer_id": "C-1"})
        with self.assertRaises(SchemaError):
            AudienceRule("r", "no_such_product", ())
        with self.assertRaises(SchemaError):
            Condition("zip3", "approx", "210")


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_benchmark(seed=42, n_customers=2000)

    def test_governed_violations_zero_naive_large(self):
        totals = self.result["totals"]
        self.assertEqual(totals["governed_ineligible"], 0)
        self.assertEqual(totals["governed_proxy_targeted"], 0)
        self.assertEqual(totals["governed_consent_violations"], 0)
        self.assertGreater(totals["naive_ineligible"], 1000)
        self.assertGreater(totals["naive_proxy_targeted"], 1000)
        self.assertGreater(totals["naive_consent_violations"], 100)

    def test_legitimate_preserved_and_opt_outs_propagated(self):
        self.assertEqual(self.result["legitimate_preserved_pct"], 100.0)
        self.assertEqual(self.result["governed_opt_out_violations"], 0)
        self.assertGreater(self.result["naive_opt_out_violations"], 0)
        self.assertEqual(self.result["suppressed_reactivations"], 0)
        self.assertGreater(self.result["tombstones_sent"], 0)

    def test_seeded_reproducibility(self):
        again = run_benchmark(seed=42, n_customers=500)
        repeat = run_benchmark(seed=42, n_customers=500)
        self.assertEqual(again["totals"], repeat["totals"])


if __name__ == "__main__":
    unittest.main()
