"""Which team handles each of the 77 Banking77 intents. This grouping is mine, not part of the dataset."""

TEAMS = {
    "Security and fraud": [
        "lost_or_stolen_card", "compromised_card", "lost_or_stolen_phone", "card_payment_not_recognised",
        "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised",
    ],
    "Card orders and delivery": [
        "card_arrival", "card_delivery_estimate", "get_physical_card", "order_physical_card", "getting_spare_card",
        "card_about_to_expire", "activate_my_card", "card_linking", "getting_virtual_card",
        "get_disposable_virtual_card", "disposable_card_limits", "visa_or_mastercard",
        "supported_cards_and_currencies",
    ],
    "Card use and payments": [
        "card_not_working", "contactless_not_working", "virtual_card_not_working", "pin_blocked", "change_pin",
        "card_acceptance", "apple_pay_or_google_pay", "declined_card_payment", "pending_card_payment",
        "reverted_card_payment?", "transaction_charged_twice", "request_refund", "Refund_not_showing_up",
    ],
    "Cash and ATM": [
        "atm_support", "card_swallowed", "declined_cash_withdrawal", "pending_cash_withdrawal",
        "wrong_amount_of_cash_received",
    ],
    "Transfers": [
        "beneficiary_not_allowed", "cancel_transfer", "declined_transfer", "failed_transfer", "pending_transfer",
        "receiving_money", "transfer_into_account", "transfer_not_received_by_recipient", "transfer_timing",
        "balance_not_updated_after_bank_transfer", "balance_not_updated_after_cheque_or_cash_deposit",
    ],
    "Top-ups": [
        "automatic_top_up", "pending_top_up", "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits",
        "top_up_reverted", "topping_up_by_card", "verify_top_up",
    ],
    "Fees and exchange rates": [
        "card_payment_fee_charged", "card_payment_wrong_exchange_rate", "cash_withdrawal_charge", "exchange_charge",
        "exchange_rate", "exchange_via_app", "extra_charge_on_statement", "fiat_currency_support",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge", "transfer_fee_charged",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "Account and identity": [
        "age_limit", "country_support", "edit_personal_details", "passcode_forgotten", "terminate_account",
        "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds", "why_verify_identity",
    ],
}

TEAM_OF = {intent: team for team, intents in TEAMS.items() for intent in intents}
# These are never left waiting in a normal queue, whatever the team.
URGENT = {"lost_or_stolen_card", "compromised_card", "lost_or_stolen_phone", "card_payment_not_recognised",
          "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised", "card_swallowed"}
