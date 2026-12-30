import pytest

from fraud.features import BALANCE_COLUMNS, build_features


def test_no_balance_set_never_uses_balances_ids_or_labels(paysim):
    columns = set(build_features(paysim, "no_balance").columns)
    assert columns == {
        "amount",
        "log_amount",
        "hour",
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_DEBIT",
        "type_PAYMENT",
        "type_TRANSFER",
    }


def test_no_balance_features_ignore_changes_to_balances(paysim):
    changed = paysim.assign(**dict.fromkeys(BALANCE_COLUMNS, 0.0))
    assert build_features(paysim).equals(build_features(changed))


def test_with_balance_adds_balances_and_errors(paysim):
    columns = build_features(paysim, "with_balance").columns
    assert set(BALANCE_COLUMNS) | {"orig_error", "dest_error"} <= set(columns)


def test_columns_do_not_depend_on_which_types_are_present(paysim):
    one_row = paysim[paysim["type"] == "PAYMENT"].head(1)
    features = build_features(one_row)
    assert list(features.columns) == list(build_features(paysim).columns)
    assert features["type_PAYMENT"].item() == 1
    assert features["type_TRANSFER"].item() == 0


def test_hour_wraps_every_24_steps(paysim):
    rows = paysim.head(3).assign(step=[1, 24, 25])
    assert build_features(rows)["hour"].tolist() == [0, 23, 0]


def test_rejects_unknown_types_and_feature_sets(paysim):
    with pytest.raises(ValueError, match="Unknown transaction types"):
        build_features(paysim.head(1).assign(type="CRYPTO"))
    with pytest.raises(ValueError, match="feature_set"):
        build_features(paysim, "everything")
