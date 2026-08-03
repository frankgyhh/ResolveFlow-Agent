import pytest

from resolveflow.business import BusinessToolError, BusinessToolGateway


def test_subscription_lookup_returns_orders_and_entitlement() -> None:
    gateway = BusinessToolGateway.from_json()

    result = gateway.lookup_subscription("customer-1")

    assert result["subscription_status"] == "active"
    assert result["entitlement_status"] == "pending_sync"
    assert result["orders"][0]["status"] == "paid"


def test_order_list_is_scoped_to_current_customer() -> None:
    gateway = BusinessToolGateway.from_json()

    result = gateway.list_customer_orders("demo-customer")

    assert result["count"] == 3
    assert {order["order_id"] for order in result["orders"]} == {
        "order-demo-2001",
        "order-demo-2002",
        "order-demo-2003",
    }
    assert all(order["customer_id"] == "demo-customer" for order in result["orders"])


def test_account_lookup_returns_auditable_fields() -> None:
    gateway = BusinessToolGateway.from_json()

    result = gateway.lookup_account("customer-1")

    assert result == {
        "customer_id": "customer-1",
        "account_status": "active",
        "login_locked": False,
        "tenant": "acme-cn",
        "role": "member",
    }


def test_unknown_customer_raises_domain_error() -> None:
    gateway = BusinessToolGateway.from_json()

    with pytest.raises(BusinessToolError, match="Customer not found"):
        gateway.lookup_account("missing-customer")


def test_refund_requires_two_matching_payment_transactions() -> None:
    gateway = BusinessToolGateway.from_json()

    with pytest.raises(BusinessToolError, match="two matching settled payments"):
        gateway.issue_refund("customer-1", "order-demo-1001", "approval-1")


def test_refund_rejects_order_owned_by_another_customer() -> None:
    gateway = BusinessToolGateway.from_json()

    with pytest.raises(BusinessToolError, match="Paid order not found"):
        gateway.issue_refund("customer-1", "order-demo-2001", "approval-wrong-owner")


def test_refund_returns_auditable_record_for_confirmed_duplicate() -> None:
    gateway = BusinessToolGateway.from_json()

    result = gateway.issue_refund("demo-customer", "order-demo-2001", "approval-2")

    assert result["order_id"] == "order-demo-2001"
    assert result["payment_id"] == "payment-demo-2001-b"
    assert result["amount"] == 199.0
    assert result["status"] == "approved_for_processing"
    assert result["approval_id"] == "approval-2"
