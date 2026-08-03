import json
from functools import cache
from hashlib import sha256
from inspect import isawaitable
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

from core.settings import BusinessBackend, settings
from resolveflow.models import ActionStatus, EvidenceReference, RiskLevel, ToolAction

DEFAULT_BUSINESS_PATH = Path("data/resolveflow_business.json")


class BusinessToolError(RuntimeError):
    pass


class BusinessToolGateway:
    def __init__(self, data: dict[str, Any]):
        self.customers = {record["customer_id"]: record for record in data.get("customers", [])}
        self.orders = data.get("orders", [])
        self.payments = data.get("payments", [])
        self.services = {record["service"]: record for record in data.get("services", [])}

    @classmethod
    def from_json(cls, path: Path = DEFAULT_BUSINESS_PATH) -> "BusinessToolGateway":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("ResolveFlow business data must be a JSON object")
        return cls(data)

    def _customer(self, customer_id: str) -> dict[str, Any]:
        customer = self.customers.get(customer_id)
        if customer is None:
            raise BusinessToolError(f"Customer not found: {customer_id}")
        return customer

    def lookup_subscription(self, customer_id: str) -> dict[str, Any]:
        customer = self._customer(customer_id)
        orders = [order for order in self.orders if order["customer_id"] == customer_id]
        return {
            "customer_id": customer_id,
            "plan": customer["plan"],
            "subscription_status": customer["subscription_status"],
            "entitlement_status": customer["entitlement_status"],
            "orders": orders,
        }

    def list_customer_orders(self, customer_id: str) -> dict[str, Any]:
        self._customer(customer_id)
        orders = [
            dict(order) for order in self.orders if order["customer_id"] == customer_id
        ]
        orders.sort(key=lambda order: str(order["order_id"]), reverse=True)
        return {"customer_id": customer_id, "count": len(orders), "orders": orders}

    def lookup_account(self, customer_id: str) -> dict[str, Any]:
        customer = self._customer(customer_id)
        return {
            key: customer[key]
            for key in ("customer_id", "account_status", "login_locked", "tenant", "role")
        }

    def inspect_service_status(self, service: str = "resolveflow-cloud") -> dict[str, Any]:
        record = self.services.get(service)
        if record is None:
            raise BusinessToolError(f"Service not found: {service}")
        return dict(record)

    def search_support_policy(self, evidence: list[EvidenceReference]) -> dict[str, Any]:
        return {
            "matches": len(evidence),
            "documents": [item.document_id for item in evidence],
            "top_score": evidence[0].score if evidence else 0.0,
        }

    def issue_refund(
        self, customer_id: str, order_id: str, approval_id: str
    ) -> dict[str, Any]:
        self._customer(customer_id)
        order = next(
            (
                item
                for item in self.orders
                if item["order_id"] == order_id
                and item["customer_id"] == customer_id
                and item["status"] == "paid"
            ),
            None,
        )
        if order is None:
            raise BusinessToolError(
                f"Paid order not found for customer: {customer_id}, order: {order_id}"
            )
        payments = sorted(
            (
                payment
                for payment in self.payments
                if payment["order_id"] == order_id
                and payment["status"] == "settled"
                and payment["amount"] == order["amount"]
                and payment["currency"] == order["currency"]
            ),
            key=lambda payment: (payment["paid_at"], payment["payment_id"]),
        )
        if len(payments) < 2:
            raise BusinessToolError(
                f"Refund requires two matching settled payments for order: {order_id}"
            )
        duplicate_payment = payments[-1]
        refund_seed = f"{order_id}|{duplicate_payment['payment_id']}|{approval_id}".encode()
        return {
            "refund_id": f"refund-{sha256(refund_seed).hexdigest()[:12]}",
            "order_id": order_id,
            "payment_id": duplicate_payment["payment_id"],
            "amount": duplicate_payment["amount"],
            "currency": duplicate_payment["currency"],
            "status": "approved_for_processing",
            "approval_id": approval_id,
        }

    def execute(self, action: ToolAction, evidence: list[EvidenceReference]) -> dict[str, Any]:
        if action.risk_level == RiskLevel.HIGH and action.status != ActionStatus.APPROVED:
            raise BusinessToolError("High-risk actions cannot execute without approval")
        customer_id = str(action.arguments["customer_id"])
        match action.tool_name:
            case "list_customer_orders":
                return self.list_customer_orders(customer_id)
            case "lookup_subscription":
                return self.lookup_subscription(customer_id)
            case "lookup_account":
                return self.lookup_account(customer_id)
            case "inspect_service_status":
                return self.inspect_service_status()
            case "search_support_policy":
                return self.search_support_policy(evidence)
            case "issue_refund":
                approval_id = str(action.arguments.get("approval_id", ""))
                order_id = str(action.arguments.get("order_id", ""))
                if not approval_id:
                    raise BusinessToolError("Approved refund requires approval_id")
                if not order_id:
                    raise BusinessToolError("Approved refund requires order_id")
                return self.issue_refund(customer_id, order_id, approval_id)
            case _:
                raise BusinessToolError(f"Unsupported business tool: {action.tool_name}")

    def persist_ticket(self, ticket: Any) -> None:
        """Offline backend intentionally keeps lifecycle data in LangGraph state only."""

    def persist_approval(self, ticket_id: str, approval: Any) -> None:
        """Offline backend intentionally keeps lifecycle data in LangGraph state only."""

    def persist_action(self, ticket_id: str, action: Any) -> None:
        """Offline backend intentionally keeps lifecycle data in LangGraph state only."""

    def persist_resolution(self, resolution: Any) -> None:
        """Offline backend intentionally keeps lifecycle data in LangGraph state only."""

    def get_ticket_by_thread(self, thread_id: str) -> None:
        """Offline backend has no durable ticket timeline."""
        return None

    def get_ticket_by_id(self, ticket_id: str) -> None:
        """Offline backend has no durable ticket lookup."""
        return None

    def sweep_overdue_tickets(self) -> dict[str, Any]:
        """Offline backend has no durable SLA queue."""
        return {"escalated_count": 0, "ticket_ids": []}

    def list_tickets(self, **kwargs: Any) -> dict[str, Any]:
        """Offline backend has no durable operations queue."""
        limit = int(kwargs.get("limit", 50))
        offset = int(kwargs.get("offset", 0))
        return {"items": [], "total": 0, "limit": limit, "offset": offset}

    def operations_overview(self) -> dict[str, Any]:
        """Offline backend has no durable team workload metrics."""
        return {"total_open": 0, "overdue_count": 0, "teams": []}

    def reassign_ticket(
        self, ticket_id: str, assignee_team: str, reviewer_id: str, note: str | None
    ) -> None:
        """Offline backend cannot reassign a non-persisted ticket."""
        return None


async def _await_if_needed(value: Any) -> Any:
    return await value if isawaitable(value) else value


async def execute_gateway_action(
    gateway: Any, action: ToolAction, evidence: list[EvidenceReference]
) -> dict[str, Any]:
    """Execute a validated action against either the JSON or MySQL gateway."""
    if action.risk_level == RiskLevel.HIGH and action.status != ActionStatus.APPROVED:
        raise BusinessToolError("High-risk actions cannot execute without approval")
    customer_id = str(action.arguments["customer_id"])
    match action.tool_name:
        case "list_customer_orders":
            return await _await_if_needed(gateway.list_customer_orders(customer_id))
        case "lookup_subscription":
            return await _await_if_needed(gateway.lookup_subscription(customer_id))
        case "lookup_account":
            return await _await_if_needed(gateway.lookup_account(customer_id))
        case "inspect_service_status":
            return await _await_if_needed(gateway.inspect_service_status())
        case "search_support_policy":
            return await _await_if_needed(gateway.search_support_policy(evidence))
        case "issue_refund":
            approval_id = str(action.arguments.get("approval_id", ""))
            order_id = str(action.arguments.get("order_id", ""))
            if not approval_id:
                raise BusinessToolError("Approved refund requires approval_id")
            if not order_id:
                raise BusinessToolError("Approved refund requires order_id")
            return await _await_if_needed(
                gateway.issue_refund(customer_id, order_id, approval_id)
            )
        case _:
            raise BusinessToolError(f"Unsupported business tool: {action.tool_name}")


@cache
def get_business_gateway() -> Any:
    if settings.BUSINESS_BACKEND == BusinessBackend.MYSQL:
        from resolveflow.business_mysql import get_mysql_gateway

        return get_mysql_gateway()
    return BusinessToolGateway.from_json()


@tool
async def list_customer_orders(customer_id: str) -> dict[str, Any]:
    """List orders owned by the current customer without exposing other customers."""
    return await _await_if_needed(get_business_gateway().list_customer_orders(customer_id))


@tool
async def lookup_subscription(customer_id: str) -> dict[str, Any]:
    """Query a customer's subscription, entitlement state, and paid orders."""
    return await _await_if_needed(get_business_gateway().lookup_subscription(customer_id))


@tool
async def lookup_account(customer_id: str) -> dict[str, Any]:
    """Query a customer's account status, lock state, tenant, and role."""
    return await _await_if_needed(get_business_gateway().lookup_account(customer_id))


@tool
async def inspect_service_status(service: str = "resolveflow-cloud") -> dict[str, Any]:
    """Query the current operational status and incident for a service."""
    return await _await_if_needed(get_business_gateway().inspect_service_status(service))


BUSINESS_TOOLS: tuple[BaseTool, ...] = (
    list_customer_orders,
    lookup_subscription,
    lookup_account,
    inspect_service_status,
)
