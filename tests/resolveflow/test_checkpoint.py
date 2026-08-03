from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from resolveflow.models import CHECKPOINT_ALLOWED_TYPES, SupportTicket, TicketCategory


def test_checkpoint_serializer_round_trips_resolveflow_types() -> None:
    serializer = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)
    ticket = SupportTicket(
        ticket_id="ticket-1",
        customer_id="customer-1",
        subject="Duplicate charge",
        description="The same order was charged twice.",
        category=TicketCategory.REFUND,
    )

    payload = serializer.dumps_typed(ticket)
    restored = serializer.loads_typed(payload)

    assert restored == ticket
    assert restored.category == TicketCategory.REFUND
