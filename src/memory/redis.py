"""Redis 8 checkpointer and store adapters for LangGraph."""

from contextlib import asynccontextmanager
from typing import Any

from core.settings import settings
from resolveflow.models import CHECKPOINT_ALLOWED_TYPES


def _redis_url() -> str:
    return settings.REDIS_URL.get_secret_value()


def _ttl() -> Any:
    if settings.REDIS_CHECKPOINT_TTL_MINUTES is None:
        return None
    return {
        "default_ttl": settings.REDIS_CHECKPOINT_TTL_MINUTES,
        "refresh_on_read": settings.REDIS_REFRESH_ON_READ,
    }


@asynccontextmanager
async def get_redis_saver():
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver
    from langgraph.checkpoint.redis.jsonplus_redis import JsonPlusRedisSerializer

    async with AsyncRedisSaver.from_conn_string(_redis_url(), ttl=_ttl()) as saver:
        saver.serde = JsonPlusRedisSerializer(
            allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES
        )
        await saver.asetup()
        yield saver


@asynccontextmanager
async def get_redis_store():
    from langgraph.store.redis.aio import AsyncRedisStore

    async with AsyncRedisStore.from_conn_string(_redis_url(), ttl=_ttl()) as store:
        await store.setup()
        yield store
