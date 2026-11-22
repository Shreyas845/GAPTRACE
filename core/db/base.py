"""Declarative base and shared columns (DECISIONS D-059)."""

from datetime import datetime
from enum import Enum

from sqlalchemy import BigInteger, Boolean, CheckConstraint, DateTime, Identity, MetaData, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class ProvenanceMixin:
    """Every stored record carries run_id, producer, created_at and is_mock."""

    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    producer: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class AppendOnlyMixin:
    """Rows are never updated or deleted; a re-assessment inserts a new row.

    `record_hash` (SHA-256 of the contract without created_at) makes re-inserting an
    identical record a no-op.
    """

    __append_only__ = True

    row_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    record_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)


def enum_check(column: str, enum_cls: type[Enum], *, nullable: bool = False) -> CheckConstraint:
    values = ", ".join(f"'{member.value}'" for member in enum_cls)
    condition = f"{column} IN ({values})"
    if nullable:
        condition = f"{column} IS NULL OR {condition}"
    return CheckConstraint(condition, name=column)
