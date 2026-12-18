"""Request and response models; requests reject unknown fields."""

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StringConstraints,
)

from backtest_lab.api.params import SymbolKind, TypeName
from backtest_lab.validation import report_schema as rs

type Value = StrictBool | StrictInt | StrictFloat | Annotated[str, StringConstraints(max_length=32)]
# What capital outside positions earns each night: a daily rate, or the 3-month Treasury
# yield published by each close (D052).
type CashRate = float | Literal["DGS3MO"]
# The yearly fee on the value of a short: one rate, or a rate for each ticker shorted (D056).
type BorrowBps = Annotated[float, Field(ge=0)] | dict[str, Annotated[float, Field(ge=0)]]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CostsIn(_Request):
    fee_bps: float = Field(default=1.0, ge=0, le=1000)
    slippage_bps: float = Field(default=5.0, ge=0, le=1000)
    borrow_bps: BorrowBps = 25.0


class BacktestRequest(_Request):
    strategy: str
    params: dict[str, Value] = {}
    start: date | None = None
    end: date | None = None
    costs: CostsIn = CostsIn()
    cash_rate: CashRate = 0.0


class ParamInfo(_Response):
    name: str
    type: TypeName
    default: Value
    symbol: SymbolKind | None  # for a string parameter: names a ticker or a macro series
    categorical: bool  # for a number: sweep it as a categorical axis (D019)


class StrategyInfo(_Response):
    name: str
    description: str
    params: list[ParamInfo]


class Curve(_Response):
    dates: list[date]  # last trading date of each week
    equity: list[float]
    drawdown: list[float]


class BacktestResponse(_Response):
    strategy: str
    params: dict[str, Value]
    costs: CostsIn
    cash_rate: CashRate
    start: date  # first date whose return follows a valid signal
    end: date
    n_days: int
    metrics: rs.Metrics
    annual_turnover: float
    annual_borrow: float  # fraction of capital paid a year to borrow shorts
    series: Curve


class SweepRequest(_Request):
    strategy: str
    axes: dict[str, list[Value]] = Field(min_length=1)
    fixed: dict[str, Value] = {}
    categorical: list[str] = []
    start: date | None = None
    end: date | None = None
    costs: CostsIn = CostsIn()
    cash_rate: CashRate = 0.0
    benchmark: str | None = None  # default: the strategy's ticker (D017)


class SweepCreated(_Response):
    id: str


class SweepStatus(_Response):
    id: str
    status: Literal["queued", "running", "done", "failed"]
    strategy: str
    n_trials: int
    done: int  # trials backtested so far; the status stays running while the report is built
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    selected_trial: int | None  # set when done
    selected_params: dict[str, Value] | None
    verdict: rs.Verdict | None
