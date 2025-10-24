from __future__ import annotations

import logging
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import argparse
import pandas as pd
import requests
import webview
from pydantic import BaseModel, ConfigDict


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


JSDA_BASE_URL = "https://market.jsda.or.jp/shijyo/saiken/baibai/baisanchi/"
JSDA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/15.6 Safari/605.1.15"
    ),
    "Referer": "https://market.jsda.or.jp/shijyo/saiken/baibai/baisanchi/index.html",
}

JSDA_COLUMNS = [
    "date",
    "issue_type",
    "issue_code",
    "issue_name",
    "maturity_date",
    "coupon_rate",
    "avg_compound_yield",
    "avg_price",
    "avg_price_change",
    "interest_payment",
    "interest_aux",
    "deviation_1",
    "deviation_2",
    "deviation_3",
    "avg_simple_yield",
    "high_price",
    "high_simple_yield",
    "low_price",
    "low_simple_yield",
    "invalid_flag",
    "reporting_members",
    "high_compound_yield",
    "high_price_change",
    "low_compound_yield",
    "low_price_change",
    "median_compound_yield",
    "median_simple_yield",
    "median_price",
    "median_price_change",
]

NULL_STRINGS = {"-----", "--", "-", "", " "}


def parse_yyyymmdd(value: str | float | int | None) -> Optional[date]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(int(value)) if isinstance(value, float) else str(value)
    if len(text) != 8:
        return None
    try:
        return datetime.strptime(text, "%Y%m%d").date()
    except ValueError:
        return None


def sanitize_numeric(value: float | int | str | None) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value in NULL_STRINGS:
            return None
        try:
            parsed = float(value.replace(",", ""))
        except ValueError:
            return None
    else:
        parsed = float(value)
    if abs(parsed) >= 999.0:
        return None
    return parsed


def _sanitize(
    obj: float | int | str | dict | list | tuple | None,
) -> float | int | str | dict | list | None:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(x) for x in obj]
    return obj


def sanitize_json(
    obj: dict,
) -> dict:
    return {k: _sanitize(v) for k, v in obj.items()}


class BondQuote(BaseModel):
    trading_date: date
    issue_type: int
    issue_code: str
    issue_name: str
    maturity_date: Optional[date]
    coupon_rate: Optional[float]
    median_compound_yield: Optional[float]
    median_simple_yield: Optional[float]
    median_price: Optional[float]
    median_price_change: Optional[float]
    previous_price: Optional[float]
    avg_price: Optional[float]
    avg_compound_yield: Optional[float]
    avg_simple_yield: Optional[float]
    high_price: Optional[float]
    low_price: Optional[float]
    reporting_members: Optional[int]
    info: Optional[str] = None
    remaining_years: Optional[float] = None
    dv01_per_100: Optional[float] = None

    model_config = ConfigDict(json_encoders={date: lambda d: d.isoformat()})


class JSDAClient:
    def __init__(
        self, cache_dir: Path | None = None, session: Optional[requests.Session] = None
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.update(JSDA_HEADERS)
        self.cache_dir = cache_dir or Path("data/jsda_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _calculate_cache_key(day: date) -> str:
        return f"S{day:%y%m%d}.csv"

    def _resolve_cache_path(self, day: date) -> Path:
        return self.cache_dir / self._calculate_cache_key(day)

    @staticmethod
    def _build_jsda_url(day: date) -> str:
        return f"{JSDA_BASE_URL}files/{day:%Y}/S{day:%y%m%d}.csv"

    def fetch_day(self, day: date) -> Optional[pd.DataFrame]:
        cache_path = self._resolve_cache_path(day)
        if cache_path.exists():
            logger.debug("Loading cached JSDA file for %s", day)
            return self._load_dataframe(cache_path.read_bytes())

        url = self._build_jsda_url(day)
        try:
            response = self.session.get(url, timeout=40)
        except requests.RequestException as exc:
            logger.warning("Failed to download %s: %s", url, exc)
            return None

        if response.status_code == 404:
            logger.info("No JSDA data for %s (404)", day)
            return None

        if not response.ok:
            logger.warning(
                "Unexpected status %s when fetching %s", response.status_code, url
            )
            return None

        cache_path.write_bytes(response.content)
        return self._load_dataframe(response.content)

    @staticmethod
    def _convert_jsda_label_to_abbrev(label: str) -> str:
        TENOR_CODE = {
            2: "JN",
            4: "JY",
            5: "JS",
            10: "JB",
            20: "JL",
            30: "JX",
            40: "JU",
        }

        s = label.strip().replace("　", " ")

        m = re.fullmatch(r"国庫短期証券\s*?(\d+)", s)
        if m:
            return f"TB{int(m.group(1))}"

        m = re.fullmatch(r"中期国債\s*?(\d+)\s*\((\d+)\)", s)
        if m:
            issue = int(m.group(1))
            tenor = int(m.group(2))
            return f"{TENOR_CODE[tenor]}{issue}"

        m = re.fullmatch(r"長期国債\s*?(\d+)", s)
        if m:
            return f"{TENOR_CODE[10]}{int(m.group(1))}"

        m = re.fullmatch(r"超長期国債\s*?(\d+)", s)
        if m:
            issue = int(m.group(1))
            return f"{TENOR_CODE[20]}{issue}"

        m = re.fullmatch(r"超長期国債\s*\((\d+)\)\s*?(\d+)", s)
        if m:
            tenor = int(m.group(1))
            issue = int(m.group(2))
            return f"{TENOR_CODE[tenor]}{issue}"

        m = re.fullmatch(r"物価連動国債\s*?(\d+)", s)
        if m:
            return f"{TENOR_CODE[10]}I{int(m.group(1))}"
        
        m = re.fullmatch(r"GX中期国債\s*?(\d+)\s*\((\d+)\)", s)
        if m:
            issue = int(m.group(1))
            tenor = int(m.group(2))
            return f"{TENOR_CODE[tenor]}X{issue}"

        m = re.fullmatch(r"GX長期国債\s*?(\d+)", s)
        if m:
            issue = int(m.group(1))
            return f"{TENOR_CODE[10]}X{issue}"

        return s
        

    def _load_dataframe(self, blob: bytes) -> pd.DataFrame:
        df = pd.read_csv(
            pd.io.common.BytesIO(blob),
            header=None,
            encoding="cp932",
            dtype=str,
            na_values=list(NULL_STRINGS),
        )
        df.columns = JSDA_COLUMNS
        for column in [
            "coupon_rate",
            "avg_compound_yield",
            "avg_price",
            "avg_price_change",
            "avg_simple_yield",
            "high_price",
            "high_simple_yield",
            "low_price",
            "low_simple_yield",
            "median_compound_yield",
            "median_simple_yield",
            "median_price",
            "median_price_change",
            "high_compound_yield",
            "high_price_change",
            "low_compound_yield",
            "low_price_change",
            "deviation_1",
            "deviation_2",
            "deviation_3",
        ]:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df[
            df["issue_name"].str.contains("国庫短期証券", na=False)
            | df["issue_name"].str.contains("国債", na=False)
        ].assign(
            issue_name=lambda d: d["issue_name"].apply(self._convert_jsda_label_to_abbrev)
        )
        for column in [
            "avg_compound_yield",
            "median_compound_yield",
            "high_compound_yield",
            "low_compound_yield",
        ]:
            df[column] = df[column].where(df[column] < 900, pd.NA)
        for column in ["avg_price", "median_price", "high_price", "low_price"]:
            df[column] = df[column].where(df[column] < 900, pd.NA)
        df["issue_type"] = pd.to_numeric(df["issue_type"], errors="coerce").astype(
            "Int64"
        )
        df["reporting_members"] = pd.to_numeric(
            df["reporting_members"], errors="coerce"
        ).astype("Int64")
        df["date"] = df["date"].apply(parse_yyyymmdd)
        df["maturity_date"] = df["maturity_date"].apply(parse_yyyymmdd)
        df["previous_price"] = df.apply(
            lambda row: (
                float(row["median_price"]) - float(row["median_price_change"])
                if pd.notnull(row["median_price"])
                and pd.notnull(row["median_price_change"])
                else None
            ),
            axis=1,
        )
        df["previous_price"] = df["previous_price"].where(
            df["previous_price"] < 900, pd.NA
        )
        df["coupon_rate"] = df["coupon_rate"].apply(
            lambda value: None
            if value is None or (isinstance(value, float) and value >= 99.0)
            else value
        )
        return df

    def load_quotes(self, start: date, end: date) -> Dict[date, List[BondQuote]]:
        quotes: Dict[date, List[BondQuote]] = {}
        for current in self._iter_days(start, end):
            frame = self.fetch_day(current)
            if frame is None or frame.empty:
                continue
            frame = frame.dropna(subset=["date"])
            day_quotes: List[BondQuote] = []
            for _, row in frame.iterrows():
                try:
                    quote = self._row_to_quote(row)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipping row due to error: %s", exc)
                    continue
                if quote is not None:
                    day_quotes.append(quote)
            if day_quotes:
                quotes[current] = day_quotes
        return quotes

    def _row_to_quote(self, row: pd.Series) -> Optional[BondQuote]:
        trading_date: date = row["date"]
        maturity = row["maturity_date"]
        median_price = row["median_price"]
        if traders := row.get("issue_code"):
            issue_code = str(traders)
        else:
            return None

        info_value = row["interest_payment"]
        info: Optional[str] = None
        if isinstance(info_value, str):
            info = info_value.strip() or None

        quote = BondQuote(
            trading_date=trading_date,
            issue_type=int(row["issue_type"]) if pd.notnull(row["issue_type"]) else 0,
            issue_code=issue_code.strip(),
            issue_name=str(row["issue_name"]).strip(),
            maturity_date=maturity,
            coupon_rate=row["coupon_rate"] if not pd.isna(row["coupon_rate"]) else None,
            median_compound_yield=row["median_compound_yield"]
            if pd.notnull(row["median_compound_yield"])
            else None,
            median_simple_yield=row["median_simple_yield"]
            if pd.notnull(row["median_simple_yield"])
            else None,
            median_price=median_price if pd.notnull(median_price) else None,
            median_price_change=row["median_price_change"]
            if pd.notnull(row["median_price_change"])
            else None,
            previous_price=row["previous_price"],
            avg_price=row["avg_price"] if pd.notnull(row["avg_price"]) else None,
            avg_compound_yield=row["avg_compound_yield"]
            if pd.notnull(row["avg_compound_yield"])
            else None,
            avg_simple_yield=row["avg_simple_yield"]
            if pd.notnull(row["avg_simple_yield"])
            else None,
            high_price=row["high_price"] if pd.notnull(row["high_price"]) else None,
            low_price=row["low_price"] if pd.notnull(row["low_price"]) else None,
            reporting_members=int(row["reporting_members"])
            if pd.notnull(row["reporting_members"])
            else None,
            info=info,
        )
        self._assign_duration_fields(quote)
        return quote

    def _assign_duration_fields(self, quote: BondQuote) -> None:
        if quote.maturity_date is None or quote.trading_date is None:
            quote.remaining_years = None
            quote.dv01_per_100 = None
            return
        remaining_days = (quote.maturity_date - quote.trading_date).days
        if remaining_days <= 0:
            quote.remaining_years = 0.0
            quote.dv01_per_100 = 0.0
            return
        quote.remaining_years = remaining_days / 365.25
        if quote.median_price is None:
            quote.dv01_per_100 = None
            return
        dv01 = compute_dv01(
            remaining_years=quote.remaining_years,
            coupon_rate=quote.coupon_rate or 0.0,
            yield_compound=quote.median_compound_yield,
            yield_simple=quote.median_simple_yield,
            issue_type=quote.issue_type,
            price=quote.median_price,
        )
        quote.dv01_per_100 = dv01

    @staticmethod
    def _iter_days(start: date, end: date) -> Iterable[date]:
        current = start
        while current <= end:
            yield current
            current += timedelta(days=1)


def compute_dv01(
    remaining_years: float,
    coupon_rate: float,
    yield_compound: Optional[float],
    yield_simple: Optional[float],
    issue_type: int,
    price: float,
) -> Optional[float]:
    if remaining_years <= 0:
        return 0.0
    face_value = 100.0
    if issue_type == 1 or coupon_rate == 0.0 or coupon_rate is None:
        if yield_simple is None:
            return None
        y = yield_simple / 100.0
        denom = (1 + y * remaining_years) ** 2
        if denom == 0:
            return None
        dv01 = face_value * remaining_years / denom * 0.0001
        model_price = face_value / (1 + y * remaining_years)
        if model_price != 0:
            dv01 *= price / model_price
        return round(dv01, 6)

    y = (yield_compound or 0.0) / 100.0
    freq = 2
    periods = max(int(math.ceil(remaining_years * freq)), 1)
    times = [(remaining_years * (i + 1)) / periods for i in range(periods)]
    coupon_per_period = (coupon_rate / 100.0) * face_value / freq

    def price_from_yield(yield_value: float) -> float:
        per_yield = yield_value / freq
        total = 0.0
        for idx, t in enumerate(times):
            discount = (1 + per_yield) ** (-freq * t)
            cash_flow = coupon_per_period
            if idx == periods - 1:
                cash_flow += face_value
            total += cash_flow * discount
        return total

    model_price = price_from_yield(y)
    price_down = price_from_yield(y - 0.0001)
    price_up = price_from_yield(y + 0.0001)
    dv01 = 0.5 * (price_down - price_up)
    if model_price != 0:
        dv01 *= price / model_price
    return round(max(dv01, 0.0), 6)


@dataclass
class Position:
    issue_code: str
    issue_name: str
    issue_type: int
    maturity_date: Optional[date]
    coupon_rate: Optional[float]
    face_value: float = 0.0
    cost_basis: float = 0.0
    entry_yield_sum: float = 0.0
    entry_yield_amount: float = 0.0
    entry_yield_type: Optional[str] = None

    def buy(
        self,
        face_value: float,
        price_per_100: float,
        trade_yield: Optional[float],
        yield_type: Optional[str],
    ) -> float:
        if face_value <= 0:
            raise ValueError("Buy face value must be positive")
        total_cost = face_value * price_per_100 / 100.0
        realized = 0.0
        remaining = face_value
        if self.face_value < 0:
            close_amount = min(remaining, abs(self.face_value))
            if close_amount > 0:
                avg_entry_price = self.avg_price
                entry_notional = close_amount * avg_entry_price / 100.0
                close_cost = close_amount * price_per_100 / 100.0
                realized += entry_notional - close_cost
                self.face_value += close_amount
                self.cost_basis += entry_notional
                self._reduce_entry_yield(close_amount)
                remaining -= close_amount
        if remaining > 0:
            additional_cost = remaining * price_per_100 / 100.0
            self.face_value += remaining
            self.cost_basis += additional_cost
            self._add_entry_yield(remaining, trade_yield, yield_type)
        if self.is_flat():
            self.face_value = 0.0
            self.cost_basis = 0.0
            self._clear_entry_yield()
        return realized

    def sell(
        self,
        face_value: float,
        price_per_100: float,
        trade_yield: Optional[float],
        yield_type: Optional[str],
    ) -> float:
        if face_value <= 0:
            raise ValueError("Sell face value must be positive")
        realized = 0.0
        remaining = face_value
        if self.face_value > 0:
            close_amount = min(remaining, self.face_value)
            if close_amount > 0:
                avg_entry_price = self.avg_price
                allocation_cost = close_amount * avg_entry_price / 100.0
                sale_proceeds = close_amount * price_per_100 / 100.0
                realized += sale_proceeds - allocation_cost
                self.face_value -= close_amount
                self.cost_basis -= allocation_cost
                self._reduce_entry_yield(close_amount)
                remaining -= close_amount
        if remaining > 0:
            short_proceeds = remaining * price_per_100 / 100.0
            self.face_value -= remaining
            self.cost_basis -= short_proceeds
            self._add_entry_yield(remaining, trade_yield, yield_type)
        if self.is_flat():
            self.face_value = 0.0
            self.cost_basis = 0.0
            self._clear_entry_yield()
        return realized

    @property
    def avg_price(self) -> float:
        if abs(self.face_value) <= 1e-6:
            return 0.0
        return abs(self.cost_basis / self.face_value) * 100.0

    @property
    def entry_yield(self) -> Optional[float]:
        if self.entry_yield_amount <= 1e-6:
            return None
        return self.entry_yield_sum / self.entry_yield_amount

    def is_flat(self) -> bool:
        return abs(self.face_value) <= 1e-6

    def _add_entry_yield(
        self, amount: float, value: Optional[float], yield_type: Optional[str]
    ) -> None:
        if amount <= 0 or value is None:
            return
        self.entry_yield_sum += value * amount
        self.entry_yield_amount += amount
        if yield_type:
            self.entry_yield_type = yield_type

    def _reduce_entry_yield(self, amount: float) -> None:
        if amount <= 0 or self.entry_yield_amount <= 1e-6:
            return
        reduction = min(amount, self.entry_yield_amount)
        current = self.entry_yield
        if current is None:
            if reduction >= self.entry_yield_amount - 1e-6:
                self._clear_entry_yield()
            else:
                self.entry_yield_amount -= reduction
            return
        self.entry_yield_sum -= current * reduction
        self.entry_yield_amount -= reduction
        if self.entry_yield_amount <= 1e-6:
            self._clear_entry_yield()

    def _clear_entry_yield(self) -> None:
        self.entry_yield_sum = 0.0
        self.entry_yield_amount = 0.0
        self.entry_yield_type = None


class TradingEngine:
    initial_capital: float = 10_000_000_000.0

    def __init__(self, client: JSDAClient) -> None:
        self.client = client
        self.reset()

    def reset(self) -> None:
        self.cash: float = self.initial_capital
        self.realized_pnl: float = 0.0
        self.positions: Dict[str, Position] = {}
        self.quotes_by_date: Dict[date, List[BondQuote]] = {}
        self.ordered_dates: List[date] = []
        self.current_index: int = -1
        self.pnl_history: "OrderedDict[date, Dict[str, float]]" = OrderedDict()
        self._latest_snapshot: Optional[Dict] = None
        self.last_quote_by_code: Dict[str, BondQuote] = {}

    @property
    def current_date(self) -> Optional[date]:
        if 0 <= self.current_index < len(self.ordered_dates):
            return self.ordered_dates[self.current_index]
        return None

    def load_range(self, start: date, end: date) -> Dict:
        self.reset()
        self.quotes_by_date = self.client.load_quotes(start, end)
        self.ordered_dates = sorted(self.quotes_by_date.keys())
        if not self.ordered_dates:
            raise ValueError("指定期間のデータが見つかりませんでした。")
        self.current_index = 0
        return self.get_state()

    def move_day(self, delta: int) -> Dict:
        if not self.ordered_dates:
            raise ValueError("データが読み込まれていません。")
        new_index = min(max(self.current_index + delta, 0), len(self.ordered_dates) - 1)
        self.current_index = new_index
        return self.get_state()

    def set_day(self, target: date) -> Dict:
        if target not in self.quotes_by_date:
            raise ValueError("指定した日付のデータがありません。")
        self.current_index = self.ordered_dates.index(target)
        return self.get_state()

    def place_order(self, issue_code: str, side: str, amount_millions: float) -> Dict:
        if self.current_date is None:
            raise ValueError("トレード可能な日付が選択されていません。")
        if amount_millions <= 0:
            raise ValueError("取引金額は正の数値を入力してください。")

        face_value = amount_millions * 1_000_000.0
        quote = self._get_quote(self.current_date, issue_code)
        if quote is None:
            raise ValueError("選択した銘柄のデータが取得できませんでした。")
        trade_price = quote.previous_price or quote.median_price
        if trade_price is None:
            raise ValueError("取引に使用できる価格が存在しません。")

        if side == "buy":
            self._execute_buy(quote, face_value, trade_price)
        elif side == "sell":
            self._execute_sell(quote, face_value, trade_price)
        else:
            raise ValueError("売買区分が不正です。")

        return self.get_state()

    def get_state(self) -> Dict:
        snapshot = self._recalculate_snapshot()
        return self._serialize_state(snapshot)

    # Internal helpers -------------------------------------------------

    def _get_quote(self, trading_date: date, issue_code: str) -> Optional[BondQuote]:
        quotes = self.quotes_by_date.get(trading_date, [])
        for quote in quotes:
            if quote.issue_code == issue_code:
                return quote
        return None

    def _execute_buy(
        self, quote: BondQuote, face_value: float, price_per_100: float
    ) -> None:
        cost = face_value * price_per_100 / 100.0
        if cost > self.cash + 1e-6:
            raise ValueError("資金が不足しています。")
        position = self.positions.get(quote.issue_code)
        if position is None:
            position = Position(
                issue_code=quote.issue_code,
                issue_name=quote.issue_name,
                issue_type=quote.issue_type,
                maturity_date=quote.maturity_date,
                coupon_rate=quote.coupon_rate,
            )
            self.positions[quote.issue_code] = position
        trade_yield = (
            quote.median_simple_yield
            if quote.issue_type == 1
            else quote.median_compound_yield
        )
        yield_type = "simple" if quote.issue_type == 1 else "compound"
        realized = position.buy(face_value, price_per_100, trade_yield, yield_type)
        if position.is_flat():
            self.positions.pop(quote.issue_code, None)
        else:
            position.issue_name = quote.issue_name
            position.maturity_date = quote.maturity_date
            position.coupon_rate = quote.coupon_rate
            position.issue_type = quote.issue_type
        self.cash -= cost
        self.realized_pnl += realized

    def _execute_sell(
        self, quote: BondQuote, face_value: float, price_per_100: float
    ) -> None:
        position = self.positions.get(quote.issue_code)
        if position is None:
            position = Position(
                issue_code=quote.issue_code,
                issue_name=quote.issue_name,
                issue_type=quote.issue_type,
                maturity_date=quote.maturity_date,
                coupon_rate=quote.coupon_rate,
            )
            self.positions[quote.issue_code] = position
        trade_yield = (
            quote.median_simple_yield
            if quote.issue_type == 1
            else quote.median_compound_yield
        )
        yield_type = "simple" if quote.issue_type == 1 else "compound"
        realized = position.sell(face_value, price_per_100, trade_yield, yield_type)
        proceeds = face_value * price_per_100 / 100.0
        if position.is_flat():
            self.positions.pop(quote.issue_code, None)
        else:
            position.issue_name = quote.issue_name
            position.maturity_date = quote.maturity_date
            position.coupon_rate = quote.coupon_rate
            position.issue_type = quote.issue_type
        self.cash += proceeds
        self.realized_pnl += realized

    def _recalculate_snapshot(self) -> Dict:
        if self.current_date is None:
            raise ValueError("表示中の日付がありません。")
        current = self.current_date
        quotes_today = self.quotes_by_date.get(current, [])
        quote_map = {quote.issue_code: quote for quote in quotes_today}
        for quote in quotes_today:
            self.last_quote_by_code[quote.issue_code] = quote

        # Handle maturities
        for code, position in list(self.positions.items()):
            if position.maturity_date and position.maturity_date <= current:
                principal = position.face_value
                realized = principal - position.cost_basis
                self.cash += principal
                self.realized_pnl += realized
                self.positions.pop(code, None)

        positions_payload, market_value, unrealized, total_dv01 = (
            self._build_positions_payload(quote_map)
        )
        snapshot = {
            "date": current,
            "quotes_today": quotes_today,
            "quote_map": quote_map,
            "positions_payload": positions_payload,
            "market_value": market_value,
            "unrealized": unrealized,
            "total_dv01": total_dv01,
        }
        self._update_pnl_history(snapshot)
        self._latest_snapshot = snapshot
        return snapshot

    def _build_positions_payload(
        self, quote_map: Dict[str, BondQuote]
    ) -> Tuple[List[Dict], float, float, float]:
        payload: List[Dict] = []
        total_value = 0.0
        total_unrealized = 0.0
        total_dv01 = 0.0
        for position in self.positions.values():
            quote = quote_map.get(position.issue_code) or self.last_quote_by_code.get(
                position.issue_code
            )
            valuation_price = None
            market_value = 0.0
            unrealized = 0.0
            dv01 = 0.0
            display_yield = None
            if quote:
                valuation_price = quote.previous_price or quote.median_price
                if valuation_price is not None:
                    market_value = valuation_price * position.face_value / 100.0
                    unrealized = market_value - position.cost_basis
                if quote.dv01_per_100 is not None:
                    dv01 = quote.dv01_per_100 * (position.face_value / 100.0)
                display_yield = (
                    quote.median_simple_yield
                    if quote.issue_type == 1
                    else quote.median_compound_yield
                )
            total_value += market_value
            total_unrealized += unrealized
            total_dv01 += dv01
            payload.append(
                {
                    "issue_code": position.issue_code,
                    "issue_name": position.issue_name,
                    "maturity_date": position.maturity_date.isoformat()
                    if position.maturity_date
                    else None,
                    "coupon_rate": position.coupon_rate,
                    "face_value": position.face_value,
                    "face_value_millions": position.face_value / 1_000_000.0,
                    "avg_price": position.avg_price,
                    "valuation_price": valuation_price,
                    "market_value": market_value,
                    "cost_basis": position.cost_basis,
                    "unrealized_pnl": unrealized,
                    "dv01": dv01,
                    "yield": display_yield,
                    "issue_type": position.issue_type,
                }
            )

        payload.sort(
            key=lambda item: (item["maturity_date"] or "9999-12-31", item["issue_code"])
        )
        return payload, total_value, total_unrealized, total_dv01

    def _build_tradeables_payload(self, quotes_today: List[BondQuote]) -> List[Dict]:
        tradeables: List[Dict] = []
        for quote in quotes_today:
            price_for_trade = quote.previous_price or quote.median_price
            display_yield = (
                quote.median_simple_yield
                if quote.issue_type == 1
                else quote.median_compound_yield
            )
            holding = self.positions.get(quote.issue_code)
            tradeables.append(
                {
                    "issue_code": quote.issue_code,
                    "issue_name": quote.issue_name,
                    "maturity_date": quote.maturity_date.isoformat()
                    if quote.maturity_date
                    else None,
                    "coupon_rate": quote.coupon_rate,
                    "trade_price": price_for_trade,
                    "median_price": quote.median_price,
                    "yield": display_yield,
                    "yield_type": "simple" if quote.issue_type == 1 else "compound",
                    "remaining_years": quote.remaining_years,
                    "dv01_per_100": quote.dv01_per_100,
                    "issue_type": quote.issue_type,
                    "reporting_members": quote.reporting_members,
                    "holding_face_value": holding.face_value if holding else 0.0,
                    "holding_face_value_millions": (holding.face_value / 1_000_000.0)
                    if holding
                    else 0.0,
                }
            )

        def sort_key(item: Dict) -> Tuple[date, float, str]:
            maturity_text = item.get("maturity_date")
            if maturity_text:
                try:
                    maturity_value = date.fromisoformat(maturity_text)
                except ValueError:
                    maturity_value = date.max
            else:
                maturity_value = date.max
            remaining_years = item.get("remaining_years")
            return (
                maturity_value,
                remaining_years if remaining_years is not None else float("inf"),
                item["issue_code"],
            )

        tradeables.sort(key=sort_key)
        return tradeables

    def _build_yield_curve_payload(self, snapshot: Dict) -> Dict:
        today_points = []
        for quote in snapshot["quotes_today"]:
            tenor = quote.remaining_years
            display_yield = (
                quote.median_simple_yield
                if quote.issue_type == 1
                else quote.median_compound_yield
            )
            if tenor is None or display_yield is None:
                continue
            today_points.append(
                {
                    "issue_code": quote.issue_code,
                    "issue_name": quote.issue_name,
                    "tenor": tenor,
                    "yield": display_yield,
                    "issue_type": quote.issue_type,
                    "price": quote.median_price,
                }
            )
        prev_points = []
        if self.current_index > 0:
            prev_date = self.ordered_dates[self.current_index - 1]
            for quote in self.quotes_by_date.get(prev_date, []):
                tenor = quote.remaining_years
                display_yield = (
                    quote.median_simple_yield
                    if quote.issue_type == 1
                    else quote.median_compound_yield
                )
                if tenor is None or display_yield is None:
                    continue
                prev_points.append(
                    {
                        "issue_code": quote.issue_code,
                        "issue_name": quote.issue_name,
                        "tenor": tenor,
                        "yield": display_yield,
                        "issue_type": quote.issue_type,
                        "price": quote.median_price,
                    }
                )
        holdings_points = []
        for position in self.positions.values():
            if position.is_flat():
                continue
            entry_yield = position.entry_yield
            if entry_yield is None:
                continue
            quote = snapshot["quote_map"].get(position.issue_code)
            tenor = quote.remaining_years if quote else None
            if tenor is None and position.maturity_date and snapshot["date"]:
                remaining_days = (position.maturity_date - snapshot["date"]).days
                tenor = max(remaining_days / 365.25, 0.0)
            if tenor is None:
                continue
            side = "long" if position.face_value > 0 else "short"
            holdings_points.append(
                {
                    "issue_code": position.issue_code,
                    "issue_name": position.issue_name,
                    "tenor": tenor,
                    "entry_yield": entry_yield,
                    "issue_type": position.issue_type,
                    "side": side,
                }
            )
        holdings_points.sort(key=lambda point: (point["tenor"], point["issue_code"]))
        return {
            "today": today_points,
            "previous": prev_points,
            "holdings": holdings_points,
        }

    def _update_pnl_history(self, snapshot: Dict) -> None:
        current = snapshot["date"]
        entry = {
            "date": current.isoformat(),
            "cash": self.cash,
            "portfolio_value": snapshot["market_value"],
            "equity": self.cash + snapshot["market_value"],
            "unrealized": snapshot["unrealized"],
            "realized": self.realized_pnl,
            "dv01": snapshot["total_dv01"],
        }
        self.pnl_history[current] = entry

    def _pnl_history_list(self) -> List[Dict]:
        return list(self.pnl_history.values())

    def _serialize_state(self, snapshot: Dict) -> Dict:
        tradeables = self._build_tradeables_payload(snapshot["quotes_today"])
        yield_curve = self._build_yield_curve_payload(snapshot)
        return {
            "current_date": snapshot["date"].isoformat(),
            "available_dates": [day.isoformat() for day in self.ordered_dates],
            "cash": self.cash,
            "capital": self.initial_capital,
            "realized_pnl": self.realized_pnl,
            "positions": snapshot["positions_payload"],
            "positions_totals": {
                "market_value": snapshot["market_value"],
                "unrealized_pnl": snapshot["unrealized"],
                "dv01": snapshot["total_dv01"],
            },
            "tradeables": tradeables,
            "yield_curve": yield_curve,
            "pnl_series": self._pnl_history_list(),
        }


client = JSDAClient()
engine = TradingEngine(client)


class WebAPI:
    def initialize(self) -> Dict:
        today = date.today()
        default_start = date(2025, 9, 1)
        return {
            "default_start": default_start.isoformat(),
            "default_end": today.isoformat(),
            "capital": engine.initial_capital,
        }

    def load_data(self, start_date: str, end_date: str) -> Dict:
        start = self._parse_date(start_date, "開始日を正しく入力してください。")
        end = self._parse_date(end_date, "終了日を正しく入力してください。")
        if start > end:
            raise ValueError("開始日は終了日以前である必要があります。")
        state = engine.load_range(start, end)
        return sanitize_json(state)

    def get_state(self) -> Dict:
        return sanitize_json(engine.get_state())

    def move_day(self, delta: int) -> Dict:
        if delta not in (-1, 1):
            raise ValueError("日付移動は±1日のみ指定できます。")
        return sanitize_json(engine.move_day(delta))

    def set_day(self, target_date: str) -> Dict:
        target = self._parse_date(target_date, "日付の形式が不正です。")
        return sanitize_json(engine.set_day(target))

    def place_order(self, issue_code: str, side: str, amount_millions: float) -> Dict:
        return sanitize_json(engine.place_order(issue_code, side, amount_millions))

    @staticmethod
    def _parse_date(value: str, error_message: str) -> date:
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(error_message) from exc


def main() -> None:
    html_path = (Path(__file__).parent / "index.html").resolve()
    if not html_path.exists():
        raise FileNotFoundError(f"UI ファイルが見つかりません: {html_path}")
    api = WebAPI()
    webview.create_window(
        "円債トレードシミュレーター",
        html_path.as_uri(),
        js_api=api,
        width=1400,
        height=900,
    )
    webview.start()


if __name__ == "__main__":
    main()
