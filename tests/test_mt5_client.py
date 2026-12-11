from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from config import Settings
from core.models import Position
from core.mt5_client import MT5Client, MT5TradingDisabled, _load_mt5


class FakeMT5:
    TIMEFRAME_M15 = 15
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_FOK = 2
    ORDER_FILLING_RETURN = 3

    def __init__(self):
        self.initialized = False
        self.trade_allowed = True
        self.tradeapi_disabled = False
        self.fail_filling = None
        self.orders = []
        self.positions = []
        self.next_ticket = 1

    def initialize(self, **kwargs):
        self.initialized = True
        return True

    def shutdown(self):
        self.initialized = False

    def last_error(self):
        return (0, "ok")

    def account_info(self):
        return SimpleNamespace(
            login=12345678,
            server="Broker-Demo",
            balance=10_000.0,
            equity=10_010.0,
            margin=50.0,
            margin_free=9_960.0,
            margin_level=20_020.0,
            profit=10.0,
            currency="USD",
            leverage=100,
            company="Broker",
            name="Demo",
        )

    def terminal_info(self):
        return {
            "connected": self.initialized,
            "trade_allowed": self.trade_allowed,
            "tradeapi_disabled": self.tradeapi_disabled,
            "build": 5000,
            "path": "terminal64.exe",
            "data_path": "data",
        }

    def symbol_select(self, symbol, enable=True):
        return True

    def symbol_info(self, symbol):
        return SimpleNamespace(
            name=symbol,
            point=0.01,
            digits=2,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            trade_tick_value=0.01,
            trade_tick_size=0.01,
            trade_contract_size=1.0,
            spread=200,
            margin_initial=0.0,
            currency_profit="USD",
        )

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(
            time=1_700_000_000,
            bid=100.00,
            ask=100.02,
            last=100.01,
            volume=12.0,
        )

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        rows = []
        for index in range(count):
            price = 100.0 + index * 0.1
            rows.append(
                {
                    "time": 1_700_000_000 + index * 900,
                    "open": price,
                    "high": price + 0.2,
                    "low": price - 0.2,
                    "close": price + 0.05,
                    "tick_volume": 100,
                    "spread": 200,
                    "real_volume": 0,
                }
            )
        return rows

    def positions_get(self, symbol=None):
        return tuple(self.positions)

    def order_send(self, request):
        # The client mutates type_filling between retries; snapshot each call.
        self.orders.append(dict(request))
        filling = request.get("type_filling")
        if self.fail_filling is not None and filling == self.fail_filling:
            return SimpleNamespace(
                retcode=10030,
                deal=0,
                order=0,
                volume=0.0,
                price=0.0,
                comment="invalid filling",
                request_id=0,
            )
        if request.get("action") == self.TRADE_ACTION_SLTP:
            return SimpleNamespace(
                retcode=10009,
                deal=0,
                order=0,
                volume=0.0,
                price=0.0,
                comment="done",
                request_id=0,
            )
        return SimpleNamespace(
            retcode=10009,
            deal=10,
            order=10,
            volume=request.get("volume", 0.0),
            price=request.get("price", 0.0),
            comment="done",
            request_id=0,
        )


def make_settings(**overrides) -> Settings:
    values = dict(
        mt5_login=12345678,
        mt5_password="secret",
        mt5_server="Broker-Demo",
        symbols=("BTCUSD",),
        timeframe="M15",
        history_candles=60,
        dry_run=False,
        log_file="",
    )
    values.update(overrides)
    return Settings(**values)


def make_client(fake: FakeMT5 | None = None, **overrides) -> tuple[MT5Client, FakeMT5]:
    fake = fake or FakeMT5()
    settings = make_settings(**overrides)
    return MT5Client(settings, mt5_module=fake), fake


class MT5ClientTests(unittest.TestCase):
    def test_connect_returns_account(self):
        client, fake = make_client()
        account = client.connect()
        self.assertEqual(account.login, 12345678)
        self.assertEqual(account.balance, 10_000.0)
        self.assertTrue(fake.initialized)
        self.assertTrue(client.connected)

    def test_connect_refuses_disabled_autotrading(self):
        fake = FakeMT5()
        fake.trade_allowed = False
        client, _ = make_client(fake)
        with self.assertRaises(MT5TradingDisabled) as context:
            client.connect()
        self.assertIn("AutoTrading", str(context.exception))

    def test_connect_refuses_disabled_python_api(self):
        fake = FakeMT5()
        fake.tradeapi_disabled = True
        client, _ = make_client(fake)
        with self.assertRaises(MT5TradingDisabled) as context:
            client.connect()
        self.assertIn("Api=0", str(context.exception))

    def test_connect_can_skip_trading_check(self):
        fake = FakeMT5()
        fake.trade_allowed = False
        client, _ = make_client(fake)
        account = client.connect(require_trading=False)
        self.assertEqual(account.login, 12345678)

    def test_get_rates(self):
        client, _ = make_client()
        client.connect()
        candles = client.get_rates("BTCUSD", 50)
        self.assertEqual(len(candles), 50)
        self.assertGreater(candles[-1].close, candles[0].close)

    def test_place_order_retries_invalid_filling(self):
        fake = FakeMT5()
        fake.fail_filling = FakeMT5.ORDER_FILLING_IOC
        client, _ = make_client(fake)
        client.connect()
        result = client.place_order("BTCUSD", "BUY", 0.01, tp=101.0)
        self.assertTrue(result.ok)
        self.assertEqual(len(fake.orders), 2)
        self.assertEqual(fake.orders[0]["type_filling"], FakeMT5.ORDER_FILLING_IOC)
        self.assertEqual(fake.orders[1]["type_filling"], FakeMT5.ORDER_FILLING_FOK)
        self.assertEqual(fake.orders[1]["tp"], 101.0)

    def test_place_order_rejects_non_filling_error(self):
        fake = FakeMT5()
        original = fake.order_send

        def reject(request):
            fake.orders.append(request)
            return SimpleNamespace(
                retcode=10027,
                deal=0,
                order=0,
                volume=0.0,
                price=0.0,
                comment="AutoTrading disabled",
                request_id=0,
            )

        fake.order_send = reject
        client, _ = make_client(fake)
        client.connect()
        result = client.place_order("BTCUSD", "SELL", 0.01)
        self.assertFalse(result.ok)
        self.assertEqual(result.retcode, 10027)
        self.assertEqual(len(fake.orders), 1)
        fake.order_send = original

    def test_modify_position_sends_sltp(self):
        client, fake = make_client()
        client.connect()
        result = client.modify_position(77, sl=90.0, tp=110.0, symbol="BTCUSD")
        self.assertTrue(result.ok)
        request = fake.orders[-1]
        self.assertEqual(request["action"], FakeMT5.TRADE_ACTION_SLTP)
        self.assertEqual(request["position"], 77)
        self.assertEqual(request["tp"], 110.0)

    def test_close_position_sends_opposite_deal(self):
        client, fake = make_client()
        client.connect()
        position = Position(
            ticket=55,
            symbol="BTCUSD",
            side="BUY",
            volume=0.02,
            price_open=100.0,
            price_current=101.0,
            magic=20_261_205,
        )
        result = client.close_position(position)
        self.assertTrue(result.ok)
        request = fake.orders[-1]
        self.assertEqual(request["action"], FakeMT5.TRADE_ACTION_DEAL)
        self.assertEqual(request["type"], FakeMT5.ORDER_TYPE_SELL)
        self.assertEqual(request["position"], 55)
        self.assertEqual(request["volume"], 0.02)

    def test_close_all_filters_by_magic(self):
        client, fake = make_client()
        client.connect()
        fake.positions = [
            SimpleNamespace(
                ticket=1,
                symbol="BTCUSD",
                type=0,
                volume=0.01,
                price_open=100.0,
                price_current=100.0,
                sl=0.0,
                tp=0.0,
                profit=0.0,
                swap=0.0,
                magic=20_261_205,
                comment="bot",
                time=1,
            ),
            SimpleNamespace(
                ticket=2,
                symbol="BTCUSD",
                type=1,
                volume=0.01,
                price_open=100.0,
                price_current=100.0,
                sl=0.0,
                tp=0.0,
                profit=0.0,
                swap=0.0,
                magic=999,
                comment="manual",
                time=2,
            ),
        ]
        results = client.close_all(scope="bot", magic=20_261_205)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].ticket, 1)

    def test_shutdown(self):
        client, fake = make_client()
        client.connect()
        client.shutdown()
        self.assertFalse(fake.initialized)
        self.assertFalse(client.connected)

    def test_rpc_bridge_is_selected_from_settings(self):
        calls = {}

        class FakeMT5Linux:
            def __init__(self, host, port):
                calls["host"] = host
                calls["port"] = port

        module = SimpleNamespace(MetaTrader5=FakeMT5Linux)
        settings = make_settings(mt5_rpc_host="mt5", mt5_rpc_port=8001)
        with patch.dict(sys.modules, {"mt5linux": module}):
            _load_mt5(settings)
        self.assertEqual(calls, {"host": "mt5", "port": 8001})

    def test_rpc_connect_does_not_send_windows_only_kwargs(self):
        fake = FakeMT5()
        seen = {}
        original = fake.initialize

        def initialize(**kwargs):
            seen.update(kwargs)
            return original(**kwargs)

        fake.initialize = initialize
        client, _ = make_client(fake, mt5_rpc_host="mt5", mt5_rpc_port=8001)
        client.connect()
        self.assertEqual(
            set(seen),
            {"login", "password", "server"},
        )


if __name__ == "__main__":
    unittest.main()
