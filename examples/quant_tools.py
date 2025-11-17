"""
量化回测工具函数库
提供股票数据获取、技术指标计算、回测引擎等功能
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional


def get_stock_data(
    symbol: str, start_date: str, end_date: str, source: str = "demo"
) -> pd.DataFrame:
    """获取股票历史数据

    Args:
        symbol: 股票代码
            - A股格式: '000001.SZ'(深圳) 或 '600519.SH'(上海)
            - 美股格式: 'AAPL', 'TSLA'
        start_date: 开始日期 'YYYY-MM-DD'
        end_date: 结束日期 'YYYY-MM-DD'
        source: 数据源 ('akshare', 'yfinance', 'demo')

    Returns:
        DataFrame with columns: date, open, high, low, close, volume

    Example:
        >>> data = get_stock_data('600519.SH', '2023-01-01', '2023-12-31')
        >>> print(data.head())
    """
    if source == "demo":
        # 生成模拟数据用于演示
        return _generate_demo_data(symbol, start_date, end_date)

    elif source == "akshare":
        try:
            import akshare as ak

            # 处理A股代码格式
            if symbol.endswith(".SH") or symbol.endswith(".SZ"):
                code = symbol.split(".")[0]
                df = ak.stock_zh_a_hist(
                    symbol=code, start_date=start_date.replace("-", ""), end_date=end_date.replace("-", ""), adjust="qfq"
                )
                df.columns = ["date", "open", "close", "high", "low", "volume", "amount", "amplitude", "pct_change", "change", "turnover"]
                df = df[["date", "open", "high", "low", "close", "volume"]]
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
                return df
        except ImportError:
            raise ImportError("请先安装 akshare: pip install akshare")

    elif source == "yfinance":
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            df = df[["Open", "High", "Low", "Close", "Volume"]]
            df.columns = ["open", "high", "low", "close", "volume"]
            df.index.name = "date"
            return df
        except ImportError:
            raise ImportError("请先安装 yfinance: pip install yfinance")

    else:
        raise ValueError(f"不支持的数据源: {source}")


def _generate_demo_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """生成模拟股票数据"""
    dates = pd.date_range(start=start_date, end=end_date, freq="B")  # B = business day
    n = len(dates)

    # 生成随机价格走势（带趋势的随机游走）
    np.random.seed(hash(symbol) % 2**32)  # 基于symbol生成确定性随机数
    returns = np.random.randn(n) * 0.02 + 0.0005  # 日收益率
    price = 100 * (1 + returns).cumprod()  # 累积收益

    df = pd.DataFrame(
        {
            "open": price * (1 + np.random.randn(n) * 0.005),
            "high": price * (1 + np.abs(np.random.randn(n)) * 0.01),
            "low": price * (1 - np.abs(np.random.randn(n)) * 0.01),
            "close": price,
            "volume": np.random.randint(1000000, 10000000, n),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def calculate_ma(prices: pd.Series, window: int) -> pd.Series:
    """计算移动平均线（Moving Average）

    Args:
        prices: 价格序列（通常是收盘价）
        window: 时间窗口（天数）

    Returns:
        移动平均线序列

    Example:
        >>> ma5 = calculate_ma(data['close'], 5)
        >>> ma20 = calculate_ma(data['close'], 20)
    """
    return prices.rolling(window=window).mean()


def calculate_ema(prices: pd.Series, span: int) -> pd.Series:
    """计算指数移动平均线（Exponential Moving Average）

    Args:
        prices: 价格序列
        span: 时间跨度

    Returns:
        EMA序列
    """
    return prices.ewm(span=span, adjust=False).mean()


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """计算相对强弱指标（RSI）

    Args:
        prices: 价格序列
        period: 计算周期（默认14）

    Returns:
        RSI值（0-100）

    解读：
        - RSI > 70: 超买区域
        - RSI < 30: 超卖区域
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(
    prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> Dict[str, pd.Series]:
    """计算MACD指标（Moving Average Convergence Divergence）

    Args:
        prices: 价格序列
        fast: 快线周期（默认12）
        slow: 慢线周期（默认26）
        signal: 信号线周期（默认9）

    Returns:
        字典包含:
            - 'macd': MACD线
            - 'signal': 信号线
            - 'histogram': 柱状图（MACD - Signal）

    Example:
        >>> macd_data = calculate_macd(data['close'])
        >>> print(macd_data['macd'])
    """
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    macd = ema_fast - ema_slow
    signal_line = calculate_ema(macd, signal)
    histogram = macd - signal_line

    return {"macd": macd, "signal": signal_line, "histogram": histogram}


def calculate_bollinger_bands(
    prices: pd.Series, window: int = 20, num_std: int = 2
) -> Dict[str, pd.Series]:
    """计算布林带（Bollinger Bands）

    Args:
        prices: 价格序列
        window: 时间窗口（默认20）
        num_std: 标准差倍数（默认2）

    Returns:
        字典包含:
            - 'upper': 上轨
            - 'middle': 中轨（移动平均）
            - 'lower': 下轨
    """
    middle = calculate_ma(prices, window)
    std = prices.rolling(window=window).std()
    upper = middle + (std * num_std)
    lower = middle - (std * num_std)

    return {"upper": upper, "middle": middle, "lower": lower}


def calculate_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """计算平均真实波幅（ATR - Average True Range）

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        period: 计算周期

    Returns:
        ATR序列
    """
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr


def backtest_strategy(
    data: pd.DataFrame,
    signals: pd.Series,
    initial_capital: float = 100000,
    commission: float = 0.0003,
) -> Dict:
    """回测交易策略

    Args:
        data: 包含价格数据的DataFrame（必须有'close'列）
        signals: 交易信号序列
            - 1: 买入/持有
            - -1: 卖出/做空（如果支持）
            - 0: 空仓
        initial_capital: 初始资金（默认10万）
        commission: 手续费率（默认万3）

    Returns:
        回测结果字典:
            - total_return: 总收益率
            - annual_return: 年化收益率
            - sharpe_ratio: 夏普比率
            - max_drawdown: 最大回撤
            - win_rate: 胜率
            - trade_count: 交易次数
            - equity_curve: 资金曲线
            - trade_log: 交易记录

    Example:
        >>> signals = pd.Series(0, index=data.index)
        >>> signals[ma5 > ma20] = 1  # 金叉买入
        >>> results = backtest_strategy(data, signals)
        >>> print(f"总收益: {results['total_return']:.2%}")
    """
    # 确保索引对齐
    signals = signals.reindex(data.index, fill_value=0)
    prices = data["close"]

    # 初始化
    positions = signals.copy()  # 持仓状态
    cash = initial_capital
    holdings = 0  # 持股数量
    equity_curve = []
    trade_log = []

    for i, (date, price) in enumerate(prices.items()):
        # 前一天的持仓
        prev_position = positions.iloc[i - 1] if i > 0 else 0
        current_signal = signals.iloc[i]

        # 检测买卖信号
        if current_signal == 1 and prev_position != 1 and cash > 0:
            # 买入
            shares_to_buy = int(cash / (price * (1 + commission)))
            if shares_to_buy > 0:
                cost = shares_to_buy * price * (1 + commission)
                cash -= cost
                holdings += shares_to_buy
                trade_log.append(
                    {
                        "date": date,
                        "action": "BUY",
                        "price": price,
                        "shares": shares_to_buy,
                        "cost": cost,
                    }
                )

        elif current_signal != 1 and prev_position == 1 and holdings > 0:
            # 卖出
            proceeds = holdings * price * (1 - commission)
            cash += proceeds
            trade_log.append(
                {
                    "date": date,
                    "action": "SELL",
                    "price": price,
                    "shares": holdings,
                    "proceeds": proceeds,
                }
            )
            holdings = 0

        # 计算当前权益
        equity = cash + holdings * price
        equity_curve.append(equity)

    # 转换为Series
    equity_curve = pd.Series(equity_curve, index=data.index)

    # 计算性能指标
    total_return = (equity_curve.iloc[-1] - initial_capital) / initial_capital
    days = (data.index[-1] - data.index[0]).days
    annual_return = (1 + total_return) ** (365 / days) - 1

    # 计算夏普比率（假设无风险利率3%）
    returns = equity_curve.pct_change().dropna()
    excess_returns = returns - 0.03 / 252  # 日化无风险利率
    sharpe_ratio = (
        np.sqrt(252) * excess_returns.mean() / excess_returns.std()
        if len(excess_returns) > 0
        else 0
    )

    # 最大回撤
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    # 胜率
    if len(trade_log) > 0:
        buy_trades = [t for t in trade_log if t["action"] == "BUY"]
        sell_trades = [t for t in trade_log if t["action"] == "SELL"]
        wins = sum(
            1
            for b, s in zip(buy_trades, sell_trades)
            if s["proceeds"] > b["cost"]
        )
        win_rate = wins / len(sell_trades) if len(sell_trades) > 0 else 0
    else:
        win_rate = 0

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "trade_count": len(trade_log),
        "equity_curve": equity_curve,
        "trade_log": trade_log,
        "final_equity": equity_curve.iloc[-1],
    }


def calculate_returns(prices: pd.Series) -> pd.Series:
    """计算收益率序列"""
    return prices.pct_change()


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.03) -> float:
    """计算夏普比率

    Args:
        returns: 收益率序列
        risk_free_rate: 无风险利率（年化）

    Returns:
        夏普比率
    """
    excess_returns = returns - risk_free_rate / 252
    return np.sqrt(252) * excess_returns.mean() / excess_returns.std()


# 示例：如何使用这些工具
if __name__ == "__main__":
    # 获取数据
    data = get_stock_data("600519.SH", "2023-01-01", "2023-12-31")
    print("数据预览:")
    print(data.head())
    print(f"\n数据形状: {data.shape}")

    # 计算技术指标
    ma5 = calculate_ma(data["close"], 5)
    ma20 = calculate_ma(data["close"], 20)
    rsi = calculate_rsi(data["close"])
    macd_data = calculate_macd(data["close"])

    print("\n技术指标示例:")
    print(f"MA5最新值: {ma5.iloc[-1]:.2f}")
    print(f"MA20最新值: {ma20.iloc[-1]:.2f}")
    print(f"RSI最新值: {rsi.iloc[-1]:.2f}")

    # 生成简单的交易信号（双均线策略）
    signals = pd.Series(0, index=data.index)
    signals[ma5 > ma20] = 1  # 金叉买入
    signals[ma5 < ma20] = 0  # 死叉卖出

    # 回测
    results = backtest_strategy(data, signals)
    print("\n回测结果:")
    print(f"总收益率: {results['total_return']:.2%}")
    print(f"年化收益: {results['annual_return']:.2%}")
    print(f"夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"最大回撤: {results['max_drawdown']:.2%}")
    print(f"胜率: {results['win_rate']:.2%}")
    print(f"交易次数: {results['trade_count']}")
    print(f"最终权益: ¥{results['final_equity']:,.2f}")
