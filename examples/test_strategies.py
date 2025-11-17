"""
快速测试脚本 - 无需 API key
测试不同的量化策略，查看回测结果
"""

from quant_tools import *
import pandas as pd

def test_dual_ma_strategy():
    """测试双均线策略"""
    print("=" * 60)
    print("策略1: 双均线策略")
    print("=" * 60)
    print("规则: 5日均线上穿20日均线买入，下穿卖出\n")

    # 获取数据
    data = get_stock_data('600519.SH', '2023-01-01', '2023-12-31')

    # 计算均线
    ma5 = calculate_ma(data['close'], 5)
    ma20 = calculate_ma(data['close'], 20)

    # 生成交易信号
    signals = pd.Series(0, index=data.index)
    signals[ma5 > ma20] = 1  # 金叉买入

    # 回测
    results = backtest_strategy(data, signals)

    print(f"📊 回测结果:")
    print(f"  总收益率: {results['total_return']:.2%}")
    print(f"  年化收益: {results['annual_return']:.2%}")
    print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {results['max_drawdown']:.2%}")
    print(f"  胜率: {results['win_rate']:.2%}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  最终权益: ¥{results['final_equity']:,.2f}")
    print()

    return results


def test_rsi_strategy():
    """测试RSI超买超卖策略"""
    print("=" * 60)
    print("策略2: RSI超买超卖策略")
    print("=" * 60)
    print("规则: RSI < 30 买入（超卖），RSI > 70 卖出（超买）\n")

    # 获取数据
    data = get_stock_data('000001.SZ', '2023-01-01', '2023-12-31')

    # 计算RSI
    rsi = calculate_rsi(data['close'], period=14)

    # 生成交易信号
    signals = pd.Series(0, index=data.index)
    signals[rsi < 30] = 1  # 超卖买入
    signals[rsi > 70] = 0  # 超买卖出

    # 回测
    results = backtest_strategy(data, signals)

    print(f"📊 回测结果:")
    print(f"  总收益率: {results['total_return']:.2%}")
    print(f"  年化收益: {results['annual_return']:.2%}")
    print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {results['max_drawdown']:.2%}")
    print(f"  胜率: {results['win_rate']:.2%}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  最终权益: ¥{results['final_equity']:,.2f}")
    print()

    return results


def test_macd_strategy():
    """测试MACD策略"""
    print("=" * 60)
    print("策略3: MACD金叉死叉策略")
    print("=" * 60)
    print("规则: MACD上穿Signal线买入，下穿卖出\n")

    # 获取数据
    data = get_stock_data('AAPL', '2023-01-01', '2023-12-31')

    # 计算MACD
    macd_data = calculate_macd(data['close'])

    # 生成交易信号
    signals = pd.Series(0, index=data.index)
    signals[macd_data['macd'] > macd_data['signal']] = 1  # 金叉买入

    # 回测
    results = backtest_strategy(data, signals)

    print(f"📊 回测结果:")
    print(f"  总收益率: {results['total_return']:.2%}")
    print(f"  年化收益: {results['annual_return']:.2%}")
    print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {results['max_drawdown']:.2%}")
    print(f"  胜率: {results['win_rate']:.2%}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  最终权益: ¥{results['final_equity']:,.2f}")
    print()

    return results


def test_bollinger_bands_strategy():
    """测试布林带策略"""
    print("=" * 60)
    print("策略4: 布林带突破策略")
    print("=" * 60)
    print("规则: 价格触及下轨买入，触及上轨卖出\n")

    # 获取数据
    data = get_stock_data('TSLA', '2023-01-01', '2023-12-31')

    # 计算布林带
    bb = calculate_bollinger_bands(data['close'])

    # 生成交易信号
    signals = pd.Series(0, index=data.index)
    signals[data['close'] < bb['lower']] = 1  # 突破下轨买入
    signals[data['close'] > bb['upper']] = 0  # 突破上轨卖出

    # 回测
    results = backtest_strategy(data, signals)

    print(f"📊 回测结果:")
    print(f"  总收益率: {results['total_return']:.2%}")
    print(f"  年化收益: {results['annual_return']:.2%}")
    print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {results['max_drawdown']:.2%}")
    print(f"  胜率: {results['win_rate']:.2%}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  最终权益: ¥{results['final_equity']:,.2f}")
    print()

    return results


def test_combined_strategy():
    """测试组合策略：双均线 + RSI 过滤"""
    print("=" * 60)
    print("策略5: 组合策略（双均线 + RSI过滤）")
    print("=" * 60)
    print("规则: MA5 > MA20 且 RSI < 70 时买入\n")

    # 获取数据
    data = get_stock_data('600519.SH', '2023-01-01', '2023-12-31')

    # 计算指标
    ma5 = calculate_ma(data['close'], 5)
    ma20 = calculate_ma(data['close'], 20)
    rsi = calculate_rsi(data['close'])

    # 生成交易信号（组合条件）
    signals = pd.Series(0, index=data.index)
    signals[(ma5 > ma20) & (rsi < 70)] = 1  # 双重条件

    # 回测
    results = backtest_strategy(data, signals)

    print(f"📊 回测结果:")
    print(f"  总收益率: {results['total_return']:.2%}")
    print(f"  年化收益: {results['annual_return']:.2%}")
    print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {results['max_drawdown']:.2%}")
    print(f"  胜率: {results['win_rate']:.2%}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  最终权益: ¥{results['final_equity']:,.2f}")
    print()

    return results


def compare_strategies():
    """对比不同策略的表现"""
    print("\n" + "=" * 60)
    print("策略对比汇总")
    print("=" * 60)

    strategies = [
        ("双均线", test_dual_ma_strategy()),
        ("RSI", test_rsi_strategy()),
        ("MACD", test_macd_strategy()),
        ("布林带", test_bollinger_bands_strategy()),
        ("组合策略", test_combined_strategy()),
    ]

    print("\n📊 策略排名（按总收益）:")
    print("-" * 60)
    sorted_strategies = sorted(strategies, key=lambda x: x[1]['total_return'], reverse=True)

    for i, (name, result) in enumerate(sorted_strategies, 1):
        print(f"{i}. {name:12s} | 收益: {result['total_return']:>7.2%} | 夏普: {result['sharpe_ratio']:>5.2f} | 回撤: {result['max_drawdown']:>7.2%}")

    print("\n最佳策略: " + sorted_strategies[0][0])


if __name__ == "__main__":
    import sys

    print("🚀 量化策略测试工具")
    print("使用模拟数据，无需API密钥\n")

    if len(sys.argv) > 1:
        strategy = sys.argv[1]
        if strategy == "1":
            test_dual_ma_strategy()
        elif strategy == "2":
            test_rsi_strategy()
        elif strategy == "3":
            test_macd_strategy()
        elif strategy == "4":
            test_bollinger_bands_strategy()
        elif strategy == "5":
            test_combined_strategy()
        elif strategy == "all":
            compare_strategies()
        else:
            print(f"未知策略编号: {strategy}")
            print("使用方法: python test_strategies.py [1-5|all]")
    else:
        # 默认运行所有策略对比
        compare_strategies()
