"""
量化回测平台示例
展示如何使用 langgraph-codeact 构建AI驱动的量化交易回测系统
"""

import builtins
import contextlib
import io
from typing import Any

from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver

from langgraph_codeact import create_codeact, create_default_prompt
from quant_tools import (
    get_stock_data,
    calculate_ma,
    calculate_ema,
    calculate_rsi,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_atr,
    backtest_strategy,
    calculate_returns,
    calculate_sharpe_ratio,
)

# ==================== 沙箱环境 ====================


def eval(code: str, _locals: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """代码执行沙箱（演示用，生产环境应使用Pyodide）"""
    original_keys = set(_locals.keys())

    try:
        with contextlib.redirect_stdout(io.StringIO()) as f:
            exec(code, builtins.__dict__, _locals)
        result = f.getvalue()
        if not result:
            result = "<代码执行成功，无输出>"
    except Exception as e:
        result = f"执行错误: {repr(e)}\n\n请检查代码并重试。"

    # 捕获新创建的变量
    new_keys = set(_locals.keys()) - original_keys
    new_vars = {key: _locals[key] for key in new_keys}
    return result, new_vars


# ==================== Prompt 设计 ====================

QUANT_SYSTEM_PROMPT = """你是一个专业的量化交易助手。用户会用自然语言描述交易策略，你需要生成Python代码来实现回测。

可用的工具函数：

# 数据获取
def get_stock_data(symbol: str, start_date: str, end_date: str, source: str = 'demo') -> pd.DataFrame:
    '''获取股票历史数据

    参数:
        symbol: 股票代码（A股: '600519.SH', 美股: 'AAPL'）
        start_date: 开始日期 'YYYY-MM-DD'
        end_date: 结束日期 'YYYY-MM-DD'
        source: 数据源 ('demo', 'akshare', 'yfinance')

    返回: DataFrame包含 date, open, high, low, close, volume
    '''

# 技术指标计算
def calculate_ma(prices: pd.Series, window: int) -> pd.Series:
    '''计算简单移动平均线'''

def calculate_ema(prices: pd.Series, span: int) -> pd.Series:
    '''计算指数移动平均线'''

def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    '''计算RSI指标（0-100），>70超买，<30超卖'''

def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    '''计算MACD，返回 {'macd': Series, 'signal': Series, 'histogram': Series}'''

def calculate_bollinger_bands(prices: pd.Series, window: int = 20, num_std: int = 2) -> dict:
    '''计算布林带，返回 {'upper': Series, 'middle': Series, 'lower': Series}'''

def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    '''计算平均真实波幅（ATR）'''

# 回测引擎
def backtest_strategy(data: pd.DataFrame, signals: pd.Series, initial_capital: float = 100000, commission: float = 0.0003) -> dict:
    '''回测策略

    参数:
        data: 价格数据（必须包含'close'列）
        signals: 交易信号（1=买入/持有，0=空仓，-1=卖出）
        initial_capital: 初始资金（默认10万）
        commission: 手续费率（默认万3）

    返回:
        {
            'total_return': 总收益率,
            'annual_return': 年化收益率,
            'sharpe_ratio': 夏普比率,
            'max_drawdown': 最大回撤,
            'win_rate': 胜率,
            'trade_count': 交易次数,
            'equity_curve': 资金曲线,
            'trade_log': 交易记录
        }
    '''

# 辅助函数
def calculate_returns(prices: pd.Series) -> pd.Series:
    '''计算收益率序列'''

def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.03) -> float:
    '''计算夏普比率'''

重要提示：
1. 所有计算结果必须用 print() 输出，否则用户看不到
2. 变量会在多轮对话中保留，可以直接引用
3. 交易信号: 1(买入/持有)、0(空仓)、-1(卖出)
4. 日期格式: 'YYYY-MM-DD'
5. 股票代码: A股用 '600519.SH'(上海) 或 '000001.SZ'(深圳)，美股用 'AAPL'
6. 默认使用演示数据（source='demo'），实盘需要安装数据源

代码示例：

# 示例1: 双均线策略
```python
# 获取数据
data = get_stock_data('600519.SH', '2023-01-01', '2023-12-31')

# 计算均线
ma5 = calculate_ma(data['close'], 5)
ma20 = calculate_ma(data['close'], 20)

# 生成信号
signals = pd.Series(0, index=data.index)
signals[ma5 > ma20] = 1  # 金叉买入

# 回测
results = backtest_strategy(data, signals)
print(f"总收益率: {results['total_return']:.2%}")
print(f"年化收益: {results['annual_return']:.2%}")
print(f"夏普比率: {results['sharpe_ratio']:.2f}")
print(f"最大回撤: {results['max_drawdown']:.2%}")
print(f"胜率: {results['win_rate']:.2%}")
print(f"交易次数: {results['trade_count']}")
```

# 示例2: RSI策略
```python
data = get_stock_data('AAPL', '2023-01-01', '2023-12-31')
rsi = calculate_rsi(data['close'])

signals = pd.Series(0, index=data.index)
signals[rsi < 30] = 1  # 超卖买入
signals[rsi > 70] = 0  # 超买卖出

results = backtest_strategy(data, signals)
print(f"总收益: {results['total_return']:.2%}")
```

请根据用户的策略描述，生成清晰的Python代码来实现回测。
记住：每次都要 print() 输出关键结果！
"""

# ==================== 工具列表 ====================

tools = [
    get_stock_data,
    calculate_ma,
    calculate_ema,
    calculate_rsi,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_atr,
    backtest_strategy,
    calculate_returns,
    calculate_sharpe_ratio,
]

# ==================== 创建 CodeAct Agent ====================

# 选择模型（可以改成其他模型）
model = init_chat_model("claude-3-7-sonnet-latest", model_provider="anthropic")

# 使用自定义 Prompt
code_act = create_codeact(
    model,
    tools,
    eval,
    prompt=QUANT_SYSTEM_PROMPT
)

# 编译 Agent（带会话记忆）
agent = code_act.compile(checkpointer=MemorySaver())

# ==================== 测试示例 ====================


def test_basic_strategy():
    """测试基础双均线策略"""
    print("=" * 60)
    print("测试案例 1: 双均线策略")
    print("=" * 60)

    messages = [
        {
            "role": "user",
            "content": "我想测试贵州茅台(600519.SH)的双均线策略，5日线和20日线，回测2023年全年",
        }
    ]

    for typ, chunk in agent.stream(
        {"messages": messages},
        stream_mode=["values", "messages"],
        config={"configurable": {"thread_id": "test1"}},
    ):
        if typ == "messages":
            print(chunk[0].content, end="")
        elif typ == "values":
            print("\n")


def test_multi_turn_conversation():
    """测试多轮对话（变量持久化）"""
    print("\n\n" + "=" * 60)
    print("测试案例 2: 多轮对话优化策略")
    print("=" * 60)

    config = {"configurable": {"thread_id": "test2"}}

    # 第一轮：基础策略
    print("\n【第一轮】建立基础策略\n")
    messages1 = [
        {
            "role": "user",
            "content": "测试平安银行(000001.SZ)的双均线策略，10日和30日，2023年数据",
        }
    ]

    for typ, chunk in agent.stream(
        {"messages": messages1}, stream_mode=["values", "messages"], config=config
    ):
        if typ == "messages":
            print(chunk[0].content, end="")

    # 第二轮：参数优化（利用变量持久化）
    print("\n\n【第二轮】优化参数\n")
    messages2 = [{"role": "user", "content": "如果改成5日和20日均线呢？对比一下哪个更好"}]

    for typ, chunk in agent.stream(
        {"messages": messages2}, stream_mode=["values", "messages"], config=config
    ):
        if typ == "messages":
            print(chunk[0].content, end="")

    # 第三轮：增加过滤条件
    print("\n\n【第三轮】增加RSI过滤\n")
    messages3 = [
        {"role": "user", "content": "在表现更好的那个策略基础上，加上RSI<30的买入条件"}
    ]

    for typ, chunk in agent.stream(
        {"messages": messages3}, stream_mode=["values", "messages"], config=config
    ):
        if typ == "messages":
            print(chunk[0].content, end="")


def test_advanced_strategy():
    """测试高级策略"""
    print("\n\n" + "=" * 60)
    print("测试案例 3: MACD + 布林带组合策略")
    print("=" * 60)

    messages = [
        {
            "role": "user",
            "content": """测试苹果股票(AAPL)的组合策略，2023年数据：
            - MACD金叉时买入
            - 价格突破布林带上轨时卖出
            - 计算收益和风险指标""",
        }
    ]

    for typ, chunk in agent.stream(
        {"messages": messages},
        stream_mode=["values", "messages"],
        config={"configurable": {"thread_id": "test3"}},
    ):
        if typ == "messages":
            print(chunk[0].content, end="")
        elif typ == "values":
            print("\n")


def interactive_mode():
    """交互式模式"""
    print("\n\n" + "=" * 60)
    print("进入交互模式（输入 'exit' 退出）")
    print("=" * 60)

    config = {"configurable": {"thread_id": "interactive"}}

    print("\n提示：你可以尝试这些问题：")
    print("  - 测试茅台的双均线策略")
    print("  - 如果改成其他参数呢？")
    print("  - 加上成交量过滤条件")
    print("  - 对比不同股票的表现\n")

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() in ["exit", "quit", "退出"]:
            print("退出交互模式")
            break

        if not user_input:
            continue

        print("\nAI: ", end="")
        messages = [{"role": "user", "content": user_input}]

        for typ, chunk in agent.stream(
            {"messages": messages}, stream_mode=["values", "messages"], config=config
        ):
            if typ == "messages":
                print(chunk[0].content, end="")


# ==================== 主函数 ====================

if __name__ == "__main__":
    import sys

    print("🚀 量化回测平台 - CodeAct 驱动")
    print("基于 langgraph-codeact 构建\n")

    # 可以通过命令行参数选择测试
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "basic":
            test_basic_strategy()
        elif mode == "multi":
            test_multi_turn_conversation()
        elif mode == "advanced":
            test_advanced_strategy()
        elif mode == "interactive":
            interactive_mode()
        else:
            print(f"未知模式: {mode}")
            print("可用模式: basic, multi, advanced, interactive")
    else:
        # 默认运行所有测试
        test_basic_strategy()
        test_multi_turn_conversation()
        test_advanced_strategy()

        # 询问是否进入交互模式
        print("\n" + "=" * 60)
        choice = input("\n是否进入交互模式？(y/n): ").strip().lower()
        if choice == "y":
            interactive_mode()

    print("\n✅ 测试完成！")
