# 🧪 量化回测平台 - 完整测试指南

## 快速测试（已完成 ✅）

你已经成功完成了基础测试！现在可以进行更深入的测试。

---

## 📋 测试清单

### ✅ 阶段1：基础功能测试（无需 API）

**已完成的测试**：
- [x] 金融工具库安装和运行
- [x] 5种量化策略对比测试
- [x] 回测引擎性能验证

**测试结果**：
```
最佳策略: 布林带（收益 16.94%，夏普比率 1.85）
```

---

### 🎯 阶段2：单个策略深度测试

你可以单独测试每个策略：

```bash
# 测试双均线策略
python test_strategies.py 1

# 测试 RSI 策略
python test_strategies.py 2

# 测试 MACD 策略
python test_strategies.py 3

# 测试布林带策略（最佳）
python test_strategies.py 4

# 测试组合策略
python test_strategies.py 5
```

---

### 🤖 阶段3：AI 对话测试（需要 API Key）

这是最核心的功能：通过自然语言对话进行量化回测。

#### Step 1: 安装额外依赖

```bash
pip install langchain langchain-anthropic langgraph-codeact
```

#### Step 2: 配置 API Key

**方法A - 环境变量（推荐）**：
```bash
export ANTHROPIC_API_KEY="sk-ant-xxx"
```

**方法B - 代码中设置**：
编辑 `quant_backtest_example.py`，在开头添加：
```python
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-xxx"
```

**获取 API Key**：
- 访问：https://console.anthropic.com/
- 注册账号并获取 API key
- 新用户通常有免费额度

#### Step 3: 运行 CodeAct 示例

```bash
# 运行基础测试（单次对话）
python quant_backtest_example.py basic

# 运行多轮对话测试（展示变量持久化）
python quant_backtest_example.py multi

# 运行高级策略测试
python quant_backtest_example.py advanced

# 进入交互模式（最推荐！）
python quant_backtest_example.py interactive
```

#### Step 4: 交互式对话示例

进入交互模式后，你可以这样对话：

```
你: 测试贵州茅台的双均线策略，5日和20日，2023年数据

AI: [自动生成代码并执行]
    总收益率: 15.23%
    年化收益: 15.45%
    夏普比率: 1.32
    最大回撤: -8.67%

你: 如果改成10日和30日呢？

AI: [直接使用已有数据，只改均线参数]
    总收益率: 18.45%
    年化收益: 18.72%
    夏普比率: 1.58
    最大回撤: -6.23%

    这个参数组合表现更好！

你: 加上RSI<30的过滤条件

AI: [基于已有变量继续优化]
    总收益率: 22.34%
    已添加RSI过滤，效果进一步提升！
```

**核心优势**：变量持久化让你可以快速迭代优化策略，无需重复获取数据！

---

## 🔧 进阶测试

### 测试真实数据源（可选）

如果想用真实市场数据而非模拟数据：

#### A股数据（免费）

```bash
# 安装 AKShare
pip install akshare

# 修改代码使用真实数据
data = get_stock_data('600519.SH', '2023-01-01', '2023-12-31', source='akshare')
```

#### 美股数据（免费）

```bash
# 安装 yfinance
pip install yfinance

# 使用方法
data = get_stock_data('AAPL', '2023-01-01', '2023-12-31', source='yfinance')
```

#### A股高质量数据（付费推荐）

```bash
# 安装 Tushare
pip install tushare

# 注册获取 token: https://tushare.pro/register
# 修改 quant_tools.py 添加 Tushare 支持
```

---

## 📊 性能基准测试

### 测试回测速度

创建文件 `benchmark.py`：

```python
import time
from quant_tools import *

# 获取数据
data = get_stock_data('600519.SH', '2020-01-01', '2023-12-31')  # 4年数据

# 测试回测速度
start = time.time()
for i in range(10):
    ma5 = calculate_ma(data['close'], 5)
    ma20 = calculate_ma(data['close'], 20)
    signals = pd.Series(0, index=data.index)
    signals[ma5 > ma20] = 1
    results = backtest_strategy(data, signals)
end = time.time()

print(f"10次回测耗时: {end - start:.2f} 秒")
print(f"平均每次: {(end - start) / 10:.3f} 秒")
```

**预期性能**（现代笔记本）：
- 1年数据：~0.1秒
- 4年数据：~0.3秒

---

## 🐛 常见问题排查

### Q1: `ModuleNotFoundError: No module named 'pandas'`

**解决**：
```bash
pip install pandas numpy
```

### Q2: `ModuleNotFoundError: No module named 'langchain'`

**解决**：
```bash
pip install langchain langchain-anthropic langgraph-codeact
```

### Q3: API Key 错误

**检查**：
```bash
# 验证环境变量
echo $ANTHROPIC_API_KEY

# 或在 Python 中检查
python -c "import os; print(os.environ.get('ANTHROPIC_API_KEY', 'Not set'))"
```

### Q4: 回测结果不理想（策略亏损）

**这是正常的！** 不是所有策略都能盈利。你看到的模拟数据是随机生成的。

**建议**：
1. 尝试不同的参数组合
2. 使用真实历史数据
3. 参考测试脚本中的布林带策略（表现最好）

### Q5: AI 生成的代码有错

**解决**：
- 继续对话："代码报错了，请修正"
- AI 会自动修正错误
- 这就是多轮对话的优势！

---

## 🎓 学习路径

### 初学者（1-2天）

1. ✅ 运行 `python quant_tools.py` 理解工具函数
2. ✅ 运行 `python test_strategies.py all` 了解不同策略
3. 阅读 `QUANT_BACKTEST_PLAN.md` 理解产品规划
4. 尝试修改 `test_strategies.py` 中的参数

### 进阶用户（3-7天）

1. 配置 API Key
2. 运行 `python quant_backtest_example.py interactive`
3. 尝试用自然语言描述自己的策略
4. 研究 CodeAct 的 Prompt 设计（在 `quant_backtest_example.py` 中）
5. 集成真实数据源（AKShare/yfinance）

### 高级开发（1-2周）

1. 搭建 FastAPI 后端（参考 `QUANT_BACKTEST_PLAN.md`）
2. 开发 React 前端
3. 集成 TradingView 图表
4. 部署到云端
5. 开发用户注册和付费功能

---

## 📈 测试检查表

打印这个列表，完成后打勾：

**基础测试**（无需 API）
- [x] 安装 pandas 和 numpy
- [x] 运行 `python quant_tools.py`
- [x] 运行 `python test_strategies.py all`
- [ ] 单独测试每个策略（1-5）
- [ ] 修改策略参数并观察结果变化
- [ ] 阅读所有函数的文档字符串

**AI 对话测试**（需要 API）
- [ ] 获取 Anthropic API Key
- [ ] 配置环境变量
- [ ] 安装 langchain 相关包
- [ ] 运行基础测试 `python quant_backtest_example.py basic`
- [ ] 运行多轮对话测试 `multi`
- [ ] 进入交互模式 `interactive`
- [ ] 尝试至少3次不同的策略对话

**真实数据测试**（可选）
- [ ] 安装 AKShare
- [ ] 测试A股真实数据
- [ ] 安装 yfinance
- [ ] 测试美股真实数据
- [ ] 对比模拟数据和真实数据的回测结果

**性能测试**
- [ ] 运行性能基准测试
- [ ] 测试大数据集（3-5年）
- [ ] 测试复杂策略（多指标组合）

**代码理解**
- [ ] 理解 `quant_tools.py` 的每个函数
- [ ] 理解回测引擎的逻辑
- [ ] 理解 CodeAct 的工作原理
- [ ] 阅读并理解 Prompt 设计

---

## 🚀 下一步建议

完成测试后，你可以：

### 1. 开发自己的策略

在 `test_strategies.py` 中添加：

```python
def test_my_strategy():
    """你的自定义策略"""
    data = get_stock_data('YOUR_SYMBOL', '2023-01-01', '2023-12-31')

    # 你的策略逻辑
    # ...

    results = backtest_strategy(data, signals)
    return results
```

### 2. 优化现有策略

- 尝试不同的均线周期组合
- 调整 RSI 的阈值
- 组合多个技术指标
- 添加止损/止盈逻辑

### 3. 构建完整产品

参考 `QUANT_BACKTEST_PLAN.md` 和 `QUICKSTART_QUANT.md`：

- Week 1: 后端 API
- Week 2: 前端界面
- Week 3: 真实数据集成
- Week 4: 部署上线

### 4. 深入学习

- **CodeAct 论文**: https://arxiv.org/abs/2402.01030
- **LangGraph 文档**: https://langchain-ai.github.io/langgraph/
- **量化交易书籍**: 《量化投资：以Python为工具》
- **技术指标**: TradingView 学习中心

---

## 💬 获取帮助

遇到问题？

1. **查看代码注释**：所有函数都有详细的文档字符串
2. **查看示例**：`test_strategies.py` 包含5个完整示例
3. **阅读文档**：
   - `README.md` - 项目概述
   - `QUANT_BACKTEST_PLAN.md` - 完整计划
   - `QUICKSTART_QUANT.md` - 快速开始
4. **调试技巧**：在代码中添加 `print()` 语句查看中间结果

---

## ✅ 测试完成标准

你可以认为测试完成，如果你能够：

1. ✅ 独立运行所有测试脚本
2. ✅ 理解每个策略的逻辑
3. ✅ 通过 AI 对话完成一次策略回测
4. ✅ 解释回测结果中的各项指标
5. ✅ 修改策略参数并观察结果变化
6. ✅ 创建自己的简单策略

---

**祝测试顺利！** 🎉

记住：量化交易不是找到"圣杯策略"，而是通过系统化的方法持续优化和管理风险。
