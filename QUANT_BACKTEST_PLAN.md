# 量化回测平台 - 项目实施方案

## 📋 项目概述

**产品名称**: QuantChat (暂定)
**定位**: AI驱动的零代码量化交易回测平台
**核心价值**: 让非程序员通过自然语言对话完成专业级量化策略回测

---

## 🎯 MVP 功能清单（4周交付）

### Week 1: 核心引擎开发
- [x] 金融工具函数库
  - 数据获取（A股/美股）
  - 技术指标计算（均线、RSI、MACD等）
  - 回测引擎（收益计算、风险指标）
- [x] CodeAct 金融领域 Prompt 工程
- [x] 基础测试用例

### Week 2: 后端服务
- [ ] FastAPI 后端框架搭建
- [ ] LangGraph CodeAct 集成
- [ ] Pyodide 沙箱环境配置
- [ ] 用户会话管理（多轮对话）
- [ ] API 接口设计

### Week 3: 前端开发
- [ ] React 前端框架
- [ ] 对话界面（类 ChatGPT）
- [ ] TradingView Lightweight Charts 集成
- [ ] 回测结果展示面板
- [ ] 策略代码查看器

### Week 4: 集成与测试
- [ ] 前后端联调
- [ ] 典型策略测试（双均线、RSI、布林带）
- [ ] 性能优化
- [ ] 用户体验打磨
- [ ] 部署到云端

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                         用户浏览器                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  对话界面     │  │  图表展示     │  │  代码查看器   │      │
│  │  (React)     │  │(TradingView) │  │  (Monaco)    │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│           │                │                  │              │
│           └────────────────┴──────────────────┘              │
│                           │                                  │
│                    WebSocket / REST API                      │
└───────────────────────────┼──────────────────────────────────┘
                            │
┌───────────────────────────┼──────────────────────────────────┐
│                      后端服务 (FastAPI)                       │
│  ┌─────────────────────────────────────────────────────────┐│
│  │          LangGraph CodeAct Agent                        ││
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ ││
│  │  │  Claude LLM  │  │ Prompt系统   │  │ 会话管理     │ ││
│  │  └──────────────┘  └──────────────┘  └──────────────┘ ││
│  └─────────────────────────────────────────────────────────┘│
│  ┌─────────────────────────────────────────────────────────┐│
│  │          Pyodide 代码沙箱                               ││
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ ││
│  │  │ 金融工具库   │  │ Pandas/Numpy │  │ 数据缓存     │ ││
│  │  └──────────────┘  └──────────────┘  └──────────────┘ ││
│  └─────────────────────────────────────────────────────────┘│
└───────────────────────────┼──────────────────────────────────┘
                            │
┌───────────────────────────┼──────────────────────────────────┐
│                     数据层                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Tushare API  │  │  yfinance    │  │  Redis缓存   │      │
│  │   (A股)      │  │   (美股)     │  │  (行情数据)  │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

---

## 💻 技术栈详细说明

### 前端
```javascript
- React 18 + TypeScript
- Vite (构建工具)
- TradingView Lightweight Charts (K线图)
- Monaco Editor (代码编辑器，可选)
- Ant Design / shadcn/ui (UI组件)
- React Query (数据状态管理)
```

### 后端
```python
- Python 3.11+
- FastAPI (Web框架)
- LangGraph + LangChain (AI编排)
- Anthropic Claude API (LLM)
- Pyodide (浏览器Python沙箱)
- Redis (会话缓存)
- PostgreSQL (用户数据，可选)
```

### 数据源
```python
- Tushare Pro (A股数据，需要积分)
- AKShare (备选，免费但不稳定)
- yfinance (美股数据，免费)
- ccxt (加密货币数据，未来扩展)
```

---

## 🛠️ 核心代码模块

### 1. 金融工具函数库 (`quant_tools.py`)

```python
def get_stock_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """获取股票历史数据

    Args:
        symbol: 股票代码（如 '000001.SZ' 或 'AAPL'）
        start_date: 开始日期 'YYYY-MM-DD'
        end_date: 结束日期 'YYYY-MM-DD'

    Returns:
        包含 open/high/low/close/volume 的 DataFrame
    """

def calculate_ma(prices: pd.Series, window: int) -> pd.Series:
    """计算移动平均线"""

def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """计算相对强弱指标"""

def calculate_macd(prices: pd.Series) -> dict:
    """计算MACD指标

    Returns:
        {'macd': Series, 'signal': Series, 'histogram': Series}
    """

def backtest_strategy(data: pd.DataFrame, signals: pd.Series) -> dict:
    """回测策略

    Args:
        data: 包含价格数据的DataFrame
        signals: 交易信号 (1=买入, -1=卖出, 0=持有)

    Returns:
        {
            'total_return': float,
            'annual_return': float,
            'sharpe_ratio': float,
            'max_drawdown': float,
            'win_rate': float,
            'trade_count': int,
            'equity_curve': pd.Series
        }
    """
```

### 2. CodeAct Prompt 设计

```python
QUANT_SYSTEM_PROMPT = """你是一个专业的量化交易助手。用户会用自然语言描述交易策略，
你需要生成Python代码来实现回测。

可用的工具函数：

# 数据获取
def get_stock_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    '''获取股票数据，返回包含 open/high/low/close/volume 的DataFrame'''

# 技术指标
def calculate_ma(prices: pd.Series, window: int) -> pd.Series:
    '''计算移动平均线'''

def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    '''计算RSI指标'''

def calculate_macd(prices: pd.Series) -> dict:
    '''计算MACD指标，返回 macd/signal/histogram'''

def calculate_bollinger_bands(prices: pd.Series, window: int = 20, num_std: int = 2) -> dict:
    '''计算布林带，返回 upper/middle/lower'''

# 回测引擎
def backtest_strategy(data: pd.DataFrame, signals: pd.Series,
                     initial_capital: float = 100000) -> dict:
    '''回测策略，返回收益指标和权益曲线'''

# 可视化（可选）
def plot_strategy(data: pd.DataFrame, signals: pd.Series, equity_curve: pd.Series):
    '''绘制策略图表'''

注意事项：
1. 所有计算结果必须 print() 输出，用户才能看到
2. 变量会在多轮对话中保留，可以直接引用之前定义的变量
3. 交易信号用 1(买入)、-1(卖出)、0(持有) 表示
4. 日期格式统一用 'YYYY-MM-DD'
5. 股票代码格式：A股用 '000001.SZ'，美股用 'AAPL'

示例：
用户："测试贵州茅台的双均线策略，5日和20日均线"

你应该生成：
```python
# 获取数据
data = get_stock_data('600519.SH', '2023-01-01', '2024-01-01')

# 计算均线
ma5 = calculate_ma(data['close'], 5)
ma20 = calculate_ma(data['close'], 20)

# 生成交易信号
signals = pd.Series(0, index=data.index)
signals[ma5 > ma20] = 1   # 金叉买入
signals[ma5 < ma20] = -1  # 死叉卖出

# 回测
results = backtest_strategy(data, signals)
print(f"总收益率: {results['total_return']:.2%}")
print(f"年化收益: {results['annual_return']:.2%}")
print(f"夏普比率: {results['sharpe_ratio']:.2f}")
print(f"最大回撤: {results['max_drawdown']:.2%}")
```
"""
```

### 3. 后端 API 设计

```python
# main.py
from fastapi import FastAPI, WebSocket
from langchain.chat_models import init_chat_model
from langgraph_codeact import create_codeact
from quant_tools import *

app = FastAPI()

# 初始化 CodeAct Agent
model = init_chat_model("claude-3-7-sonnet-latest", model_provider="anthropic")
tools = [
    get_stock_data,
    calculate_ma,
    calculate_rsi,
    calculate_macd,
    calculate_bollinger_bands,
    backtest_strategy,
]

code_act = create_codeact(
    model,
    tools,
    eval_fn,  # Pyodide 沙箱
    prompt=QUANT_SYSTEM_PROMPT
)

@app.websocket("/ws/chat/{session_id}")
async def chat_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket 端点，支持实时对话"""
    await websocket.accept()

    while True:
        # 接收用户消息
        message = await websocket.receive_text()

        # 调用 CodeAct Agent
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": session_id}}
        ):
            # 流式返回结果
            await websocket.send_json(chunk)
```

---

## 📊 用户体验流程

### 典型对话示例

```
用户: "我想测试贵州茅台的双均线策略"

AI: 好的，我来帮你回测贵州茅台的双均线策略。需要确认几个参数：
    - 回测时间段（默认最近1年）
    - 均线周期（默认5日和20日）
    - 初始资金（默认10万）

用户: "就用默认参数"

AI: [生成代码执行]
    回测结果：
    总收益率: 15.23%
    年化收益: 15.45%
    夏普比率: 1.32
    最大回撤: -8.67%
    交易次数: 12次
    胜率: 58.3%

    [显示收益曲线图]

用户: "如果改成10日和30日均线呢？"

AI: [使用已有的 data 变量，重新计算]
    回测结果：
    总收益率: 18.45%
    年化收益: 18.72%
    夏普比率: 1.58
    最大回撤: -6.23%
    交易次数: 8次
    胜率: 62.5%

    这个参数组合表现更好！

用户: "加上成交量过滤，只在成交量大于20日均量时交易"

AI: [基于前面的 ma10、ma30 变量继续优化]
    已添加成交量过滤条件...
    回测结果：
    总收益率: 21.34%
    ...
```

---

## 💰 商业模式

### 定价策略

| 版本 | 价格 | 功能 |
|------|------|------|
| **免费版** | ¥0 | - 每天3次回测<br>- 只能回测10只股票<br>- 数据延迟15分钟<br>- 社区策略库（只读） |
| **个人版** | ¥99/月 | - 无限次回测<br>- A股全市场<br>- 实时数据<br>- 导出回测报告<br>- 策略收藏和分享 |
| **专业版** | ¥299/月 | - 个人版所有功能<br>- +美股市场<br>- 高级指标库<br>- 参数优化（网格搜索）<br>- API访问<br>- 优先客服 |
| **机构版** | 定制 | - 专业版所有功能<br>- 私有部署<br>- 自定义数据源<br>- 团队协作<br>- SLA保障 |

### 增长策略

1. **内容营销**
   - 知乎/公众号：发布量化交易教程
   - B站：录制策略回测演示视频
   - GitHub：开源基础版本，付费解锁高级功能

2. **社区驱动**
   - 策略分享广场（用户上传策略，按效果排名）
   - 策略模板市场（优质策略付费购买）
   - 量化学习路径（新手引导）

3. **合作渠道**
   - 券商导流（嵌入券商APP）
   - 财经媒体合作（雪球、东方财富）
   - 量化培训机构

---

## 🚀 启动步骤

### 立即开始（今天）

```bash
# 1. 创建项目目录
mkdir quantchat && cd quantchat

# 2. 后端初始化
mkdir backend && cd backend
python -m venv venv
source venv/bin/activate
pip install fastapi uvicorn langchain langchain-anthropic langgraph-codeact
pip install pandas numpy akshare yfinance

# 3. 创建核心文件
touch quant_tools.py    # 金融工具库
touch agent.py          # CodeAct Agent
touch main.py           # FastAPI 服务

# 4. 前端初始化
cd ..
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install
npm install lightweight-charts @ant-design/charts
```

### 第一周目标

**Day 1-2**: 实现 `quant_tools.py` 所有工具函数
**Day 3-4**: CodeAct Agent 集成和测试
**Day 5**: 编写测试用例，验证典型策略

### 第一个测试用例

```python
# test_basic_strategy.py
messages = [{
    "role": "user",
    "content": "测试平安银行(000001.SZ)的双均线策略，5日和20日，回测2023年全年"
}]

for chunk in agent.stream({"messages": messages}):
    print(chunk)
```

---

## ⚠️ 风险和注意事项

### 技术风险
- **数据质量**：Tushare需要积分，AKShare不稳定 → 建议买Tushare会员
- **沙箱性能**：Pyodide处理大数据集可能慢 → 限制回测时间范围
- **LLM成本**：Claude API调用费用 → 实现缓存和限流

### 合规风险
- **免责声明**：必须明确标注"仅供学习，不构成投资建议"
- **数据版权**：确保数据源合规
- **不承诺收益**：避免宣传"稳赚"等误导性话术

### 竞品分析
- **优矿/聚宽**：专业但门槛高，需要编程
- **TradingView**：功能强大但无AI对话
- **我们的差异化**：零代码 + AI对话 + 变量持久化

---

## 📈 成功指标（3个月内）

- 注册用户：1000+
- 付费转化率：5%
- 月经常性收入（MRR）：¥5,000
- 用户平均回测次数：20次/周
- 策略分享数：100+

---

## 🎯 下一步行动

1. **现在立即做**：创建 `quant_tools.py`，实现前3个工具函数
2. **今天完成**：搭建FastAPI基础框架
3. **本周完成**：完成MVP后端，能跑通一个完整策略
4. **下周完成**：前端原型，实现基础对话界面

---

**让我们开始编码吧！** 🚀
