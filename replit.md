# SmartTrade Pro AI

## Overview

SmartTrade Pro AI is an intelligent trading platform for the Indian Stock Market (NSE/BSE) that combines technical analysis, AI-powered predictions, and risk management to generate trade recommendations. The platform supports multiple trading styles (Scalping, Intraday, Swing, Positional) and provides comprehensive market analysis including equities, indices, options, and futures.

The application is built as a Streamlit-based web interface that provides real-time market data visualization, technical indicator analysis, candlestick pattern recognition, options chain analysis, and AI-driven price predictions using LSTM neural networks.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology Stack:**
- **Streamlit**: Core web framework for the application interface
- **Plotly**: Interactive charting and visualization library
- **streamlit-option-menu**: Navigation menu component

**Design Pattern:**
- Single-page application with sidebar navigation
- Session state management for user watchlists and trading preferences
- Responsive layout with wide-screen configuration
- Real-time data caching to minimize API calls

**Rationale**: Streamlit was chosen for rapid development and its Python-native approach, eliminating the need for separate frontend/backend codebases. Plotly provides professional-grade interactive charts essential for financial data visualization.

### Backend Architecture

**Core Engines (Modular Design):**

1. **MarketDataEngine** (`market_data.py`)
   - Fetches stock data from Yahoo Finance API
   - Supports NSE indices and popular Indian stocks
   - Implements caching (5-minute TTL) to reduce API load
   - Handles symbol normalization (.NS suffix for NSE stocks)

2. **TechnicalAnalysisEngine** (`technical_analysis.py`)
   - Calculates 15+ technical indicators using pandas_ta library
   - Adapts indicator periods based on trading style (Scalping, Intraday, Swing, Positional)
   - Generates composite technical scores (0-100 scale)
   - Provides safe column extraction for pandas_ta's varying output formats

3. **PatternRecognition** (`pattern_recognition.py`)
   - Detects candlestick patterns (Doji, Hammer, Shooting Star, etc.)
   - Identifies chart patterns (support/resistance levels)
   - Rule-based pattern matching using OHLC data relationships

4. **AIPredictionEngine** (`ai_predictor.py`)
   - LSTM-based price prediction using TensorFlow/Keras
   - MinMaxScaler normalization for neural network input
   - Configurable lookback windows (default: 60 periods)
   - Graceful degradation if TensorFlow unavailable

5. **TradeSignalGenerator** (`trade_signals.py`)
   - Combines technical scores, patterns, and AI predictions
   - Generates BUY/SELL/HOLD signals with confidence levels
   - Calculates entry, stop-loss, and target prices using ATR
   - Adjusts risk-reward ratios based on trading style

6. **OptionsAnalyzer** (`options_analyzer.py`)
   - Analyzes options chain data (open interest, implied volatility)
   - Calculates Put-Call Ratio (PCR) for market sentiment
   - Identifies max pain points and OI concentration
   - Recommends options strategies based on market conditions

7. **RiskManagementCalculator** (`risk_calculator.py`)
   - Position sizing based on account balance and risk percentage
   - Calculates risk-reward ratios
   - Determines maximum loss and investment percentages

**Design Principles:**
- **Separation of Concerns**: Each engine handles a specific domain (data, analysis, prediction, signals)
- **Static Methods**: Engines use static methods for stateless operations, enabling easy testing and reuse
- **Fail-Safe Design**: Empty DataFrame checks and exception handling throughout
- **Type Hints**: Extensive use of Python typing for clarity and IDE support

**Pros:**
- Modular architecture allows easy feature additions
- Clear separation enables independent testing of each component
- Static methods reduce memory overhead

**Cons:**
- No database persistence (all data is ephemeral)
- Limited scalability for concurrent users without refactoring
- No user authentication or personalization storage

### Data Processing Pipeline

**Flow:**
1. User selects stock symbol and trading style
2. MarketDataEngine fetches historical OHLC data (cached)
3. TechnicalAnalysisEngine calculates all indicators
4. PatternRecognition identifies chart patterns
5. AIPredictionEngine generates price forecast
6. TradeSignalGenerator combines signals into final recommendation
7. Visualization rendered using Plotly charts

**Data Structures:**
- Primary: Pandas DataFrames for time-series data
- Indicators stored as additional DataFrame columns
- Signals returned as Python dictionaries for flexibility

### Machine Learning Architecture

**LSTM Model Design:**
- **Architecture**: Sequential model with 2 LSTM layers (50 units each)
- **Dropout**: 20% dropout between layers to prevent overfitting
- **Dense Layers**: 25-unit hidden layer, single-unit output
- **Input Shape**: (lookback_period, 1) for univariate time series
- **Target**: Next-period closing price

**Data Preparation:**
- MinMaxScaler normalization to [0,1] range
- Sliding window approach for sequence creation
- Train-test split for validation (implemented but training code incomplete)

**Rationale**: LSTM networks excel at capturing temporal dependencies in sequential data, making them suitable for stock price prediction. The architecture balances complexity with training efficiency.

**Alternatives Considered**: 
- Traditional statistical methods (ARIMA) - less flexible for non-linear patterns
- Transformer models - computationally expensive for this use case

**Current Limitation**: The LSTM model structure is defined but training and prediction logic is incomplete in the provided code.

## External Dependencies

### Third-Party APIs

**Yahoo Finance (yfinance)**
- **Purpose**: Primary data source for stock prices, historical data, and options chains
- **Usage**: Real-time and historical OHLC data for NSE/BSE stocks
- **Rate Limiting**: Cached with 5-minute TTL to respect API limits
- **Fallback**: No alternative data source configured

### Python Libraries

**Data & Analysis:**
- `pandas`: DataFrame operations and time-series manipulation
- `numpy`: Numerical computations and array operations
- `pandas_ta`: Technical analysis indicator calculations
- `scipy`: Statistical functions (normal distribution for options pricing)
- `sklearn`: Data preprocessing (MinMaxScaler, train_test_split)

**Machine Learning:**
- `tensorflow`/`keras`: LSTM neural network implementation
- **Conditional Import**: Application functions without TensorFlow if unavailable

**Visualization:**
- `plotly`: Interactive financial charts
- `streamlit`: Web application framework
- `streamlit-option-menu`: Enhanced navigation menus

**Configuration:**
- All dependencies appear to be managed via standard pip installation
- No requirements.txt or poetry configuration file included in repository
- Warning filters applied for cleaner output (`warnings.filterwarnings('ignore')`)

### Data Storage

**Current State:**
- **No persistent storage**: All data stored in memory via Streamlit session state
- **Caching Strategy**: Streamlit's `@st.cache_data` decorator with TTL
- **Session Management**: Watchlists and preferences stored in `st.session_state`

**Implications:**
- User data lost on session end
- No historical trade tracking across sessions
- Scalability limited by server memory

**Future Consideration**: Integration with PostgreSQL or similar database would enable:
- User account management
- Trade history persistence
- Portfolio tracking across sessions
- Backtesting result storage

### External Services (Potential)

**Not Currently Implemented but Referenced in Documentation:**
- NSETools API (alternative Indian market data source)
- Upstox/Zerodha broker APIs (for live trading integration)
- Financial news APIs (for sentiment analysis)
- Twitter/social media APIs (for sentiment tracking)

**Note**: The attached asset files reference ambitious features (news sentiment, social media analysis, fundamental analysis) that are not implemented in the current codebase.