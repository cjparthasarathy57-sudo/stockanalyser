import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from market_data import MarketDataEngine
from technical_analysis import TechnicalAnalysisEngine
from pattern_recognition import PatternRecognition
from ai_predictor import AIPredictionEngine
from trade_signals import TradeSignalGenerator
from options_analyzer import OptionsAnalyzer
from risk_calculator import RiskManagementCalculator

st.set_page_config(
    page_title="SmartTrade Pro AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'watchlist' not in st.session_state:
    st.session_state.watchlist = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS']

if 'trading_style' not in st.session_state:
    st.session_state.trading_style = 'Swing'

def create_candlestick_chart(df: pd.DataFrame, symbol: str, show_indicators: dict) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f'{symbol} - Price Chart', 'Volume', 'Indicators')
    )
    
    fig.add_trace(
        go.Candlestick(
            x=df['Date'],
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    if show_indicators.get('BB', False) and 'BB_upper' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_upper'], name='BB Upper', 
                                line=dict(color='rgba(250, 128, 114, 0.5)', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_middle'], name='BB Middle',
                                line=dict(color='rgba(135, 206, 250, 0.5)')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_lower'], name='BB Lower',
                                line=dict(color='rgba(250, 128, 114, 0.5)', dash='dash')), row=1, col=1)
    
    if show_indicators.get('EMA', False):
        if 'EMA_fast' in df.columns:
            fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA_fast'], name='EMA Fast',
                                    line=dict(color='#FFA726', width=1.5)), row=1, col=1)
        if 'EMA_slow' in df.columns:
            fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA_slow'], name='EMA Slow',
                                    line=dict(color='#42A5F5', width=1.5)), row=1, col=1)
    
    if show_indicators.get('SMA', False):
        if 'SMA_50' in df.columns:
            fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_50'], name='SMA 50',
                                    line=dict(color='#66BB6A', width=1)), row=1, col=1)
        if 'SMA_200' in df.columns:
            fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_200'], name='SMA 200',
                                    line=dict(color='#EF5350', width=1)), row=1, col=1)
    
    if show_indicators.get('SuperTrend', False) and 'SuperTrend' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SuperTrend'], name='SuperTrend',
                                line=dict(color='#AB47BC', width=2)), row=1, col=1)
    
    colors = ['#26a69a' if row['Close'] >= row['Open'] else '#ef5350' for _, row in df.iterrows()]
    fig.add_trace(
        go.Bar(x=df['Date'], y=df['Volume'], name='Volume', marker_color=colors, opacity=0.5),
        row=2, col=1
    )
    
    if show_indicators.get('RSI', False) and 'RSI' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['RSI'], name='RSI',
                                line=dict(color='#9C27B0', width=2)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)
    
    if show_indicators.get('MACD', False) and 'MACD' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['MACD'], name='MACD',
                                line=dict(color='#2196F3', width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=df['MACD_signal'], name='Signal',
                                line=dict(color='#FF5722', width=1.5)), row=3, col=1)
    
    fig.update_layout(
        template='plotly_dark',
        height=800,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128, 128, 128, 0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128, 128, 128, 0.2)')
    
    return fig

def display_trade_card(recommendation: dict):
    signal = recommendation['signal']
    confidence = recommendation['confidence']
    
    if signal == 'BUY':
        color = '#26a69a'
        emoji = '🟢'
    elif signal == 'SELL':
        color = '#ef5350'
        emoji = '🔴'
    else:
        color = '#FFA726'
        emoji = '🟡'
    
    st.markdown(f"""
    <div style='background: linear-gradient(135deg, rgba(38, 166, 154, 0.1), rgba(255, 167, 38, 0.1)); 
                padding: 25px; border-radius: 15px; border-left: 5px solid {color}; margin: 20px 0;'>
        <h2 style='margin: 0; color: {color};'>{emoji} {signal} Signal - {recommendation['symbol']}</h2>
        <p style='font-size: 18px; margin: 10px 0;'><strong>Confidence:</strong> 
           <span style='color: {color}; font-size: 24px;'>{confidence}%</span></p>
        <hr style='border: 1px solid rgba(255,255,255,0.1);'>
        <div style='display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-top: 15px;'>
            <div><strong>Entry Price:</strong> ₹{recommendation['entry_price']}</div>
            <div><strong>Target 1:</strong> ₹{recommendation['target_1']}</div>
            <div><strong>Target 2:</strong> ₹{recommendation['target_2']}</div>
            <div><strong>Stop Loss:</strong> ₹{recommendation['stop_loss']}</div>
            <div><strong>Risk:Reward:</strong> {recommendation['risk_reward']}</div>
            <div><strong>Style:</strong> {recommendation['trading_style']}</div>
        </div>
        <p style='margin-top: 15px; padding: 15px; background: rgba(0,0,0,0.3); border-radius: 10px;'>
            <strong>AI Analysis:</strong><br>{recommendation['reasoning']}
        </p>
    </div>
    """, unsafe_allow_html=True)

def main():
    st.markdown("""
    <style>
        .main { background-color: #0e1117; }
        .stButton>button { width: 100%; }
        h1, h2, h3 { color: #26a69a; }
        .metric-card { 
            background: linear-gradient(135deg, rgba(38, 166, 154, 0.1), rgba(255, 167, 38, 0.1));
            padding: 20px; border-radius: 10px; margin: 10px 0;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📈 SmartTrade Pro AI")
    st.markdown("### Professional AI-Powered Trading Platform for Indian Markets")
    
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=80)
        st.title("Navigation")
        
        selected = option_menu(
            menu_title=None,
            options=["Dashboard", "AI Insights", "Chart Analysis", "Options Chain", "Technical Screener", "Risk Calculator"],
            icons=['speedometer2', 'robot', 'graph-up', 'list-check', 'funnel', 'calculator'],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#0e1117"},
                "icon": {"color": "#26a69a", "font-size": "18px"},
                "nav-link": {"font-size": "14px", "text-align": "left", "margin": "0px", "--hover-color": "#1e2129"},
                "nav-link-selected": {"background-color": "#26a69a"},
            }
        )
        
        st.markdown("---")
        st.subheader("Trading Settings")
        
        st.session_state.trading_style = st.selectbox(
            "Trading Style",
            ['Scalping', 'Intraday', 'Swing', 'Positional'],
            index=['Scalping', 'Intraday', 'Swing', 'Positional'].index(st.session_state.trading_style)
        )
        
        style_info = {
            'Scalping': '⚡ 1-5 min | Quick trades',
            'Intraday': '📊 15-30 min | Same day',
            'Swing': '📈 Days-Weeks | Medium term',
            'Positional': '📅 Weeks-Months | Long term'
        }
        st.info(style_info[st.session_state.trading_style])
    
    if selected == "Dashboard":
        col_header, col_refresh = st.columns([4, 1])
        with col_header:
            st.header("🎯 Live Market Overview")
        with col_refresh:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Refresh Prices", use_container_width=True):
                st.cache_data.clear()
                st.rerun()
        
        st.markdown(f"*Auto-refresh every 10 seconds | Last update: {pd.Timestamp.now().strftime('%H:%M:%S')}*")
        
        col1, col2, col3 = st.columns(3)
        
        indices = ['^NSEI', '^NSEBANK', '^BSESN']
        names = ['NIFTY 50', 'NIFTY BANK', 'SENSEX']
        
        for col, idx, name in zip([col1, col2, col3], indices, names):
            with col:
                live_data = MarketDataEngine.get_live_price(idx)
                
                st.metric(
                    label=f"🔴 {name}",
                    value=f"₹{live_data['price']:,.2f}",
                    delta=f"{live_data['change_pct']:+.2f}%"
                )
                
                st.caption(f"High: ₹{live_data['high']:,.2f} | Low: ₹{live_data['low']:,.2f}")
                st.caption(f"📊 {live_data['timestamp']}")
        
        st.markdown("---")
        st.subheader("📋 Your Watchlist")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            new_symbol = st.text_input("Add to Watchlist (e.g., HDFCBANK, INFY)", "")
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Add Symbol"):
                if new_symbol:
                    symbol_with_suffix = f"{new_symbol}.NS" if not new_symbol.endswith('.NS') else new_symbol
                    if symbol_with_suffix not in st.session_state.watchlist:
                        st.session_state.watchlist.append(symbol_with_suffix)
                        st.success(f"Added {new_symbol}")
                        st.rerun()
        
        st.markdown("### 📊 Watchlist Live Prices")
        
        for symbol in st.session_state.watchlist[:5]:
            live_data = MarketDataEngine.get_live_price(symbol)
            symbol_name = symbol.replace('.NS', '')
            
            with st.expander(f"{'🟢' if live_data['change_pct'] > 0 else '🔴'} {symbol_name} - ₹{live_data['price']} ({live_data['change_pct']:+.2f}%)"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("**Live Price Data**")
                    st.metric("Current Price", f"₹{live_data['price']}", f"{live_data['change_pct']:+.2f}%")
                    st.write(f"Prev Close: ₹{live_data['prev_close']}")
                    st.write(f"Day High: ₹{live_data['high']}")
                    st.write(f"Day Low: ₹{live_data['low']}")
                    st.write(f"Volume: {live_data['volume']:,}")
                
                period, interval = MarketDataEngine.get_timeframe_config(st.session_state.trading_style)
                df = MarketDataEngine.fetch_stock_data(symbol, period=period, interval=interval)
                
                if not df.empty:
                    df = TechnicalAnalysisEngine.calculate_all_indicators(df, st.session_state.trading_style)
                    recommendation = TradeSignalGenerator.generate_trade_recommendation(
                        df, symbol, st.session_state.trading_style
                    )
                    
                    with col2:
                        st.markdown("**AI Trade Signal**")
                        signal_color = '#26a69a' if recommendation['signal'] == 'BUY' else '#ef5350' if recommendation['signal'] == 'SELL' else '#FFA726'
                        st.markdown(f"<h2 style='color: {signal_color};'>{recommendation['signal']}</h2>", unsafe_allow_html=True)
                        st.metric("Confidence", f"{recommendation['confidence']}%")
                        st.write(f"Tech Score: {recommendation['technical_score']}/100")
                        st.write(f"AI Confidence: {recommendation['ai_confidence']}%")
                    
                    with col3:
                        st.markdown("**Price Targets**")
                        st.write(f"**Entry:** ₹{recommendation['entry_price']}")
                        st.write(f"**Target 1:** ₹{recommendation['target_1']}")
                        st.write(f"**Target 2:** ₹{recommendation['target_2']}")
                        st.write(f"**Stop Loss:** ₹{recommendation['stop_loss']}")
                        st.write(f"**Risk:Reward:** {recommendation['risk_reward']}")
    
    elif selected == "AI Insights":
        st.header("🧠 AI-Powered Trade Recommendations")
        
        symbol_input = st.text_input("Enter Stock Symbol (e.g., RELIANCE, TCS, HDFCBANK)", "RELIANCE")
        
        if st.button("Generate AI Analysis", type="primary"):
            with st.spinner("🤖 AI analyzing market data..."):
                symbol = f"{symbol_input}.NS" if not symbol_input.endswith('.NS') else symbol_input
                
                period, interval = MarketDataEngine.get_timeframe_config(st.session_state.trading_style)
                df = MarketDataEngine.fetch_stock_data(symbol, period=period, interval=interval)
                
                if not df.empty:
                    df = TechnicalAnalysisEngine.calculate_all_indicators(df, st.session_state.trading_style)
                    recommendation = TradeSignalGenerator.generate_trade_recommendation(
                        df, symbol, st.session_state.trading_style
                    )
                    
                    display_trade_card(recommendation)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 📊 Technical Breakdown")
                        st.progress(recommendation['technical_score'] / 100)
                        st.write(f"**Technical Score:** {recommendation['technical_score']}/100")
                        
                        if recommendation['patterns']:
                            st.markdown("**Candlestick Patterns:**")
                            for pattern in recommendation['patterns']:
                                st.write(f"- {pattern['pattern']}: {pattern['signal']} ({pattern['strength']})")
                    
                    with col2:
                        st.markdown("#### 🤖 AI Prediction")
                        st.progress(recommendation['ai_confidence'] / 100)
                        st.write(f"**AI Confidence:** {recommendation['ai_confidence']}%")
                        st.write(f"**Predicted Price:** ₹{recommendation['ai_prediction']}")
                        st.write(f"**Expected Move:** {recommendation['price_forecast_pct']:+.2f}%")
                    
                    if recommendation['key_levels']['support'] or recommendation['key_levels']['resistance']:
                        st.markdown("#### 📍 Key Levels")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Support Levels:**")
                            for level in recommendation['key_levels']['support']:
                                st.write(f"₹{level}")
                        with col2:
                            st.write("**Resistance Levels:**")
                            for level in recommendation['key_levels']['resistance']:
                                st.write(f"₹{level}")
                else:
                    st.error("Unable to fetch data for this symbol")
    
    elif selected == "Chart Analysis":
        st.header("📈 Advanced Chart Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            symbol_input = st.text_input("Symbol", "RELIANCE")
        with col2:
            chart_period = st.selectbox("Period", ['1mo', '3mo', '6mo', '1y', '2y'], index=1)
        
        st.markdown("**Select Indicators to Display:**")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        show_indicators = {
            'EMA': col1.checkbox('EMA', value=True),
            'SMA': col2.checkbox('SMA', value=False),
            'BB': col3.checkbox('Bollinger Bands', value=True),
            'SuperTrend': col4.checkbox('SuperTrend', value=False),
            'RSI': col5.checkbox('RSI', value=True),
        }
        show_indicators['MACD'] = st.checkbox('MACD', value=False)
        
        symbol = f"{symbol_input}.NS" if not symbol_input.endswith('.NS') else symbol_input
        
        period, interval = MarketDataEngine.get_timeframe_config(st.session_state.trading_style)
        df = MarketDataEngine.fetch_stock_data(symbol, period=chart_period, interval=interval)
        
        if not df.empty:
            df = TechnicalAnalysisEngine.calculate_all_indicators(df, st.session_state.trading_style)
            
            fig = create_candlestick_chart(df, symbol.replace('.NS', ''), show_indicators)
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            
            if 'RSI' in df.columns:
                col1.metric("RSI", f"{df['RSI'].iloc[-1]:.2f}")
            if 'MACD' in df.columns:
                col2.metric("MACD", f"{df['MACD'].iloc[-1]:.2f}")
            if 'ATR' in df.columns:
                col3.metric("ATR", f"{df['ATR'].iloc[-1]:.2f}")
            if 'ADX' in df.columns:
                col4.metric("ADX", f"{df['ADX'].iloc[-1]:.2f}")
        else:
            st.error("Unable to load chart data")
    
    elif selected == "Options Chain":
        st.header("🎲 Options Chain Analyzer")
        
        index_symbol = st.selectbox("Select Index", ["NIFTY 50 (^NSEI)", "NIFTY BANK (^NSEBANK)"])
        symbol_map = {"NIFTY 50 (^NSEI)": "^NSEI", "NIFTY BANK (^NSEBANK)": "^NSEBANK"}
        symbol = symbol_map[index_symbol]
        
        if st.button("Analyze Options Chain", type="primary"):
            with st.spinner("Fetching options data..."):
                options_data = MarketDataEngine.fetch_options_chain(symbol)
                spot_price = MarketDataEngine.get_realtime_price(symbol)
                
                if options_data and spot_price:
                    analysis = OptionsAnalyzer.analyze_options_chain(options_data, spot_price)
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Spot Price", f"₹{spot_price:.2f}")
                    col2.metric("PCR Ratio", f"{analysis['pcr_ratio']:.3f}")
                    col3.metric("Market Sentiment", analysis['market_sentiment'])
                    
                    st.info(f"📊 {analysis['sentiment_description']}")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("#### Call Open Interest")
                        st.metric("Total Call OI", f"{analysis['total_call_oi']:,}")
                        st.write(f"**Max OI Strike:** ₹{analysis['max_call_oi_strike']}")
                    
                    with col2:
                        st.markdown("#### Put Open Interest")
                        st.metric("Total Put OI", f"{analysis['total_put_oi']:,}")
                        st.write(f"**Max OI Strike:** ₹{analysis['max_put_oi_strike']}")
                    
                    st.markdown("---")
                    st.markdown("### 💡 Recommended Strategy")
                    
                    strategy = analysis['strategy_recommendation']
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, rgba(38, 166, 154, 0.1), rgba(255, 167, 38, 0.1));
                                padding: 20px; border-radius: 10px; border-left: 5px solid #26a69a;'>
                        <h3 style='color: #26a69a;'>{strategy['strategy']}</h3>
                        <p><strong>Description:</strong> {strategy['description']}</p>
                        <p><strong>Rationale:</strong> {strategy['rationale']}</p>
                        <p><strong>Risk:</strong> {strategy['risk']} | <strong>Reward:</strong> {strategy['reward']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning("Options data not available for this symbol")
    
    elif selected == "Technical Screener":
        st.header("🔍 Technical Stock Screener")
        
        st.markdown("### Filter Criteria")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            rsi_min = st.number_input("RSI Min", 0, 100, 30)
            rsi_max = st.number_input("RSI Max", 0, 100, 70)
        
        with col2:
            volume_threshold = st.slider("Volume Multiplier", 1.0, 3.0, 1.5, 0.1)
        
        with col3:
            price_min = st.number_input("Min Price (₹)", 0, 10000, 0)
            price_max = st.number_input("Max Price (₹)", 0, 10000, 5000)
        
        if st.button("Run Screener", type="primary"):
            with st.spinner("Screening stocks..."):
                results = []
                
                stocks_to_screen = MarketDataEngine.POPULAR_STOCKS
                
                progress_bar = st.progress(0)
                
                for i, symbol in enumerate(stocks_to_screen):
                    try:
                        period, interval = MarketDataEngine.get_timeframe_config(st.session_state.trading_style)
                        df = MarketDataEngine.fetch_stock_data(symbol, period=period, interval=interval)
                        
                        if not df.empty:
                            df = TechnicalAnalysisEngine.calculate_all_indicators(df, st.session_state.trading_style)
                            
                            latest = df.iloc[-1]
                            current_price = latest['Close']
                            
                            if price_min <= current_price <= price_max:
                                if 'RSI' in df.columns and pd.notna(latest['RSI']):
                                    if rsi_min <= latest['RSI'] <= rsi_max:
                                        volume_avg = df['Volume'].tail(20).mean()
                                        
                                        if latest['Volume'] >= volume_avg * volume_threshold:
                                            tech_score = TechnicalAnalysisEngine.calculate_technical_score(df)
                                            
                                            results.append({
                                                'Symbol': symbol.replace('.NS', ''),
                                                'Price': round(current_price, 2),
                                                'RSI': round(latest['RSI'], 2),
                                                'Signal': tech_score['signal'],
                                                'Score': tech_score['score'],
                                                'Volume': f"{latest['Volume']:,.0f}"
                                            })
                        
                        progress_bar.progress((i + 1) / len(stocks_to_screen))
                    
                    except:
                        continue
                
                progress_bar.empty()
                
                if results:
                    st.success(f"Found {len(results)} stocks matching criteria")
                    
                    results_df = pd.DataFrame(results)
                    results_df = results_df.sort_values('Score', ascending=False)
                    
                    st.dataframe(results_df, use_container_width=True, height=400)
                else:
                    st.warning("No stocks match the specified criteria")
    
    elif selected == "Risk Calculator":
        st.header("⚖️ Risk Management Calculator")
        
        tab1, tab2, tab3 = st.tabs(["Position Sizing", "Risk-Reward Analysis", "Portfolio Allocation"])
        
        with tab1:
            st.subheader("Calculate Position Size")
            
            col1, col2 = st.columns(2)
            
            with col1:
                account_balance = st.number_input("Account Balance (₹)", 10000, 10000000, 100000, 10000)
                risk_pct = st.slider("Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5)
            
            with col2:
                entry_price = st.number_input("Entry Price (₹)", 0.0, 100000.0, 1500.0, 10.0)
                stop_loss = st.number_input("Stop Loss (₹)", 0.0, 100000.0, 1450.0, 10.0)
            
            if st.button("Calculate Position Size"):
                result = RiskManagementCalculator.calculate_position_size(
                    account_balance, risk_pct, entry_price, stop_loss
                )
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Position Size", f"{result['position_size']} shares")
                col2.metric("Total Investment", f"₹{result['total_investment']:,.2f}")
                col3.metric("Max Loss", f"₹{result['max_loss']:,.2f}")
                
                st.info(f"💡 This position represents {result['investment_percentage']:.2f}% of your account")
        
        with tab2:
            st.subheader("Risk-Reward Ratio Calculator")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                entry = st.number_input("Entry (₹)", 0.0, 100000.0, 1500.0, 10.0, key='rr_entry')
            with col2:
                target = st.number_input("Target (₹)", 0.0, 100000.0, 1600.0, 10.0, key='rr_target')
            with col3:
                sl = st.number_input("Stop Loss (₹)", 0.0, 100000.0, 1450.0, 10.0, key='rr_sl')
            
            if st.button("Calculate R:R"):
                result = RiskManagementCalculator.calculate_reward_risk_ratio(entry, target, sl)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Risk:Reward", result['ratio'])
                col2.metric("Risk Amount", f"₹{result['risk']}")
                col3.metric("Reward Amount", f"₹{result['reward']}")
                
                if result['risk'] > 0:
                    st.info(f"📊 Risk: {result.get('risk_pct', 0):.2f}% | Reward: {result.get('reward_pct', 0):.2f}%")
        
        with tab3:
            st.subheader("Portfolio Allocation Strategy")
            
            col1, col2 = st.columns(2)
            
            with col1:
                total_capital = st.number_input("Total Capital (₹)", 10000, 10000000, 500000, 10000, key='port_capital')
                num_positions = st.slider("Number of Positions", 1, 20, 5)
            
            with col2:
                max_allocation = st.slider("Max Allocation per Position (%)", 5, 50, 20)
            
            if st.button("Calculate Allocation"):
                result = RiskManagementCalculator.portfolio_allocation_strategy(
                    total_capital, num_positions, max_allocation
                )
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Per Position", f"₹{result['recommended_per_position']:,.2f}")
                col2.metric("Max Positions", result['max_positions'])
                col3.metric("Diversification", result['diversification_level'])
                
                st.progress(result['allocation_percentage'] / 100)
                st.write(f"Each position: {result['allocation_percentage']:.2f}% of total capital")

if __name__ == "__main__":
    main()
