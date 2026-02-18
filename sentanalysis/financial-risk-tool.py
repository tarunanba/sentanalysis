import yfinance as yf
import pandas as pd
import requests
import string
from datetime import datetime, date
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
import dash

# ── API Keys ──────────────────────────────────────────────────────────────────
NEWS_API_KEY = '18707ad038b142cab5797d424931a2b4'

# Set to True to use mock news data (avoids burning API calls while testing)
BYPASS_NEWS_API = True

# ── VADER Sentiment Analyzer (replaces Google NLP — free, no API needed) ─────
analyzer = SentimentIntensityAnalyzer()


# ── 1. Fetch stock data for one or more tickers ───────────────────────────────
def fetch_stock_data(tickers, start_date, end_date):
    """
    Accepts a list of tickers. Returns a dict of {ticker: DataFrame} and
    a dict of {ticker: error_message}. Either value may be None.
    """
    results, errors = {}, {}
    for ticker in tickers:
        ticker = ticker.strip().upper()
        try:
            data = yf.download(ticker, start=start_date, end=end_date, interval='1d', progress=False)
            if data.empty:
                errors[ticker] = f"No data available for {ticker} in the selected range."
            else:
                data.reset_index(inplace=True)
                # Flatten MultiIndex columns that yfinance sometimes returns
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [col[0] for col in data.columns]
                results[ticker] = data[['Date', 'Close']]
        except Exception as e:
            errors[ticker] = f"Error fetching {ticker}: {str(e)}"
    return results, errors


# ── 2. Fetch (or mock) news data ──────────────────────────────────────────────
def fetch_news_data(start_date, end_date):
    if BYPASS_NEWS_API:
        print("Bypassing NewsAPI: Using mock news data.")
        mock_articles = [
            {
                'source': 'Mock News',
                'title': 'Financial Risk on the Rise',
                'description': 'Experts suggest an increase in financial risk due to market volatility.',
                'publishedAt': start_date,
                'url': 'https://mocknews.com/financial-risk'
            },
            {
                'source': 'Mock News',
                'title': 'Markets Post Strong Gains',
                'description': 'Investor confidence is growing as markets rally on positive economic data.',
                'publishedAt': end_date,
                'url': 'https://mocknews.com/market-gains'
            }
        ]
        return pd.DataFrame(mock_articles), None

    url = 'https://newsapi.org/v2/everything'
    all_articles, page = [], 1

    while True:
        params = {
            'q': 'financial risk OR volatility OR bankruptcy',
            'from': start_date,
            'to': end_date,
            'language': 'en',
            'sortBy': 'publishedAt',
            'page': page,
            'pageSize': 100,
            'apiKey': NEWS_API_KEY
        }
        response = requests.get(url, params=params)
        if response.status_code != 200:
            return None, f"NewsAPI error {response.status_code}: {response.text}"

        data = response.json()
        articles = data.get('articles', [])
        if not articles:
            break

        for a in articles:
            all_articles.append({
                'source': a['source']['name'],
                'title': a['title'],
                'description': a['description'],
                'publishedAt': a['publishedAt'],
                'url': a['url']
            })

        if len(articles) < 100:
            break
        page += 1

    if not all_articles:
        return None, "No articles found for the given date range."

    return pd.DataFrame(all_articles), None


# ── 3. Text cleaning ──────────────────────────────────────────────────────────
def clean_text(text):
    if not text:
        return ""
    return ''.join([c for c in text.lower() if c not in string.punctuation])


# ── 4. VADER sentiment (replaces Google NLP) ──────────────────────────────────
def analyze_sentiment(text):
    """
    Returns a compound score between -1 (most negative) and +1 (most positive).
    VADER is purpose-built for short, news-style text — free and runs locally.
    """
    if not text:
        return 0.0
    return analyzer.polarity_scores(text)['compound']


# ── 5. Buy / Sell / Hold logic ────────────────────────────────────────────────
def buy_sell_recommendation(sentiment, close, average_price):
    if sentiment > 0.05 and close < average_price:
        return 'Buy'
    elif sentiment < -0.05 and close > average_price:
        return 'Sell'
    return 'Hold'


# ── Dash app ──────────────────────────────────────────────────────────────────
app = dash.Dash(__name__)
server = app.server  # Required for Render/gunicorn deployment

app.layout = html.Div([
    html.H1("Financial Risk Dashboard", style={'textAlign': 'center'}),

    # ── Inputs row ────────────────────────────────────────────────────────────
    html.Div([

        # Improvement 2: multi-ticker input
        html.Div([
            html.Label("Stock Tickers (comma-separated)"),
            dcc.Input(
                id='stock-ticker-input',
                type='text',
                placeholder='e.g. AAPL, MSFT, TSLA',
                value='AAPL, MSFT',
                style={'width': '100%'}
            ),
        ], style={'flex': 1, 'padding': '0 10px'}),

        # Improvement 3: date range picker (replaces year + month dropdowns)
        html.Div([
            html.Label("Date Range"),
            dcc.DatePickerRange(
                id='date-picker',
                min_date_allowed=date(2010, 1, 1),
                max_date_allowed=date.today(),
                start_date=date(datetime.now().year, 1, 1),
                end_date=date.today(),
                display_format='YYYY-MM-DD'
            ),
        ], style={'flex': 1, 'padding': '0 10px'}),

        # Sentiment filter
        html.Div([
            html.Label("Sentiment Filter"),
            dcc.Dropdown(
                id='sentiment-dropdown',
                options=[
                    {'label': 'All',      'value': 'all'},
                    {'label': 'Positive', 'value': 'positive'},
                    {'label': 'Negative', 'value': 'negative'},
                ],
                value='all',
                clearable=False
            ),
        ], style={'flex': 1, 'padding': '0 10px'}),

        # Fetch button
        html.Div([
            html.Br(),
            html.Button('Fetch Data', id='submit-button', n_clicks=0,
                        style={'height': '36px', 'width': '100%'})
        ], style={'flex': 0.5, 'padding': '0 10px'}),

    ], style={'display': 'flex', 'alignItems': 'flex-end', 'marginBottom': '20px'}),

    # ── Outputs ───────────────────────────────────────────────────────────────
    dcc.Loading(type="default", children=[
        html.Div(id='error-message', style={'color': 'red', 'fontWeight': 'bold', 'padding': '10px'}),

        # Improvement 2: multi-ticker price chart
        html.H2("Stock Price Comparison"),
        dcc.Graph(id='price-graph'),

        # Risk score chart
        html.H2("Risk Score Over Time"),
        dcc.Graph(id='risk-graph'),

        # Recommendations table
        html.H2("Buy / Sell Recommendations"),
        html.Div(id='recommendation-table'),
    ])
])


# ── Callback ──────────────────────────────────────────────────────────────────
@app.callback(
    Output('price-graph', 'figure'),
    Output('risk-graph', 'figure'),
    Output('recommendation-table', 'children'),
    Output('error-message', 'children'),
    Input('submit-button', 'n_clicks'),
    State('stock-ticker-input', 'value'),
    State('date-picker', 'start_date'),
    State('date-picker', 'end_date'),
    State('sentiment-dropdown', 'value'),
)
def update_dashboard(n_clicks, tickers_input, start_date, end_date, selected_sentiment):
    if n_clicks == 0:
        return go.Figure(), go.Figure(), [], ""

    # Parse tickers
    tickers = [t.strip().upper() for t in tickers_input.split(',') if t.strip()]
    if not tickers:
        return go.Figure(), go.Figure(), [], "Please enter at least one ticker."

    # ── Fetch stock data for all tickers ──────────────────────────────────────
    stock_data_map, stock_errors = fetch_stock_data(tickers, start_date, end_date)
    error_msgs = list(stock_errors.values())

    if not stock_data_map:
        return go.Figure(), go.Figure(), [], " | ".join(error_msgs)

    # ── Improvement 2: multi-line price chart ─────────────────────────────────
    price_fig = go.Figure()
    for ticker, df in stock_data_map.items():
        price_fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], mode='lines', name=ticker))
    price_fig.update_layout(
        title="Closing Price — " + ", ".join(stock_data_map.keys()),
        xaxis_title="Date", yaxis_title="Price (USD)"
    )

    # ── Fetch & score news ────────────────────────────────────────────────────
    df_news, news_error = fetch_news_data(start_date, end_date)
    if df_news is None:
        return price_fig, go.Figure(), [], news_error

    df_news['cleaned']         = df_news['description'].apply(clean_text)
    df_news['sentiment_score'] = df_news['cleaned'].apply(analyze_sentiment)   # VADER
    df_news['publishedAt']     = pd.to_datetime(df_news['publishedAt'])
    df_news['date_only']       = df_news['publishedAt'].dt.normalize()

    # ── Build per-ticker risk + recommendations ───────────────────────────────
    risk_fig    = go.Figure()
    all_recs    = []

    for ticker, stock_df in stock_data_map.items():
        stock_df['Date'] = pd.to_datetime(stock_df['Date'])
        merged = pd.merge(df_news, stock_df, left_on='date_only', right_on='Date', how='left')
        merged['Close'].fillna(method='ffill', inplace=True)

        avg_price = merged['Close'].mean()
        merged['risk_score']     = merged['sentiment_score'].abs() * 100
        merged['recommendation'] = merged.apply(
            lambda r: buy_sell_recommendation(r['sentiment_score'], r['Close'], avg_price), axis=1
        )
        merged['ticker'] = ticker

        # Sentiment filter
        if selected_sentiment == 'positive':
            merged = merged[merged['sentiment_score'] > 0.05]
        elif selected_sentiment == 'negative':
            merged = merged[merged['sentiment_score'] < -0.05]

        risk_fig.add_trace(go.Scatter(
            x=merged['publishedAt'], y=merged['risk_score'],
            mode='lines+markers', name=ticker
        ))

        all_recs.append(merged[['publishedAt', 'ticker', 'title', 'sentiment_score', 'recommendation']])

    risk_fig.update_layout(
        title="Risk Score Over Time", xaxis_title="Date", yaxis_title="Risk Score"
    )

    # ── Recommendation table ──────────────────────────────────────────────────
    if all_recs:
        combined = pd.concat(all_recs).sort_values('publishedAt', ascending=False)
        combined['publishedAt']     = combined['publishedAt'].dt.strftime('%Y-%m-%d %H:%M')
        combined['sentiment_score'] = combined['sentiment_score'].round(3)
        combined.rename(columns={
            'publishedAt':    'Date',
            'ticker':         'Ticker',
            'title':          'Headline',
            'sentiment_score':'Sentiment',
            'recommendation': 'Action'
        }, inplace=True)

        rec_table = dash_table.DataTable(
            data=combined.to_dict('records'),
            columns=[{'name': c, 'id': c} for c in combined.columns],
            style_table={'overflowX': 'auto'},
            style_cell={'textAlign': 'left', 'padding': '6px', 'fontSize': '13px'},
            style_header={'fontWeight': 'bold', 'backgroundColor': '#f0f0f0'},
            style_data_conditional=[
                {'if': {'filter_query': '{Action} = "Buy"'},  'backgroundColor': '#d4edda', 'color': '#155724'},
                {'if': {'filter_query': '{Action} = "Sell"'}, 'backgroundColor': '#f8d7da', 'color': '#721c24'},
                {'if': {'filter_query': '{Action} = "Hold"'}, 'backgroundColor': '#fff3cd', 'color': '#856404'},
            ],
            page_size=15,
            sort_action='native',
            filter_action='native',
        )
    else:
        rec_table = html.P("No recommendations to display for the selected filters.")

    all_errors = " | ".join(error_msgs) if error_msgs else ""
    return price_fig, risk_fig, rec_table, all_errors


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run_server(debug=True)
