import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objs as go


np.random.seed(42)
n = 200
noise = np.random.normal(0, 1, n)
series = [0]
for i in range(1, n):
    series.append(0.7 * series[i-1] + noise[i])

series = np.array(series)

def compute_acf(x, lag_max):
    n = len(x)
    mean = np.mean(x)
    var = np.sum((x - mean) ** 2)
    acf_vals = []
    for k in range(lag_max + 1):
        num = np.sum((x[k:] - mean) * (x[:n-k] - mean))
        acf_vals.append(num / var)
    return np.array(acf_vals)

def compute_pacf(acf_vals, lag_max):
    pacf_vals = [1]
    for k in range(1, lag_max + 1):
        R = np.array([[acf_vals[abs(i-j)] for j in range(k)] for i in range(k)])
        r = acf_vals[1:k+1]
        phi = np.linalg.solve(R, r)
        pacf_vals.append(phi[-1])
    return np.array(pacf_vals)


app = Dash(__name__)

app.layout = html.Div([
    html.H1("ACF & PACF Dashboard", style={'textAlign': 'center'}),

    html.Label("Select Max Lag:"),
    dcc.Slider(id='lag-slider', min=5, max=50, step=1, value=20,
               marks={i: str(i) for i in range(5, 51, 5)}),

    dcc.Graph(id='time-series'),
    dcc.Graph(id='acf-plot'),
    dcc.Graph(id='pacf-plot')
])


@app.callback(
    [Output('time-series', 'figure'),
     Output('acf-plot', 'figure'),
     Output('pacf-plot', 'figure')],
    [Input('lag-slider', 'value')]
)
def update_graphs(lag_max):
    acf_vals = compute_acf(series, lag_max)
    pacf_vals = compute_pacf(acf_vals, lag_max)

    
    ts_fig = go.Figure()
    ts_fig.add_trace(go.Scatter(y=series, mode='lines', name='Series'))
    ts_fig.update_layout(title="Time Series")

 
    acf_fig = go.Figure()
    acf_fig.add_trace(go.Bar(x=list(range(len(acf_vals))), y=acf_vals))
    acf_fig.update_layout(title="ACF Plot")

    pacf_fig = go.Figure()
    pacf_fig.add_trace(go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals))
    pacf_fig.update_layout(title="PACF Plot")

    return ts_fig, acf_fig, pacf_fig


if __name__ == '__main__':
    app.run(debug=True)
