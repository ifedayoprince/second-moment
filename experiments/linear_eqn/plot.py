import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

params = [4.00031635, 10.00075294, 14.99986207]


def plot_input_space(scale: int):
    x1 = np.linspace(-scale, scale, 100)
    x2 = np.linspace(-scale, scale, 100)
    X1, X2 = np.meshgrid(x1, x2)

    Y = params[0] * X1 + params[1] * X2 + params[2]

    fig = make_subplots(
        rows=1,
        cols=1,
        specs=[[{"type": "scene"}]],
        column_widths=[1],
        subplot_titles=["Input Space"],
    )

    fig.add_trace(
        go.Surface(x=X1, y=X2, z=Y, name="Input", showscale=True), row=1, col=1
    )

    fig.update_layout(
        title={"text": "Input Space", "x": 0.5},
        template="plotly_dark",
        scene1={
            "xaxis_title": "Input X1",
            "yaxis_title": "Input X2",
            "zaxis_title": "Activations",
        },
    )

    fig.write_html(
        "experiments/linear_eqn/l1_act.html",
        # auto_open=True,
        include_plotlyjs="cdn",
    )


def plot_loss_space():
    w_scale = 11
    w1 = np.linspace(3, w_scale, 1000)
    w2 = np.linspace(3, w_scale, 1000)
    W1, W2 = np.meshgrid(w1, w2)

    x1, x2 = 10, 5
    target = 4 * x1 + 10 * x2 + 15
    Y = W1 * x1 + W2 * x2 + params[2]
    loss = (Y - target) ** 2
    loss = np.log(loss)
    # loss = np.minimum(loss, -12)

    fig = make_subplots(
        rows=1,
        cols=1,
        specs=[[{"type": "scene"}]],
        column_widths=[1],
        subplot_titles=["Loss Space"],
    )

    print(np.min(loss))
    fig.add_trace(
        go.Surface(
            x=W1, 
            y=W2,
            z=loss,
            name="Loss", 
            showscale=True
        ), row=1, col=1
    )

    fig.update_layout(
        title={"text": "Loss Space", "x": 0.5},
        template="plotly_dark",
        scene1={
            "xaxis_title": "Weight W1",
            "yaxis_title": "Weight W2",
            "zaxis_title": "Log Loss",
        },
    )

    fig.write_html(
        "experiments/linear_eqn/l1_loss.html",
        # auto_open=True,
        include_plotlyjs="cdn",
    )

plot_loss_space()