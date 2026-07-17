import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def probability_gauge(probability):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={"text": "<b>Podium Probability</b>"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#E10600"},
                "steps": [
                    {"range": [0, 40], "color": "#3b3b3b"},
                    {"range": [40, 70], "color": "#6b7280"},
                    {"range": [70, 100], "color": "#16a34a"},
                ],
            },
        )
    )

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
    )

    return fig


def feature_importance_chart(model, columns):

    importance = model.feature_importances_

    df = pd.DataFrame(
        {
            "Feature": columns,
            "Importance": importance,
        }
    )

    df = df.sort_values(
        "Importance",
        ascending=True,
    )

    fig = px.bar(
        df,
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".3f",
    )

    fig.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=40, b=20),
    )

    return fig


def prediction_history(history):

    if len(history) == 0:
        return None

    df = pd.DataFrame(history)

    fig = px.line(
        df,
        x="Prediction",
        y="Probability",
        markers=True,
    )

    fig.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig