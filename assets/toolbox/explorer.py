"""Explore labelled calls in two projections; export a self-contained local viewer.

Both maps use the same standardized features. Neighbours and distances in
the plots are exploratory, not a classification. Shared HTML files contain
copies of every selected audio snippet, not the entire source recording.
"""
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler


def _check_events(audio, rate, events):
    audio = np.asarray(audio)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono recording.")
    if not np.isfinite(rate) or rate < 10:
        raise ValueError("Check the original sampling rate in Hz.")
    if events.note_id.isna().any():
        raise ValueError("Missing note IDs.")
    ids = events.note_id.astype(str).tolist()
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Each note needs a unique, non-empty ID.")
    bounds = events[["start_sample", "end_sample"]].to_numpy(dtype=float)
    start, end = bounds.T
    valid = ((0 <= start) & (start < end) & (end <= len(audio)))
    if not valid.all() or not (np.floor(bounds) == bounds).all():
        raise ValueError("Use integer sample bounds [start, end) within the recording.")
    return audio, ids, bounds.astype(int)


def view_space(features, metrics, audio, rate, events, *, seed=42):
    """Return a UMAP / PaCMAP Plotly figure. Use save_viewer for click-to-play.

    features and metrics: DataFrames indexed by note ID in exactly the order
    of events. Pass numeric feature columns only. metrics.meanfreq is in kHz.
    events: DataFrame with note_id, start_sample and exclusive end_sample.
    """
    _, ids, bounds = _check_events(audio, rate, events)
    if any(frame.index.astype(str).tolist() != ids for frame in (features, metrics)):
        raise ValueError("Align both DataFrame indices to events.note_id before plotting.")
    x = features.to_numpy(dtype=float)
    frequencies = metrics["meanfreq"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(frequencies).all():
        raise ValueError("Check the features and meanfreq for missing or infinite values.")
    if len(ids) < 12 or (np.ptp(x, axis=0) > 0).sum() < 2:
        raise ValueError("Use at least 12 notes and two nonconstant feature columns.")

    from umap import UMAP
    from pacmap import PaCMAP

    scaled = StandardScaler().fit_transform(x)
    settings = dict(n_components=2, n_neighbors=min(10, len(ids) // 4), random_state=seed)
    maps = {
        "UMAP": UMAP(**settings, n_jobs=1).fit_transform(scaled),
        "PaCMAP": PaCMAP(**settings).fit_transform(scaled),
    }
    fig = make_subplots(rows=1, cols=2, subplot_titles=list(maps), horizontal_spacing=0.05)
    durations = (bounds[:, 1] - bounds[:, 0]) * 1000 / rate
    for col, (name, coords) in enumerate(maps.items(), 1):
        if not np.isfinite(coords).all():
            raise ValueError(f"{name} returned invalid coordinates. Check feature variation.")
        fig.add_scatter(
            row=1, col=col, name=name, mode="markers",
            x=coords[:, 0], y=coords[:, 1], ids=ids,
            text=[html.escape(note) for note in ids],
            customdata=np.column_stack((durations, frequencies)).tolist(),
            hovertemplate=("<b>%{text}</b><br>%{customdata[0]:.2f} ms"
                           "<br>Mean frequency: %{customdata[1]:.1f} kHz<extra></extra>"),
            marker=dict(color=frequencies.tolist(), coloraxis="coloraxis", size=10,
                        line=dict(color="#111827", width=0.7)),
            selected=dict(marker=dict(size=18)), unselected=dict(marker=dict(opacity=0.78)),
        )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_layout(
        template="plotly_dark", height=420, margin=dict(l=10, r=10, t=45, b=80),
        paper_bgcolor="#151b24", plot_bgcolor="#10151b", font=dict(color="#e8edf3"),
        showlegend=False, dragmode="zoom", hovermode="closest",
        coloraxis=dict(colorscale="Viridis", colorbar=dict(
            title=dict(text="Mean frequency (kHz)", side="bottom"),
            orientation="h", thickness=10, len=0.7, y=-0.03, yanchor="top")),
        meta=dict(rate=float(rate), sample_bounds=bounds.tolist()),
    )
    return fig


def _preview(clip, rate):
    """Prepare a per-note, peak-normalized listening copy and relative-dB image."""
    from scipy.signal import stft
    from matplotlib.image import imsave
    from animal_chatter import time_expanded_wav

    clip = np.asarray(clip, dtype=float)
    peak = np.max(np.abs(clip))
    audible = clip * (0.65 / peak) if peak else clip
    wav = time_expanded_wav(audible, rate, factor=10)
    # Keep the original sampling frequency on the spectrogram.
    _, _, spectrum = stft(np.pad(clip, (0, max(0, 256 - len(clip)))),
                          fs=rate, nperseg=256, noverlap=240)
    magnitude = np.abs(spectrum)
    relative = magnitude / max(magnitude.max(), 1e-12)
    db = 20 * np.log10(np.maximum(relative, 1e-3))
    image = io.BytesIO()
    imsave(image, db[::-1], cmap="inferno", vmin=-60, vmax=0, format="png")
    return [base64.b64encode(buf).decode("ascii") for buf in (wav, image.getvalue())]


def save_viewer(fig, audio, rate, events, path):
    """Save an offline HTML file containing Plotly and each annotated snippet."""
    audio, ids, bounds = _check_events(audio, rate, events)
    if (any(list(trace.ids) != ids for trace in fig.data)
            or fig.layout.meta != dict(rate=float(rate), sample_bounds=bounds.tolist())):
        raise ValueError("Use the same note IDs, sample bounds and rate as view_space.")
    previews = [_preview(audio[a:b], rate) for a, b in bounds]
    script = _SELECT.replace("__PREVIEWS__", json.dumps(previews))
    chart = fig.to_html(full_html=False, include_plotlyjs=True, div_id="maps",
                        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
                        post_script=script)
    path = Path(path)
    path.write_text(_PAGE + chart + "</main></body></html>", encoding="utf-8")
    return path


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Animal Chatter | Explore acoustic space</title>
<style>
body {background:#10151b;color:#e8edf3;font:16px/1.45 system-ui;margin:0}
main {max-width:1150px;margin:auto;padding:1rem}
h1 {font-size:1.5rem;margin:0}
p {color:#b8c9d8;margin:.35rem 0 1rem}
section {display:grid;grid-template-columns:1fr 1fr;gap:1rem;padding:1rem;background:#151b24}
select {font:inherit;background:#10151b;color:#68ddd0;padding:.2rem}
audio {width:100%;max-width:420px;height:40px}
figure {margin:0;display:grid;grid-template-columns:auto 1fr;gap:.4rem}
img {width:100%;height:114px}
aside {font:13px system-ui;text-align:right;display:flex;flex-direction:column;justify-content:space-between}
figcaption {grid-column:2;font-size:.8rem;color:#b8c9d8}
#maps {margin-top:1rem}
@media(max-width:650px) {section {grid-template-columns:1fr} main {padding:.5rem}}
</style></head><body><main>
<h1>Explore acoustic space</h1>
<p>Click a point to hear the note and highlight it in both maps. Drag to zoom. Double-click to reset.</p>
<section>
<div><label>Note <select id="note"></select></label>
<span id="summary" aria-live="polite"></span>
<p>10× slower · level adjusted for each note</p>
<audio id="player" controls></audio></div>
<figure><aside><span id="top"></span><span>0 kHz</span></aside>
<img id="spectrum" alt="Spectrogram of the selected note">
<figcaption id="duration"></figcaption></figure>
</section>
"""

_SELECT = """
const graph = document.getElementById('maps');
const menu = document.getElementById('note');
const player = document.getElementById('player');
const previews = __PREVIEWS__;
const {sample_bounds: bounds, rate} = graph.layout.meta;
graph.data[0].ids.forEach((id, i) => menu.add(new Option(id, i)));
document.getElementById('top').textContent = (rate / 2000).toFixed(1) + ' kHz';
function inspectNote(i, play) {
    const [wav, png] = previews[i];
    const ms = 1000 * (bounds[i][1] - bounds[i][0]) / rate;
    menu.selectedIndex = i;
    player.src = 'data:audio/wav;base64,' + wav;
    if (play) player.play().catch(() => {});
    document.getElementById('spectrum').src = 'data:image/png;base64,' + png;
    document.getElementById('summary').textContent =
        ' · ' + ms.toFixed(2) + ' ms · ' + graph.data[0].marker.color[i].toFixed(1) + ' kHz';
    document.getElementById('duration').textContent =
        '0–' + ms.toFixed(2) + ' ms · original frequency · −60 to 0 dB relative to peak';
    const outlines = bounds.map((_, j) => i === j ? '#ffffff' : '#111827');
    const widths = bounds.map((_, j) => i === j ? 2.5 : 0.7);
    Plotly.restyle(graph, {selectedpoints: [[i]], 'marker.line.color': [outlines],
                           'marker.line.width': [widths]});
}
graph.on('plotly_click', event => inspectNote(event.points[0].pointNumber, true));
menu.onchange = () => inspectNote(menu.selectedIndex, true);
inspectNote(0, false);
"""
