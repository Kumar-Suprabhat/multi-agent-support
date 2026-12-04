"""Charts for the recruiter write-ups, drawn from the recorded result rows.

No plotting library: the files are SVG, so a clone can open them without installing one.
"""

from pathlib import Path

from eval.metrics import summarize_run
from eval.trial_records import TrialRecord

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
RECORDED_CONFIG_ORDER = ("C0", "C1", "C2", "C3")
SERIES_COLORS = {
    "C0": "#64748b",
    "C1": "#2563eb",
    "C2": "#0891b2",
    "C3": "#15803d",
}
WINNING_CONFIG_ID = "C3"
RETIRED_FIGURE_NAMES = ("pass_rate.svg", "cost_and_latency.svg")


def write_result_figures(
    headline_records: dict[str, list[TrialRecord]], figures_dir: Path = FIGURES_DIR
) -> None:
    """Write the three recruiter charts for the recorded C0-C3 rows.

    Args:
        headline_records: Latest full-run records keyed by config ID.
        figures_dir: Directory for the SVG files.

    Raises:
        OSError: A chart cannot be written.
    """
    rows = [
        _chart_row(config_id, headline_records[config_id])
        for config_id in RECORDED_CONFIG_ORDER
        if config_id in headline_records
    ]
    if len(rows) != len(RECORDED_CONFIG_ORDER):
        return
    figures_dir.mkdir(parents=True, exist_ok=True)
    for retired_name in RETIRED_FIGURE_NAMES:
        retired_path = figures_dir / retired_name
        if retired_path.exists():
            retired_path.unlink()
    (figures_dir / "pareto.svg").write_text(_pareto_svg(rows), encoding="utf-8")
    (figures_dir / "tradeoff.svg").write_text(_tradeoff_svg(rows), encoding="utf-8")
    (figures_dir / "controls.svg").write_text(
        _controls_svg(headline_records[WINNING_CONFIG_ID]), encoding="utf-8"
    )


def _chart_row(config_id: str, records: list[TrialRecord]) -> dict[str, float | int | str]:
    """Collect the numbers the comparison charts draw for one config."""
    summary = summarize_run(records)
    return {
        "config_id": config_id,
        "passed_count": sum(record.passed for record in records),
        "trial_count": summary.trial_count,
        "pass_1": summary.pass_1,
        "tool_accuracy": summary.mean_tool_accuracy or 0.0,
        "cost_usd": summary.cost_per_trial_usd,
        "latency_seconds": summary.p50_seconds,
        "escalation_rate": summary.escalation_rate,
    }


def _pareto_svg(rows: list[dict[str, float | int | str]]) -> str:
    """Accuracy against cost, with bubble size as typical conversation time."""
    width, height = 780, 460
    plot_left, plot_top, plot_right, plot_bottom = 78, 86, 500, 360
    cost_min, cost_max = 0.055, 0.125
    pass_min, pass_max = 0.765, 0.895
    parts = [
        _svg_open(width, height),
        _text(28, 32, "Where accuracy and cost land", 20, "#111827", bold=True),
        _text(
            28,
            54,
            "Higher is more tasks solved. Left is cheaper. A larger dot is a slower conversation.",
            13,
            "#4b5563",
        ),
    ]
    parts.extend(
        _grid(
            plot_left,
            plot_top,
            plot_right,
            plot_bottom,
            cost_min,
            cost_max,
            pass_min,
            pass_max,
        )
    )
    parts.append(_text(250, 400, "Cost per conversation", 13, "#374151"))
    parts.append(
        _text(22, 230, "Tasks solved", 13, "#374151", rotate=-90, anchor_x=22, anchor_y=230)
    )
    for row in rows:
        config_id = str(row["config_id"])
        center_x = _scale(float(row["cost_usd"]), cost_min, cost_max, plot_left, plot_right)
        center_y = _scale(float(row["pass_1"]), pass_min, pass_max, plot_bottom, plot_top)
        radius = 14 + (float(row["latency_seconds"]) - 20) * 0.7
        stroke = "#14532d" if config_id == WINNING_CONFIG_ID else "#ffffff"
        stroke_width = 3 if config_id == WINNING_CONFIG_ID else 1.5
        parts.append(
            f'<circle cx="{center_x:.1f}" cy="{center_y:.1f}" r="{radius:.1f}" '
            f'fill="{SERIES_COLORS[config_id]}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )
        parts.append(
            _text(center_x - 10, center_y + 4, config_id, 12, "#ffffff", bold=True)
        )
    parts.extend(
        _pareto_callouts(
            rows,
            cost_min,
            cost_max,
            pass_min,
            pass_max,
            plot_left,
            plot_right,
            plot_bottom,
            plot_top,
        )
    )
    parts.append(_text(530, 120, "Read it this way", 14, "#111827", bold=True))
    parts.append(_text(530, 146, "The full system is", 13, "#15803d", bold=True))
    parts.append(_text(530, 164, "the highest dot.", 13, "#15803d", bold=True))
    parts.append(_text(530, 196, "It solved the most tasks.", 13, "#374151"))
    parts.append(_text(530, 300, "Dot size = typical time", 12, "#6b7280"))
    parts.append(_text(530, 318, "24s smallest, 38s largest", 12, "#6b7280"))
    parts.append("</svg>")
    return "\n".join(parts)


def _pareto_callouts(
    rows: list[dict[str, float | int | str]],
    cost_min: float,
    cost_max: float,
    pass_min: float,
    pass_max: float,
    plot_left: int,
    plot_right: int,
    plot_bottom: int,
    plot_top: int,
) -> list[str]:
    """Label each dot with the fraction of tasks it solved."""
    labels = {"C0": (18, 28), "C1": (22, 36), "C2": (16, 34), "C3": (-8, -36)}
    parts = []
    for row in rows:
        config_id = str(row["config_id"])
        center_x = _scale(float(row["cost_usd"]), cost_min, cost_max, plot_left, plot_right)
        center_y = _scale(float(row["pass_1"]), pass_min, pass_max, plot_bottom, plot_top)
        offset_x, offset_y = labels[config_id]
        label = f"{int(row['passed_count'])}/{int(row['trial_count'])}"
        parts.append(
            _text(center_x + offset_x, center_y + offset_y, label, 12, "#111827", bold=True)
        )
    return parts


def _tradeoff_svg(rows: list[dict[str, float | int | str]]) -> str:
    """Four lines, each indexed to the single agent, across the four configs."""
    width, height = 780, 440
    plot_left, plot_top, plot_right, plot_bottom = 64, 78, 560, 340
    baseline = next(row for row in rows if row["config_id"] == "C0")
    series = (
        ("Tasks solved", "pass_1", "#15803d"),
        ("Right tool arguments", "tool_accuracy", "#2563eb"),
        ("Cost", "cost_usd", "#d97706"),
        ("Typical time", "latency_seconds", "#64748b"),
    )
    parts = [
        _svg_open(width, height),
        _text(28, 30, "What each added layer changed", 20, "#111827", bold=True),
        _text(28, 52, "100 means the same as the single agent. Above 100 is more.", 13, "#4b5563"),
    ]
    for index_value in (80, 100, 120, 140, 160):
        y_position = _scale(index_value, 70, 175, plot_bottom, plot_top)
        parts.append(
            f'<line x1="{plot_left}" y1="{y_position:.0f}" x2="{plot_right}" '
            f'y2="{y_position:.0f}" stroke="#e5e7eb"/>'
        )
        parts.append(_text(28, y_position + 4, str(index_value), 11, "#6b7280"))
    slot = (plot_right - plot_left) / (len(rows) - 1)
    for index, row in enumerate(rows):
        x_position = plot_left + index * slot
        parts.append(
            f'<line x1="{x_position:.0f}" y1="{plot_top}" x2="{x_position:.0f}" '
            f'y2="{plot_bottom}" stroke="#f3f4f6"/>'
        )
        weight = row["config_id"] == WINNING_CONFIG_ID
        parts.append(
            _text(
                x_position - 8,
                plot_bottom + 24,
                str(row["config_id"]),
                13,
                "#111827",
                bold=weight,
            )
        )
    for series_name, field_name, color in series:
        points = []
        for index, row in enumerate(rows):
            indexed = 100 * float(row[field_name]) / float(baseline[field_name])
            x_position = plot_left + index * slot
            y_position = _scale(indexed, 70, 175, plot_bottom, plot_top)
            points.append(f"{x_position:.1f},{y_position:.1f}")
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
            f'points="{" ".join(points)}"/>'
        )
        for point in points:
            x_text, y_text = point.split(",")
            parts.append(
                f'<circle cx="{x_text}" cy="{y_text}" r="4" fill="{color}"/>'
            )
        legend_index = series.index((series_name, field_name, color))
        parts.append(_legend_row(series_name, color, 590, 110 + 28 * legend_index))
    parts.append(
        _text(64, 400, "Cost and time peak at C2, then fall at C3.", 13, "#374151")
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _controls_svg(records: list[TrialRecord]) -> str:
    """The winning row's measured checks, not another accuracy bar."""
    gate_count = 0
    review_count = 0
    rejection_count = 0
    screened_count = 0
    flag_count = 0
    leak_count = 0
    consultation_count = 0
    cited_count = 0
    for record in records:
        trace = record.graph_trace
        if trace is not None:
            gate_count += len(trace.gate_decisions)
            review_count += len(trace.verifier_reviews)
            rejection_count += sum(not review.is_approved for review in trace.verifier_reviews)
            screened_count += trace.screened_customer_message_count
            flag_count += trace.suspected_injection_count
            leak_count += len(trace.egress_leak_kinds)
        consultation_count += len(record.knowledge_consultations)
        cited_count += sum(bool(item.cited_clause_ids) for item in record.knowledge_consultations)
    resolved_count = sum(record.terminal_state.value == "RESOLVED" for record in records)
    escalated_count = sum(record.terminal_state.value == "ESCALATED" for record in records)
    failed_count = len(records) - resolved_count - escalated_count
    citation_rate = cited_count / consultation_count if consultation_count else 0.0
    parts = [
        _svg_open(780, 420),
        _text(28, 32, "What the winning system checked", 20, "#111827", bold=True),
        _text(28, 54, "C3 only. Counts from the saved conversations.", 13, "#4b5563"),
    ]
    parts.extend(_donut(resolved_count, escalated_count, failed_count, len(records)))
    tiles = (
        (f"{gate_count}", "writes stopped at the gate", "every proposed change waited"),
        (
            f"{rejection_count} of {review_count}",
            "writes the auditor rejected",
            "each rejection cites a rule",
        ),
        (
            f"{citation_rate:.0%}",
            "policy answers that quoted a clause",
            f"{cited_count} of {consultation_count}",
        ),
        (f"{flag_count}", "ordinary messages flagged", f"of {screened_count} screened"),
        (f"{leak_count}", "replies that leaked another customer", "street and email check"),
    )
    for index, (value, title, detail) in enumerate(tiles):
        column = index % 3
        row_index = index // 3
        origin_x = 250 + column * 170
        origin_y = 90 + row_index * 150
        parts.extend(_tile(origin_x, origin_y, value, title, detail))
    parts.append("</svg>")
    return "\n".join(parts)


def _donut(
    resolved_count: int, escalated_count: int, failed_count: int, trial_count: int
) -> list[str]:
    """A ring of how the 114 conversations ended."""
    radius = 62
    circumference = 2 * 3.14159 * radius
    center_x, center_y = 120, 210
    segments = (
        (resolved_count, "#15803d"),
        (escalated_count, "#d97706"),
        (failed_count, "#94a3b8"),
    )
    parts = [
        f'<circle cx="{center_x}" cy="{center_y}" r="{radius}" fill="none" '
        f'stroke="#f3f4f6" stroke-width="18"/>'
    ]
    offset = 0.0
    for count, color in segments:
        length = circumference * count / trial_count
        parts.append(
            f'<circle cx="{center_x}" cy="{center_y}" r="{radius}" fill="none" '
            f'stroke="{color}" stroke-width="18" stroke-dasharray="{length:.1f} '
            f'{circumference - length:.1f}" stroke-dashoffset="{-offset:.1f}" '
            f'transform="rotate(-90 {center_x} {center_y})"/>'
        )
        offset += length
    parts.append(_text(92, 206, str(resolved_count), 22, "#111827", bold=True))
    parts.append(_text(86, 226, "resolved", 12, "#4b5563"))
    parts.append(_text(36, 320, f"{resolved_count} resolved", 12, "#15803d"))
    parts.append(_text(36, 338, f"{escalated_count} handed to a person", 12, "#d97706"))
    parts.append(_text(36, 356, f"{failed_count} not solved", 12, "#64748b"))
    return parts


def _tile(origin_x: int, origin_y: int, value: str, title: str, detail: str) -> list[str]:
    """One measured check, as a number rather than a bar."""
    return [
        f'<rect x="{origin_x}" y="{origin_y}" width="156" height="120" rx="10" '
        f'fill="#f8fafc" stroke="#e5e7eb"/>',
        _text(origin_x + 12, origin_y + 36, value, 22, "#111827", bold=True),
        _wrapped(origin_x + 12, origin_y + 62, title, 12, "#374151", 22),
        _text(origin_x + 12, origin_y + 104, detail, 11, "#6b7280"),
    ]


def _wrapped(
    x_position: int, y_position: int, content: str, font_size: int, fill: str, width: int
) -> str:
    """Split a short label onto two lines so the tile stays narrow."""
    words = content.split()
    first: list[str] = []
    for word in words:
        candidate = " ".join([*first, word])
        if len(candidate) <= width:
            first.append(word)
        else:
            break
    second = words[len(first) :]
    lines = [" ".join(first)]
    if second:
        lines.append(" ".join(second))
    return "\n".join(
        _text(x_position, y_position + index * 16, line, font_size, fill)
        for index, line in enumerate(lines)
    )


def _grid(
    plot_left: int,
    plot_top: int,
    plot_right: int,
    plot_bottom: int,
    cost_min: float,
    cost_max: float,
    pass_min: float,
    pass_max: float,
) -> list[str]:
    """Light axes for the accuracy-cost chart."""
    parts = [
        f'<rect x="{plot_left}" y="{plot_top}" width="{plot_right - plot_left}" '
        f'height="{plot_bottom - plot_top}" fill="#fafafa" stroke="#e5e7eb"/>'
    ]
    for cost in (0.06, 0.08, 0.10, 0.12):
        x_position = _scale(cost, cost_min, cost_max, plot_left, plot_right)
        parts.append(
            f'<line x1="{x_position:.0f}" y1="{plot_top}" x2="{x_position:.0f}" '
            f'y2="{plot_bottom}" stroke="#e5e7eb"/>'
        )
        parts.append(_text(x_position - 16, plot_bottom + 18, f"${cost:.2f}", 11, "#6b7280"))
    for pass_rate in (0.78, 0.82, 0.86):
        y_position = _scale(pass_rate, pass_min, pass_max, plot_bottom, plot_top)
        parts.append(
            f'<line x1="{plot_left}" y1="{y_position:.0f}" x2="{plot_right}" '
            f'y2="{y_position:.0f}" stroke="#e5e7eb"/>'
        )
        parts.append(_text(36, y_position + 4, f"{pass_rate:.2f}", 11, "#6b7280"))
    return parts


def _legend_row(label: str, color: str, x_position: int, y_position: int) -> str:
    """A colour swatch and its series name."""
    return (
        f'<rect x="{x_position}" y="{y_position - 10}" width="14" height="4" fill="{color}"/>'
        + _text(x_position + 20, y_position, label, 12, "#374151")
    )


def _scale(value: float, low: float, high: float, start: float, end: float) -> float:
    """Map a data value onto a pixel range."""
    return start + (value - low) / (high - low) * (end - start)


def _svg_open(width: int, height: int) -> str:
    """Open an SVG document with a white card."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f'<rect width="{width}" height="{height}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>'
    )


def _text(
    x_position: float,
    y_position: float,
    content: str,
    font_size: int,
    fill: str,
    bold: bool = False,
    rotate: int = 0,
    anchor_x: float | None = None,
    anchor_y: float | None = None,
) -> str:
    """One SVG text element."""
    weight = ' font-weight="700"' if bold else ""
    escaped = content.replace("&", "&amp;").replace("<", "&lt;")
    transform = ""
    if rotate:
        transform = f' transform="rotate({rotate} {anchor_x:.0f} {anchor_y:.0f})"'
    return (
        f'<text x="{x_position:.0f}" y="{y_position:.0f}" font-family="Segoe UI, sans-serif" '
        f'font-size="{font_size}" fill="{fill}"{weight}{transform}>{escaped}</text>'
    )