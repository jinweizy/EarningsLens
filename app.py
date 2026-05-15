from __future__ import annotations

import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue

import streamlit as st
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from earningslens import config, llm_router
from earningslens.credibility import score_credibility
from earningslens.evasion import analyze_evasion
from earningslens.guidance import detect_guidance
from earningslens.hedging import analyze_hedging, compute_density
from earningslens.local_llm import warmup_local_llm
from earningslens.parser import parse_transcript
from earningslens.risk_vocab import analyze_risk_vocab
from earningslens.sentiment import analyze_sentiment, release_sentiment_model, warmup_sentiment_model
from earningslens.synthesizer import synthesize
from earningslens.transcript_fetcher import (
    TranscriptFetchError,
    fetch_latest_two_transcripts,
    fetch_single_transcript,
    fetch_transcript_pair,
    list_recent_quarters,
    search_companies,
)
from earningslens.topics import analyze_topics, release_topic_models, warmup_topic_models

LOGGER = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

_DEFAULT_AV_KEY = config.ALPHA_VANTAGE_API_KEY or ""

SAMPLES = {
    "Goldman Sachs Q4 2025→Q1 2026 (Real)": {
        "company": "Goldman Sachs",
        "current_quarter": "Q1 2026",
        "prior_quarter": "Q4 2025",
        "current_path": Path("data/samples/GS_Q1_2026.txt"),
        "prior_path": Path("data/samples/GS_Q4_2025.txt"),
    },
    "Microsoft Q4 2025→Q1 2026 (Real)": {
        "company": "Microsoft",
        "current_quarter": "Q1 2026",
        "prior_quarter": "Q4 2025",
        "current_path": Path("data/samples/MSFT_Q1_2026.txt"),
        "prior_path": Path("data/samples/MSFT_Q4_2025.txt"),
    },
}

SIGNAL_COPY = {
    "green": {
        "emoji": "🟢",
        "label": "GREEN — Quarter looks clean",
        "bg": "#d8f3dc",
        "bg2": "#b7e4c7",
        "fg": "#1b4332",
        "accent": "#1b998b",
    },
    "amber": {
        "emoji": "🟡",
        "label": "AMBER — Watch list",
        "bg": "#fff3bf",
        "bg2": "#ffe066",
        "fg": "#8d6e00",
        "accent": "#e0a458",
    },
    "red": {
        "emoji": "🔴",
        "label": "RED — Multiple stress signals",
        "bg": "#ffe3e3",
        "bg2": "#ffc9c9",
        "fg": "#9b2226",
        "accent": "#c8553d",
    },
}

@st.cache_data(show_spinner=False)
def _read_text_file(path_str: str) -> str:
    return Path(path_str).read_text()


@st.cache_data(show_spinner=False)
def _search_companies_cached(query: str):
    return search_companies(query)


@st.cache_data(show_spinner=False)
def _list_recent_quarters_cached(symbol: str):
    return list_recent_quarters(symbol)


@st.cache_data(show_spinner=False)
def _fetch_transcript_pair_cached(symbol: str, company_name: str, current_quarter_code: str, prior_quarter_code: str):
    return fetch_transcript_pair(symbol, company_name, current_quarter_code, prior_quarter_code)


@st.cache_data(show_spinner=False)
def _fetch_latest_two_transcripts_cached(symbol: str, company_name: str):
    return fetch_latest_two_transcripts(symbol, company_name)


@st.cache_data(show_spinner=False)
def _parse_transcript_cached(text: str, company: str, quarter: str, ticker: str | None = None):
    return parse_transcript(text, company=company, quarter=quarter, ticker=ticker)


@st.cache_data(show_spinner=False)
def _compute_trend_data_cached(symbol: str, company_name: str, quarter_codes: tuple) -> list[dict]:
    from earningslens.sentiment import warmup_sentiment_model as _warmup, release_sentiment_model as _release
    from earningslens.parser import parse_transcript as _parse

    _warmup()
    results: list[dict] = []
    try:
        for code in quarter_codes:
            try:
                rt = fetch_single_transcript(symbol, company_name, code)
                t = _parse(rt.transcript_text, company=company_name, quarter=rt.quarter_label)
                sentiment = analyze_sentiment(t)
                density = compute_density(t)
                results.append({
                    "quarter": rt.quarter_label,
                    "code": code,
                    "sentiment_prepared": round(sentiment.prepared_score, 4),
                    "sentiment_qa": round(sentiment.qa_score, 4),
                    "sentiment_gap": round(sentiment.gap, 4),
                    "hedging_density": round(density, 2),
                })
            except Exception as exc:
                LOGGER.warning("Trend fetch/parse failed for %s %s: %s", symbol, code, exc)
    finally:
        _release()

    results.sort(key=lambda x: x["code"])
    return results


def _init_session_state() -> None:
    if "alpha_vantage_api_key" not in st.session_state:
        st.session_state["alpha_vantage_api_key"] = _DEFAULT_AV_KEY


def _init_llm_session_state() -> None:
    import os
    if "llm_provider" not in st.session_state:
        use_or = os.getenv("USE_OPENROUTER", "").strip().lower() in {"1", "true", "yes"}
        st.session_state["llm_provider"] = llm_router.PROVIDER_OPENROUTER if use_or else llm_router.PROVIDER_LOCAL
    for provider, models in llm_router.PROVIDER_MODELS.items():
        mk = f"llm_model_{provider}"
        ak = f"llm_api_key_{provider}"
        if mk not in st.session_state:
            import os
            default = models[0]
            if provider == llm_router.PROVIDER_OPENROUTER:
                default = os.getenv("OPENROUTER_MODEL", default)
            st.session_state[mk] = default
        if ak not in st.session_state:
            import os
            default_key = os.getenv("OPENROUTER_API_KEY", "") if provider == llm_router.PROVIDER_OPENROUTER else ""
            st.session_state[ak] = default_key


def _render_sidebar_llm_settings() -> None:
    st.sidebar.subheader("LLM Settings")
    st.sidebar.selectbox("Provider", llm_router.ALL_PROVIDERS, key="llm_provider")
    provider = st.session_state["llm_provider"]
    if provider == llm_router.PROVIDER_LOCAL:
        st.sidebar.caption("Runs on-device. No API key needed.")
        return
    models = llm_router.PROVIDER_MODELS[provider]
    mk = f"llm_model_{provider}"
    ak = f"llm_api_key_{provider}"
    if st.session_state.get(mk) not in models:
        st.session_state[mk] = models[0]
    st.sidebar.selectbox("Model", models, key=mk)
    st.sidebar.text_input("API Key", type="password", key=ak, placeholder="Paste your API key here")
    if not st.session_state.get(ak):
        st.sidebar.warning("Enter an API key to use this provider.")
    else:
        st.sidebar.caption(f"{provider} · {st.session_state[mk]}")


def _configure_llm_router() -> None:
    import os
    provider = st.session_state.get("llm_provider", llm_router.PROVIDER_LOCAL)
    if provider == llm_router.PROVIDER_LOCAL:
        llm_router.configure(provider)
        return
    ak = f"llm_api_key_{provider}"
    mk = f"llm_model_{provider}"
    api_key = st.session_state.get(ak, "")
    if provider == llm_router.PROVIDER_OPENROUTER:
        api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
    model = st.session_state.get(mk, "")
    llm_router.configure(provider, api_key, model)


def _render_sidebar_data_settings() -> None:
    st.sidebar.subheader("Data Settings")
    st.sidebar.text_input(
        "Alpha Vantage API Key",
        type="password",
        key="alpha_vantage_api_key",
        placeholder="Leave blank to use .env default",
    )
    current = st.session_state.get("alpha_vantage_api_key", "").strip()
    if not current:
        st.sidebar.warning("No Alpha Vantage key — search mode disabled.")
    elif current == _DEFAULT_AV_KEY:
        st.sidebar.caption("Using .env key (session default).")
    else:
        st.sidebar.caption("Using custom key for this session.")


def _apply_session_config() -> None:
    key = st.session_state.get("alpha_vantage_api_key", "").strip()
    config.ALPHA_VANTAGE_API_KEY = key or None


def _render_sidebar_options() -> None:
    st.session_state["show_debug"] = st.sidebar.toggle(
        "Show diagnostics",
        value=bool(st.session_state.get("show_debug", False)),
    )


def _load_inputs(mode: str):
    if mode == "Use sample":
        selection = st.sidebar.selectbox("Sample pair", list(SAMPLES.keys()))
        sample = SAMPLES[selection]
        return {
            "company": sample["company"],
            "current_quarter": sample["current_quarter"],
            "prior_quarter": sample["prior_quarter"],
            "current_text": _read_text_file(str(sample["current_path"])),
            "prior_text": _read_text_file(str(sample["prior_path"])),
        }

    if mode == "Search company":
        query = st.sidebar.text_input("Ticker", value=st.session_state.get("company_query", "MSFT"))
        st.session_state["company_query"] = query

        if st.sidebar.button("Find companies", key="find_companies"):
            if not query.strip():
                st.sidebar.error("Enter a ticker first.")
            else:
                st.session_state["search_results"] = _search_companies_cached(query)
                st.session_state.pop("quarter_options", None)
                st.session_state.pop("quarter_options_symbol", None)

        results = st.session_state.get("search_results", [])
        if not results:
            st.sidebar.caption("Enter an exact ticker, then choose the returned match.")
            return None

        labels = [result.label for result in results]
        selected_label = st.sidebar.selectbox("Best matches", labels, key="search_match")
        selected = next(result for result in results if result.label == selected_label)

        if st.sidebar.button("Load quarters", key="load_quarters"):
            st.session_state["quarter_options"] = _list_recent_quarters_cached(selected.symbol)
            st.session_state["quarter_options_symbol"] = selected.symbol

        quarter_options = st.session_state.get("quarter_options", [])
        current_symbol = st.session_state.get("quarter_options_symbol")
        if not quarter_options or current_symbol != selected.symbol:
            st.sidebar.caption("Load recent quarters, then choose the pair to compare.")
            return None

        quarter_labels = [option.label for option in quarter_options]
        current_label = st.sidebar.selectbox("Current quarter", quarter_labels, index=0, key="current_quarter_pick")
        remaining_prior_labels = [label for label in quarter_labels if label != current_label]
        if not remaining_prior_labels:
            st.sidebar.error("Not enough distinct quarters available for comparison.")
            return None
        prior_label = st.sidebar.selectbox(
            "Prior quarter",
            remaining_prior_labels,
            index=0,
            key="prior_quarter_pick",
        )
        current_option = next(option for option in quarter_options if option.label == current_label)
        prior_option = next(option for option in quarter_options if option.label == prior_label)
        return {
            "mode": "search",
            "company": selected.name,
            "symbol": selected.symbol,
            "current_quarter_code": current_option.code,
            "prior_quarter_code": prior_option.code,
            "current_quarter": current_option.label,
            "prior_quarter": prior_option.label,
        }
    return None


def _metric_bar(label: str, value: float, min_value: float, max_value: float):
    normalized = (value - min_value) / (max_value - min_value) if max_value > min_value else 0.0
    st.caption(f"{label}: {value:+.2f}")
    st.progress(max(0, min(100, int(normalized * 100))))


def _render_chip(text: str, color: str, background: str):
    st.markdown(
        f"<span style='display:inline-block;padding:0.25rem 0.6rem;border-radius:999px;background:{background};color:{color};margin:0.15rem;'>{text}</span>",
        unsafe_allow_html=True,
    )


def _format_delta_pct(value: float) -> str:
    return "NEW" if value == 999.0 else f"{value:+.1f}%"


def _build_pdf(brief) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 50
    text_width = width - 80

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(40, y, f"EarningsLens Brief — {brief.company} {brief.quarter}")
    y -= 28

    pdf.setFont("Helvetica", 11)
    for line in [
        f"Signal: {brief.overall_signal.upper()} | Flags: {brief.flag_count}",
        brief.executive_summary,
        "",
        "Bullet points:",
        *[f"- {bullet}" for bullet in brief.bullet_points],
        "",
        f"Sentiment gap: {brief.sentiment.gap:+.2f}",
        f"Hedging density delta: {_format_delta_pct(brief.hedging.delta_pct)}",
        f"Topic similarity: {brief.topics.semantic_similarity:.2f}",
    ]:
        wrapped_lines = simpleSplit(line, "Helvetica", 11, text_width) or [""]
        for wrapped_line in wrapped_lines:
            if y < 80:
                pdf.showPage()
                y = height - 50
                pdf.setFont("Helvetica", 11)
            pdf.drawString(40, y, wrapped_line)
            y -= 16

    flagged_evasions = [item for item in brief.evasions if item.flagged][:3]
    if flagged_evasions:
        pdf.drawString(40, y, "Top evasions:")
        y -= 16
        for item in flagged_evasions:
            for wrapped_line in simpleSplit(f"- {item.answer_speaker}: {item.responsiveness}/10", "Helvetica", 11, text_width - 10):
                if y < 80:
                    pdf.showPage()
                    y = height - 50
                    pdf.setFont("Helvetica", 11)
                pdf.drawString(50, y, wrapped_line)
                y -= 16

    pdf.save()
    return buffer.getvalue()


def _render_trend_analysis(company: str, symbol: str, quarter_options: list) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    available_codes = [opt.code for opt in quarter_options[:6]]
    if not available_codes:
        st.caption("No quarter history available. Run a search-mode analysis first.")
        return

    n = len(available_codes)
    st.warning(
        f"Loading trend data makes **{n} additional Alpha Vantage API calls** "
        f"(free tier limit: 25/day, already used ~2 for the analysis above). "
        "Only click if you have remaining quota today."
    )
    if st.button(f"Load trend data ({n} API calls)", key="load_trend_btn"):
        st.session_state["trend_quarter_codes"] = tuple(available_codes)

    quarter_codes = st.session_state.get("trend_quarter_codes")
    if not quarter_codes:
        return

    with st.spinner(f"Analyzing {len(quarter_codes)} quarters…"):
        trend_data = _compute_trend_data_cached(symbol, company, quarter_codes)

    if not trend_data:
        st.warning("No trend data could be loaded. Check your Alpha Vantage key and daily quota.")
        return

    quarters = [d["quarter"] for d in trend_data]
    sentiment_gaps = [d["sentiment_gap"] for d in trend_data]
    hedging_densities = [d["hedging_density"] for d in trend_data]
    gap_colors = ["#c8553d" if g < -0.05 else "#2ecc71" if g > 0.05 else "#6c757d" for g in sentiment_gaps]

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Sentiment Gap (Q&A − Prepared)", "Hedging Density (per 1000 words)"),
        vertical_spacing=0.18,
    )
    fig.add_trace(
        go.Bar(x=quarters, y=sentiment_gaps, marker_color=gap_colors, name="Sentiment Gap"),
        row=1, col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#adb5bd", row=1, col=1)
    fig.add_trace(
        go.Bar(x=quarters, y=hedging_densities, marker_color="#4a90d9", name="Hedging Density"),
        row=2, col=1,
    )
    fig.update_layout(height=520, showlegend=False, margin=dict(t=60, b=40))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        [
            {
                "Quarter": d["quarter"],
                "Sentiment Gap": f"{d['sentiment_gap']:+.3f}",
                "Prepared": f"{d['sentiment_prepared']:+.3f}",
                "Q&A": f"{d['sentiment_qa']:+.3f}",
                "Hedging /1000w": f"{d['hedging_density']:.1f}",
            }
            for d in trend_data
        ],
        use_container_width=True,
    )


def _run_analysis(input_payload: dict):
    _configure_llm_router()
    progress = st.progress(0, text="Parsing transcripts")
    if input_payload.get("mode") == "search":
        if input_payload.get("current_quarter_code") and input_payload.get("prior_quarter_code"):
            progress.progress(5, text=f"Fetching transcripts for {input_payload['company']} ({input_payload['current_quarter']} vs {input_payload['prior_quarter']})")
            current_doc, prior_doc = _fetch_transcript_pair_cached(
                symbol=input_payload["symbol"],
                company_name=input_payload["company"],
                current_quarter_code=input_payload["current_quarter_code"],
                prior_quarter_code=input_payload["prior_quarter_code"],
            )
        else:
            progress.progress(5, text=f"Fetching recent transcripts for {input_payload['company']} ({input_payload['symbol']})")
            current_doc, prior_doc = _fetch_latest_two_transcripts_cached(
                symbol=input_payload["symbol"],
                company_name=input_payload["company"],
            )
        input_payload = {
            "company": current_doc.company,
            "symbol": current_doc.symbol,
            "current_quarter": current_doc.quarter_label,
            "prior_quarter": prior_doc.quarter_label,
            "current_text": current_doc.transcript_text,
            "prior_text": prior_doc.transcript_text,
        }

    current = _parse_transcript_cached(
        input_payload["current_text"],
        company=input_payload["company"],
        quarter=input_payload["current_quarter"],
        ticker=input_payload.get("symbol"),
    )
    prior = _parse_transcript_cached(
        input_payload["prior_text"],
        company=input_payload["company"],
        quarter=input_payload["prior_quarter"],
        ticker=input_payload.get("symbol"),
    )

    progress_updates: SimpleQueue[tuple[float, str]] = SimpleQueue()

    def evasion_progress(fraction: float, label: str):
        progress_updates.put((fraction, label))

    results: dict[str, object] = {}
    analysis_notes: dict[str, list[str]] = {
        "parser": [*current.parser_notes, *prior.parser_notes],
    }
    analysis_provenance: dict[str, str] = {}
    analysis_errors: list[str] = []
    failed_analyses: set[str] = set()

    def record_analysis_result(name: str, result: object) -> None:
        results[name] = result
        if name == "evasions":
            sources = sorted({item.source for item in result if getattr(item, "source", "")})
            analysis_provenance[name] = ", ".join(sources) if sources else "computed"
            combined_notes: list[str] = []
            for item in result:
                combined_notes.extend(item.notes)
            analysis_notes[name] = combined_notes
        elif name == "risk_vocab":
            analysis_provenance[name] = "normalized_lexicon"
            analysis_notes[name] = []
        else:
            analysis_provenance[name] = getattr(result, "source", "computed")
            analysis_notes[name] = list(getattr(result, "notes", []))

    def record_analysis_failure(name: str, exc: Exception) -> None:
        LOGGER.exception("%s analysis failed", name)
        reason = f"{name} analysis failed: {type(exc).__name__}: {exc}"
        analysis_errors.append(reason)
        analysis_provenance[name] = "failed"
        failed_analyses.add(name)
        analysis_notes[name] = [reason]

    def release_completed_analysis(name: str) -> None:
        if name == "sentiment":
            release_sentiment_model()
        elif name == "topics":
            release_topic_models()

    def run_one(name: str, label: str, progress_value: int, fn) -> None:
        progress.progress(progress_value, text=label)
        try:
            record_analysis_result(name, fn())
        except Exception as exc:
            record_analysis_failure(name, exc)
        finally:
            release_completed_analysis(name)

    if config.LOW_MEMORY_MODE:
        progress.progress(15, text="Running low-memory analysis plan")

        run_one("hedging", "Running hedging analysis", 22, lambda: analyze_hedging(current, prior))
        run_one("risk_vocab", "Running risk vocabulary analysis", 28, lambda: analyze_risk_vocab(current, prior))

        def run_sentiment_low_memory():
            warmup_sentiment_model()
            return analyze_sentiment(current)

        run_one("sentiment", "Running sentiment model", 38, run_sentiment_low_memory)

        def run_topics_low_memory():
            warmup_topic_models()
            return analyze_topics(current, prior)

        run_one("topics", "Running topic analysis", 52, run_topics_low_memory)

        def evasion_progress_low_memory(fraction: float, label: str):
            progress.progress(min(80, 65 + int(fraction * 15)), text=label)

        def run_evasion_low_memory():
            if llm_router.is_local():
                warmup_local_llm()
            return analyze_evasion(current, evasion_progress_low_memory)

        run_one("evasions", "Running Q&A evasion analysis", 65, run_evasion_low_memory)
    else:
        progress.progress(15, text="Loading local models")
        warmup_sentiment_model()
        warmup_topic_models()
        if llm_router.is_local():
            warmup_local_llm()

        progress.progress(20, text="Running sentiment / hedging / topics / risk vocab / evasion in parallel")

        executor = ThreadPoolExecutor(max_workers=5)
        try:
            futures = {
                "sentiment": executor.submit(analyze_sentiment, current),
                "hedging": executor.submit(analyze_hedging, current, prior),
                "topics": executor.submit(analyze_topics, current, prior),
                "risk_vocab": executor.submit(analyze_risk_vocab, current, prior),
                "evasions": executor.submit(analyze_evasion, current, evasion_progress),
            }
            pending = {future: name for name, future in futures.items()}
            while pending:
                while True:
                    try:
                        fraction, label = progress_updates.get_nowait()
                    except Empty:
                        break
                    progress.progress(min(80, 20 + int(fraction * 50)), text=label)

                done = [future for future in pending if future.done()]
                if not done:
                    time.sleep(0.1)
                    continue

                for future in done:
                    name = pending.pop(future)
                    try:
                        record_analysis_result(name, future.result())
                    except Exception as exc:
                        record_analysis_failure(name, exc)
                    finally:
                        release_completed_analysis(name)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    for name in ["sentiment", "hedging", "topics", "risk_vocab", "evasions"]:
        if name in failed_analyses:
            continue
        if name not in results:
            reason = f"{name} analysis did not return a result."
            analysis_errors.append(reason)
            analysis_provenance[name] = "failed"
            failed_analyses.add(name)
            analysis_notes[name] = [reason]

    if analysis_errors:
        progress.empty()
        st.error("Analysis failed. See details below.")
        for reason in analysis_errors:
            st.code(reason, language="text")
        st.stop()

    if "risk_vocab" not in analysis_notes:
        analysis_notes["risk_vocab"] = []
    if not results["risk_vocab"]:
        analysis_notes["risk_vocab"].append("No tracked risk-vocabulary movers were detected in either quarter.")
    analysis_provenance.setdefault("risk_vocab", "normalized_lexicon")

    evasion_notes = analysis_notes.setdefault("evasions", [])
    low_conf_pairs = sum(1 for item in results["evasions"] if getattr(item, "low_confidence", False))
    if low_conf_pairs:
        evasion_notes.append(f"{low_conf_pairs} Q&A pairs were skipped or downweighted due to low parser confidence.")

    parser_overview = {
        "current_parse_confidence": round(current.parse_confidence, 2),
        "prior_parse_confidence": round(prior.parse_confidence, 2),
        "current_qa_boundary_detected": current.qa_boundary_detected,
        "prior_qa_boundary_detected": prior.qa_boundary_detected,
        "current_turns": len(current.turns),
        "prior_turns": len(prior.turns),
        "current_turn_preview": [
            {
                "idx": turn.idx,
                "section": turn.section,
                "speaker": turn.speaker,
                "title": turn.title or "",
                "role": turn.role,
                "confidence": round(turn.role_confidence, 2),
                "text": turn.text[:180],
            }
            for turn in current.turns[:40]
        ],
        "prior_turn_preview": [
            {
                "idx": turn.idx,
                "section": turn.section,
                "speaker": turn.speaker,
                "title": turn.title or "",
                "role": turn.role,
                "confidence": round(turn.role_confidence, 2),
                "text": turn.text[:180],
            }
            for turn in prior.turns[:40]
        ],
    }

    progress.progress(85, text="Synthesizing brief")
    brief = synthesize(
        company=input_payload["company"],
        quarter=input_payload["current_quarter"],
        prior_quarter=input_payload["prior_quarter"],
        sentiment=results["sentiment"],
        hedging=results["hedging"],
        topics=results["topics"],
        risk_vocab=results["risk_vocab"],
        evasions=results["evasions"],
        analysis_provenance=analysis_provenance,
        analysis_notes=analysis_notes,
        parser_overview=parser_overview,
    )

    progress.progress(92, text="Detecting forward guidance")
    try:
        guidance = detect_guidance(current, input_payload["company"], input_payload["current_quarter"])
    except Exception as exc:
        LOGGER.warning("Guidance detection failed: %s", exc)
        guidance = []
    st.session_state["guidance"] = guidance
    st.session_state["analysis_symbol"] = input_payload.get("symbol", "")
    st.session_state["analysis_company"] = input_payload["company"]

    progress.progress(100, text="Complete")
    return brief


def _render_results(brief):
    signal = SIGNAL_COPY[brief.overall_signal]
    flagged_evasion_count = sum(1 for item in brief.evasions if item.flagged)
    total_evasion_pairs = len(brief.evasions)

    period_label = f"{brief.prior_quarter} → {brief.quarter}"

    # Hero — full-width signal banner
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {signal['bg']} 0%, {signal['bg2']} 100%);
            color: {signal['fg']};
            padding: 1.4rem 1.6rem;
            border-radius: 18px;
            border-left: 6px solid {signal['accent']};
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
            margin-bottom: 1rem;
        ">
            <div style="display:flex;align-items:center;gap:1.1rem;flex-wrap:wrap;">
                <div style="font-size:3rem;line-height:1;">{signal['emoji']}</div>
                <div style="flex:1;min-width:240px;">
                    <div style="font-size:0.72rem;opacity:0.75;letter-spacing:0.12em;text-transform:uppercase;">
                        {brief.company} &middot; {period_label}
                    </div>
                    <div style="font-size:1.55rem;font-weight:700;line-height:1.15;margin-top:0.25rem;">
                        {signal['label']}
                    </div>
                    <div style="font-size:0.92rem;opacity:0.85;margin-top:0.3rem;">
                        {brief.flag_count} flagged dimension{'s' if brief.flag_count != 1 else ''}
                        &nbsp;&middot;&nbsp;
                        {total_evasion_pairs} Q&amp;A pair{'s' if total_evasion_pairs != 1 else ''} reviewed
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Executive summary card
    st.markdown(
        f"""
        <div style="
            background: #ffffff;
            border: 1px solid #e9ecef;
            border-left: 4px solid {signal['accent']};
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.7rem;
        ">
            <div style="font-size:0.72rem;color:#6c757d;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.45rem;">
                Executive summary
            </div>
            <div style="font-size:1.02rem;line-height:1.55;color:#1a1a1a;">
                {brief.executive_summary}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Key takeaways
    if brief.bullet_points:
        bullets_html = "".join(
            f"<li style='margin-bottom:0.35rem;'>{bullet}</li>" for bullet in brief.bullet_points
        )
        st.markdown(
            f"""
            <div style="
                background: #fbfbfd;
                border: 1px solid #e9ecef;
                border-radius: 12px;
                padding: 1.1rem 1.3rem;
                margin-bottom: 0.9rem;
            ">
                <div style="font-size:0.72rem;color:#6c757d;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.55rem;">
                    Key takeaways
                </div>
                <ul style="margin:0;padding-left:1.15rem;line-height:1.55;color:#1a1a1a;">
                    {bullets_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KPI strip — four headline metrics with flagged accent
    sentiment_flagged = brief.sentiment.flagged
    hedging_flagged = brief.hedging.flagged
    topics_flagged = brief.topics.flagged
    evasion_flagged = flagged_evasion_count > 0

    kpis = [
        {
            "label": "Sentiment gap",
            "value": f"{brief.sentiment.gap:+.2f}",
            "sub": "Q&A vs prepared",
            "flagged": sentiment_flagged,
        },
        {
            "label": "Hedging Δ",
            "value": _format_delta_pct(brief.hedging.delta_pct),
            "sub": "quarter-over-quarter",
            "flagged": hedging_flagged,
        },
        {
            "label": "Topic similarity",
            "value": f"{brief.topics.semantic_similarity:.2f}",
            "sub": "semantic vs prior",
            "flagged": topics_flagged,
        },
        {
            "label": "Q&A flags",
            "value": f"{flagged_evasion_count} / {total_evasion_pairs}",
            "sub": "low-responsiveness pairs",
            "flagged": evasion_flagged,
        },
    ]

    kpi_cols = st.columns(4)
    for col, kpi in zip(kpi_cols, kpis):
        accent = signal["accent"] if kpi["flagged"] else "#dee2e6"
        value_color = signal["accent"] if kpi["flagged"] else "#0B2545"
        col.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e9ecef;
                border-top:3px solid {accent};
                border-radius:12px;
                padding:0.9rem 0.9rem 0.95rem;
                text-align:center;
                height:100%;
            ">
                <div style="font-size:0.66rem;color:#6c757d;letter-spacing:0.1em;text-transform:uppercase;">
                    {kpi['label']}
                </div>
                <div style="font-size:1.5rem;font-weight:700;color:{value_color};margin-top:0.25rem;line-height:1.1;">
                    {kpi['value']}
                </div>
                <div style="font-size:0.74rem;color:#6c757d;margin-top:0.2rem;">
                    {kpi['sub']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Flagged-dimensions chip row
    chip_states = [
        ("Sentiment", sentiment_flagged),
        ("Hedging", hedging_flagged),
        ("Topics", topics_flagged),
        ("Q&A", evasion_flagged),
    ]
    chips_html = "".join(
        f"""<span style="
            display:inline-block;
            padding:0.32rem 0.85rem;
            border-radius:999px;
            font-size:0.82rem;
            font-weight:600;
            margin:0.15rem 0.3rem 0.15rem 0;
            background:{'#ffe3e3' if flagged else '#e9f7ef'};
            color:{'#9b2226' if flagged else '#1b4332'};
            border:1px solid {'#f1aeae' if flagged else '#b7e4c7'};
        ">{'⚑' if flagged else '✓'}&nbsp;{name}</span>"""
        for name, flagged in chip_states
    )
    st.markdown(
        f"""
        <div style="margin:0.5rem 0 1.1rem;">
            <span style="font-size:0.72rem;color:#6c757d;letter-spacing:0.1em;text-transform:uppercase;margin-right:0.6rem;">
                Dimensions
            </span>
            {chips_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Provenance — small inline caption so reviewers know which path produced each section
    provenance_items = list(brief.analysis_provenance.items())
    if provenance_items:
        chips = " &nbsp;·&nbsp; ".join(
            f"<span style='color:#0B2545;font-weight:600;'>{name}</span> "
            f"<code style='background:#f1f3f5;padding:1px 6px;border-radius:6px;font-size:0.78rem;'>{source}</code>"
            for name, source in provenance_items
        )
        st.markdown(
            f"<div style='font-size:0.78rem;color:#6c757d;margin-bottom:0.9rem;'>"
            f"<span style='letter-spacing:0.1em;text-transform:uppercase;font-size:0.68rem;'>Provenance</span>"
            f" &nbsp; {chips}</div>",
            unsafe_allow_html=True,
        )

    sentiment_tab, hedging_tab, topics_tab, risk_tab, guidance_tab, credibility_tab, diagnostics_tab = st.tabs(
        ["Sentiment", "Hedging", "Topics", "Risk vocab", "Guidance", "Credibility", "Diagnostics"]
    )

    with sentiment_tab:
        import plotly.graph_objects as go

        bar_colors = ["#4a90d9", "#c8553d" if brief.sentiment.flagged else "#4a90d9"]
        fig_s = go.Figure(data=[go.Bar(
            x=["Prepared Remarks", "Q&A Session"],
            y=[brief.sentiment.prepared_score, brief.sentiment.qa_score],
            marker_color=bar_colors,
            text=[f"{brief.sentiment.prepared_score:+.3f}", f"{brief.sentiment.qa_score:+.3f}"],
            textposition="outside",
        )])
        fig_s.update_layout(yaxis_range=[-1.2, 1.2], yaxis_title="Sentiment Score", height=260, margin=dict(t=10, b=10))
        fig_s.add_hline(y=0, line_dash="dash", line_color="#adb5bd")
        st.plotly_chart(fig_s, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            _metric_bar("Prepared remarks", brief.sentiment.prepared_score, -1, 1)
        with col2:
            _metric_bar("Q&A", brief.sentiment.qa_score, -1, 1)
        st.metric("Gap", f"{brief.sentiment.gap:+.2f}", help="Negative means the Q&A was more negative than prepared remarks.")
        st.caption("A negative gap means management sounded worse under questioning than in prepared remarks.")
        for note in brief.analysis_notes.get("sentiment", []):
            st.caption(note)

    with hedging_tab:
        import plotly.graph_objects as go

        fig_h = go.Figure(data=[go.Bar(
            x=["Prior quarter", "Current quarter"],
            y=[brief.hedging.prior_density, brief.hedging.current_density],
            marker_color=["#6c757d", "#c8553d" if brief.hedging.flagged else "#4a90d9"],
            text=[f"{brief.hedging.prior_density:.1f}", f"{brief.hedging.current_density:.1f}"],
            textposition="outside",
        )])
        fig_h.update_layout(yaxis_title="Hedges per 1000 words", height=260, margin=dict(t=10, b=10))
        st.plotly_chart(fig_h, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prior density", f"{brief.hedging.prior_density:.1f} / 1000w")
            st.progress(min(100, int(brief.hedging.prior_density)))
        with col2:
            st.metric("Current density", f"{brief.hedging.current_density:.1f} / 1000w")
            st.progress(min(100, int(brief.hedging.current_density)))
        st.metric("Delta", _format_delta_pct(brief.hedging.delta_pct))
        st.table([{"hedge": word, "count": count} for word, count in brief.hedging.top_hedges])
        for note in brief.analysis_notes.get("hedging", []):
            st.caption(note)

    with topics_tab:
        st.metric("Semantic similarity", f"{brief.topics.semantic_similarity:.2f}")
        st.progress(max(0, min(100, int(brief.topics.semantic_similarity * 100))))
        left, right = st.columns(2)
        with left:
            st.subheader("New themes")
            for theme in brief.topics.new_themes or ["None"]:
                risk_flag = any(term in theme.lower() for item in brief.risk_vocab[:20] for term in [item.keyword.lower()])
                _render_chip(theme, "#9b2226" if risk_flag else "#7f5539", "#ffe3e3" if risk_flag else "#fefae0")
        with right:
            st.subheader("Dropped themes")
            for theme in brief.topics.dropped_themes or ["None"]:
                _render_chip(theme, "#495057", "#e9ecef")
        with st.expander("Full theme lists"):
            st.write("Current:", brief.topics.current_themes)
            st.write("Prior:", brief.topics.prior_themes)
        for note in brief.analysis_notes.get("topics", []):
            st.caption(note)

    with risk_tab:
        rows = []
        for item in brief.risk_vocab:
            delta_pct = "NEW" if item.delta_pct == 999.0 else f"{item.delta_pct:+.1f}%"
            rows.append(
                {
                    "keyword": item.keyword,
                    "category": item.category,
                    "prior": item.prior_count,
                    "current": item.current_count,
                    "Δ": item.delta,
                    "Δ%": delta_pct,
                }
            )
        st.dataframe(rows, use_container_width=True)
        st.caption("Rows with large positive deltas or NEW entries are the biggest vocabulary movers.")
        for note in brief.analysis_notes.get("risk_vocab", []):
            st.caption(note)

    DIRECTION_COLORS: dict[str, tuple[str, str]] = {
        "raise":    ("#1b4332", "#d8f3dc"),
        "cut":      ("#9b2226", "#ffe3e3"),
        "maintain": ("#0B2545", "#dbe4ff"),
        "withdraw": ("#7f4f24", "#ffe8cc"),
        "new":      ("#3b0764", "#f3d9fa"),
        "reaffirm": ("#155f75", "#c5f6fa"),
    }

    with guidance_tab:
        guidance = st.session_state.get("guidance", [])
        if not guidance:
            st.info(
                "No forward guidance was detected in the prepared remarks, "
                "or guidance detection has not run yet."
            )
        else:
            st.caption(f"{len(guidance)} guidance item{'s' if len(guidance) != 1 else ''} detected from prepared remarks.")
            for item in guidance:
                fg, bg = DIRECTION_COLORS.get(item.direction, ("#495057", "#f8f9fa"))
                badge = (
                    f"<span style='background:{bg};color:{fg};padding:2px 10px;"
                    f"border-radius:999px;font-size:0.78rem;font-weight:600;'>"
                    f"{item.direction.upper()}</span>"
                )
                metric_html = f"<strong>{item.metric}</strong>" if item.metric else ""
                value_html = f" &middot; <code>{item.value}</code>" if item.value else ""
                period_html = f" &middot; {item.time_period}" if item.time_period else ""
                quote_html = (
                    f"<div style='color:#495057;font-size:0.88rem;margin-top:0.4rem;"
                    f"font-style:italic;'>&ldquo;{item.statement}&rdquo;</div>"
                    if item.statement else ""
                )
                st.markdown(
                    f"<div style='border:1px solid #e9ecef;border-left:4px solid {fg};"
                    f"border-radius:8px;padding:0.7rem 1rem;margin-bottom:0.5rem;'>"
                    f"{badge} {metric_html}{value_html}{period_html}"
                    f"{quote_html}</div>",
                    unsafe_allow_html=True,
                )

    with credibility_tab:
        import plotly.graph_objects as go

        credibility = score_credibility(brief.evasions)
        if not credibility:
            st.info("No executive credibility data available (requires Q&A evasion scores with confident pairs).")
        else:
            st.caption("Credibility score is 0–100 based on average Q&A responsiveness. Lower = more evasive.")
            speakers = [c.speaker for c in credibility]
            scores = [c.credibility_score for c in credibility]
            bar_colors_c = [
                "#c8553d" if s < 50 else "#e0a458" if s < 70 else "#2ecc71"
                for s in scores
            ]
            fig_c = go.Figure(go.Bar(
                x=scores,
                y=speakers,
                orientation="h",
                marker_color=bar_colors_c,
                text=[f"{s:.0f}" for s in scores],
                textposition="outside",
            ))
            fig_c.update_layout(
                xaxis=dict(range=[0, 105], title="Credibility Score (0–100)"),
                height=max(220, len(credibility) * 50),
                margin=dict(l=10, r=40, t=20, b=40),
            )
            st.plotly_chart(fig_c, use_container_width=True)
            st.dataframe(
                [
                    {
                        "Speaker": c.speaker,
                        "Q&A pairs": c.n_pairs,
                        "Avg responsiveness": f"{c.avg_responsiveness:.1f}/10",
                        "Flagged": c.flagged_count,
                        "Credibility": f"{c.credibility_score:.0f}/100",
                    }
                    for c in credibility
                ],
                use_container_width=True,
            )

    flagged_only_default = any(item.flagged for item in brief.evasions)
    with st.expander("Q&A Evasion Inspector", expanded=flagged_only_default):
        show_all = st.toggle("Show all Q&A pairs, not just flagged", value=False)
        flagged_evasions = [item for item in brief.evasions if item.flagged]
        evasion_rows = brief.evasions if show_all else flagged_evasions
        st.caption(f"{len(flagged_evasions)} flagged of {len(brief.evasions)} Q&A pairs scored.")
        if not evasion_rows:
            if brief.evasions:
                st.write("No flagged evasions found. Turn on `Show all Q&A pairs, not just flagged` to review scored pairs.")
            else:
                st.write("No Q&A pairs were extracted for evasion scoring.")
        for item in evasion_rows:
            if not item.question and not item.answer:
                st.caption(item.reasoning)
                continue
            st.markdown(f"**{item.question_speaker}:** {item.question}")
            if item.answer_turns:
                for answer_turn in item.answer_turns:
                    st.markdown(f"> **{answer_turn.speaker}:** *{answer_turn.text}*")
            else:
                st.markdown(f"> **{item.answer_speaker}:** *{item.answer}*")
            confidence_label = f"Pair confidence: {item.pair_confidence:.2f}"
            source_label = f"Source: {item.source}"
            if item.low_confidence:
                caption_parts = [confidence_label, "Low-confidence pair"]
            else:
                caption_parts = [f"Responsiveness: {item.responsiveness}/10", confidence_label]
            if st.session_state.get("show_debug", False):
                caption_parts.append(source_label)
            st.caption(" | ".join(caption_parts))
            if item.coverage:
                status_icon = {"answered": "[answered]", "partial": "[partial]", "missed": "[missed]"}
                for coverage_item in item.coverage:
                    st.caption(f"{status_icon.get(coverage_item.status, '[partial]')} {coverage_item.part}: {coverage_item.reasoning}")
            st.write(item.reasoning)
            for note in item.notes:
                if st.session_state.get("show_debug", False):
                    st.caption(note)
            st.divider()

    with diagnostics_tab:
        parser_overview = brief.parser_overview
        cols = st.columns(4)
        cols[0].metric("Current parse confidence", f"{parser_overview.get('current_parse_confidence', 0):.2f}")
        cols[1].metric("Prior parse confidence", f"{parser_overview.get('prior_parse_confidence', 0):.2f}")
        cols[2].metric("Current turns", str(parser_overview.get("current_turns", 0)))
        cols[3].metric("Prior turns", str(parser_overview.get("prior_turns", 0)))
        st.caption(
            f"Q&A boundary detected: current={parser_overview.get('current_qa_boundary_detected')} | prior={parser_overview.get('prior_qa_boundary_detected')}"
        )
        for note in brief.analysis_notes.get("parser", []):
            st.caption(note)
        if st.session_state.get("show_debug", False):
            with st.expander("Parsed Turns Preview"):
                st.write("Current quarter")
                st.dataframe(parser_overview.get("current_turn_preview", []), use_container_width=True)
                st.write("Prior quarter")
                st.dataframe(parser_overview.get("prior_turn_preview", []), use_container_width=True)
        else:
            st.caption("Enable `Show diagnostics` in the sidebar to inspect parsed speaker roles and turn segmentation.")
        with st.expander("Analysis Notes"):
            for name, notes in brief.analysis_notes.items():
                if not notes:
                    continue
                st.write(f"**{name}**")
                for note in notes:
                    st.write(f"- {note}")

    symbol = st.session_state.get("analysis_symbol", "")
    company_for_trend = st.session_state.get("analysis_company", brief.company)
    quarter_options = st.session_state.get("quarter_options", [])

    if symbol and quarter_options:
        with st.expander("Trend Analysis — last 4–6 quarters"):
            _render_trend_analysis(company_for_trend, symbol, quarter_options)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download analyst brief (PDF)",
            data=_build_pdf(brief),
            file_name=f"{brief.company}_{brief.quarter.replace(' ', '_')}_brief.pdf",
            mime="application/pdf",
        )
    with col2:
        if st.button("Re-run"):
            st.session_state.pop("brief", None)
            st.session_state.pop("guidance", None)
            st.session_state.pop("trend_quarter_codes", None)
            st.rerun()


def main():
    st.set_page_config(page_title="EarningsLens", layout="wide")
    _init_session_state()
    _init_llm_session_state()
    _apply_session_config()

    if "show_disclaimer" not in st.session_state:
        st.session_state.show_disclaimer = True

    st.title("🔍 EarningsLens")
    st.caption("Read earnings calls like a senior analyst.")

    if st.session_state.show_disclaimer:
        cols = st.columns([8, 1])
        with cols[0]:
            st.warning(
                "EarningsLens is an analytical tool, not investment advice. Outputs are AI-generated and may contain errors. Do your own diligence."
            )
        with cols[1]:
            if st.button("Dismiss"):
                st.session_state.show_disclaimer = False
                st.rerun()

    _render_sidebar_llm_settings()
    st.sidebar.divider()
    _render_sidebar_data_settings()
    st.sidebar.divider()
    st.sidebar.header("Inputs")
    _render_sidebar_options()
    mode = st.sidebar.radio("Mode", ["Search company", "Use sample"])
    payload = _load_inputs(mode)

    if st.sidebar.button("Analyze", type="primary"):
        if payload is None:
            if mode == "Search company":
                st.sidebar.error("Search by exact ticker and choose the returned match first.")
            else:
                st.sidebar.error("Choose a sample pair first.")
        else:
            try:
                st.session_state["brief"] = _run_analysis(payload)
            except TranscriptFetchError as exc:
                st.session_state.pop("brief", None)
                st.error(str(exc))
            except Exception as exc:
                LOGGER.exception("Analysis failed")
                st.session_state.pop("brief", None)
                st.error(f"Analysis failed: {exc}")

    if "brief" in st.session_state:
        _render_results(st.session_state["brief"])
    else:
        st.info("Search by exact ticker or select a sample pair, then click Analyze.")


if __name__ == "__main__":
    main()
