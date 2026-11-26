"""FIFA World Cup 2026 – Full-stack analytics dashboard (Streamlit)."""
import streamlit as st

st.set_page_config(page_title="WC 2026 Analytics", page_icon="⚽", layout="wide", initial_sidebar_state="expanded")

from core import ui  # noqa: E402
from core.data import load  # noqa: E402
from views import (about, awards, bracket, compare, creation, data_explorer, discipline, errors, fantasy, gamestate, goal_analysis, goalkeepers,  # noqa: E402
                   match_centre, overview, physical, pitch_studio, player, power, profiling, scouting, set_pieces, squad, story, style_form, tactics,
                   team, xg_lab,
                   heat_atlas, pass_atlas, player_card, defensive_atlas, territory, delivery,
                   simulator, best_matches, substitutions, counterpress, finishing, roles, data_quality, predictor, home)

ui.inject_css()
data = load()

SECTIONS = {
    "🏠 Home": {"🏠 Home": home},
    "🏆 Tournament": {
        "🏆 Tournament Overview": overview, "🏅 Awards & Best XI": awards, "📈 Power Rankings": power, "🥇 Bracket & Path": bracket,
        "🎲 Result Simulator": simulator, "🔮 Match Predictor": predictor, "⭐ Best Matches": best_matches,
    },
    "🔥 Pitch Atlas": {
        "🔥 Heatmap Atlas": heat_atlas, "➡️ Pass Arrow Atlas": pass_atlas, "🎯 Delivery Maps": delivery, "🧱 Defensive Atlas": defensive_atlas,
        "🗺️ Territory & Dominance": territory, "🪪 Player Pitch Card": player_card,
    },
    "🏟️ Matches & Tactics": {
        "🏟️ Match Centre": match_centre, "🎬 Match Story": story, "🧭 Pitch Studio": pitch_studio, "🧪 Tactics Lab": tactics, "⚽ Goal Analysis": goal_analysis,
        "🧱 Chance Creation": creation, "🎚️ Game State": gamestate, "🚩 Set Pieces": set_pieces, "🟨 Discipline & Duels": discipline, "⚠️ Errors & Turnovers": errors,
        "🧮 xG Model Lab": xg_lab, "🔁 Substitutions": substitutions, "🔄 Counter-Press": counterpress, "🥅 Finishing & Placement": finishing,
    },
    "🛡️ Teams & Squads": {"🛡️ Team Explorer": team, "🧭 Team Style & Form": style_form, "⚖️ Head-to-Head": compare, "🌍 Squad Intelligence": squad},
    "👤 Players": {
        "👤 Player Explorer": player, "🧬 Player Profiling": profiling, "🏃 Physical & Carries": physical, "🧤 Goalkeeper Lab": goalkeepers, "🔍 Scouting Hub": scouting, "🎮 Fantasy": fantasy, "🧭 Player Roles": roles,
    },
    "🗃️ Data": {"🗃️ Data Explorer": data_explorer, "🧪 Data Quality": data_quality, "ℹ️ Methodology": about},
}

home.NAV = SECTIONS

with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">⚽</div><div><div class="t1">WC 2026 Analytics</div>'
                '<div class="t2">xT · Passing · Goals</div></div></div>', unsafe_allow_html=True)
    section = st.selectbox("Section", list(SECTIONS), key="nav_section")
    page = st.radio("Navigate", list(SECTIONS[section]), label_visibility="collapsed", key=f"nav_{section}")
    st.divider()
    st.caption("Data: FotMob + SofaScore + WhoScored-style event data · 104 matches · xG, xT, shot maps, passing sequences.")

SECTIONS[section][page].render(data)
