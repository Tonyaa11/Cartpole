"""
make_video_clips.py - Animated clips of the Push-and-Balance game for the final-project video.

Final project (Team 5) - Multi-agent game playing

The figures of the reports show what the agents learned; these clips show the agents
PLAYING. Every clip replays complete games with the stored checkpoints of the main run
(``checkpoints/final/main_s42``, nothing is retrained) on held-out game seeds (9800+, never
used in training or in the reported evaluation) and draws them as an MP4:

    clip1_team_learning.mp4      before vs after self-play: the W3 DQN team (generation 0)
                                 and the generation-6 team, both against the W1 minimax pusher
    clip2_pusher_evolution.mp4   pusher of generation 1 vs pusher of generation 6, both against
                                 the same rule-based team (PD + XcoM rule)
    clip3_coordination.mp4       generation-6 team vs the minimax pusher at half speed: the
                                 guardian switches the assist on right after each push
    clip4_arms_race.mp4          generation-6 team vs generation-6 pusher: the newest pusher
                                 has learned to beat the newest team (failure analysis)

Two stages:
    --simulate   plays the games (needs PyTorch: the agents are neural networks) and writes
                 runs/final/video/{steps.csv.gz, episodes.csv, launches.csv, clips.json}
    --render     draws the MP4 files from those traces (only numpy, pandas, matplotlib and ffmpeg)
Without flags both stages run. The traces are kept, so the clips can be re-rendered (other
language, speed or size) without playing the games again.

Usage
-----
    python scripts/make_video_clips.py                 # simulate + render (~3-5 min on CPU)
    python scripts/make_video_clips.py --render        # re-render from the stored traces
    python scripts/make_video_clips.py --render --lang en

Output: runs/final/video/*.mp4 (1280 x 720, 25 fps, H.264).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "final" / "video"
TAU = 0.02           # control period (s)
X_LIMIT = 2.4        # m
THETA_LIMIT = 12.0   # degrees
MAX_STEPS = 500      # 10 s episodes
SEED = 42            # main training run whose population is replayed
GAME_SEED = 9800     # held-out game seeds for the clips

# --------------------------------------------------------------------------- #
# Clip definitions: each panel = (team, pusher) by population index
#   teams[0] = gen0 (W3 DQN), teams[1] = heuristic (PD + XcoM), teams[g + 1] = team g
#   pushers[0..2] = Random, Greedy, Minimax, pushers[g + 2] = pusher g
# --------------------------------------------------------------------------- #
CLIPS = {
    "clip1_team_learning": {
        "speed": 1.0,
        "panels": [dict(team=0, pusher=2, prefer="fell"), dict(team="last", pusher=2, prefer="survived")],
    },
    "clip2_pusher_evolution": {
        "speed": 1.0,
        "panels": [dict(team=1, pusher=3, prefer="fell"), dict(team=1, pusher="last", prefer="fell")],
    },
    "clip3_coordination": {
        "speed": 0.5,
        "panels": [dict(team="last", pusher=2, prefer="survived")],
    },
    "clip4_arms_race": {
        "speed": 1.0,
        "panels": [dict(team="last", pusher="last", prefer="fell")],
    },
}

TEXT = {
    "es": {
        "clip1_team_learning": ("El equipo aprende con self-play",
                                ["Antes: balancer del W3 (gen 0), sin guardian", "Después: balancer + guardian de la gen 6"]),
        "clip2_pusher_evolution": ("El pusher también aprende",
                                   ["Pusher de la generación 1", "Pusher de la generación 6"]),
        "clip3_coordination": ("Coordinación del equipo (cámara lenta 0.5x)",
                               ["Equipo gen 6 contra el pusher minimax (W1)"]),
        "clip4_arms_race": ("Carrera armamentista: el pusher más nuevo vence al equipo más nuevo",
                            ["Equipo gen 6 contra pusher gen 6"]),
        "vs": "contra", "time": "t", "fell": "CAYÓ a los {:.1f} s", "survived": "SOBREVIVIÓ 10 s",
        "pushes": "empujes", "assist": "GUARDIAN: ASISTIENDO", "risk": "riesgo (W2)",
        "push": "empuje (GAN)", "cart": "balancer", "angle": "ángulo del péndulo (°)",
        "limit": "límite ±12°", "angle_short": "ángulo", "assist_short": "guardian asistiendo",
    },
    "en": {
        "clip1_team_learning": ("The team learns through self-play",
                                ["Before: W3 balancer (gen 0), no guardian", "After: gen-6 balancer + guardian"]),
        "clip2_pusher_evolution": ("The pusher learns too",
                                   ["Generation-1 pusher", "Generation-6 pusher"]),
        "clip3_coordination": ("Team coordination (slow motion 0.5x)",
                               ["Gen-6 team vs the minimax pusher (W1)"]),
        "clip4_arms_race": ("Arms race: the newest pusher beats the newest team",
                            ["Gen-6 team vs gen-6 pusher"]),
        "vs": "vs", "time": "t", "fell": "FELL at {:.1f} s", "survived": "SURVIVED 10 s",
        "pushes": "pushes", "assist": "GUARDIAN: ASSISTING", "risk": "risk (W2)",
        "push": "push (GAN)", "cart": "balancer", "angle": "pole angle (deg)",
        "limit": "±12° limit", "angle_short": "angle", "assist_short": "guardian assisting",
    },
}

# Colours (same family as the report figures)
BLUE, RED, ORANGE, AQUA, GRAY, GREEN, DARK = "#2E6FBA", "#C8312E", "#E8871E", "#22A7A0", "#8C8C8C", "#2E9D4B", "#222222"


# =========================================================================== #
# Stage 1 - play the games (PyTorch)
# =========================================================================== #
def simulate(episodes: int = 16) -> None:
    """Replay complete games of every clip panel and store the traces.

    Args:
        episodes (int): Games played per panel (the clip shows one representative game).

    Returns:
        None
    """
    sys.path.insert(0, str(ROOT / "src"))
    import evaluate as E
    from environment.codebook import get_codebook
    from environment.rollout import GameRunner

    pop = E.load_population("main", SEED)
    teams, pushers = pop["teams"], pop["pushers"]
    cfg = E.game_config("main")
    waves = get_codebook("gan")["waves"]

    def pick(lst, idx):
        return lst[-1] if idx == "last" else lst[idx]

    S, EP, L, meta = [], [], [], {}
    for k, (clip, spec) in enumerate(CLIPS.items()):
        meta[clip] = {"speed": spec["speed"], "panels": []}
        for j, panel in enumerate(spec["panels"]):
            team, pusher = pick(teams, panel["team"]), pick(pushers, panel["pusher"])
            runner = GameRunner(cfg, waves, episodes, GAME_SEED + 10 * k + j, perception=True)
            res = runner.run([team[1]], [team[2]], [pusher[1]], np.ones(1), np.ones(1),
                             episodes=episodes, record=True, trace_frac=1.0)
            tag = f"{clip}/{j}"
            st, ep, la = res["steps"], res["episodes"], res["launches"]
            S.append(st.assign(panel=tag))
            EP.append(ep.assign(panel=tag))
            L.append(la.assign(panel=tag))
            meta[clip]["panels"].append({"tag": tag, "team": team[0], "pusher": pusher[0],
                                         "prefer": panel["prefer"],
                                         "fall_rate": float(ep.fell.mean())})
            print(f"  {tag:<28} {team[0]:<24} vs {pusher[0]:<12} falls {ep.fell.mean():.0%} "
                  f"(mean length {ep.length.mean() * TAU:.1f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(S, ignore_index=True).to_csv(OUT / "steps.csv.gz", index=False)
    pd.concat(EP, ignore_index=True).to_csv(OUT / "episodes.csv", index=False)
    pd.concat(L, ignore_index=True).to_csv(OUT / "launches.csv", index=False)
    with open(OUT / "clips.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Traces saved in {OUT.relative_to(ROOT)}/")


# =========================================================================== #
# Stage 2 - draw the clips (matplotlib + ffmpeg)
# =========================================================================== #
def choose_episode(ep: pd.DataFrame, prefer: str) -> pd.Series:
    """Representative game of a panel.

    ``prefer = "fell"``: the fall with the median length (a typical failure).
    ``prefer = "survived"``: among the games that reached 10 s, the one with most pushes.
    If no game has the preferred outcome, the most typical game of the other outcome is used.

    Args:
        ep (pd.DataFrame): Episodes of the panel.
        prefer (str): ``"fell"`` or ``"survived"``.

    Returns:
        pd.Series: The chosen episode row.
    """
    want_fall = prefer == "fell"
    cand = ep[ep.fell == want_fall]
    if cand.empty:
        cand, want_fall = ep, not want_fall
    if want_fall:
        cand = cand.sort_values("length")
        return cand.iloc[len(cand) // 2]
    return cand.sort_values(["launches", "length"], ascending=False).iloc[0]


def panel_trace(steps: pd.DataFrame, ep_row: pd.Series) -> pd.DataFrame:
    """Steps of one episode, in time order."""
    s = steps[(steps.slot == ep_row.slot) & (steps.ep == ep_row.ep)].sort_values("t")
    return s.reset_index(drop=True)


def render_clip(name: str, panels: List[Dict], speed: float, lang: str, out: Path) -> None:
    """Draw one clip (one or two side-by-side games) and encode it as MP4.

    Args:
        name (str): Clip key (title lookup).
        panels (List[Dict]): ``{"trace", "episode", "label"}`` per panel.
        speed (float): Playback speed (1 = real time, 0.5 = slow motion).
        lang (str): ``"es"`` or ``"en"``.
        out (Path): Destination file.

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    T = TEXT[lang]
    title, labels = T[name]
    fps = 25
    stride = max(1, int(round(speed * (1.0 / TAU) / fps)))     # simulation steps per frame
    n_steps = max(len(p["trace"]) for p in panels)
    hold = int(1.5 * fps)                                      # freeze the final frame 1.5 s
    n_frames = int(np.ceil(n_steps / stride)) + hold

    n = len(panels)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.suptitle(title, fontsize=20, fontweight="bold", color=DARK, y=0.965)
    width = 0.92 / n
    artists = []
    for i, p in enumerate(panels):
        left = 0.04 + i * width
        ax = fig.add_axes([left, 0.36, width - 0.03, 0.50])
        ax.set_xlim(-2.9, 2.9)
        ax.set_ylim(-0.45, 1.75)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(p["label"] + f"\n{p['team']}  {T['vs']}  {p['pusher']}", fontsize=11.5, color=DARK)
        ax.plot([-X_LIMIT - 0.25, X_LIMIT + 0.25], [0, 0], color=GRAY, lw=2.5, zorder=1)
        for xl in (-X_LIMIT, X_LIMIT):
            ax.plot([xl, xl], [-0.12, 0.12], color=RED, lw=3, zorder=1)
        cart = Rectangle((0, 0), 0.5, 0.25, color=BLUE, zorder=4)
        ax.add_patch(cart)
        halo, = ax.plot([], [], color=AQUA, lw=16, alpha=0.35, solid_capstyle="round", zorder=2)
        pole, = ax.plot([], [], color="#7A4A1E", lw=7, solid_capstyle="round", zorder=3)
        bob = Circle((0, 0), 0.06, color="#7A4A1E", zorder=5)
        ax.add_patch(bob)
        push_arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=28, color=ORANGE,
                                     lw=4, zorder=6)
        ax.add_patch(push_arrow)
        cart_arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=18, color=BLUE,
                                     lw=2.5, zorder=6, alpha=0.8)
        ax.add_patch(cart_arrow)
        clock = ax.text(-2.85, 1.65, "", fontsize=13, color=DARK, va="top", family="monospace")
        counter = ax.text(-2.85, 1.42, "", fontsize=12, color=ORANGE, va="top")
        assist_txt = ax.text(0, -0.36, "", fontsize=13, color=AQUA, ha="center", fontweight="bold")
        banner = ax.text(0, -0.3, "", fontsize=24, ha="center", va="center", fontweight="bold", zorder=10,
                         bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="none", alpha=0.0))

        # risk bar (W2 LSTM) on the right edge of the panel
        rax = fig.add_axes([left + width - 0.035, 0.40, 0.012, 0.40])
        rax.set_xlim(0, 1)
        rax.set_ylim(0, 1)
        rax.set_xticks([])
        rax.set_yticks([0, 1])
        rax.tick_params(labelsize=8)
        rax.set_title(T["risk"], fontsize=8, color=GRAY)
        risk_bar = Rectangle((0, 0), 1, 0, color=RED, alpha=0.8)
        rax.add_patch(risk_bar)

        # angle strip: pole angle over time, pushes and assist
        sax = fig.add_axes([left + 0.02, 0.07, width - 0.07, 0.22])
        tr = p["trace"]
        tt = tr.t.to_numpy() * TAU
        th = np.degrees(tr.theta.to_numpy())
        sax.set_xlim(0, MAX_STEPS * TAU)
        sax.set_ylim(-15, 15)
        sax.axhline(THETA_LIMIT, color=RED, lw=1, ls="--")
        sax.axhline(-THETA_LIMIT, color=RED, lw=1, ls="--", label=T["limit"])
        sax.axhline(0, color=GRAY, lw=0.6)
        sax.set_ylabel(T["angle"], fontsize=9)
        sax.set_xlabel("s", fontsize=9)
        sax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            sax.spines[sp].set_visible(False)
        line, = sax.plot([], [], color=BLUE, lw=1.6, label=T["angle_short"])
        push_line, = sax.plot([], [], color=ORANGE, lw=6, solid_capstyle="butt", label=T["push"])
        cursor = sax.axvline(0, color=DARK, lw=0.8, alpha=0.5)
        if i == 0:
            from matplotlib.patches import Patch
            h, l_ = sax.get_legend_handles_labels()
            sax.legend(h + [Patch(color=AQUA, alpha=0.3)], l_ + [T["assist_short"]], loc="lower left",
                       bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False, ncol=4)
        # assist spans drawn progressively as filled regions
        assist = tr.assist.to_numpy() > 0
        fpush = tr.f_push.to_numpy()
        launches = np.r_[False, (np.abs(fpush[1:]) > 1e-6) & (np.abs(fpush[:-1]) <= 1e-6)]
        if abs(fpush[0]) > 1e-6:
            launches[0] = True
        artists.append(dict(ax=ax, cart=cart, pole=pole, bob=bob, halo=halo, push=push_arrow, carr=cart_arrow,
                            clock=clock, counter=counter, assist_txt=assist_txt, banner=banner, risk=risk_bar,
                            sax=sax, line=line, push_line=push_line, cursor=cursor, tr=tr, tt=tt, th=th,
                            assist=assist, fpush=fpush, launches=np.cumsum(launches), ep=p["episode"],
                            spans=[]))

    pole_len = 1.2   # drawn length (m); the physical half-length is 0.5 m

    def draw(frame: int):
        k = frame * stride
        for a in artists:
            tr = a["tr"]
            m = len(tr)
            i = min(k, m - 1)
            row = tr.iloc[i]
            x, th = float(row.x), float(row.theta)
            a["cart"].set_xy((x - 0.25, 0.0))
            base = np.array([x, 0.25])
            tip = base + pole_len * np.array([np.sin(th), np.cos(th)])
            a["pole"].set_data([base[0], tip[0]], [base[1], tip[1]])
            a["bob"].center = tuple(tip)
            on = bool(a["assist"][i]) and k < m
            a["halo"].set_data(([base[0], tip[0]], [base[1], tip[1]]) if on else ([], []))
            a["assist_txt"].set_text(T["assist"] if on else "")
            f = float(a["fpush"][i]) if k < m else 0.0
            mid = base + 0.5 * pole_len * np.array([np.sin(th), np.cos(th)])
            if abs(f) > 1e-6:
                L = 0.35 + 0.9 * min(abs(f) / 0.8, 1.0)
                a["push"].set_positions(tuple(mid - np.array([np.sign(f) * L, 0])), tuple(mid))
                a["push"].set_alpha(1.0)
            else:
                a["push"].set_alpha(0.0)
            d = 1 if int(row.a_bal) == 1 else -1
            a["carr"].set_positions((x, -0.2), (x + 0.35 * d, -0.2))
            a["carr"].set_alpha(0.8 if k < m else 0.0)
            a["clock"].set_text(f"{T['time']} = {min(k, m) * TAU:4.1f} s")
            a["counter"].set_text(f"{T['pushes']}: {int(a['launches'][i])}")
            risk = float(row.risk) if np.isfinite(row.risk) else 0.0
            a["risk"].set_height(risk)
            j = i + 1
            a["line"].set_data(a["tt"][:j], a["th"][:j])
            # pushes as an orange band along the top of the strip
            a["push_line"].set_data(a["tt"][:j], np.where(np.abs(a["fpush"][:j]) > 1e-6, 13.8, np.nan))
            a["cursor"].set_xdata([a["tt"][i]] * 2)
            if k < m and on and (not a["spans"] or a["spans"][-1][1] < i - 1):
                a["spans"].append([i, i])
            elif k < m and on:
                a["spans"][-1][1] = i
            if k >= m - 1 or k >= n_steps - 1:
                ep = a["ep"]
                fell = bool(ep.fell)
                a["banner"].set_text(T["fell"].format(ep.length * TAU) if fell else T["survived"])
                a["banner"].set_color(RED if fell else GREEN)
                a["banner"].get_bbox_patch().set_alpha(0.9)
                a["assist_txt"].set_text("")
                a["carr"].set_alpha(0.0)
        return []

    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=4000,
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
    span_patches = {id(a): [] for a in artists}
    with writer.saving(fig, str(out), dpi=100):
        for frame in range(n_frames):
            draw(frame)
            # assist spans on the angle strip (redrawn when they grow)
            for a in artists:
                for p_ in span_patches[id(a)]:
                    p_.remove()
                span_patches[id(a)] = [a["sax"].axvspan(a["tt"][s0], a["tt"][s1] + TAU, color=AQUA, alpha=0.3,
                                                         lw=0) for s0, s1 in a["spans"]]
            writer.grab_frame()
    plt.close(fig)


def render(lang: str = "es") -> None:
    """Render every clip from the stored traces.

    Args:
        lang (str): Language of the on-screen text.

    Returns:
        None
    """
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found: install it (Colab has it; Windows: winget install ffmpeg)")
    steps = pd.read_csv(OUT / "steps.csv.gz")
    episodes = pd.read_csv(OUT / "episodes.csv")
    with open(OUT / "clips.json") as f:
        meta = json.load(f)
    labels = {k: v[1] for k, v in TEXT[lang].items() if isinstance(v, tuple)}
    for clip, info in meta.items():
        panels = []
        for j, p in enumerate(info["panels"]):
            ep = episodes[episodes.panel == p["tag"]]
            row = choose_episode(ep, p["prefer"])
            tr = panel_trace(steps[steps.panel == p["tag"]], row)
            panels.append({"trace": tr, "episode": row, "label": labels[clip][j],
                           "team": p["team"], "pusher": p["pusher"]})
        out = OUT / f"{clip}{'' if lang == 'es' else '_' + lang}.mp4"
        render_clip(clip, panels, info["speed"], lang, out)
        outcome = ", ".join(("fell %.1f s" % (pp["episode"].length * TAU)) if pp["episode"].fell else "survived"
                            for pp in panels)
        print(f"  {out.relative_to(ROOT)}  ({outcome})", flush=True)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Animated clips of the Push-and-Balance game (final-project video)")
    ap.add_argument("--simulate", action="store_true", help="only play the games and store the traces")
    ap.add_argument("--render", action="store_true", help="only draw the clips from the stored traces")
    ap.add_argument("--lang", choices=["es", "en"], default="es", help="language of the on-screen text")
    ap.add_argument("--episodes", type=int, default=16, help="games played per panel")
    args = ap.parse_args()
    both = not args.simulate and not args.render
    if args.simulate or both:
        print("Playing the games with the stored checkpoints (main, seed 42)...")
        simulate(args.episodes)
    if args.render or both:
        print("Rendering the clips...")
        render(args.lang)


if __name__ == "__main__":
    main()
