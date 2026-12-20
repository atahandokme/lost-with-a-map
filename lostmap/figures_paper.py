"""Drawing code of Figures 2 and 3, as used for the paper. The data are passed in (figures/data/*.json or your own results)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Times-like type to match the paper body; the first installed family is used.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["pdf.fonttype"] = 42

CANVAS = 0.82          # the figure is included at text width; a smaller canvas enlarges everything
MS = 0.60              # marker area scale
MSL = MS ** 0.5
BLUE, ORANGE, GRAY, PALE, INK = "#0087B0", "#FF5D00", "#888888", "#BBD4DD", "#000000"
FSP, FSL, FST, FSG = 7.2, 5.8, 5.4, 5.6     # panel title, axis label, tick, legend


def figure2(data, out):
    """Accessibility of conversational state across the eight models."""
    TAGS, D = data["models"], data["values"]
    N = len(TAGS); X = list(range(N))
    W, H = 7.2 * CANVAS, 2.42 * CANVAS
    fig = plt.figure(figsize=(W, H))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.0, 1.0],
                             left=.058, right=.997, bottom=.258, top=.850, wspace=.285)
    AA = [fig.add_subplot(g) for g in outer[0].subgridspec(3, 1, hspace=.30)]
    BB = [fig.add_subplot(g) for g in outer[1].subgridspec(2, 1, height_ratios=[1.55, 1.0],
                                                          hspace=.34)]
    CC = [fig.add_subplot(g) for g in outer[2].subgridspec(2, 1, hspace=.46)]


    # Legends are anchored in FIGURE coordinates, keyed to each column's left edge, so the
    # 3-row (a) stack and the 2-row (b) stack cannot push them to different heights. Both sit
    # on the SAME baseline, below the x tick labels.
    fig.canvas.draw()
    LEG_X = [ax.get_position().x0 - .012 for ax in (AA[0], BB[0], CC[0])]
    LEG_Y_A = LEG_Y_B = .208          # both legends on ONE baseline


    def frame(ax, ylab, last_row, yticks=(0, .5, 1)):
        """plain black left+bottom axes, as in the original"""
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(.7)
        ax.tick_params(length=2.2, width=.7, color=INK, labelsize=FST, pad=1.8, labelcolor=INK)
        ax.set_xlim(-.62, N - .38)
        ax.set_xticks(X)
        ax.set_xticklabels(TAGS if last_row else [], fontsize=FST, color=INK)
        ax.set_yticks(list(yticks))
        ax.set_yticklabels([("0" if t == 0 else "1" if t == 1 else f"{t:g}".lstrip("0"))
                            for t in yticks], fontsize=FST, color=INK)
        ax.set_ylabel(ylab, fontsize=FSL, color=INK, labelpad=2.4, linespacing=1.15)


    def ptitle(ax, s):
        """title drawn in FIGURE coords at the column's left edge: immune to axes clipping"""
        fig.canvas.draw()
        x0 = ax.get_position().x0
        fig.text(x0 - .012, .965, s, fontsize=FSP, color=INK, ha="left", va="top",
                 fontweight="bold")


    # ---------------------------------------------------------------- (a) structural strips
    ptitle(AA[0], "(a) Structural Accessibility")
    for ax, name in zip(AA, ["Slot", "Request", "Domain"]):
        d = D["struct"][name]
        frame(ax, f"{name}\nF1", ax is AA[-1])
        ax.set_ylim(-.05, 1.10)
        # PCA and shuffled sit within ~.04 of each other in the real data, so the four series
        # are dodged on x; undodged the shuffled control disappears underneath PCA entirely.
        DX = .20
        ax.scatter([i - DX for i in X], d["full"], s=7*MS, marker="o", facecolors="none",
                   edgecolors=BLUE, lw=.55, alpha=.55, zorder=2)
        ax.scatter([i - DX for i in X], d["sup"], s=13*MS, marker="o", c=BLUE, lw=0, zorder=5)
        ax.scatter(X, d["pca"], s=11*MS, marker="D", c=GRAY, lw=0, zorder=4)
        ax.scatter([i + DX for i in X], d["shf"], s=20*MS, marker="+", c=ORANGE, lw=.85, zorder=3)

    AA[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=3.0*MSL, mfc=BLUE, mec="none",
                                 label="Supervised"),
                          Line2D([], [], ls="", marker="o", ms=3.0*MSL, mfc="none", mec=BLUE,
                                 mew=.55, alpha=.6, label="Full"),
                          Line2D([], [], ls="", marker="D", ms=2.7*MSL, mfc=GRAY, mec="none",
                                 label="PCA"),
                          Line2D([], [], ls="", marker="+", ms=3.6*MSL, mec=ORANGE, mew=.85,
                                 label="Shuffled")],
                 loc="upper left", bbox_to_anchor=(LEG_X[0], LEG_Y_A), ncol=4,
                 bbox_transform=fig.transFigure, frameon=False,
                 fontsize=FSG, handletextpad=.26, columnspacing=.62, labelcolor=INK)

    # ---------------------------------------------------- (b) exact value accessibility
    ptitle(BB[0], "(b) Exact Value Accessibility")
    frame(BB[0], "Exact-value\naccuracy", False)
    BB[0].set_ylim(-.05, 1.10)
    for i in X:
        BB[0].plot([i, i], [D["pre"][i], D["mention"][i]], color=GRAY, lw=.65, zorder=2,
                   solid_capstyle="round")
    BB[0].scatter(X, D["mention"], s=14*MS, marker="o", c=BLUE, lw=0, zorder=4)
    BB[0].scatter(X, D["pre"], s=13*MS, marker="s", c=GRAY, lw=0, zorder=4)
    BB[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=3.0*MSL, mfc=BLUE, mec="none",
                                 label="Historical mention"),
                          Line2D([], [], ls="", marker="s", ms=2.8*MSL, mfc=GRAY, mec="none",
                                 label="Decision site")],
                 loc="upper left", bbox_to_anchor=(-.155, 1.255), ncol=2, frameon=False,
                 fontsize=FSG, handletextpad=.18, columnspacing=.22, labelcolor=INK)

    # SGD replication as its own row. The original floated this in a box over the dumbbells,
    # where it covered them; a second row costs the same height and stays legible.
    frame(BB[1], "SGD\naccuracy", True)
    BB[1].set_ylim(-.05, 1.10)
    g = D["sgd"]
    BB[1].scatter([i - .17 for i in X], g["old"], s=8*MS, marker="o", facecolors="none",
                  edgecolors=BLUE, lw=.55, zorder=3)
    BB[1].scatter([i + .17 for i in X], g["new"], s=10*MS, marker="o", c=BLUE, lw=0, zorder=3)
    BB[1].scatter(X, g["pre_new"], s=10*MS, marker="s", c=GRAY, lw=0, zorder=3)
    BB[1].legend(handles=[Line2D([], [], ls="", marker="o", ms=2.6*MSL, mfc="none", mec=BLUE,
                                 mew=.55, label="Old"),
                          Line2D([], [], ls="", marker="o", ms=2.6*MSL, mfc=BLUE, mec="none",
                                 label="New"),
                          Line2D([], [], ls="", marker="s", ms=2.5*MSL, mfc=GRAY, mec="none",
                                 label="At decision site")],
                 loc="upper left", bbox_to_anchor=(LEG_X[1], LEG_Y_B), ncol=3,
                 bbox_transform=fig.transFigure, frameon=False,
                 fontsize=FSG, handletextpad=.24, columnspacing=.62, labelcolor=INK)

    # ------------------------------------------------ (c) current binding vs native behaviour
    ptitle(CC[0], "(c) Current Binding vs. Behavior")
    frame(CC[0], "Readout\naccuracy", False)
    CC[0].set_ylim(-.05, 1.10)
    for i in X:
        CC[0].plot([i, i], [D["pre_current_lo"][i], D["pre_current_hi"][i]], color=BLUE,
                   lw=.7, alpha=.5, zorder=3, solid_capstyle="round")
    CC[0].scatter(X, D["pre_current"], s=14*MS, marker="o", c=BLUE, lw=0, zorder=4)
    CC[0].text(.5, 1.035, "Frozen Decision-Site Readout", transform=CC[0].transAxes,
               fontsize=FSG, color=INK, ha="center", va="bottom")

    frame(CC[1], "Counterfactual-\npair accuracy", True)
    CC[1].set_ylim(-.05, 1.10)
    for i in X:
        CC[1].plot([i, i], [D["switchpair_lo"][i], D["switchpair_hi"][i]], color=ORANGE,
                   lw=.7, alpha=.5, zorder=3, solid_capstyle="round")
    CC[1].scatter(X, D["switchpair"], s=16*MS, marker="^", c=ORANGE, lw=0, zorder=4)
    CC[1].text(.5, 1.035, "Unmodified Model", transform=CC[1].transAxes,
               fontsize=FSG, color=INK, ha="center", va="bottom")

    fig.savefig(out)
    plt.close(fig)


def figure3(data, out):
    """Causal source influence and natural failure responses."""
    MODELS, D = data["models"], data["values"]
    N = len(MODELS); X = list(range(N)); P = D["prof"]
    W, H = 7.2 * CANVAS, 2.95 * CANVAS
    fig = plt.figure(figsize=(W, H))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.0, 1.02],
                             left=.078, right=.995, bottom=.098, top=.815, wspace=.31)
    axA = fig.add_subplot(outer[0])
    axB = fig.add_subplot(outer[1])
    CC = [fig.add_subplot(g) for g in
          outer[2].subgridspec(3, 1, height_ratios=[0.40, 1.0, 0.85], hspace=.90)]

    fig.canvas.draw()
    LEG_X = [ax.get_position().x0 - .012 for ax in (axA, axB, CC[0])]


    def spines(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(.7)
        ax.tick_params(length=2.2, width=.7, color=INK, labelsize=FST, pad=1.8, labelcolor=INK)


    def ptitle(ax, s):
        x0 = ax.get_position().x0
        fig.text(x0 - .012, .975, s, fontsize=FSP, color=INK, ha="left", va="top",
                 fontweight="bold")


    # ------------------------------------------------------------------ (a) matched validity
    ptitle(axA, "(a) Source Influence vs. Validity")
    spines(axA)
    axA.axhline(0, color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
    for i in X:
        axA.plot([i, i], [D["cur"][i], D["sup"][i]], color=GRAY, lw=.65, zorder=2,
                 solid_capstyle="round")
        axA.plot([i - .13, i - .13], [D["cur_lo"][i], D["cur_hi"][i]], color=BLUE, lw=.6,
                 alpha=.55, zorder=3)
        axA.plot([i + .13, i + .13], [D["sup_lo"][i], D["sup_hi"][i]], color=ORANGE, lw=.6,
                 alpha=.55, zorder=3)
    axA.scatter([i - .13 for i in X], D["cur"], s=13 * MS, marker="o", c=BLUE, lw=0, zorder=5)
    axA.scatter([i + .13 for i in X], D["sup"], s=13 * MS, marker="s", c=ORANGE, lw=0, zorder=5)
    axA.set_xlim(-.62, N - .38); axA.set_ylim(-23.5, 3.2)
    axA.set_xticks(X); axA.set_xticklabels(MODELS, fontsize=FST, color=INK)
    axA.set_yticks([0, -5, -10, -15, -20])
    axA.set_yticklabels(["0", "-5", "-10", "-15", "-20"], fontsize=FST, color=INK)
    axA.set_ylabel("$\\Delta$ support after\nsource masking", fontsize=FSL, color=INK,
                   labelpad=2.4, linespacing=1.15)
    axA.annotate("", xy=(-.30, -21.4), xytext=(-.30, -15.0),
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=.55, mutation_scale=4))
    axA.text(-.02, -18.2, "stronger\ninfluence", fontsize=FSG, color=GRAY, ha="left",
             va="center", linespacing=1.12)
    axA.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.0 * MSL, mfc=BLUE, mec="none",
                               label="Current"),
                        Line2D([], [], ls="", marker="s", ms=2.8 * MSL, mfc=ORANGE, mec="none",
                               label="Superseded")],
               loc="upper left", bbox_to_anchor=(-.018, 1.015), ncol=2, frameon=False,
               fontsize=FSG, handletextpad=.26, columnspacing=.72, labelcolor=INK)

    # -------------------------------------------------------------- (b) temporal dependence
    ptitle(axB, "(b) Dependence After an Update")
    spines(axB)
    LAG = [0, 1, 2, 3, 4]
    for i in range(N):
        axB.plot(LAG, D["c_new"][i], color=BLUE, lw=.4, alpha=.30, zorder=2)
        axB.plot(LAG, D["c_old"][i], color=ORANGE, lw=.4, alpha=.30, zorder=2)
    mean_new = [sum(D["c_new"][i][t] for i in range(N)) / N for t in range(5)]
    mean_old = [sum(D["c_old"][i][t] for i in range(N)) / N for t in range(5)]
    axB.plot(LAG, mean_new, color=BLUE, lw=1.15, zorder=5, solid_capstyle="round")
    axB.plot(LAG, mean_old, color=ORANGE, lw=1.15, zorder=5, solid_capstyle="round")
    axB.scatter(LAG, mean_new, s=13 * MS, marker="o", c=BLUE, lw=0, zorder=6)
    axB.scatter(LAG, mean_old, s=13 * MS, marker="o", c=ORANGE, lw=0, zorder=6)
    axB.set_xlim(-.30, 4.30); axB.set_ylim(0, 34)
    axB.set_xticks(LAG)
    axB.set_xticklabels(["$\\tau_0$", "$+1$", "$+2$", "$+3$", "$+4$"], fontsize=FST, color=INK)
    axB.set_yticks([0, 10, 20, 30]); axB.set_yticklabels(["0", "10", "20", "30"], fontsize=FST)
    axB.set_ylabel("Dependence on\noriginal mention", fontsize=FSL, color=INK, labelpad=2.4,
                   linespacing=1.15)
    axB.set_xlabel("Update step", fontsize=FSL, color=INK, labelpad=1.6)
    axB.legend(handles=[Line2D([], [], color=BLUE, lw=1.15, marker="o", ms=2.6 * MSL,
                               mfc=BLUE, mec="none", label="New source"),
                        Line2D([], [], color=ORANGE, lw=1.15, marker="o", ms=2.6 * MSL,
                               mfc=ORANGE, mec="none", label="Old source")],
               loc="upper right", bbox_to_anchor=(.995, 1.015), ncol=1, frameon=False,
               fontsize=FSG, handletextpad=.26, labelcolor=INK)

    # ------------------------------------------------------------------- (c) failure profiles
    ptitle(CC[0], "(c) Profiles and Slot Forcing")
    PM = D["prof_models"]; NP = len(PM); PX = list(range(NP))
    PCOL = {"Structure": GRAY, "Binding": BLUE, "Deployment": ORANGE, "Ambiguous": PALE}
    bottom = [0.0] * NP
    for name in ("Structure", "Binding", "Deployment", "Ambiguous"):
        v = P[name]
        CC[0].bar(PX, v, bottom=bottom, width=.74, color=PCOL[name], lw=0, zorder=3)
        bottom = [b + x for b, x in zip(bottom, v)]
    for s in ("top", "right", "left", "bottom"):
        CC[0].spines[s].set_visible(False)
    CC[0].set_xlim(-.62, NP - .38); CC[0].set_ylim(0, 1)
    CC[0].set_xticks(PX); CC[0].set_xticklabels(PM, fontsize=FST, color=INK)
    CC[0].tick_params(axis="x", length=0, pad=1.4, labelcolor=INK)
    CC[0].set_yticks([])
    CC[0].text(-.95, .5, "Profile\nmix", fontsize=FSL, color=INK, ha="right", va="center",
               linespacing=1.15)
    CC[0].legend(handles=[Line2D([], [], ls="", marker="s", ms=2.5 * MSL, mfc=PCOL[k],
                                 mec="none", label=k)
                          for k in ("Structure", "Binding", "Deployment", "Ambiguous")],
                 loc="lower left", bbox_to_anchor=(-.035, 1.05), ncol=2, frameon=False,
                 fontsize=FSG, handletextpad=.24, columnspacing=.56, labelcolor=INK)

    # FORCE repair rate by profile: only Qwen-7B and Llama-8B have absolute per-profile rates
    spines(CC[1])
    FO = D["force_order"]; FX = list(range(len(FO)))
    for m, dx, mk, col in (("Q7", -.14, "o", BLUE), ("L8", +.14, "D", GRAY)):
        if m not in D["force"]:
            continue
        f = D["force"][m]
        for j in FX:
            CC[1].plot([j + dx, j + dx], [f["lo"][j], f["hi"][j]], color=col, lw=.6,
                       alpha=.55, zorder=3)
        CC[1].scatter([j + dx for j in FX], f["r"], s=13 * MS, marker=mk, c=col, lw=0, zorder=5)
    CC[1].set_xlim(-.55, len(FO) - .45); CC[1].set_ylim(-.05, 1.08)
    CC[1].set_xticks(FX)
    CC[1].set_xticklabels(["Struct.", "Bind.", "Deploy.", "Ambig."], fontsize=FST, color=INK)
    CC[1].set_yticks([0, .5, 1]); CC[1].set_yticklabels(["0", ".5", "1"], fontsize=FST)
    CC[1].set_ylabel("Force-Slot\nrepair", fontsize=FSL, color=INK, labelpad=2.4,
                     linespacing=1.15)
    CC[1].legend(handles=[h for h in (Line2D([], [], ls="", marker="o", ms=2.6 * MSL, mfc=BLUE, mec="none",
                                 label="Q7"),
                          Line2D([], [], ls="", marker="D", ms=2.4 * MSL, mfc=GRAY, mec="none",
                                 label="L8")) if h.get_label() in D["force"]],
                 loc="upper left", bbox_to_anchor=(.265, 1.14), ncol=1, frameon=False,
                 fontsize=FSG, handletextpad=.24, labelspacing=.25, labelcolor=INK)

    # Deployment - Structure contrast: the generalisable result, seven frozen checkpoints
    spines(CC[2])
    DM = D["ds_models"]; DX = list(range(len(DM)))
    CC[2].axhline(0, color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
    for j in DX:
        CC[2].plot([j, j], [D["ds_lo"][j], D["ds_hi"][j]], color=ORANGE, lw=.6, alpha=.6,
                   zorder=3)
    CC[2].scatter(DX, D["ds"], s=14 * MS, marker="^", c=ORANGE, lw=0, zorder=5)
    CC[2].set_xlim(-.55, len(DM) - .45); CC[2].set_ylim(-.62, 1.06)
    CC[2].set_xticks(DX); CC[2].set_xticklabels(DM, fontsize=FST, color=INK)
    CC[2].set_yticks([-.5, 0, .5, 1]); CC[2].set_yticklabels(["-.5", "0", ".5", "1"], fontsize=FST)
    CC[2].set_ylabel("Deploy.$-$\nStruct.", fontsize=FSL, color=INK, labelpad=2.4,
                     linespacing=1.15)
    fig.savefig(out)
    plt.close(fig)
