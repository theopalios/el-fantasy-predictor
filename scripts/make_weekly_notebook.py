"""Regenerate notebooks/weekly_picks.ipynb (keeps the notebook's cells in reviewable code)."""

import argparse
from pathlib import Path

import nbformat as nbf

argparse.ArgumentParser(description=__doc__).parse_args()

ROOT = Path(__file__).resolve().parents[1]

cells = [
    nbf.v4.new_markdown_cell(
        "# EuroLeague Fantasy: weekly picks\n\n"
        "Run this before each round's deadline (the first tip-off). A GitHub Action saves the app's\n"
        "line-ups at 14:41 UTC on game days; running after that uses the freshest injury news.\n\n"
        "1. Adjust the settings cell (budget, players you know are out, optional roster).\n"
        "2. **Run all**. It refreshes the data, trains the models on all history (1-2 min) and\n"
        "   picks the best 11 within your budget.\n"
        "3. With `SAVE = True` the result is saved under `recommendations/` (used for tracking).\n\n"
        "Line-ups are fetched live from the app on every run, so run it as late as possible\n"
        "before the deadline (the first tip-off). It needs an internet connection."
    ),
    nbf.v4.new_code_cell(
        "import pandas as pd\n"
        "from IPython.display import Markdown, display\n"
        "from elfantasy.weekly import recommend\n\n"
        "pd.set_option('display.max_columns', 20)\n"
        "pd.set_option('display.width', 200)"
    ),
    nbf.v4.new_markdown_cell("## Settings"),
    nbf.v4.new_code_cell(
        "MATCHDAY = None        # None = the next round; or a round number, e.g. 15\n"
        "BUDGET = 100.0         # your team value + bank if it has grown\n"
        "REFRESH = True         # fetch new box scores and the current player list first\n\n"
        "# Injury news the app has not picked up yet: 'OUT' (0%), 'DOUBTFUL' (30%),\n"
        "# 'PROBABLE' (75%) or 'FIT' (use the model even if the app lists him as out)\n"
        "OVERRIDES = {\n"
        "    # 'Mike James': 'OUT',\n"
        "}\n"
        "LOCKED = []            # players that must be in the squad\n"
        "EXCLUDED = []          # players to leave out\n\n"
        "# Optional: your current 10 players + coach (names) to get the best trades instead\n"
        "ROSTER = None          # e.g. ['Sasha Vezenkov', ..., 'Georgios Bartzokas']\n"
        "BANK = 0.0             # unspent credits\n"
        "MAX_TRADES = 4         # 4 per round; raise it during an unlimited window\n"
        "SAVE = True            # save the result to recommendations/ (set False for test runs)\n\n"
        "# Calibration (docs/live_review_r14_r19.md)\n"
        "PRICE_BLEND = False    # blend the model with the app's price (calibrates; not needed with the haircut)\n"
        "HAIRCUT = 'all'        # falling-minutes haircut: 'all' roles, 'bench' only, or 'off'"
    ),
    nbf.v4.new_code_cell(
        "rec = recommend(matchday=MATCHDAY, budget=BUDGET, overrides=OVERRIDES, locked=LOCKED,\n"
        "                excluded=EXCLUDED, roster=ROSTER, bank=BANK, max_trades=MAX_TRADES,\n"
        "                refresh=REFRESH, price_blend=PRICE_BLEND, haircut=HAIRCUT)\n"
        "print(f'Round {rec.matchday} | deadline {rec.deadline:%a %d %b %H:%M} UTC | '\n"
        "      f'expected {rec.squad.objective:.1f} pts | cost {rec.squad.cost:.1f} / {rec.budget:.1f}')\n"
        "for n in rec.notes:\n"
        "    print('note:', n)"
    ),
    nbf.v4.new_markdown_cell("## Best 11\n\n`exp_pts` = P(plays) × points if he plays × reliability "
                             "(falling-minutes haircut). Captain marked (C)."),
    nbf.v4.new_code_cell("display(rec.squad_table())\nrec.coach_pick()"),
    nbf.v4.new_markdown_cell("## Captain shortlist"),
    nbf.v4.new_code_cell("rec.captain_shortlist()"),
    nbf.v4.new_markdown_cell("## Rankings by position"),
    nbf.v4.new_code_cell(
        "for pos in ('G', 'F', 'C'):\n"
        "    display(Markdown(f'### {pos}'))\n"
        "    display(rec.rankings(pos, n=10))"
    ),
    nbf.v4.new_markdown_cell("## Value picks (expected points per credit)"),
    nbf.v4.new_code_cell("rec.value_picks(n=12)"),
    nbf.v4.new_markdown_cell("## Coaches"),
    nbf.v4.new_code_cell("rec.coach_table()"),
    nbf.v4.new_markdown_cell(
        "## Why these picks\n\nEach feature's contribution (fantasy points) to the prediction, "
        "relative to the average player."
    ),
    nbf.v4.new_code_cell(
        "for name in rec.squad_table()['name']:\n"
        "    display(Markdown(f'**{name}**'))\n"
        "    display(rec.why(name).head(5))"
    ),
    nbf.v4.new_markdown_cell("## Trades for your roster (if `ROSTER` is set)"),
    nbf.v4.new_code_cell(
        "if rec.trades:\n"
        "    print('Out:', ', '.join(rec.trades['out']) or 'none')\n"
        "    print('In: ', ', '.join(rec.trades['in']) or 'none')\n"
        "    print(f\"Expected gain: {rec.trades['gain']:+.1f} pts\")\n"
        "    display(Markdown('**Your squad after these trades**'))\n"
        "    display(rec.my_squad_table())\n"
        "    display(rec.coach_pick(rec.my_squad))\n"
        "else:\n"
        "    print('No roster given.')"
    ),
    nbf.v4.new_markdown_cell("## Save"),
    nbf.v4.new_code_cell("if SAVE:\n    print('saved to', rec.save())\nelse:\n    print('not saved (SAVE = False)')"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
out = ROOT / "notebooks" / "weekly_picks.ipynb"
nbf.write(nb, out)
print("wrote", out)
