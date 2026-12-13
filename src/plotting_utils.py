"""Shared matplotlib style helpers for AutoFOIL.

Copied from Transition_MFSM/plotting_functions.py so AutoFOIL has no
cross-project dependencies.
"""
import matplotlib.pyplot as plt

label_font = {'weight': 'bold', 'size': 14}
title_font = {'weight': 'bold', 'size': 16}
TICK_FONT_SIZE = 12


def grid_lines(ax=None, tick_font=TICK_FONT_SIZE):
    """Draw major/minor grid lines and tick sizes on ``ax``.

    ``ax`` defaults to the current axes, so ``grid_lines()`` keeps working for
    single-axes pyplot code; pass an axes explicitly when looping over
    subplots.
    """
    ax = plt.gca() if ax is None else ax
    ax.minorticks_on()
    ax.grid(which='major', linewidth=0.8, color='dimgray', zorder=1)
    ax.grid(which='minor', linewidth=0.6, color='darkgray', zorder=1)
    ax.tick_params(axis='both', labelsize=tick_font)
    return ax
