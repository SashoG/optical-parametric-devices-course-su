"""Decimal comma on matplotlib tick labels (Bulgarian convention).

Usage (before creating figures):
    import sys; sys.path.insert(0, '<path to common>')
    import figcomma; figcomma.use()
Uses the Bulgarian locale (on Windows it is built in). On Linux it needs bg_BG.UTF-8 (Debian: apt-get install locales;
echo 'bg_BG.UTF-8 UTF-8' >> /etc/locale.gen; locale-gen).
Without it the figures are still drawn, with a decimal point.
Text you format yourself (annotations, legends, f-strings) is not touched:
use figcomma.num(x, fmt) for those.
"""
import locale
import warnings
import matplotlib

def use():
    for loc in ('bg_BG.UTF-8', 'bg_BG.utf8', 'bg_BG', 'bg-BG', 'Bulgarian_Bulgaria.1251', 'Bulgarian'):
        try:
            locale.setlocale(locale.LC_NUMERIC, loc)
            break
        except locale.Error:
            continue
    else:
        warnings.warn('Bulgarian locale not found: tick labels keep the decimal point (see module docstring)')
        return
    matplotlib.rcParams['axes.formatter.use_locale'] = True

def num(x, fmt='{:g}'):
    """Format a number with a decimal comma for labels/annotations."""
    return fmt.format(x).replace('.', ',')
